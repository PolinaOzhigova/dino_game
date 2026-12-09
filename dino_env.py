"""
Домашняя работа 1. Игра: Dino Runner (Chrome T-Rex), 2D-аркада.

Описание в терминах MDP. Агент (динозавр) бежит вправо, навстречу ему едут
препятствия: кактусы (на земле, через них надо прыгать) и птицы (в воздухе,
под ними надо пригнуться). Скорость игры постепенно растёт.

Состояние s = (y, vy, d, h, w, v): высота динозавра над землёй, его
вертикальная скорость, расстояние до ближайшего препятствия, высота
препятствия над землёй (0 = кактус, >0 = птица), ширина препятствия и
текущая скорость игры. Действия A = {0: ничего, 1: прыжок, 2: пригнуться}.
Переходы P(s'|s,a): детерминированная физика (гравитация, движение
препятствий), стохастическая только генерация новых препятствий (тип и
интервал случайны). Награда R: +1 за каждый шаг выживания, -10 при
столкновении. Эпизод заканчивается при столкновении (terminated) или по
лимиту шагов (truncated). Коэффициент дисконтирования gamma = 0.99.
Если агент видит весь вектор s, марковское свойство выполнено, это MDP.

Описание как POMDP (partial=True). Агенту не видна вертикальная скорость
vy и препятствия дальше радиуса обзора VIEW (тогда d = VIEW, h = w = 0).
Наблюдение o = O(s) теряет информацию: по одному кадру нельзя понять,
летит динозавр вверх или вниз, и неизвестно, что появится за краем обзора.
Получается POMDP (S, A, P, R, Omega, O, gamma), и агенту нужна память
(стек кадров или RNN), чтобы восстановить belief-состояние. Настоящая игра
по пикселям экрана тоже POMDP: одна картинка не содержит скорости.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

GROUND, GRAVITY, JUMP_V = 0.0, -2.0, 12.0
DINO_X, DINO_W, DINO_H, DUCK_H = 5.0, 4.0, 8.0, 4.0
VIEW, MAX_D = 60.0, 100.0
IMG_H, IMG_W = 48, 80  # пиксельная версия: 1 пиксель = 1 единица


class DinoRunnerEnv(gym.Env):
    metadata = {"render_modes": ["ansi", "rgb_array"]}

    def __init__(self, partial=False, max_steps=2000, render_mode=None):
        self.partial, self.max_steps, self.render_mode = partial, max_steps, render_mode
        self.action_space = spaces.Discrete(3)
        if partial:  # y, d, h, w, v
            low, high = [0, 0, 0, 0, 0], [50, VIEW, 20, 10, 5]
        else:        # y, vy, d, h, w, v
            low, high = [0, -30, 0, 0, 0, 0], [50, 30, MAX_D, 20, 10, 5]
        self.observation_space = spaces.Box(np.array(low, np.float32), np.array(high, np.float32))

    def _new_obstacle(self, start):
        bird = self.np_random.random() < 0.3 and self.speed > 1.5
        h = float(self.np_random.choice([5.0, 9.0])) if bird else 0.0  # птица низко/высоко
        w = 4.0 if bird else float(self.np_random.integers(2, 6))
        # зазор в "шагах", чтобы между препятствиями всегда успеть приземлиться
        return [start + 2 * self.speed * self.np_random.uniform(15, 30), h, w]

    def _obs(self):
        d, h, w = self.obs_list[0]
        d = max(d - (DINO_X + DINO_W), 0.0)
        if self.partial:
            if d > VIEW:
                d, h, w = VIEW, 0.0, 0.0
            o = [self.y, d, h, w, self.speed]
        else:
            o = [self.y, self.vy, min(d, MAX_D), h, w, self.speed]
        return np.array(o, np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.y = self.vy = 0.0
        self.speed, self.t, self.ducking = 1.0, 0, False
        self.obs_list = [self._new_obstacle(30.0)]
        return self._obs(), {}

    def step(self, action):
        on_ground = self.y <= GROUND
        self.ducking = action == 2 and on_ground
        if action == 1 and on_ground:
            self.vy = JUMP_V
        self.vy += GRAVITY if not on_ground or self.vy > 0 else 0.0
        self.y = max(self.y + self.vy, GROUND)
        if self.y == GROUND and self.vy < 0:
            self.vy = 0.0

        for o in self.obs_list:
            o[0] -= self.speed * 2
        if self.obs_list[0][0] + self.obs_list[0][2] < DINO_X:
            self.obs_list.pop(0)
        if not self.obs_list or self.obs_list[-1][0] < 70:
            last = self.obs_list[-1][0] if self.obs_list else 30.0
            self.obs_list.append(self._new_obstacle(max(last, 70.0)))
        self.speed = min(1.0 + self.t / 500, 3.0)
        self.t += 1

        x, h, w = self.obs_list[0]
        top = self.y + (DUCK_H if self.ducking else DINO_H)
        obs_bottom, obs_top = h, h + (4.0 if h > 0 else 6.0)
        hit = x < DINO_X + DINO_W and x + w > DINO_X and self.y < obs_top and top > obs_bottom

        reward = -10.0 if hit else 1.0
        return self._obs(), reward, hit, self.t >= self.max_steps, {}

    def render(self):
        return self.frame() if self.render_mode == "rgb_array" else self.text()

    def frame(self):
        """Картинка IMG_H x IMG_W x 3 (uint8): земля, динозавр, препятствия."""
        img = np.zeros((IMG_H, IMG_W), np.uint8)
        g = IMG_H - 4  # строка земли
        img[g:] = 80

        def box(x0, x1, y0, y1, color):
            x0, x1 = max(int(x0), 0), min(int(x1), IMG_W)
            r0, r1 = max(g - int(y1), 0), g - int(y0)
            if x0 < x1 and r0 < r1:
                img[r0:r1, x0:x1] = color

        top = DUCK_H if self.ducking else DINO_H
        box(DINO_X, DINO_X + DINO_W, self.y, self.y + top, 255)
        for x, h, w in self.obs_list:
            box(x, x + w, h, h + (4 if h > 0 else 6), 160)
        return np.repeat(img[:, :, None], 3, axis=2)

    def text(self):
        row_air, row_gnd = [" "] * 60, ["_"] * 60
        for x, h, w in self.obs_list:
            for i in range(int(x), int(x + w)):
                if 0 <= i < 60:
                    (row_air if h > 0 else row_gnd)[i] = "v" if h > 0 else "#"
        (row_air if self.y > 3 else row_gnd)[int(DINO_X)] = "D"
        return "".join(row_air) + "\n" + "".join(row_gnd)


gym.register(id="DinoRunner-v0", entry_point=DinoRunnerEnv)

if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    for partial in (False, True):
        env = DinoRunnerEnv(partial=partial)
        check_env(env)
        obs, _ = env.reset(seed=0)
        total, done = 0.0, False
        while not done:  # простая эвристика: прыгать перед кактусом, пригибаться под птицей
            d, h = (obs[1], obs[2]) if partial else (obs[2], obs[3])
            a = 0 if d > 6 else (2 if h > 0 else 1)
            obs, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        print(("POMDP" if partial else "MDP"), "return:", total)
