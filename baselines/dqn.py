import random
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent))
from dino_env import DinoRunnerEnv  # noqa: E402


def make_env(max_steps=1000):
    # агент видит только картинку; 4 последних кадра, чтобы была видна скорость
    env = DinoRunnerEnv(render_mode="rgb_array", max_steps=max_steps)
    env = gym.wrappers.AddRenderObservation(env, render_only=True)
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, 4)
    return env  # obs: (4, 48, 80) uint8


class QNetwork(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 8, stride=4), nn.ReLU(),   # -> 16 x 11 x 19
            nn.Conv2d(16, 32, 4, stride=2), nn.ReLU(),  # -> 32 x 4 x 8
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, 256), nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        return self.net(x / 255.0)


class ReplayBuffer:
    def __init__(self, size, obs_shape):
        self.obs = np.zeros((size, *obs_shape), np.uint8)
        self.next_obs = np.zeros((size, *obs_shape), np.uint8)
        self.actions = np.zeros(size, np.int64)
        self.rewards = np.zeros(size, np.float32)
        self.dones = np.zeros(size, np.float32)
        self.size, self.pos, self.full = size, 0, False

    def add(self, o, a, r, o2, d):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i], self.next_obs[i], self.dones[i] = o, a, r, o2, d
        self.pos = (self.pos + 1) % self.size
        self.full = self.full or self.pos == 0

    def sample(self, n):
        idx = np.random.randint(0, self.size if self.full else self.pos, n)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.obs), t(self.actions), t(self.rewards), t(self.next_obs), t(self.dones)


def train(double=False, seed=0, total_steps=100_000, buffer_size=50_000, lr=1e-4, gamma=0.99,
          batch_size=32, learning_starts=5_000, train_freq=4, target_freq=1_000,
          eps_start=1.0, eps_end=0.05, eps_fraction=0.3, verbose=True):
    """double=False -> обычный DQN, double=True -> Double DQN. Остальное одинаково."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = make_env()
    n_actions = env.action_space.n

    q = QNetwork(n_actions)
    q_target = QNetwork(n_actions)
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    rb = ReplayBuffer(buffer_size, env.observation_space.shape)

    log_steps, log_returns = [], []
    obs, _ = env.reset(seed=seed)
    ep_return, t0 = 0.0, time.time()

    for step in range(total_steps):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (eps_fraction * total_steps))
        if random.random() < eps:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = q(torch.as_tensor(obs[None])).argmax(1).item()

        next_obs, reward, term, trunc, _ = env.step(action)
        rb.add(obs, action, reward, next_obs, float(term))  # при truncation не обнуляем бутстрап
        obs = next_obs
        ep_return += reward

        if term or trunc:
            log_steps.append(step)
            log_returns.append(ep_return)
            if verbose and len(log_returns) % 20 == 0:
                print(f"{'DDQN' if double else 'DQN'} seed={seed} step={step} "
                      f"return(last20)={np.mean(log_returns[-20:]):.1f} eps={eps:.2f} {time.time() - t0:.0f}s")
            obs, _ = env.reset()
            ep_return = 0.0

        if step >= learning_starts and step % train_freq == 0:
            o, a, r, o2, d = rb.sample(batch_size)
            with torch.no_grad():
                if double:
                    # Double DQN: действие выбирает онлайн-сеть, оценивает target-сеть
                    a2 = q(o2).argmax(1, keepdim=True)
                    next_q = q_target(o2).gather(1, a2).squeeze(1)
                else:
                    next_q = q_target(o2).max(1).values
                target = r + gamma * next_q * (1 - d)
            pred = q(o).gather(1, a[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(pred, target)  # Huber, стабильнее MSE
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()

        if step % target_freq == 0:
            q_target.load_state_dict(q.state_dict())

    env.close()
    return q, np.array(log_steps), np.array(log_returns)


def play(q, episodes=5, seed=100, record=False):
    """Жадная игра обученного агента. Возвращает награды (и кадры первого эпизода)."""
    env = make_env()
    returns, frames = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                action = q(torch.as_tensor(obs[None])).argmax(1).item()
            obs, r, term, trunc, _ = env.step(action)
            total += r
            done = term or trunc
            if record and ep == 0:
                frames.append(env.unwrapped.frame())
        returns.append(total)
    env.close()
    return returns, frames


if __name__ == "__main__":
    q, s, r = train(double=True, total_steps=8_000, learning_starts=1_000)
    assert len(r) > 0
    print("ok, greedy returns:", play(q, episodes=2)[0])
