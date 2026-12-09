# baselines: DQN и Double DQN на DinoRunner (пиксели)

`dqn.py` — DQN и Double DQN в одной функции `train(double=...)`; отличается только расчёт таргета.
Агент получает картинку 48×80 (оттенки серого, стек из 4 кадров), а не внутреннее состояние среды.
`train.ipynb` — обучение (3 сида × 2 алгоритма × 100k шагов), графики, сравнение, визуализация и выводы.
`results/` — сохранённые модели, логи наград, графики и gif с эпизодами.

## Запуск

```bash
pip install gymnasium torch numpy matplotlib imageio jupyter
cd baselines
python dqn.py                 # быстрая проверка (~30 с)
jupyter notebook train.ipynb  # Run All
```

Среда `dino_env.py` лежит в корне репозитория (ДЗ 1). Обучение всех 6 прогонов занимает около 20 минут на 2 ядрах CPU.
Если в `results/` уже есть прогоны, ноутбук их загружает. Чтобы переобучить, удалите `results/`.
