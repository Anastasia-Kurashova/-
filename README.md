# Практика 2 — Архитектура решений Physical AI

Задача: PandaPickCube (MuJoCo Playground); обучение PPO через RSL-RL.
Исходный учебный репозиторий: https://git.sourcecraft.dev/practicum/ap-physicalai-1 (commit 70ea0fe).

Пять контролируемых запусков: baseline, изменение числа итераций, два изменения весов награды, отдельный эксперимент с learning rate. Из-за отсутствия CUDA выбран компактный бюджет CPU: 64 среды, 101 итерация для контроля и трёх модификаций, 51 для эксперимента масштаба. Это сокращённая версия относительно учебных 1001/500 итераций; качество моделей может быть ниже рекомендованного.

Общий seed обучения: 1. Оценка: 10 эпизодов, seed=42, критерий успеха — расстояние куба от цели менее 0.05 м в конце эпизода. Весовые изменения сравниваются по SR отдельно от численного mean_reward, поскольку меняется шкала награды.

## Воспроизведение

Зависимости: Python 3.12, PyTorch 2.7.1 CPU, `playground[learning]==0.1.0`, `jax==0.6.2`, `jaxlib==0.6.2`, `mujoco==3.5.0`, `mujoco-mjx==3.5.0`, `rsl-rl-lib==5.5.2` (интерфейс actor/critic). Скачивание ресурсов Menagerie выполняется библиотекой при первом запуске.

```bash
python3 train.py --exp_name baseline --num_envs 64 --max_iters 101 --save_interval 25
python3 train.py --exp_name max_iters_50 --num_envs 64 --max_iters 51
python3 train.py --exp_name box_target_strong --num_envs 64 --max_iters 101 --reward_key box_target --reward_value 40
python3 train.py --exp_name qpos_strong --num_envs 64 --max_iters 101 --reward_key robot_target_qpos --reward_value 30
python3 train.py --exp_name lr_3e_4 --num_envs 64 --max_iters 101 --learning_rate 0.0003
python3 inference.py --checkpoint logs/baseline/model_100.pt --episodes 10 --seed 42 --headless
python3 scripts/summarize.py
```

Фактический baseline был запущен с исходным бюджетом 1001 итерация, при ограничении ресурсов для сравнения выбран сохранённый checkpoint `model_100.pt` (101 выполненное обновление, индексация с нуля). Логи содержат и более поздние строки; в сравнении используются только строки до выбранного чекпоинта.

`HYPOTHESES.md` — гипотезы; `results/` — таблица и график на основе фактических логов; `logs/` — конфигурации, логи и чекпоинты. Незавершённые показатели в таблице не заменяются вымышленными данными.

## Результаты экспериментов

| Эксперимент | Итерации | Mean reward | SR | Время, с |
|---|---:|---:|---:|---:|
| baseline | 101 | 295.40 | 0/10 | 204.06 |
| max_iters_50 | 51 | 261.92 | 0/10 | 93.38 |
| box_target_strong | 101 | 367.23 | 0/10 | 142.17 |
| qpos_strong | 101 | 3820.58 | 0/10 | 135.69 |
| lr_3e_4 | 101 | 290.97 | 0/10 | 102.03 |

Полный анализ: [REPORT.md](REPORT.md). Таблица: [comparison.csv](results/comparison.csv).

![Кривые обучения](results/training_curves.png)

Все пять запусков и 50 эпизодов оценки выполнены, но при сокращённом бюджете SR равен 0/10. Это измеренный отрицательный результат, не демонстрация решения задачи.

## Дополнительные прогоны

См. раздел 8 REPORT.md: обучен исходный baseline до checkpoint 1000, исправлена нормализация наблюдений, проведено дообучение с усиленной целевой наградой. Для воспроизведения пяти ранних запусков после исправления нормализации добавьте `--no-obs-normalization` к командам train.py. Все 50 дополнительных эпизодов оценки также дали отрицательный результат по SR.
