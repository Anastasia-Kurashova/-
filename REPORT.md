# Практическая работа №2. Архитектура решений
## 1. Цель работы
Исследовать влияние масштаба обучения, структуры награды и гиперпараметра PPO на поведение манипулятора PandaPickCube. Сравнить оптимизируемую награду с фактическим выполнением задачи.
## 2. Условия эксперимента
MuJoCo Playground, PPO (RSL-RL), CPU, 64 параллельных среды, 150 шагов в эпизоде, 40 шагов на итерацию, seed=1. Размер сети: 512–256–128. На каждом запуске изменён только исследуемый параметр. Из-за отсутствия GPU выбран сокращённый бюджет 101/51 итерация (вместо рекомендованных 1001/500). В исходном запуске baseline выбран промежуточный checkpoint model_100.pt; нумерация с нуля.
Оценка всех моделей в одной исходной среде: 10 эпизодов, seed=42, порог успеха — расстояние куба от цели менее 0.05 м. Mean reward берётся из обучающего лога на выбранном чекпоинте; SR — из независимого инференса. Кривые обучения и исходные логи приложены. Время — сумма длительностей итераций до выбранного чекпоинта; запуск box_target_strong был возобновлён с model_50.pt после остановки среды, поэтому для повторённых индексов берётся последняя запись.
## 3. Таблица наблюдений
| Эксперимент | Изменение | Команда запуска | Mean reward | SR | Время, с | Поведение |
|---|---|---|---:|---:|---:|---|
| baseline | Без изменений | `python3 train.py --exp_name baseline --save_interval 25` | 295.4 | 0/10 | 204.06 | Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.375 м. |
| max_iters_50 | Масштаб: 101 → 51 итерация | `python3 train.py --exp_name max_iters_50 --num_envs 64 --max_iters 51` | 261.92 | 0/10 | 93.38 | Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.368 м. |
| box_target_strong | env_cfg.reward_config.scales.box_target = 40.0 | `python3 train.py --exp_name box_target_strong --num_envs 64 --max_iters 101 --reward_key box_target --reward_value 40` | 367.23 | 0/10 | 142.17 | Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.378 м. |
| qpos_strong | env_cfg.reward_config.scales.robot_target_qpos = 30.0 | `python3 train.py --exp_name qpos_strong --num_envs 64 --max_iters 101 --reward_key robot_target_qpos --reward_value 30` | 3820.58 | 0/10 | 135.69 | Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.368 м. |
| lr_3e_4 | cfg_dict["algorithm"]["learning_rate"] = 0.0003 | `python3 train.py --exp_name lr_3e_4 --num_envs 64 --max_iters 101 --learning_rate 0.0003` | 290.97 | 0/10 | 102.03 | Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.397 м. |

![Кривые обучения](results/training_curves.png)

## 4. Команды запуска
### baseline
Изменение: Без изменений
```bash
python3 train.py --exp_name baseline --save_interval 25
python3 inference.py --checkpoint logs/baseline/model_100.pt --episodes 10 --seed 42 --headless
```
### max_iters_50
Изменение: Масштаб: 101 → 51 итерация
```bash
python3 train.py --exp_name max_iters_50 --num_envs 64 --max_iters 51
python3 inference.py --checkpoint logs/max_iters_50/model_50.pt --episodes 10 --seed 42 --headless
```
### box_target_strong
Изменение: env_cfg.reward_config.scales.box_target = 40.0
```bash
python3 train.py --exp_name box_target_strong --num_envs 64 --max_iters 101 --reward_key box_target --reward_value 40
python3 inference.py --checkpoint logs/box_target_strong/model_100.pt --episodes 10 --seed 42 --headless
```
### qpos_strong
Изменение: env_cfg.reward_config.scales.robot_target_qpos = 30.0
```bash
python3 train.py --exp_name qpos_strong --num_envs 64 --max_iters 101 --reward_key robot_target_qpos --reward_value 30
python3 inference.py --checkpoint logs/qpos_strong/model_100.pt --episodes 10 --seed 42 --headless
```
### lr_3e_4
Изменение: cfg_dict["algorithm"]["learning_rate"] = 0.0003
```bash
python3 train.py --exp_name lr_3e_4 --num_envs 64 --max_iters 101 --learning_rate 0.0003
python3 inference.py --checkpoint logs/lr_3e_4/model_100.pt --episodes 10 --seed 42 --headless
```
## 5. Анализ результатов
- **max_iters_50:** изменение mean reward относительно контроля: -33.48; SR — 0/10 против 0/10. Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.368 м.
- **box_target_strong:** изменение mean reward относительно контроля: +71.83; SR — 0/10 против 0/10. Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.378 м.
- **qpos_strong:** изменение mean reward относительно контроля: +3525.18; SR — 0/10 против 0/10. Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.368 м.
- **lr_3e_4:** изменение mean reward относительно контроля: -4.43; SR — 0/10 против 0/10. Подъём куба: 0/10; доставлено к цели: 0/10; среднее расстояние до цели: 0.397 м.

Эксперимент масштаба сократил измеренное время с 204.1 до 93.4 с (на 54.2%), а mean reward снизился. Усиление box_target повысило mean reward на 71.83, но не изменило SR. Усиление robot_target_qpos дало 3820.58 при SR 0/10: политика получает большой вклад за сохранение позы, хотя куб не доставлен. Все 50 оценочных эпизодов завершились без успешной доставки; из-за сокращённого бюджета различия по успешности оказались неразличимы.

При изменении весов награды её численные значения не означают автоматически лучшую способность переносить куб. Для оценки решения задачи используется SR. Сокращённый бюджет не позволяет делать выводы о сходимости или максимальном качестве модели.
## 6. Самостоятельный эксперимент
До запуска была сформулирована гипотеза: снижение learning rate с 0.001 до 0.0003 может уменьшить величину шагов обновления и замедлить рост награды при одинаковом количестве итераций. Остальные параметры зафиксированы.
Фактическая средняя награда: 290.97 против 295.40 у baseline. SR: 0/10 против 0/10. Наблюдаемое снижение награды согласуется с гипотезой. На одной паре запусков нельзя доказать устойчивость обучения.

## 7. Вывод
Практика демонстрирует методику контролируемого эксперимента: сравнение конфигураций на фиксированных начальных условиях, сохранение чекпоинтов и независимая оценка. Mean reward отражает оптимизируемую функцию награды, а SR — достижение цели. Отрицательный результат при малом бюджете обучения является наблюдением, а не доказательством невозможности решения задачи. Для достижения рекомендованного качества необходим более длительный прогон на GPU.

## 8. Дополнительная диагностика и попытки улучшения

Для проверки ограничения вычислительного бюджета проведены дополнительные прогоны. Обнаружено, что адаптер конфигурации RSL-RL не переносил флаг empirical_normalization в actor/critic; исправлена передача настройки и загрузка сохранённой конфигурации при оценке. В исходной таблице оставлены сопоставимые ранние прогоны. Для их воспроизведения после исправления следует добавить к каждой команде обучения `--no-obs-normalization`.

| Чекпоинт | Среды | Mean reward при оценке в исходной среде | Захват | SR |
|---|---:|---:|---:|---:|
| baseline_long/model_1000.pt | 64 | 423.98 | 0/10 | 0/10 |
| baseline_normalized/model_150.pt | 128 | 471.07 | 0/10 | 0/10 |
| baseline_normalized/model_350.pt | 128 | 684.00 | 0/10 | 0/10 |
| baseline_normalized/model_500.pt | 128 | 689.56 | 0/10 | 0/10 |
| box_target_warm/model_600.pt | 128 | 685.16 | 0/10 | 0/10 |

Последний эксперимент — дообучение от model_500.pt с весом box_target=40, не независимый запуск и не замена эксперимента из основной таблицы. В оценке сохранена исходная функция награды. Улучшение приближения захвата к кубу не привело к устойчивому подъёму: к концу обучения нормализованной модели компонент gripper_box достигал около 0.95, тогда как box_target оставался около 0.08. Вероятно, политика нашла локально выгодную стратегию приближения без захвата. Причина требует проверки по визуальным траекториям. Увеличение целевой награды при дообучении не устранило проблему. Успешное решение задачи не подтверждено.

Команды дополнительных прогонов (этапы возобновления):
```bash
python3 train.py --exp_name baseline_long --num_envs 64 --max_iters 151 --save_interval 25 --no-obs-normalization
python3 train.py --exp_name baseline_long --num_envs 64 --max_iters 851 --save_interval 25 --resume logs/baseline_long/model_150.pt --no-obs-normalization
python3 train.py --exp_name baseline_normalized --num_envs 128 --max_iters 151 --save_interval 25
python3 train.py --exp_name baseline_normalized --num_envs 128 --max_iters 201 --save_interval 25 --resume logs/baseline_normalized/model_150.pt
python3 train.py --exp_name baseline_normalized --num_envs 128 --max_iters 151 --save_interval 25 --resume logs/baseline_normalized/model_350.pt
python3 train.py --exp_name box_target_warm --num_envs 128 --max_iters 101 --save_interval 25 --resume logs/baseline_normalized/model_500.pt --reward_key box_target --reward_value 40
```

Оценка каждого перечисленного чекпоинта: `python3 inference.py --checkpoint logs/<путь из таблицы> --episodes 10 --seed 42 --headless`. Исходные логи оценки приложены. Итоговое качество модели ниже целевого; требуется дальнейшее исследование стратегии захвата.
