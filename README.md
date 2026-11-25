# Эвакуация людей из здания: мультиагентная модель толпы

## Назначение

Имитационная модель эвакуации людей с этажа корпуса ФРКТ БГУ. Движение людей описывается
клеточным автоматом с полем пола (статическое поле расстояний до выходов и динамическое поле
следов). Агенты-люди различаются скоростью и знанием выходов, могут паниковать и следовать за
толпой. Сравниваются механизмы координации: базовый (без координации), информаторы
(передают сведения о свободных и заблокированных выходах) и проводники.

## Требования к компьютеру

- Python 3.11 или новее
- Windows, macOS или Linux
- Обычный персональный компьютер, специальное оборудование не требуется

## Установка

```bash
git clone https://github.com/Crowd-evacuation/evacuation.git
cd evacuation
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Запуск демонстрации

```bash
python -m evacuation.run --config configs/base.yaml
```

Параметры (число агентов, механизм координации, seed, блокировка выхода) задаются в
конфигурационном файле или аргументами командной строки, например

```bash
python -m evacuation.run --config configs/base.yaml --n-agents 300 --mechanism informers --seed 7
```

## Запуск экспериментов

```bash
python experiments/run_batch.py --config configs/base.yaml
python experiments/plot_results.py
```

Результаты сохраняются в `results/` (CSV), графики строятся из этих файлов.

## Тесты

```bash
pytest
```

## Структура проекта

```
src/evacuation/   код модели
configs/          конфигурационные файлы
maps/             планы этажей
experiments/      скрипты экспериментов и графиков
results/          результаты экспериментов (CSV, графики)
docs/             документация, пояснительная записка
tests/            автоматические тесты
```

## Состав команды и роли

| Участник | Роль |
| --- | --- |
| [torylis](https://github.com/torylis) | тимлид; среда: план этажа, поля пола, модель, запуск |
| [Haron5647](https://github.com/Haron5647) | агенты (люди, проводники), визуализация |
| [rovarna](https://github.com/rovarna) | координация (информаторы, сообщения), метрики и эксперименты, оцифровка карты |

## Лицензия

MIT, см. файл `LICENSE`.
