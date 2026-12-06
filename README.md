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

Анимация эвакуации с 6-го этажа корпуса ФРКТ:

```bash
python -m evacuation.run --config configs/frkt.yaml
```

Параметры (число агентов, механизм координации, seed, блокировка выхода, пожар) задаются в
конфигурационном файле или аргументами командной строки. Без анимации, только итог прогона:

```bash
python -m evacuation.run --config configs/frkt.yaml --no-viz --n-agents 200 --mechanism informers --seed 7
```

Механизмы координации: `baseline`, `informers`, `guides` и `combined` (информаторы и
проводники вместе). Конфиг `configs/base.yaml` задаёт маленькую тестовую комнату и значения
всех параметров по умолчанию.

## Веб-страница

```bash
python -m evacuation.web
```

Страница откроется в браузере (адрес `http://127.0.0.1:8050/`). Сначала идёт режим подготовки:
выбор конфига, число людей и доли, расширенные настройки, расстановка кликом по карте
(информаторы, закрытые выходы, огонь, дым), сохранение настроек в `configs/custom/`. Кнопка
«Запустить» начинает прогон.

## Запуск экспериментов

```bash
python experiments/make_configs.py
python experiments/run_batch.py --config "configs/experiments/*.yaml" --out results/runs.csv
python experiments/plot_results.py --csv results/runs.csv
```

`make_configs.py` создаёт конфиги серий в `configs/experiments/`, `run_batch.py` прогоняет
каждый конфиг с несколькими seed и сохраняет метрики в CSV, `plot_results.py` строит графики
в `results/plots/`.

## Тесты

```bash
pytest
ruff check .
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
| [torylis](https://github.com/torylis) | тимлид; среда: план этажа, поля пола, модель, пожар и дым, запуск |
| [Haron5647](https://github.com/Haron5647) | агенты (люди, проводники), визуализация |
| [rovarna](https://github.com/rovarna) | координация (информаторы, сообщения), метрики и эксперименты, оцифровка карты |
| [KsuriTemniy](https://github.com/KsuriTemniy) | распознавание плана эвакуации по фото и перевод его в карту модели |

## Лицензия

MIT, см. файл `LICENSE`.
