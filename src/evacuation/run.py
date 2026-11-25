"""Запуск демонстрации одной командой.

Пример:
    python -m evacuation.run --config configs/base.yaml --n-agents 200 --seed 7
"""

import argparse

from evacuation.config import load_config


def parse_args():
    """Разобрать аргументы командной строки."""
    parser = argparse.ArgumentParser(description="Симуляция эвакуации")
    parser.add_argument("--config", default="configs/base.yaml", help="Путь к конфигу")
    parser.add_argument("--n-agents", type=int, help="Число агентов")
    parser.add_argument("--mechanism", help="baseline | informers | guides | dispatcher")
    parser.add_argument("--seed", type=int, help="Начальное значение генератора")
    parser.add_argument("--no-viz", action="store_true", help="Без визуализации")
    return parser.parse_args()


def main():
    """Загрузить конфиг, применить аргументы и запустить модель."""
    args = parse_args()
    config = load_config(args.config)

    # аргументы командной строки переопределяют конфиг
    if args.n_agents is not None:
        config["n_agents"] = args.n_agents
    if args.mechanism is not None:
        config["mechanism"] = args.mechanism
    if args.seed is not None:
        config["seed"] = args.seed

    print("Конфигурация:", config)
    # TODO (участник 1): создать EvacuationModel(config) и запустить визуализацию
    # или цикл model.step() до конца эвакуации


if __name__ == "__main__":
    main()
