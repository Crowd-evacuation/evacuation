"""Запуск демонстрации одной командой.

Пример:
    python -m evacuation.run --config configs/base.yaml --n-agents 200 --seed 7
    python -m evacuation.run --config configs/base.yaml --no-viz
"""

import argparse
from collections import Counter

from evacuation.config import load_config
from evacuation.model import EvacuationModel


def parse_args(argv=None):
    """Разобрать аргументы командной строки."""
    parser = argparse.ArgumentParser(description="Симуляция эвакуации")
    parser.add_argument("--config", default="configs/base.yaml", help="Путь к конфигу")
    parser.add_argument("--n-agents", type=int, help="Число агентов")
    parser.add_argument("--mechanism", help="baseline | informers | guides")
    parser.add_argument("--seed", type=int, help="Начальное значение генератора")
    parser.add_argument("--no-viz", action="store_true", help="Без визуализации")
    return parser.parse_args(argv)


def apply_overrides(config, args):
    """Аргументы командной строки переопределяют значения из конфига."""
    if args.n_agents is not None:
        config["n_agents"] = args.n_agents
    if args.mechanism is not None:
        config["mechanism"] = args.mechanism
    if args.seed is not None:
        config["seed"] = args.seed
    return config


def run_headless(model):
    """Крутить шаги без визуализации до конца эвакуации."""
    while not model.is_finished():
        model.step()


def summary(model):
    """Короткий итог прогона в виде текста."""
    seconds = model.step_count * model.config["step_seconds"]
    by_exit = Counter(a.exit_used for a in model.evacuated)
    lines = [
        f"Шагов: {model.step_count} ({seconds:.1f} с)",
        f"Вышло: {len(model.evacuated)}, осталось: {len(model.agents)}",
    ]
    for exit_id in sorted(model.exits):
        lines.append(f"Через выход {exit_id}: {by_exit.get(exit_id, 0)}")
    if model.victims:
        lines.append(f"Пострадало: {len(model.victims)}")
    if model.mechanism == "informers":
        lines.append(f"Сообщений отправлено: {model.messages_sent}")
    return "\n".join(lines)


def main(argv=None):
    """Загрузить конфиг, применить аргументы и запустить модель."""
    args = parse_args(argv)
    config = apply_overrides(load_config(args.config), args)
    model = EvacuationModel(config)

    if args.no_viz:
        run_headless(model)
    else:
        from evacuation.visualization import run_animation
        run_animation(model)

    print(summary(model))


if __name__ == "__main__":
    main()
