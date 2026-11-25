"""Пакетные прогоны экспериментов и сохранение результатов в results/ (участник 3)."""

import argparse


def main():
    """Прогнать все конфигурации с несколькими seed и сохранить CSV."""
    parser = argparse.ArgumentParser(description="Пакетные прогоны")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    print("Конфиг:", args.config, "seed:", args.seeds)
    # TODO (участник 3): цикл по механизмам, числу агентов и seed, запись в results/*.csv


if __name__ == "__main__":
    main()
