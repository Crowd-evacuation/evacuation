"""Анимация на заглушке модели, пока нет model.py.

Запуск: python tests/demo_viz.py
"""

from pathlib import Path

from stub_model import StubModel

from evacuation.agents import Evacuee
from evacuation.visualization import run_animation

MAP = Path(__file__).resolve().parent.parent / "maps" / "test_room.txt"


def populate(model):
    """Расставить агентов из конфига по случайным свободным клеткам."""
    cfg = model.config
    exit_ids = list(model.exits)
    floor = [(r, c) for r, c in zip(*(model.grid == 0).nonzero())
             if not any((r, c) in cells for cells in model.exits.values())]
    for i in model.rng.choice(len(floor), size=cfg["n_agents"], replace=False):
        if model.rng.random() < cfg["known_exits_share"]:
            known = exit_ids
        else:
            known = [exit_ids[model.rng.integers(len(exit_ids))]]
        model.agents.append(Evacuee(model, tuple(map(int, floor[i])), known, speed=1.0,
                                    k_s=cfg["k_s"], k_d=cfg["k_d"], vision=cfg["vision"]))


if __name__ == "__main__":
    model = StubModel(MAP, seed=42)
    populate(model)
    run_animation(model)
