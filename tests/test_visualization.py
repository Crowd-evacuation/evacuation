"""Тесты анимации matplotlib (без окна: бэкенд Agg)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from evacuation import visualization
from evacuation.config import load_config
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def test_informer_marker_follows_informer(monkeypatch):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(mechanism="informers", informer_positions=[[5, 3]])
    model = EvacuationModel(config, populate=False)
    monkeypatch.setattr(plt, "show", lambda: None)
    anim = visualization.run_animation(model)
    informer = model.informers[0]
    model.move_informer(informer.id, (2, 25))
    anim._func(0)   # следующий кадр: шаг модели и перерисовка
    markers = [c for c in plt.gca().collections if c.get_label() == "Информатор"]
    assert markers[0].get_offsets().tolist() == [[25, 2]]
    plt.close("all")
