"""Тесты полосы с числами веб-страницы (участник 3)."""

import pytest

pytest.importorskip("dash")

from evacuation.config import load_config
from evacuation.metrics import MetricsRecorder
from evacuation.model import EvacuationModel
from evacuation.web import panels


def run(steps, **params):
    """Модель тестовой комнаты и её журнал после steps шагов."""
    config = load_config("configs/base.yaml")
    config.update(n_agents=20, **params)
    model = EvacuationModel(config)
    recorder = MetricsRecorder(model)
    for _ in range(steps):
        model.step()
        recorder.record(model)
    return model, recorder


def texts(component):
    """Все строки внутри компонента Dash (для проверки, что показано)."""
    found = []
    children = getattr(component, "children", None)
    if isinstance(children, str):
        found.append(children)
    elif isinstance(children, list):
        for child in children:
            found += texts(child)
    elif children is not None:
        found += texts(children)
    return found


def test_tiles_show_step_and_evacuated():
    model, recorder = run(5)
    tiles = panels.render(model, recorder)
    shown = [t for tile in tiles for t in texts(tile)]
    assert "шаг 5" in shown
    out = len(model.evacuated)
    assert f"{out} из 20" in shown
    assert all("stat" in tile.className for tile in tiles)


def test_only_main_tiles_are_shown():
    model, recorder = run(3, mechanism="informers", informer_positions=[[5, 3]])
    tiles = panels.render(model, recorder)
    shown = [t for tile in tiles for t in texts(tile)]
    assert len(tiles) == 6
    assert "сообщений информаторов" in shown and "слухов / из них ложь" in shown
    assert not any("ошибаются" in t or "на постах" in t for t in shown)
    assert not any(getattr(tile, "style", None) for tile in tiles)   # графика нет


def test_works_without_recorder():
    model, _ = run(1)
    assert panels.render(model, None)
