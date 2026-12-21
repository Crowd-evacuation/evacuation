"""Тесты разбора фото плана эвакуации.

Синтетический бланк проверяет сам конвейер. tests/fixtures/plan_holdout.jpg — снимок
1-го этажа: на нём пороги не подбирались, тест только проверяет, что карта запускается.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from evacuation.config import load_config
from evacuation.floorplan import load_map, validate_map
from evacuation.model import EvacuationModel
from evacuation.plan_photo import _erase_route_spine, _square_bangs, photo_to_map
from evacuation.web.app import Session

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = Path(__file__).resolve().parent / "fixtures" / "plan_holdout.jpg"


def gost_sheet():
    """Маленький бланк: шапка, коридор, комнаты, лестница, легенда, плашка инструкции."""
    height, width = 700, 1100
    image = np.full((height, width, 3), 245, dtype=np.uint8)
    image[:50, :] = (200, 30, 30)
    image[560:575, :] = (200, 30, 30)
    image[120:123, 80:1020] = 20
    image[477:480, 80:1020] = 20
    image[120:480, 80:83] = 20
    image[120:480, 1017:1020] = 20
    image[250:253, 80:1020] = 20
    image[330:333, 80:1020] = 20
    # двери в коридор, иначе комнаты замкнуты
    image[250:253, 200:236] = 245
    image[250:253, 700:736] = 245
    image[330:333, 400:436] = 245
    for col in (250, 450, 650, 850):
        image[123:250, col:col + 3] = 20
        image[333:477, col:col + 3] = 20
    image[285:292, 120:900] = (30, 180, 40)
    for row in range(256, 326, 6):
        image[row:row + 2, 900:980] = 20
    image[500:506, 100:140] = (30, 180, 40)
    return image


def _run(image, tmp_path, agents=12, steps=800):
    """Проверить классическую карту и что люди из неё выходят."""
    rgb = photo_to_map(image, engine="classic")
    path = tmp_path / "plan.png"
    Image.fromarray(rgb).save(path)
    grid, exits = load_map(path)
    validate_map(grid, exits)
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(map=str(path), n_agents=agents, max_steps=steps, seed=1,
                  main_exit=min(exits))
    model = EvacuationModel(config)
    for _ in range(steps):
        if model.is_finished():
            break
        model.step()
    return model, exits


def test_sheet_becomes_a_map_people_leave(tmp_path):
    model, exits = _run(gost_sheet(), tmp_path)
    assert 1 <= len(exits) <= 8
    assert 0.08 < model.grid.mean() < 0.55
    assert len(model.evacuated) == 12


def test_route_in_the_corridor_is_not_a_wall():
    walls = np.zeros((11, 20), dtype=bool)
    walls[2, :] = True
    walls[8, :] = True
    walls[5, 2:18] = True
    route = np.zeros(walls.shape, dtype=np.int32)
    route[5, 2:18] = 4
    _erase_route_spine(walls, route)
    assert not walls[5].any()
    assert walls[2].all() and walls[8].all()


def test_room_bangs_are_shaved():
    walls = np.zeros((8, 16), dtype=bool)
    walls[3, 2:14] = True
    walls[4, 6:10] = True
    _square_bangs(walls)
    assert not walls[4, 6:10].any()
    assert walls[3, 2:14].all()


def test_blank_photo_is_rejected():
    blank = np.full((200, 300, 3), 250, dtype=np.uint8)
    with pytest.raises(ValueError):
        photo_to_map(blank)


def test_install_uses_photo_engine_from_config(tmp_path, monkeypatch):
    sheet = gost_sheet()
    path = tmp_path / "sheet.png"
    Image.fromarray(sheet).save(path)
    seen = []
    real = photo_to_map

    def wrapped(source, engine="auto", **kwargs):
        seen.append(engine)
        return real(source, engine="classic")

    monkeypatch.setattr("evacuation.plan_photo.photo_to_map", wrapped)
    from evacuation.plan_photo import install

    session = Session("configs/base.yaml")
    assert session.config()["photo_engine"] == "classic"
    install(session, path.read_bytes(), "sheet.png")
    session.overrides["photo_engine"] = "net"
    install(session, path.read_bytes(), "sheet.png")
    assert seen == ["classic", "net"]


def test_install_rejects_unknown_photo_engine(tmp_path):
    sheet = gost_sheet()
    path = tmp_path / "sheet.png"
    Image.fromarray(sheet).save(path)
    from evacuation.plan_photo import install

    session = Session("configs/base.yaml")
    session.overrides["photo_engine"] = "magic"
    with pytest.raises(ValueError, match="engine"):
        install(session, path.read_bytes(), "sheet.png")


def test_upload_replaces_the_session_map(tmp_path):
    sheet = gost_sheet()
    path = tmp_path / "sheet.png"
    Image.fromarray(sheet).save(path)
    session = Session("configs/base.yaml")
    before = session.preview.grid.shape
    plan_bytes = path.read_bytes()
    from evacuation.plan_photo import install
    install(session, plan_bytes, "sheet.png")
    assert session.preview is not None
    assert session.preview.grid.shape != before
    assert session.config()["map"].endswith("sheet.png")
    session.apply_form({"n_agents": 8, "seed": session.base_config["seed"]})
    assert session.config()["map"].endswith("sheet.png")
    assert session.start()
    session.steps(400)
    assert session.model.evacuated


def test_holdout_floor_was_not_used_for_thresholds(tmp_path):
    """1-й этаж: другой телефон и другая планировка, в подборе порогов не участвовал."""
    model, exits = _run(HOLDOUT, tmp_path, agents=10, steps=1000)
    assert 1 <= len(exits) <= 8
    assert 0.08 < float(model.grid.mean()) < 0.55
    assert min(model.grid.shape) >= 15
    # нижнее крыло с комнатами ниже коридора, а не только верхняя полоса
    assert model.grid.shape[0] > 120
    assert len(model.evacuated) == 10
