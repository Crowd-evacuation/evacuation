"""Тесты сети плана: тайлы, сетка, масштаб, стиль, запасной классический путь."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from evacuation.floorplan import load_map, validate_map
from evacuation.plan_net.grid import (
    cell_from_doors,
    cell_from_length,
    cell_from_scale,
    classes_to_walls,
)
from evacuation.plan_net.segment import blend_tiles
from evacuation.plan_photo import photo_to_map
from tests.test_plan_photo import gost_sheet

ROOT = Path(__file__).resolve().parent.parent
ONNX = ROOT / "models" / "plan_net.onnx"
HOLDOUT = ROOT / "tests" / "fixtures" / "plan_holdout.jpg"


def _script(name):
    path = ROOT / "experiments" / "plan_net" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tile_blend_has_no_seams_and_keeps_shape():
    image = np.full((600, 700, 3), 128, dtype=np.uint8)

    def predict(tile):
        logits = np.zeros((4, tile.shape[0], tile.shape[1]), dtype=np.float32)
        logits[2] = 4
        return logits

    logits = blend_tiles(image, predict, tile=512, overlap=96)
    assert logits.shape == (4, 600, 700)
    assert np.all(logits.argmax(axis=0) == 2)
    assert np.allclose(logits[2], 4)


def test_door_opens_window_stays_wall_speck_is_removed():
    labels = np.zeros((20, 20), dtype=np.uint8)
    labels[10, 2:16] = 1
    labels[10, 8:11] = 2
    labels[4, 4:7] = 3
    labels[2, 2] = 1
    walls = classes_to_walls(labels, cell=1, fill_fraction=0.2, speck_fraction=2 / 400)
    assert walls[10, 5]
    assert not walls[10, 9]
    assert walls[4, 5]
    assert not walls[2, 2]


def test_scale_from_length_from_pixel_and_from_doors():
    assert cell_from_length(100, 40, 0.4) == 1
    assert cell_from_scale(0.05, 0.4) == 8
    assert cell_from_doors([9, 9, 12], 0.9, 0.4) == 4
    assert cell_from_doors([], 0.9, 0.4) is None


def test_stylize_is_deterministic_and_labels_follow_walls():
    stylize_mod = _script("stylize.py")
    mask = stylize_mod.synthetic_mask(3)
    first, first_labels = stylize_mod.stylize(mask, 5)
    second, second_labels = stylize_mod.stylize(mask, 5)
    assert np.array_equal(first, second)
    assert np.array_equal(first_labels, second_labels)
    wall = first_labels == 1
    floor = first_labels == 0
    assert wall.any() and floor.any()
    assert first[wall].mean() < first[floor].mean()


def test_svg_door_covers_wall(tmp_path):
    svg = tmp_path / "model.svg"
    svg.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="100" height="80">
        <g class="Floor">
          <g class="Wall"><polygon points="10,10 90,10 90,20 10,20"/></g>
          <g class="Door"><polygon points="40,10 55,10 55,20 40,20"/></g>
          <g class="Window"><polygon points="70,10 85,10 85,20 70,20"/></g>
        </g></svg>""",
        encoding="utf-8",
    )
    prepare = _script("prepare_cubicasa.py")
    mask = prepare.rasterize(prepare.polygons_of(svg), (80, 100))
    assert mask[15, 20] == 1
    assert mask[15, 45] == 2
    assert mask[15, 75] == 3


def test_net_sheet_validates_and_people_leave(monkeypatch, tmp_path):
    def fake(rgb, cfg=None, predict=None):
        labels = np.zeros(rgb.shape[:2], dtype=np.uint8)
        labels[rgb.max(axis=2) < 80] = 1
        return labels

    monkeypatch.setattr("evacuation.plan_net.segment.weights_ready", lambda cfg=None: True)
    monkeypatch.setattr("evacuation.plan_net.segment.segment_image", fake)
    image = photo_to_map(gost_sheet(), engine="net", length_m=40)
    path = tmp_path / "plan_net_sheet.png"
    Image.fromarray(image).save(path)
    grid, exits = load_map(path)
    validate_map(grid, exits)
    assert 1 <= len(exits) <= 8


def test_auto_matches_classic_without_weights(monkeypatch):
    monkeypatch.setattr("evacuation.plan_net.segment.weights_ready", lambda cfg=None: False)
    sheet = gost_sheet()
    classic = photo_to_map(sheet, engine="classic")
    assert np.array_equal(photo_to_map(sheet, engine="auto"), classic)


@pytest.mark.skipif(not ONNX.is_file(), reason="нет models/plan_net.onnx")
def test_holdout_onnx_runs(tmp_path):
    image = photo_to_map(HOLDOUT, engine="net", length_m=100)
    path = tmp_path / "plan_net_holdout.png"
    Image.fromarray(image).save(path)
    grid, exits = load_map(path)
    validate_map(grid, exits)
    assert exits
