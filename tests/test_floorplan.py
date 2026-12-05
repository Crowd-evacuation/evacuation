"""Тесты загрузки и проверки карты."""

from pathlib import Path

import numpy as np
import pytest

from evacuation.floorplan import load_map, load_text_map, validate_map

ROOT = Path(__file__).resolve().parent.parent
TEST_ROOM = ROOT / "maps" / "test_room.txt"


def write_map(tmp_path, text):
    """Сохранить текстовую карту во временный файл и вернуть путь."""
    path = tmp_path / "map.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_test_room_shape_and_walls():
    grid, _ = load_text_map(TEST_ROOM)
    assert grid.shape == (10, 30)
    # верхняя, нижняя и левая границы целиком стены
    assert grid[0].all() and grid[-1].all() and grid[:, 0].all()


def test_test_room_exits():
    grid, exits = load_text_map(TEST_ROOM)
    assert exits == {"A": [(2, 29), (3, 29)], "B": [(6, 29), (7, 29)]}
    # клетки выхода проходимы
    for cells in exits.values():
        for r, c in cells:
            assert grid[r, c] == 0


def test_load_map_dispatches_by_suffix(tmp_path):
    grid, exits = load_map(TEST_ROOM)
    assert grid.shape == (10, 30) and set(exits) == {"A", "B"}
    with pytest.raises(ValueError):
        load_map(tmp_path / "plan.jpg")


def test_unknown_symbol_raises(tmp_path):
    path = write_map(tmp_path, "###\n#?A\n###\n")
    with pytest.raises(ValueError):
        load_text_map(path)


def test_validate_map_accepts_test_room():
    validate_map(*load_text_map(TEST_ROOM))


def test_validate_map_finds_closed_room(tmp_path):
    # клетка (1, 1) отрезана стенами от выхода
    path = write_map(tmp_path, "#####\n#.#.A\n#####\n")
    with pytest.raises(ValueError, match="не достижимы"):
        validate_map(*load_text_map(path))


def test_validate_map_finds_walled_off_exit(tmp_path):
    # выход B замурован: вокруг него только стены, пол и выход A в другой части карты
    path = write_map(tmp_path, "#######\n#...A##\n#####B#\n#######\n")
    with pytest.raises(ValueError, match="Выход B отрезан стенами"):
        validate_map(*load_text_map(path))


def test_validate_map_without_exits(tmp_path):
    path = write_map(tmp_path, "###\n#.#\n###\n")
    with pytest.raises(ValueError, match="нет ни одного выхода"):
        validate_map(*load_text_map(path))


def test_png_map(tmp_path):
    from PIL import Image

    # 5 x 6: рамка из стен, выход шириной 2 пикселя справа
    img = np.full((5, 6, 3), 255, dtype=np.uint8)
    img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = 0
    img[1:3, -1] = (0, 200, 0)
    path = tmp_path / "plan.png"
    Image.fromarray(img).save(path)

    grid, exits = load_map(path)
    assert grid.shape == (5, 6)
    assert exits == {"A": [(1, 5), (2, 5)]}
    assert grid[1, 5] == 0 and grid[0, 0] == 1
