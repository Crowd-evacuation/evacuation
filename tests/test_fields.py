"""Тесты статического поля пола."""

import math

import numpy as np

from evacuation.fields import static_field


def test_open_room_distances():
    grid = np.zeros((3, 3), dtype=int)
    dist = static_field(grid, [(0, 0)])
    assert dist[0, 0] == 0
    assert dist[0, 2] == 2
    assert math.isclose(dist[1, 1], math.sqrt(2))
    assert math.isclose(dist[2, 2], 2 * math.sqrt(2))


def test_wall_forces_detour():
    # стена между выходом (0, 0) и клеткой (0, 2), обходить через нижний ряд
    grid = np.array([
        [0, 1, 0],
        [0, 1, 0],
        [0, 0, 0],
    ])
    dist = static_field(grid, [(0, 0)])
    assert dist[0, 1] == math.inf
    assert dist[0, 2] > 2  # по прямой было бы 2
    # диагонали у торца стены запрещены (срезали бы угол), поэтому обход
    # идёт только прямыми шагами: вниз 2, вправо 2, вверх 2
    assert dist[0, 2] == 6


def test_no_corner_cutting():
    # диагональ (0, 0) -> (1, 1) срезала бы угол стены (0, 1)
    grid = np.array([
        [0, 1],
        [0, 0],
    ])
    dist = static_field(grid, [(0, 0)])
    assert dist[1, 1] == 2


def test_unreachable_cell_is_inf():
    grid = np.array([
        [0, 1, 0],
    ])
    dist = static_field(grid, [(0, 0)])
    assert dist[0, 2] == math.inf


def test_several_exit_cells():
    grid = np.zeros((1, 5), dtype=int)
    dist = static_field(grid, [(0, 0), (0, 4)])
    assert list(dist[0]) == [0, 1, 2, 1, 0]
