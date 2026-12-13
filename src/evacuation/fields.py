"""Поля пола (участник 1).

Статическое поле: расстояние от каждой клетки до выхода; пересчитывается, только когда
меняется огонь или стены.
Динамическое поле (следы): растёт там, откуда уходят люди, затухает и расплывается.
"""

import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2)

# соседство Мура: (dr, dc, цена шага)
MOVES = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2),
]


def static_field(grid, exit_cells):
    """Посчитать расстояние до выхода для всех клеток пола.

    Алгоритм Дейкстры, стартующий сразу со всех клеток выхода. Шаг по прямой стоит 1,
    по диагонали sqrt(2). Диагональный шаг запрещён, если он «срезает» угол стены,
    то есть если хотя бы одна из двух клеток по сторонам от него стена.

    Args:
        grid: массив (0 пол, 1 стена).
        exit_cells: список клеток выхода (row, col).

    Returns:
        массив расстояний той же формы, inf для стен и недостижимых клеток.
    """
    rows, cols = grid.shape
    dist = np.full(grid.shape, np.inf)
    heap = []
    for r, c in exit_cells:
        dist[r, c] = 0.0
        heap.append((0.0, r, c))
    heapq.heapify(heap)

    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c]:
            continue  # устаревшая запись в очереди
        for dr, dc, cost in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or grid[nr, nc] == 1:
                continue
            # нельзя срезать угол стены по диагонали
            if dr and dc and (grid[r, nc] == 1 or grid[nr, c] == 1):
                continue
            nd = d + cost
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(heap, (nd, nr, nc))
    return dist


def update_trails(trails, vacated, grid, alpha, delta):
    """Обновить поле следов за один шаг.

    Args:
        trails: текущий массив следов.
        vacated: список клеток, которые люди покинули на этом шаге.
        grid: массив (0 пол, 1 стена).
        alpha: доля диффузии.
        delta: доля затухания.

    Returns:
        новый массив следов.
    """
    new = trails.astype(float)
    for cell in vacated:
        new[cell] += 1.0

    # диффузия: доля alpha уходит поровну в 4 соседние клетки
    spread = alpha * new
    padded = np.pad(spread, 1)
    incoming = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) / 4
    new = new - spread + incoming

    # затухание и обнуление в стенах
    new *= 1 - delta
    new[grid == 1] = 0.0
    return new
