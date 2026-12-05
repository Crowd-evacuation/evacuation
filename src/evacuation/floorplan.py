"""Загрузка плана этажа (участник 1).

Карта в текстовом файле: '#' стена, '.' пол, латинские буквы (A, B, ...) клетки выходов.
Карта в PNG: 1 пиксель = 1 клетка 0,4 x 0,4 м, чёрный стена, белый пол, зелёный выход.
"""

from pathlib import Path

import numpy as np

from evacuation.fields import static_field

WALL = 1
FLOOR = 0


def load_map(path):
    """Загрузить план этажа из .txt или .png.

    Args:
        path: путь к файлу карты.

    Returns:
        (grid, exits), где grid это numpy-массив (0 пол, 1 стена),
        exits это словарь {id выхода: список клеток (row, col)}.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return load_text_map(path)
    if suffix == ".png":
        return load_png_map(path)
    raise ValueError(f"Неизвестный формат карты: {path.name} (нужен .txt или .png)")


def load_text_map(path):
    """Загрузить карту из текстового файла.

    Каждая строка файла это ряд клеток. Все строки должны быть одной длины.
    Клетки выхода считаются полом, их координаты собираются в словарь exits.
    """
    lines = [line.rstrip("\n") for line in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line.strip()]
    if not lines:
        raise ValueError(f"Карта {path} пустая")

    width = len(lines[0])
    if any(len(line) != width for line in lines):
        raise ValueError(f"В карте {path} строки разной длины")

    grid = np.zeros((len(lines), width), dtype=int)
    exits = {}
    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch == "#":
                grid[r, c] = WALL
            elif ch == ".":
                grid[r, c] = FLOOR
            elif ch.isascii() and ch.isalpha():
                grid[r, c] = FLOOR
                exits.setdefault(ch, []).append((r, c))
            else:
                raise ValueError(f"Неизвестный символ {ch!r} в карте {path}, строка {r + 1}")
    return grid, exits


def load_png_map(path):
    """Загрузить карту из PNG-картинки.

    Чёрный пиксель стена, зелёный выход, всё остальное пол. Соседние зелёные пиксели
    считаются одним выходом, выходы нумеруются буквами A, B, C ... сверху вниз и слева направо.
    """
    from PIL import Image
    from scipy import ndimage

    img = np.array(Image.open(path).convert("RGB")).astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    walls = (r < 80) & (g < 80) & (b < 80)
    green = (g > 150) & (r < 120) & (b < 120)

    grid = np.where(walls, WALL, FLOOR).astype(int)

    # соседние зелёные пиксели (включая диагональ) = один выход
    labels, n = ndimage.label(green, structure=np.ones((3, 3), dtype=int))
    exits = {}
    for i in range(1, n + 1):
        cells = [(int(rr), int(cc)) for rr, cc in zip(*np.nonzero(labels == i))]
        exits[chr(ord("A") + i - 1)] = cells
    return grid, exits


def validate_map(grid, exits):
    """Проверить карту: есть выход, к каждому выходу можно подойти, все клетки пола достижимы.

    Raises:
        ValueError: если выходов нет, если какой-то выход отрезан стенами (к нему не подойти
            ни с одной клетки пола, кроме его собственных) или если есть клетки пола,
            от которых нельзя дойти ни до одного выхода.
    """
    if not exits:
        raise ValueError("На карте нет ни одного выхода")

    nearest = np.full(grid.shape, np.inf)
    for exit_id, cells in exits.items():
        field = static_field(grid, cells)
        # выход нужен хоть кому-то: до него должна дотягиваться хотя бы одна чужая клетка пола
        reachable = (grid == FLOOR) & np.isfinite(field)
        for r, c in cells:
            reachable[r, c] = False
        if not reachable.any():
            raise ValueError(
                f"Выход {exit_id} отрезан стенами: к нему нельзя подойти ни с одной клетки пола. "
                "Проверьте, нарисован ли проход к выходу"
            )
        nearest = np.minimum(nearest, field)

    unreachable = (grid == FLOOR) & np.isinf(nearest)
    if unreachable.any():
        r, c = np.argwhere(unreachable)[0]
        raise ValueError(
            f"{int(unreachable.sum())} клеток пола не достижимы ни из одного выхода, "
            f"например ({r}, {c}). Проверьте, замкнуты ли стены и нарисованы ли двери"
        )
