"""Загрузка плана этажа (участник 1).

Карта в текстовом файле: '#' стена, '.' пол, латинские буквы (A, B, ...) клетки выходов.
Карта в PNG: 1 пиксель = 1 клетка 0,4 x 0,4 м, чёрный стена, белый пол, зелёный выход.
"""


def load_map(path):
    """Загрузить план этажа из .txt или .png.

    Args:
        path: путь к файлу карты.

    Returns:
        (grid, exits), где grid это numpy-массив (0 пол, 1 стена),
        exits это словарь {id выхода: список клеток (row, col)}.
    """
    raise NotImplementedError


def load_text_map(path):
    """Загрузить карту из текстового файла."""
    raise NotImplementedError


def load_png_map(path):
    """Загрузить карту из PNG-картинки."""
    raise NotImplementedError


def validate_map(grid, exits):
    """Проверить карту: есть хотя бы один выход, все клетки пола достижимы."""
    raise NotImplementedError
