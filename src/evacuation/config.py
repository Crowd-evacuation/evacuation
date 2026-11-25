"""Загрузка конфигурации модели из YAML-файла."""

from pathlib import Path

import yaml


def load_config(path):
    """Прочитать конфиг и вернуть словарь параметров.

    Args:
        path: путь к YAML-файлу.

    Returns:
        dict с параметрами модели.
    """
    with open(Path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)
