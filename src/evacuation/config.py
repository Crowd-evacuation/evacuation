"""Загрузка конфигурации модели из YAML-файла.

Конфиг может наследовать другой через ключ extends:

    extends: base.yaml        # путь относительно этого файла
    mechanism: informers      # всё остальное заменяет значения родителя
    n_agents: 200

Значения родителя берутся целиком, а ключи дочернего конфига их заменяют.
Вложенные словари (например block_exit) заменяются целиком, а не по частям.
"""

from pathlib import Path

import yaml


def load_config(path):
    """Прочитать конфиг (с учётом extends) и вернуть словарь параметров.

    Args:
        path: путь к YAML-файлу.

    Returns:
        dict с параметрами модели.

    Raises:
        ValueError: если конфиги наследуют друг друга по кругу.
    """
    return _load(Path(path).resolve(), seen=())


def _load(path, seen):
    """Загрузить один файл и рекурсивно подмешать его родителя."""
    if path in seen:
        chain = " -> ".join(p.name for p in (*seen, path))
        raise ValueError(f"Конфиги наследуют друг друга по кругу: {chain}")

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    parent = data.pop("extends", None)
    if parent is None:
        return data

    config = _load((path.parent / parent).resolve(), seen=(*seen, path))
    config.update(data)
    return config
