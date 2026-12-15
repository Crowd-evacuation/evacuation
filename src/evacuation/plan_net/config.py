"""Чтение configs/plan_net.yaml. Чисел, зашитых в код сети, нет: они лежат здесь."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "configs" / "plan_net.yaml"


def load_config(path=None):
    """Словарь параметров сети. Пути к весам считаются от корня репозитория."""
    file = Path(path) if path else DEFAULT
    with file.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw["onnx"] = str(ROOT / raw["onnx"])
    raw["meta"] = str(ROOT / raw["meta"])
    raw["root"] = str(ROOT)
    return raw
