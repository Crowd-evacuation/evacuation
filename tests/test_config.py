"""Проверка, что базовый конфиг читается и содержит нужные параметры."""

from pathlib import Path

from evacuation.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_base_config_loads():
    config = load_config(ROOT / "configs" / "base.yaml")
    for key in ["map", "seed", "n_agents", "mechanism", "k_s", "k_d", "mu"]:
        assert key in config


def test_base_map_exists():
    config = load_config(ROOT / "configs" / "base.yaml")
    assert (ROOT / config["map"]).exists()
