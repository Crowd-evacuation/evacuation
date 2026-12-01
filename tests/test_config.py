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


def test_config_extends_parent(tmp_path):
    (tmp_path / "parent.yaml").write_text("a: 1\nb: 2\nnested: {x: 1}\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text(
        "extends: parent.yaml\nb: 20\nnested: {y: 2}\n", encoding="utf-8"
    )
    config = load_config(tmp_path / "child.yaml")
    assert config == {"a": 1, "b": 20, "nested": {"y": 2}}


def test_config_extends_chain_and_loop(tmp_path):
    import pytest

    (tmp_path / "a.yaml").write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\ny: 2\n", encoding="utf-8")
    (tmp_path / "c.yaml").write_text("extends: b.yaml\nz: 3\n", encoding="utf-8")
    assert load_config(tmp_path / "c.yaml") == {"x": 1, "y": 2, "z": 3}

    (tmp_path / "loop1.yaml").write_text("extends: loop2.yaml\n", encoding="utf-8")
    (tmp_path / "loop2.yaml").write_text("extends: loop1.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="по кругу"):
        load_config(tmp_path / "loop1.yaml")
