"""Проверка конфигов: наследование через extends и базовый сценарий в frkt.yaml."""

from pathlib import Path

from evacuation.config import load_config

ROOT = Path(__file__).resolve().parent.parent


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


def test_frkt_turns_on_base_scenario():
    # в базовом сценарии (все серии и страница) эти возможности включены всегда
    config = load_config(ROOT / "configs" / "frkt.yaml")
    assert (config["premove_min"], config["premove_max"]) == (10, 60)
    assert config["guide_start"] == 30
    assert config["panic_contagion"] == 0.2 and config["rumor_repeats"] == 3
    assert config["trust_informer"] == 1 and config["trust_rumor"] == 0.8
