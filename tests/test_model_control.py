"""Тесты новых интерфейсов модели: номера агентов, управление во время прогона, скорость."""

from pathlib import Path

import pytest

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_config(**overrides):
    """Базовый конфиг (тестовая комната) с заменой нужных параметров."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return config


def person(model, pos, speed=1.0):
    """Человек, который знает оба выхода тестовой комнаты."""
    cfg = model.config
    return Evacuee(model, pos, {"A", "B"}, speed=speed, k_s=cfg["k_s"], k_d=cfg["k_d"],
                   vision=cfg["vision"])


def test_new_features_are_off_by_default():
    config = make_config()
    assert config["premove_max"] == 0
    assert config["panic_contagion"] == 0
    assert config["fire"] is None and config["smoke_sources"] == []
    assert config["rumor_repeats"] == 0
    assert config["share_panickers"] == config["share_skeptics"] == 0
    assert config["share_in_groups"] == 0


def test_agents_get_unique_ids_and_guide_keeps_id():
    model = EvacuationModel(make_config(n_agents=50, mechanism="guides", share_guides=0.2))
    ids = [a.id for a in model.agents]
    assert sorted(ids) == list(range(50))
    assert any(isinstance(a, Guide) for a in model.agents)


def test_add_agent_gives_next_id():
    model = EvacuationModel(make_config(), populate=False)
    first, second = person(model, (1, 1)), person(model, (1, 2))
    model.add_agent(first)
    model.add_agent(second)
    assert (first.id, second.id) == (0, 1)


def test_block_and_open_exit():
    model = EvacuationModel(make_config(), populate=False)
    model.block_exit("A")
    assert "A" in model.blocked and not model.is_free((2, 29))
    model.open_exit("A")
    assert "A" not in model.blocked and model.is_free((2, 29))
    with pytest.raises(ValueError):
        model.block_exit("Z")


def test_exit_opened_by_hand_stays_open():
    # событие из конфига срабатывает один раз и не закрывает выход снова
    model = EvacuationModel(make_config(n_agents=10, block_exit={"exit": "A", "at_step": 0}))
    assert "A" in model.blocked
    model.open_exit("A")
    model.step()
    model.step()
    assert "A" not in model.blocked


def test_burning_cell_is_not_free():
    model = EvacuationModel(make_config(), populate=False)
    model.add_fire((5, 5))
    assert model.fire[5, 5] and not model.is_free((5, 5))
    assert model.fire_changed
    with pytest.raises(ValueError):
        model.add_fire((0, 0))   # стена


def test_cannot_open_burning_exit():
    model = EvacuationModel(make_config(), populate=False)
    for cell in model.exits["A"]:
        model.add_fire(cell)
    model.block_exit("A")
    with pytest.raises(ValueError):
        model.open_exit("A")


def test_add_smoke_source():
    model = EvacuationModel(make_config(), populate=False)
    model.add_smoke((3, 3))
    assert (3, 3) in model.smoke_sources
    assert model.smoke_at((3, 3)) == 0.0   # сам дым появится, когда его посчитает fire.py
    with pytest.raises(ValueError):
        model.add_smoke((0, 5))


def test_move_informer():
    config = make_config(mechanism="informers", informer_positions=[[2, 10]])
    model = EvacuationModel(config, populate=False)
    model.move_informer(0, (5, 20))
    assert model.informers[0].pos == (5, 20)
    for bad in [(0, 0), (2, 29)]:   # стена и выход
        with pytest.raises(ValueError):
            model.move_informer(0, bad)
    model.add_fire((6, 6))
    with pytest.raises(ValueError):
        model.move_informer(0, (6, 6))
    with pytest.raises(ValueError):
        model.move_informer(3, (5, 5))


def test_prev_panic_is_panic_at_start_of_step(monkeypatch):
    model = EvacuationModel(make_config(), populate=False)
    agent = person(model, (5, 5))
    model.add_agent(agent)
    agent.panic = 0.4
    seen = []
    monkeypatch.setattr(Evacuee, "decide", lambda self: seen.append(self.prev_panic))
    model.step()
    assert seen == [0.4]


def test_effective_speed_is_used_when_agent_has_it():
    class Frozen(Evacuee):
        def effective_speed(self):
            return 0.0

    model = EvacuationModel(make_config(), populate=False)
    cfg = model.config
    agent = Frozen(model, (5, 5), {"A", "B"}, speed=1.0, k_s=cfg["k_s"], k_d=cfg["k_d"],
                   vision=cfg["vision"])
    model.add_agent(agent)
    for _ in range(10):
        model.step()
    assert agent.pos == (5, 5)
