"""Тесты проводника и следования за ним на настоящей модели."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_model(**overrides):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return EvacuationModel(config, populate=False)


def add(model, cls, pos, exits=("A", "B")):
    agent = cls(model, pos, exits, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def test_guide_replans_when_sees_blocked_exit():
    model = make_model(block_exit={"exit": "A", "at_step": 0})
    guide = add(model, Guide, (2, 26))
    guide.decide()
    assert guide.target_exit == "B"


def test_guide_does_not_panic():
    model = make_model()
    guide = add(model, Guide, (5, 20))
    for cell in model.neighbors(guide.pos):
        add(model, Evacuee, cell)
    for _ in range(10):
        guide.decide()
    assert guide.panic == 0
    assert guide.k_s == guide.base_k_s


def test_human_follows_guide():
    model = make_model()
    human = add(model, Evacuee, (6, 20), exits=["A"])
    guide = add(model, Guide, (6, 22))
    guide.decide()
    human.decide()
    assert guide.target_exit == "B"
    assert human.target_exit == "B"
    assert "B" in human.known_exits


def test_human_does_not_see_guide_through_wall():
    model = make_model()
    human = add(model, Evacuee, (3, 12), exits=["A"])
    guide = add(model, Guide, (5, 12))
    guide.decide()
    human.decide()
    assert guide.target_exit == "B"
    assert human.target_exit == "A"


def test_guides_mechanism_evacuates_everyone():
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(mechanism="guides", block_exit={"exit": "A", "at_step": 0})
    model = EvacuationModel(config)
    while not model.is_finished():
        model.step()
    assert not model.agents
    assert all(a.exit_used == "B" for a in model.evacuated)
