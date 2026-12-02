"""Тесты поиска выхода, когда агент не знает ни одного открытого выхода."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_config(**overrides):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return config


def lost_agent(model, pos):
    agent = Evacuee(model, pos, ["A"], speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    agent.learn_blocked("A")
    return agent


def test_lost_agent_prefers_new_cell():
    model = EvacuationModel(make_config(), populate=False)
    agent = lost_agent(model, (5, 20))
    new_cell = (6, 21)
    agent.visited[agent.pos] = 10
    for cell in model.neighbors(agent.pos):
        if cell != new_cell:
            agent.visited[cell] = 10
    agent.decide()
    assert agent.target_exit is None
    picks = [agent.choose_cell() for _ in range(100)]
    assert picks.count(new_cell) > 90


def test_lost_agent_explores_instead_of_standing():
    model = EvacuationModel(make_config(), populate=False)
    agent = lost_agent(model, (5, 5))
    for _ in range(30):
        model.step()
    assert len(agent.visited) > 20


def test_lost_people_find_other_exit():
    config = make_config(seed=0, block_exit={"exit": "A", "at_step": 0})
    model = EvacuationModel(config)
    while not model.is_finished():
        model.step()
    assert not model.agents
    assert model.step_count < config["max_steps"]
