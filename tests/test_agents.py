"""Тесты агента-человека на заглушке модели."""

from pathlib import Path

from stub_model import StubModel

from evacuation.agents import Evacuee

MAP = Path(__file__).resolve().parent.parent / "maps" / "test_room.txt"


def make_agent(model, pos, exits=("A", "B")):
    agent = Evacuee(model, pos, exits, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.agents.append(agent)
    return agent


def test_agent_never_chooses_wall():
    model = StubModel(MAP, seed=1)
    agent = make_agent(model, (1, 1))
    agent.decide()
    for _ in range(200):
        r, c = agent.choose_cell()
        assert model.grid[r, c] == 0


def test_decide_skips_blocked_exit():
    model = StubModel(MAP)
    agent = make_agent(model, (2, 20))
    agent.decide()
    assert agent.target_exit == "A"

    model.blocked.add("A")
    agent.decide()
    assert agent.target_exit == "B"


def test_agent_reaches_exit():
    model = StubModel(MAP, seed=2)
    agent = make_agent(model, (5, 2))
    for _ in range(200):
        agent.decide()
        agent.pos = agent.choose_cell()
        if agent.pos in model.exits[agent.target_exit]:
            break
    assert agent.pos in model.exits[agent.target_exit]
