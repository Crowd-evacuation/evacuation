"""Тесты агента-человека на заглушке модели."""

from pathlib import Path

from stub_model import StubModel

from evacuation.agents import Evacuee
from evacuation.messages import Message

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


def test_agent_switches_exit_after_blocked_message():
    model = StubModel(MAP)
    agent = make_agent(model, (2, 20))
    agent.decide()
    assert agent.target_exit == "A"

    # выход закрыли, но агент далеко и не видит этого
    model.blocked.add("A")
    agent.decide()
    assert agent.target_exit == "A"

    agent.receive(Message("exit_status", "A", "blocked", step=1, sender=0))
    assert agent.target_exit == "B"


def test_agent_sees_blocked_exit():
    model = StubModel(MAP)
    model.blocked.add("A")
    agent = make_agent(model, (2, 26))
    agent.decide()
    assert agent.target_exit == "B"


def test_agent_learns_exit_by_vision():
    model = StubModel(MAP)
    agent = make_agent(model, (8, 26), exits=())
    agent.decide()
    assert "B" in agent.known_exits
    assert "A" not in agent.known_exits


def test_panic_grows_in_crowd():
    model = StubModel(MAP)
    agent = make_agent(model, (5, 20))
    for cell in model.neighbors(agent.pos):
        make_agent(model, cell)
    for _ in range(5):
        agent.decide()
    assert agent.panic > 0
    assert agent.k_s < agent.base_k_s
    assert agent.k_d > agent.base_k_d


def test_agent_reaches_exit():
    model = StubModel(MAP, seed=2)
    agent = make_agent(model, (5, 2))
    for _ in range(200):
        model.step()
        if model.evacuated:
            break
    assert agent.exit_used in ("A", "B")
