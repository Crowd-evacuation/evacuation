"""Тесты сообщений и model.send_message (участник 3)."""

from pathlib import Path

import pytest

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.messages import Message, exit_status
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def empty_room():
    """Тестовая комната без агентов."""
    return EvacuationModel(load_config(ROOT / "configs" / "base.yaml"), populate=False)


def add(model, pos, known=("A", "B")):
    """Поставить агента в клетку pos."""
    agent = Evacuee(model, pos, known, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def test_message_reaches_only_agents_in_radius():
    model = empty_room()
    near = add(model, (5, 7))     # расстояние 2
    edge = add(model, (5, 8))     # расстояние ровно 3
    far = add(model, (5, 15))     # расстояние 10
    sender = add(model, (5, 5))
    message = exit_status("A", "blocked", step=0, sender=0)

    recipients = model.send_message(sender, message, 3)

    assert set(recipients) == {near, edge}
    assert "A" in near.known_blocked and "A" in edge.known_blocked
    assert "A" not in far.known_blocked
    assert "A" not in sender.known_blocked    # сам себе не отправляет
    assert model.messages_sent == 1           # одна рассылка = одно сообщение


def test_message_does_not_pass_through_wall():
    model = empty_room()
    sender = add(model, (5, 12))
    behind_wall = add(model, (3, 12))     # расстояние 2, между ними стена (4, 12)
    same_side = add(model, (7, 12))       # расстояние 2, стен нет
    message = exit_status("A", "blocked", step=0, sender=0)

    recipients = model.send_message(sender, message, 3)

    assert recipients == [same_side]
    assert "A" in same_side.known_blocked
    assert "A" not in behind_wall.known_blocked


def test_message_tells_about_unknown_exit():
    model = empty_room()
    agent = add(model, (5, 5), known=["A"])
    sender = add(model, (5, 6))
    model.send_message(sender, exit_status("B", "free", 0, 0), 2)
    assert agent.known_exits == {"A", "B"}


def test_unknown_status_raises():
    with pytest.raises(ValueError):
        Message("exit_status", "A", "burning", 0, 0)


def test_danger_status_and_priority():
    from evacuation.messages import PRIORITY
    assert Message("exit_status", "A", "danger", 0, 0).status == "danger"
    assert PRIORITY == ("blocked", "danger", "crowded", "free")
