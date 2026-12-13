"""Тесты карточки человека на веб-странице."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.messages import Message
from evacuation.model import EvacuationModel
from evacuation.web import inspector

ROOT = Path(__file__).resolve().parent.parent


def make_model(**overrides):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return EvacuationModel(config, populate=False)


def add(model, pos, exits=("A", "B")):
    agent = Evacuee(model, pos, exits, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def text(components):
    """Весь текст карточки одной строкой."""
    parts = []

    def walk(node):
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, list):
            for child in node:
                walk(child)
        elif node is not None:
            walk(getattr(node, "children", None))

    walk(components)
    return " ".join(parts)


def test_card_for_waiting_person():
    model = make_model()
    agent = add(model, (5, 5), exits=["A"])
    agent.start_step = 100
    agent.is_skeptic = True
    model.step()
    card = text(inspector.render(agent, model))
    assert "Человек" in card and "ещё не начал движение" in card
    assert "скептик" in card and "A" in card


def test_card_after_exit():
    model = make_model(seed=2)
    agent = add(model, (5, 27))
    while agent in model.agents:
        model.step()
    card = text(inspector.render(agent, model))
    assert f"вышел через {agent.exit_used}" in card


def test_card_for_victim():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 1000            # стоит на месте
    agent.smoke_dose = 1000.0          # уже надышался
    model.smoke[5, 5] = 1.0
    model.step()
    assert agent in model.victims
    assert "жертва (дым)" in text(inspector.render(agent, model))


def test_card_shows_beliefs_and_lies():
    model = make_model(rumor_repeats=3)
    agent = add(model, (5, 5))
    agent.is_panicker = True
    agent.receive(Message("exit_status", "A", "blocked", step=0, sender=0))
    agent.panic = 0.9
    card = text(inspector.render(agent, model))
    assert "A: +1.00" in card
    assert "паникёр, врёт: A открыт" in card


def test_card_shows_fire_and_dangerous_exits():
    model = make_model(fire_spread_prob=0.0)
    model.add_fire((2, 27))
    agent = add(model, (2, 22))
    agent.decide()
    card = text(inspector.render(agent, model))
    assert "Считает опасными A" in card
    assert "Видел огонь 1 кл." in card
