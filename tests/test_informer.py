"""Тесты информатора (участник 3)."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent
NEAR_A = [2, 25]    # видит выход A (клетки (2, 29), (3, 29))
FAR = [5, 3]        # в другом конце комнаты, выходов не видит


def informer_room(positions, block=None):
    """Тестовая комната без людей, с информаторами в клетках positions."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(mechanism="informers", informer_positions=positions, block_exit=block)
    return EvacuationModel(config, populate=False)


def add(model, pos, known=("A",)):
    """Поставить агента, который знает только выходы known."""
    agent = Evacuee(model, pos, known, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def test_informer_reports_blocked_exit_once():
    model = informer_room([NEAR_A], block={"exit": "A", "at_step": 0})
    agent = add(model, (4, 24))
    informer = model.informers[0]

    informer.step()
    assert informer.knowledge["A"] == "blocked"
    assert "A" in agent.known_blocked
    sent = model.messages_sent
    assert sent >= 1

    informer.step()                       # агент уже всё слышал: повторять не нужно
    assert model.messages_sent == sent


def test_informer_is_silent_when_everyone_is_behind_wall():
    model = informer_room([[5, 12]])
    informer = model.informers[0]
    informer.knowledge["A"] = "blocked"
    agent = add(model, (3, 12))           # рядом, но за стеной (4, 12)

    informer.step()
    informer.step()

    assert model.messages_sent == 0       # не повторяет сообщение, которое не слышно
    assert "A" not in agent.known_blocked


def test_radio_passes_news_to_far_informer():
    model = informer_room([NEAR_A, FAR], block={"exit": "A", "at_step": 0})
    agent = add(model, (5, 4))            # рядом с дальним информатором
    near, far = model.informers
    assert model.visible_exits(far.pos, far.radius) == []

    near.step()                           # ближний видит закрытый A и сообщает по рации
    assert far.knowledge["A"] == "blocked"
    assert far.knowledge == near.knowledge    # A закрыт, B свободен: обе новости по рации
    assert near.radio_sent == len(near.knowledge)

    far.step()                            # дальний рассказывает людям рядом с собой
    assert "A" in agent.known_blocked


def test_informers_lead_everyone_out_through_open_exit():
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(n_agents=40, mechanism="informers", informer_positions=[NEAR_A, FAR],
                  block_exit={"exit": "A", "at_step": 0}, known_exits_share=0.0)
    model = EvacuationModel(config)
    while not model.is_finished():
        model.step()
    assert not model.agents
    assert {a.exit_used for a in model.evacuated} == {"B"}
    assert model.messages_sent > 0
