"""Тесты подключения убеждений и слухов к человеку (agents.py)."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.messages import exit_status
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_model(**overrides):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return EvacuationModel(config, populate=False)


def add(model, pos, exits=("A", "B"), cls=Evacuee):
    agent = cls(model, pos, exits, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def informer(exit_id, status):
    return exit_status(exit_id, status, 0, 0)


def rumor(exit_id, status):
    return exit_status(exit_id, status, 0, 99, source="rumor")


def test_own_eyes_beat_rumor():
    model = make_model()
    agent = add(model, (2, 26))
    agent.decide()                    # видит, что A открыт
    agent.receive(rumor("A", "blocked"))
    assert "A" not in agent.known_blocked
    assert agent.target_exit == "A"


def test_seeing_open_exit_removes_it_from_blocked():
    model = make_model()
    agent = add(model, (2, 20))
    agent.receive(informer("A", "blocked"))
    assert "A" in agent.known_blocked
    agent.pos = (2, 26)
    agent.decide()
    assert "A" not in agent.known_blocked


def test_rumors_outweigh_informer_only_with_enough_trust():
    def blocked_after(trust_rumor):
        model = make_model(trust_rumor=trust_rumor)
        agent = add(model, (5, 5))
        agent.receive(informer("A", "blocked"))
        agent.receive(rumor("A", "free"))
        agent.receive(rumor("A", "free"))
        return "A" in agent.known_blocked

    assert blocked_after(0.4)        # 2 · 0,4 < 1
    assert not blocked_after(0.6)


def test_skeptic_does_not_learn_exit_from_message():
    model = make_model(skeptic_trust=0.0)
    agent = add(model, (5, 5), exits=["A"])
    agent.is_skeptic = True
    agent.receive(informer("B", "free"))
    agent.receive(informer("A", "blocked"))
    assert "B" not in agent.known_exits
    assert "A" not in agent.known_blocked


def test_doubting_skeptic_needs_several_messages():
    model = make_model(skeptic_trust=0.3, trust_informer=1.0)
    agent = add(model, (5, 5))
    agent.is_skeptic = True
    agent.receive(rumor("A", "free"))       # −0,15
    agent.receive(informer("A", "blocked"))  # +0,3
    assert "A" in agent.known_blocked


def test_skeptic_does_not_follow_guide():
    model = make_model()
    agent = add(model, (5, 20), exits=["A"])
    agent.is_skeptic = True
    guide = add(model, (5, 21), exits=["B"], cls=Guide)
    guide.decide()
    agent.decide()
    assert agent.target_exit == "A"


def test_group_believes_member():
    model = make_model(skeptic_trust=0.0)
    a, b = add(model, (5, 5)), add(model, (5, 6))
    b.is_skeptic = True               # своей группе скептик верит
    for agent in (a, b):
        agent.group_id = 0
    model.groups[0] = [a, b]
    a.receive(informer("A", "blocked"))
    assert "A" in b.known_blocked
    assert b.target_exit == "B"


def test_person_passes_news_on():
    model = make_model(rumor_repeats=3, talk_radius=2)
    teller, near = add(model, (5, 5)), add(model, (5, 7))
    far = add(model, (5, 12))
    teller.receive(informer("A", "blocked"))
    teller.decide()
    assert model.rumors_sent == 1
    assert "A" in near.known_blocked
    assert "A" not in far.known_blocked


def test_no_rumors_when_off():
    model = make_model(rumor_repeats=0)
    teller, near = add(model, (5, 5)), add(model, (5, 7))
    teller.receive(informer("A", "blocked"))
    teller.decide()
    assert model.rumors_sent == 0
    assert "A" not in near.known_blocked


def test_panicker_lies_in_decide():
    model = make_model(rumor_repeats=3, talk_radius=2, lie_modes=["deny"])
    model.blocked.add("A")
    liar = add(model, (5, 5))
    add(model, (5, 7))                 # слушатель, без него врать некому
    liar.is_panicker = True
    liar.receive(informer("A", "blocked"))
    liar.panic = 0.9
    liar.decide()
    assert model.lies_sent == 1
    assert "A" in liar.known_blocked   # сам по-прежнему считает закрытым


def test_new_open_exit_is_news():
    model = make_model(rumor_repeats=3, talk_radius=2)
    teller, near = add(model, (5, 5), exits=["B"]), add(model, (5, 7), exits=["B"])
    teller.receive(informer("A", "free"))
    teller.decide()
    assert "A" in near.known_exits
