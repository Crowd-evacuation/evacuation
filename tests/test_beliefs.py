"""Тесты убеждений и доверия (участник 3)."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.beliefs import Beliefs, source_weight
from evacuation.config import load_config
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def room(**params):
    """Тестовая комната без людей, параметры конфига можно поменять."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(params)
    return EvacuationModel(config, populate=False)


def test_default_trust_works_as_before():
    beliefs = Beliefs(room())
    w = room().config["trust_informer"]
    assert not beliefs.is_blocked("A")
    assert beliefs.hear("A", "blocked", w)     # одно «закрыт» — закрыт
    assert beliefs.blocked_exits() == {"A"}
    assert beliefs.hear("A", "free", w)        # одно «открыт» — открыт
    assert beliefs.blocked_exits() == set()


def test_own_eyes_beat_rumors():
    beliefs = Beliefs(room())
    beliefs.see("B", blocked=True)
    assert not beliefs.hear("B", "free", 1.0)
    assert not beliefs.hear("B", "free", 1.0)
    assert beliefs.is_blocked("B")
    assert beliefs.see("B", blocked=False)     # увидел снова, уже открыт — мнение меняется
    assert not beliefs.is_blocked("B")


def test_two_rumors_outweigh_informer_only_if_heavier():
    for trust_rumor, blocked in ((0.4, True), (0.6, False)):
        model = room(trust_rumor=trust_rumor)
        beliefs = Beliefs(model)
        beliefs.hear("B", "blocked", model.config["trust_informer"])
        beliefs.hear("B", "free", trust_rumor)
        beliefs.hear("B", "free", trust_rumor)
        assert beliefs.is_blocked("B") == blocked, trust_rumor


def test_crowded_and_zero_weight_change_nothing():
    beliefs = Beliefs(room())
    assert not beliefs.hear("A", "crowded", 1.0)
    assert not beliefs.hear("A", "blocked", 0.0)
    assert beliefs.score == {}


def test_decay_weakens_old_messages():
    model = room(belief_decay=0.5)
    beliefs = Beliefs(model)
    beliefs.hear("A", "blocked", 1.0)
    beliefs.decay()
    assert beliefs.is_blocked("A")             # затухание само мнение не меняет
    beliefs.hear("A", "free", 0.6)             # но слабое «открыт» теперь перевешивает
    assert not beliefs.is_blocked("A")


def test_skeptic_trusts_only_group():
    model = room(skeptic_trust=0.0)
    agent = Evacuee(model, (5, 5), ["A"], speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    assert source_weight(agent, "informer") == model.config["trust_informer"]
    agent.is_skeptic = True
    assert source_weight(agent, "informer") == 0
    assert source_weight(agent, "rumor") == 0
    assert source_weight(agent, "group") == model.config["trust_group"]


def test_doubting_skeptic_listens_a_little():
    model = room(skeptic_trust=0.3)
    agent = Evacuee(model, (5, 5), ["A"], speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    agent.is_skeptic = True
    assert source_weight(agent, "informer") == 0.3 * model.config["trust_informer"]
