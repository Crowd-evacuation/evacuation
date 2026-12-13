"""Тесты реакции человека на огонь: опасные выходы, отход от огня, сообщение danger."""

from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.messages import exit_status
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_model(**overrides):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(fire_spread_prob=0.0)   # огонь не растёт, чтобы тесты были предсказуемы
    config.update(overrides)
    return EvacuationModel(config, populate=False)


def add(model, pos, exits=("A", "B")):
    agent = Evacuee(model, pos, exits, speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def danger(exit_id):
    return exit_status(exit_id, "danger", 0, 0)


def test_fire_behind_wall_is_not_seen():
    model = make_model()
    model.add_fire((6, 12))
    agent = add(model, (2, 12))   # между ними стена в ряду 4
    agent.decide()
    assert not agent.known_fire


def test_goes_to_other_exit_if_fire_at_own():
    model = make_model()
    model.add_fire((2, 27))       # в двух клетках от выхода A
    agent = add(model, (2, 20))
    agent.decide()
    assert (2, 27) in agent.known_fire
    assert "A" in agent.known_dangerous
    assert agent.target_exit == "B"


def test_goes_to_only_exit_despite_fire():
    model = make_model()
    model.block_exit("B")
    model.add_fire((1, 28))       # огонь вплотную к единственному открытому выходу
    agent = add(model, (2, 10), exits=["A"])
    for _ in range(300):
        model.step()
        if agent in model.evacuated or agent in model.victims:
            break
    assert agent.exit_used == "A"   # не застрял перед опасным выходом


def test_moves_away_from_fire():
    def share_toward_fire(with_fire):
        model = make_model(seed=4)
        if with_fire:
            model.add_fire((5, 17))
        agent = add(model, (5, 15), exits=())
        agent.decide()
        picks = [agent.choose_cell() for _ in range(300)]
        return sum(c[1] == 16 for c in picks) / len(picks)

    assert share_toward_fire(True) < share_toward_fire(False) / 2


def test_panicking_person_ignores_danger():
    model = make_model()
    model.add_fire((2, 27))
    agent = add(model, (2, 20))
    agent.panic = 0.95
    agent.decide()
    assert "A" in agent.known_dangerous
    assert agent.target_exit == "A"   # ближайший, хоть и опасный


def test_danger_message_changes_target():
    model = make_model()
    agent = add(model, (2, 20))
    agent.receive(danger("A"))
    assert agent.target_exit == "B"


def test_skeptic_ignores_danger_message():
    model = make_model(skeptic_trust=0.0)
    agent = add(model, (2, 20), exits=["B"])
    agent.is_skeptic = True
    agent.receive(danger("A"))
    assert "A" not in agent.known_dangerous
    assert "A" not in agent.known_exits


def test_exit_from_danger_message_is_known_but_not_news():
    model = make_model(rumor_repeats=3, talk_radius=2)
    teller = add(model, (5, 5), exits=["B"])
    add(model, (5, 7), exits=["B"])
    teller.receive(danger("A"))
    assert "A" in teller.known_exits and "A" in teller.known_dangerous
    teller.decide()
    assert model.rumors_sent == 0


def test_exit_learned_after_fire_is_dangerous():
    model = make_model()
    model.add_fire((2, 27))
    agent = add(model, (2, 22), exits=["B"])
    agent.see_fire()                  # огонь увидел, про выход A ещё не знает
    assert "A" not in agent.known_dangerous
    agent.receive(exit_status("A", "free", 0, 0))
    assert "A" in agent.known_dangerous


def test_group_shares_fire():
    model = make_model()
    model.add_fire((2, 27))
    seer, other = add(model, (2, 22)), add(model, (8, 2))
    for agent in (seer, other):
        agent.group_id = 0
    model.groups[0] = [seer, other]
    seer.decide()
    other.decide()
    assert (2, 27) in other.known_fire
    assert "A" in other.known_dangerous
