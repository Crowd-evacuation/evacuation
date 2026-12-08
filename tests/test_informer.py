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


def test_frkt_informer_candidates_are_valid_and_first_four_are_used():
    config = load_config(ROOT / "configs" / "frkt.yaml")
    candidates = config["informer_candidates"]
    assert len(candidates) >= 8                            # серия coord берёт до 8 точек
    assert config["informer_positions"] == candidates[:4]
    assert len({tuple(c) for c in candidates}) == len(candidates)
    model = EvacuationModel({**config, "mechanism": "informers",
                             "informer_positions": candidates}, populate=False)
    assert len(model.informers) == len(candidates)        # все точки — пол, не выход
    # главный выход B кто-то из первых четырёх видит сам, иначе о его закрытии не узнают
    first = model.informers[:4]
    assert any(config["main_exit"] in model.visible_exits(i.pos, i.radius) for i in first)


def fire_room(positions, **params):
    """Комната без людей, огонь не распространяется, ожидание «пусто» короткое (1 шаг)."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(mechanism="informers", informer_positions=positions, fire_spread_prob=0.0,
                  informer_empty_wait=0.3)
    config.update(params)
    return EvacuationModel(config, populate=False)


def test_informer_retreats_from_fire_and_keeps_working():
    model = fire_room([[6, 10]], informer_empty_wait=60)   # людей нет, но и уходить рано
    informer = model.informers[0]
    model.add_fire((6, 12))
    for _ in range(4):
        model.step()                               # каждый шаг отходит на одну клетку
    assert informer in model.informers             # с поста не ушёл
    radius = model.config["informer_danger_radius"]
    assert model.distance_to_fire(informer.pos) >= radius   # отошёл и дальше стоит
    agent = add(model, (informer.pos[0], informer.pos[1] - 1))
    informer.knowledge["A"] = "blocked"
    informer.step()
    assert "A" in agent.known_blocked              # и продолжает говорить с людьми


def test_informer_retreats_from_thick_smoke():
    model = fire_room([[6, 10]])
    informer = model.informers[0]
    model.smoke[6, 10] = 1.0
    assert informer.retreat()
    assert informer.pos != (6, 10)
    assert model.smoke_at(informer.pos) <= model.config["informer_smoke_level"]


def test_informer_stays_while_another_still_has_people():
    model = fire_room([[2, 5], [7, 25]])
    first, second = model.informers
    add(model, (2, 6))
    person = add(model, (7, 24))
    first.step(); second.step()                    # у обоих были люди
    model.agents.remove(model.occupied.pop((2, 6)))   # у первого люди ушли
    for _ in range(3):
        first.step(); second.step()
    assert first.id in first.empty and second.id not in first.empty
    assert first in model.informers and second in model.informers
    assert person.pos == (7, 24)


def test_informers_leave_together_after_empty_reports():
    model = fire_room([[2, 5], [7, 25], [5, 15]])  # третий людей не видел
    first, second, third = model.informers
    a, b = add(model, (2, 6)), add(model, (7, 24))
    for informer in model.informers:
        informer.step()
    for agent in (a, b):
        model.agents.remove(agent)
        del model.occupied[agent.pos]
    for _ in range(3):
        for informer in list(model.informers):
            informer.step()
    assert not model.informers                     # ушли все, в том числе третий
    guides = [g for g in model.agents if g.is_informer]
    assert len(guides) == 3 and all(g.is_guide for g in guides)
    assert sorted(g.informer_id for g in guides) == [first.id, second.id, third.id]


def test_returning_people_cancel_empty_report():
    model = fire_room([[2, 5], [7, 25]])
    first, second = model.informers
    add(model, (7, 24))
    agent = add(model, (2, 6))
    first.step(); second.step()
    model.agents.remove(agent); del model.occupied[agent.pos]
    first.step(); first.step()
    assert first.id in second.empty
    model.add_agent(agent)                         # человек вернулся
    first.step()
    assert first.id not in second.empty


def test_full_run_ends_when_informers_are_out():
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(n_agents=30, mechanism="informers", informer_positions=[NEAR_A, FAR],
                  informer_empty_wait=3)
    model = EvacuationModel(config)
    while not model.is_finished():
        model.step()
    assert model.step_count < config["max_steps"]
    assert not model.informers and not model.agents
    assert sum(a.is_informer for a in model.evacuated) == 2
