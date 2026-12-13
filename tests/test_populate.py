"""Тесты расстановки людей: время реакции, паникёры, скептики, группы."""

import math
from pathlib import Path

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_config(**overrides):
    """Базовый конфиг (тестовая комната) с заменой нужных параметров."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return config


def snapshot(model):
    """Что разыгрывается до новых свойств: позиция, скорость, известные выходы."""
    return [(a.pos, a.speed, sorted(a.known_exits)) for a in model.agents]


def test_defaults_are_set_for_every_agent():
    model = EvacuationModel(make_config(), populate=False)
    cfg = model.config
    agent = Evacuee(model, (5, 5), {"A"}, speed=1.0, k_s=cfg["k_s"], k_d=cfg["k_d"],
                    vision=cfg["vision"])
    model.add_agent(agent)
    assert agent.start_step == 0 and agent.group_id is None
    assert not agent.is_panicker and not agent.is_skeptic and agent.smoke_dose == 0.0


def test_new_features_do_not_move_people():
    # с одним seed позиции, скорости и знания одинаковы, что бы ни включили
    plain = EvacuationModel(make_config(n_agents=80, seed=3))
    changed = EvacuationModel(make_config(n_agents=80, seed=3, premove_max=60,
                                          share_panickers=0.3, share_skeptics=0.3))
    assert snapshot(plain) == snapshot(changed)


def test_reaction_time_is_drawn_in_steps():
    model = EvacuationModel(make_config(n_agents=100, premove_min=10, premove_max=60))
    steps = [a.start_step for a in model.agents]
    assert min(steps) >= round(10 / 0.3) and max(steps) <= round(60 / 0.3)
    assert len(set(steps)) > 10   # время у людей разное


def test_share_of_panickers_and_skeptics():
    model = EvacuationModel(make_config(n_agents=200, share_panickers=0.3, share_skeptics=0.1))
    panickers = sum(a.is_panicker for a in model.agents)
    skeptics = sum(a.is_skeptic for a in model.agents)
    assert 40 <= panickers <= 80 and 5 <= skeptics <= 35
    none = EvacuationModel(make_config(n_agents=200))
    assert not any(a.is_panicker or a.is_skeptic for a in none.agents)


def test_groups_stand_together_and_start_together():
    model = EvacuationModel(make_config(n_agents=100, share_in_groups=0.5, premove_max=60))
    grouped = [a for a in model.agents if a.group_id is not None]
    assert 47 <= len(grouped) <= 50
    assert len({a.pos for a in model.agents}) == 100   # двое в одной клетке не стоят
    for members in model.groups.values():
        assert 2 <= len(members) <= 4
        assert len({a.start_step for a in members}) == 1
        center = members[0].pos
        assert all(math.dist(a.pos, center) <= 3 for a in members)
    assert all(model.occupied[a.pos] is a for a in model.agents)


def test_group_leader_knows_most_exits():
    model = EvacuationModel(make_config(n_agents=100, share_in_groups=1.0,
                                        known_exits_share=0.5, premove_max=60))
    for members in model.groups.values():
        leader = min(members, key=lambda a: (-len(a.known_exits), a.id))
        assert all(a.start_step == leader.start_step for a in members)


def test_guide_takes_place_in_group():
    model = EvacuationModel(make_config(n_agents=60, share_in_groups=1.0, mechanism="guides",
                                        share_guides=0.5, premove_max=60))
    guides = [a for a in model.agents if isinstance(a, Guide)]
    assert all(g.start_step == 0 for g in guides)   # guide_start: 0 в base.yaml
    for members in model.groups.values():
        assert all(m in model.agents for m in members)   # заменённых людей в группах нет
        if any(isinstance(m, Guide) for m in members):
            assert all(m.start_step == 0 for m in members)   # группа выходит с проводником
    assert any(g.group_id is not None for g in guides)


def test_guides_start_after_guide_start():
    model = EvacuationModel(make_config(n_agents=60, share_in_groups=0.5, mechanism="guides",
                                        share_guides=0.2, premove_min=10, premove_max=60,
                                        guide_start=30))
    start = round(30 / 0.3)
    guides = [a for a in model.agents if isinstance(a, Guide)]
    assert guides and all(g.start_step == start for g in guides)
    in_group = [g for g in guides if g.group_id is not None]
    assert in_group   # хотя бы один проводник в группе
    for guide in in_group:
        assert all(m.start_step == start for m in model.groups[guide.group_id])


def test_combined_mechanism_has_informers_and_guides():
    model = EvacuationModel(make_config(n_agents=60, mechanism="combined", share_guides=0.1,
                                        informer_positions=[[5, 10]]))
    assert len(model.informers) == 1
    assert sum(isinstance(a, Guide) for a in model.agents) == 6
