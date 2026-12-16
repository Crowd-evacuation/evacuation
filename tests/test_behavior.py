"""Тесты поведения людей: время реакции, заразная паника, дым, группы."""

import math
from pathlib import Path

import numpy as np

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.messages import Message
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_model(**overrides):
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return EvacuationModel(config, populate=False)


def add(model, pos, exits=("A", "B"), cls=Evacuee, speed=1.0):
    agent = cls(model, pos, exits, speed=speed, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    return agent


def make_group(model, agents):
    group_id = len(model.groups)
    for agent in agents:
        agent.group_id = group_id
    model.groups[group_id] = list(agents)


def informer_news():
    return Message("exit_status", "A", "free", step=0, sender=0)


# время реакции

def test_waits_until_start_step():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 10
    for _ in range(9):
        model.step()
        assert agent.pos == (5, 5)
    for _ in range(10):
        model.step()
    assert agent.pos != (5, 5)


def test_waiting_agent_still_looks_and_listens():
    model = make_model()
    agent = add(model, (8, 26), exits=())
    agent.start_step = 100
    model.step()
    assert "B" in agent.known_exits
    assert agent.pos == (8, 26)


def test_informer_message_shortens_wait():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 100
    agent.receive(informer_news())
    assert agent.start_step == 100 * model.config["premove_factor_informer"]


def test_slow_agent_still_starts_later():
    model = make_model()
    slow, fast = add(model, (5, 5)), add(model, (5, 7))
    slow.start_step, fast.start_step = 100, 20
    for agent in (slow, fast):
        agent.receive(informer_news())
    assert slow.start_step > fast.start_step


def test_wait_not_shorter_than_min_reaction():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 5
    min_steps = model.config["premove_min_reaction"] / model.config["step_seconds"]
    for _ in range(5):
        agent.receive(informer_news())
    assert math.isclose(agent.start_step, min_steps)


def test_skeptic_ignores_informer_signal():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 100
    agent.is_skeptic = True
    agent.receive(informer_news())
    assert agent.start_step == 100


def test_moving_people_shorten_wait():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 100
    for col in (7, 8, 9):
        add(model, (5, col))   # они уже идут: start_step = 0
    agent.decide()
    assert agent.start_step == 100 * model.config["premove_factor_social"]


def test_visible_smoke_shortens_wait():
    model = make_model()
    agent = add(model, (5, 5))
    agent.start_step = 100
    model.smoke[5, 8] = 0.5
    agent.decide()
    assert agent.start_step == 100 * model.config["premove_factor_smoke"]


def test_group_starts_together():
    model = make_model()
    a, b = add(model, (5, 5)), add(model, (5, 6))
    make_group(model, [a, b])
    a.start_step = b.start_step = 100
    a.receive(informer_news())
    assert b.start_step == a.start_step < 100


def test_guide_starts_exactly_at_guide_start():
    model = make_model(guide_start=3.0)
    guide = add(model, (5, 5), cls=Guide)
    start = round(model.config["guide_start"] / model.config["step_seconds"])
    guide.start_step = start
    for col in (7, 8, 9):
        add(model, (5, col))   # идущие люди рядом тоже не торопят проводника
    for _ in range(start - 1):
        guide.receive(informer_news())
        model.step()
        assert guide.pos == (5, 5)
    assert guide.start_step == start


def test_signals_do_not_shorten_wait_of_group_with_guide():
    model = make_model()
    guide, member = add(model, (5, 5), cls=Guide), add(model, (5, 6))
    make_group(model, [guide, member])
    guide.start_step = member.start_step = 100
    member.receive(informer_news())
    model.smoke[5, 8] = 0.5
    member.decide()
    assert guide.start_step == member.start_step == 100


# заразная паника

def test_calm_agent_catches_panic():
    model = make_model(panic_contagion=0.2)
    agent = add(model, (5, 20))
    for cell in [(5, 21), (6, 21)]:
        add(model, cell).prev_panic = 0.8
    agent.decide()
    assert agent.panic > 0.1


def test_no_contagion_when_off():
    model = make_model(panic_contagion=0.0)
    agent = add(model, (5, 20))
    for cell in [(5, 21), (6, 21)]:
        add(model, cell).prev_panic = 0.8
    agent.decide()
    assert agent.panic == 0


def test_guide_calms_people():
    def panic_after(contagion):
        model = make_model(panic_contagion=contagion)
        agent = add(model, (5, 20))
        agent.panic = agent.prev_panic = 0.8
        add(model, (5, 21), cls=Guide)
        agent.decide()
        return agent.panic

    assert panic_after(0.2) < panic_after(0.0)


# дым и огонь

def test_agent_avoids_smoke():
    def share_east(smoky):
        model = make_model(seed=3, k_smoke=20.0)
        agent = add(model, (5, 20), exits=["B"])
        if smoky:
            for r in (4, 5, 6):
                model.smoke[r, 21] = 1.0
        agent.decide()
        picks = [agent.choose_cell() for _ in range(200)]
        return sum(c[1] == 21 for c in picks) / len(picks)

    assert share_east(True) < 0.2 < share_east(False)


def test_smoke_slows_down_and_blinds():
    model = make_model()
    agent = add(model, (8, 26), exits=(), speed=0.8)
    model.smoke[8, 26] = 1.0
    assert math.isclose(agent.effective_speed(), 0.8 * (1 - model.config["smoke_speed_drop"]))
    agent.decide()
    assert "B" not in agent.known_exits   # в дыму выход рядом не видно


def test_smoke_raises_panic():
    model = make_model()
    agent = add(model, (5, 20))
    model.smoke[5, 20] = 1.0
    agent.decide()
    assert agent.panic > 0


def test_unreachable_exit_is_not_chosen():
    model = make_model()
    agent = add(model, (5, 20), exits=["A"])
    model.static_fields["A"][:] = np.inf   # огонь отрезал выход
    agent.decide()
    assert agent.target_exit is None
    agent.target_exit = "A"                 # даже если цель осталась, падать нельзя
    cell = agent.choose_cell()
    assert model.grid[cell] == 0


def test_fire_in_corridor_does_not_crash():
    config = make_model().config
    config.update(n_agents=60, fire={"cell": [5, 20], "at_step": 0}, fire_spread_prob=0.2)
    model = EvacuationModel(config)
    for _ in range(300):
        model.step()
        if model.is_finished():
            break
    assert len(model.agents) + len(model.evacuated) + len(model.victims) == 60


# группы

def test_member_takes_leader_target():
    model = make_model()
    leader = add(model, (6, 20), exits=["A", "B"])
    member = add(model, (6, 21), exits=["A"])
    make_group(model, [leader, member])
    leader.decide()
    member.decide()
    assert leader.target_exit == "B"
    assert member.target_exit == "B"
    assert "B" in member.known_exits   # знания общие


def test_group_waits_for_straggler():
    model = make_model(group_max_dist=5)
    near = [add(model, (5, 2)), add(model, (5, 3)), add(model, (6, 2))]
    straggler = add(model, (5, 14))
    make_group(model, near + [straggler])
    for agent in near + [straggler]:
        agent.decide()
    assert all(a.waiting and a.choose_cell() == a.pos for a in near)
    assert not straggler.waiting


def test_waiting_stops_after_max_wait():
    model = make_model(group_max_dist=5, group_max_wait=0.9)   # 3 шага
    near = [add(model, (5, 2)), add(model, (5, 3)), add(model, (6, 2))]
    straggler = add(model, (5, 14))
    make_group(model, near + [straggler])
    for _ in range(5):
        near[0].decide()
    assert not near[0].waiting


def test_no_waiting_in_narrow_place():
    model = make_model(group_max_dist=5)
    corner, open_cell = add(model, (1, 1)), add(model, (1, 2))
    other, straggler = add(model, (2, 1)), add(model, (1, 12))
    make_group(model, [corner, open_cell, other, straggler])
    corner.decide()
    open_cell.decide()
    assert not corner.waiting   # в углу у стен не стоим
    assert open_cell.waiting


def test_group_moves_at_slowest_speed():
    model = make_model()
    fast, slow = add(model, (5, 5), speed=1.0), add(model, (5, 6), speed=0.5)
    make_group(model, [fast, slow])
    assert fast.effective_speed() == 0.5


def test_group_stays_together():
    config = make_model().config
    config.update(n_agents=4, share_in_groups=1.0, group_size_min=4, group_size_max=4,
                  known_exits_share=1.0, seed=5)
    model = EvacuationModel(config)
    for _ in range(15):
        model.step()
    members = model.groups[0]
    center = np.mean([m.pos for m in members], axis=0)
    assert all(math.dist(m.pos, center) <= config["group_max_dist"] + 1 for m in members)


def test_straggler_stops_regrouping_after_max_wait():
    # без предела оторвавшийся за толстой стеной тянулся бы к центру группы вечно
    model = make_model(group_max_dist=3, group_max_wait=0.9)   # 3 шага
    near = [add(model, (5, 2)), add(model, (5, 3)), add(model, (6, 2))]
    straggler = add(model, (5, 14))
    make_group(model, near + [straggler])
    straggler.decide()
    assert straggler.regrouping
    for _ in range(4):
        straggler.decide()
    assert not straggler.regrouping
    assert straggler.target_exit is not None
