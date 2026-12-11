"""Тесты пожара и дыма (fire.py)."""

from pathlib import Path

import numpy as np
import pytest

from evacuation import fire
from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.informer import Informer
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent


def make_config(**overrides):
    """Базовый конфиг (тестовая комната) с заменой нужных параметров."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return config


def person(model, pos):
    """Человек, который знает оба выхода тестовой комнаты."""
    cfg = model.config
    agent = Evacuee(model, pos, {"A", "B"}, speed=1.0, k_s=cfg["k_s"], k_d=cfg["k_d"],
                    vision=cfg["vision"])
    model.add_agent(agent)
    return agent


def test_fire_event_from_config():
    config = make_config(fire=[{"cell": [5, 5], "at_step": 0}, {"cell": [5, 20], "at_step": 3}],
                         fire_spread_prob=0.0)
    model = EvacuationModel(config, populate=False)
    assert model.fire[5, 5] and not model.fire[5, 20]
    for _ in range(3):
        model.step()
    assert model.fire[5, 20]


def test_fire_event_in_wall_raises():
    with pytest.raises(ValueError):
        EvacuationModel(make_config(fire={"cell": [0, 0], "at_step": 0}), populate=False)


def test_fire_spreads_over_floor_only():
    model = EvacuationModel(make_config(fire={"cell": [5, 5], "at_step": 0},
                                        fire_spread_prob=1.0), populate=False)
    for _ in range(3):
        model.step()
    burning = {tuple(c) for c in np.argwhere(model.fire)}
    # при вероятности 1 за 3 шага огонь проходит 3 клетки по четырём направлениям
    assert (5, 8) in burning and (2, 5) in burning and (5, 9) not in burning
    assert not (model.fire & (model.grid == 1)).any()


def test_no_spread_with_zero_probability():
    model = EvacuationModel(make_config(fire={"cell": [5, 5], "at_step": 0},
                                        fire_spread_prob=0.0), populate=False)
    for _ in range(20):
        model.step()
    assert model.fire.sum() == 1


def test_exit_closes_only_when_all_cells_burn():
    model = EvacuationModel(make_config(fire_spread_prob=0.0), populate=False)
    first, second = model.exits["A"]
    model.add_fire(first)
    model.step()
    assert "A" not in model.blocked   # горит одна клетка из двух: выход сузился
    model.add_fire(second)
    model.step()
    assert "A" in model.blocked


def test_field_goes_around_fire():
    model = EvacuationModel(make_config(fire_spread_prob=0.0), populate=False)
    before = model.distance_to_exit((2, 20), "A")
    for r in range(1, 9):   # стена огня поперёк комнаты между клеткой и выходом A
        model.add_fire((r, 25))
    model.step()
    assert model.distance_to_exit((2, 20), "A") == np.inf
    assert before < np.inf


def test_smoke_spreads_and_stays_on_floor():
    model = EvacuationModel(make_config(smoke_sources=[{"cell": [5, 5], "at_step": 0}]),
                            populate=False)
    for _ in range(50):
        model.step()
    assert model.smoke_at((5, 5)) > model.smoke_at((5, 8)) > 0
    assert model.smoke.max() <= 1.0
    assert not model.smoke[model.grid == 1].any()


def test_smoke_does_not_leak_into_walls():
    # без источников и рассеивания весь дым сохраняется, даже у стены
    model = EvacuationModel(make_config(smoke_delta=0.0), populate=False)
    model.smoke[1, 1] = 1.0
    for _ in range(30):
        fire.update_smoke(model)
    assert model.smoke.sum() == pytest.approx(1.0)


def test_person_in_burning_cell_becomes_victim():
    model = EvacuationModel(make_config(fire_spread_prob=0.0, panic_crowd_limit=99),
                            populate=False)
    agent = person(model, (5, 5))
    agent.speed = 0.0          # не успевает уйти с клетки
    model.add_fire((5, 5))     # огонь под человеком
    model.step()
    assert agent in model.victims and agent not in model.agents
    assert agent.victim_reason == "fire" and (5, 5) not in model.occupied


def test_smoke_dose_makes_victim():
    model = EvacuationModel(make_config(smoke_dose_limit=0.5, smoke_delta=0.0), populate=False)
    agent = person(model, (5, 5))
    model.smoke[:, :] = np.where(model.grid == 0, 1.0, 0.0)
    model.step()
    assert agent in model.victims and agent.victim_reason == "smoke"


def test_informer_in_fire_is_silent(monkeypatch):
    calls = []
    monkeypatch.setattr(Informer, "step", lambda self: calls.append(self.pos))
    config = make_config(mechanism="informers", informer_positions=[[2, 10], [7, 20]],
                         fire_spread_prob=0.0)
    model = EvacuationModel(config, populate=False)
    model.add_fire((2, 10))
    model.step()
    assert calls == [(7, 20)]


def test_nobody_starts_in_fire():
    config = make_config(n_agents=100, fire={"cell": [5, 5], "at_step": 0}, fire_spread_prob=0.0)
    model = EvacuationModel(config)
    assert all(not model.fire[a.pos] for a in model.agents)


def test_evacuated_and_victims_leave_their_group():
    model = EvacuationModel(make_config(n_agents=40, share_in_groups=1.0))
    gid, members = next(iter(model.groups.items()))
    victim = members[0]
    fire.remove_victim(model, victim, "fire")
    assert victim not in model.groups[gid]


def test_guides_breathe_smoke_too():
    # у проводника тоже есть доза дыма, иначе прогон с дымом и проводниками падал
    config = make_config(n_agents=30, mechanism="guides", share_guides=0.3,
                         smoke_sources=[{"cell": [5, 5], "at_step": 0}])
    model = EvacuationModel(config)
    for _ in range(30):
        model.step()
    guides = [a for a in model.agents + model.evacuated + model.victims if a.is_guide]
    assert guides and all(not g.is_panicker and not g.is_skeptic for g in guides)


def test_summary_shows_victims():
    from evacuation.run import summary

    model = EvacuationModel(make_config(fire_spread_prob=0.0), populate=False)
    agent = person(model, (5, 5))
    agent.speed = 0.0
    model.add_fire((5, 5))
    model.step()
    assert "Пострадало: 1" in summary(model)


def test_burned_exit_keeps_field_until_people_see_it():
    # человек знает только выход A и не видит его; A сгорел целиком
    model = EvacuationModel(make_config(fire_spread_prob=0.0), populate=False)
    cfg = model.config
    agent = Evacuee(model, (5, 2), {"A"}, speed=1.0, k_s=cfg["k_s"], k_d=cfg["k_d"], vision=3)
    model.add_agent(agent)
    for cell in model.exits["A"]:
        model.add_fire(cell)
    model.step()
    assert "A" in model.blocked
    assert model.distance_to_exit((5, 2), "A") < np.inf   # идёт к A, как к закрытому выходу
    for _ in range(5):
        model.step()


# видимость огня (model.visible_fire)

def test_visible_fire_in_radius():
    model = EvacuationModel(make_config(fire_spread_prob=0.0), populate=False)
    model.add_fire((5, 10))
    model.add_fire((5, 27))
    assert model.visible_fire((5, 5), 6) == [(5, 10)]   # дальний очаг за радиусом
    assert model.visible_fire((5, 5), 30) == [(5, 10), (5, 27)]
    assert model.visible_fire((5, 5)) == [(5, 10)]   # без radius — fire_vision = 15


def test_fire_behind_wall_is_not_visible():
    model = EvacuationModel(make_config(fire_spread_prob=0.0), populate=False)
    model.add_fire((5, 12))   # прямо под стеной в ряду 4 (столбцы 10-15)
    assert model.visible_fire((3, 12), 5) == []   # по прямой 2 клетки, но через стену
    assert model.visible_fire((5, 17), 5) == [(5, 12)]


def test_smoke_shortens_fire_vision():
    model = EvacuationModel(make_config(fire_spread_prob=0.0, smoke_vision_drop=0.8),
                            populate=False)
    model.add_fire((5, 20))
    assert model.visible_fire((5, 5)) == [(5, 20)]   # 15 клеток, fire_vision = 15
    model.smoke[5, 5] = 0.5   # обзор 15 · (1 − 0,8 · 0,5) = 9 клеток
    assert model.visible_fire((5, 5)) == []
    assert model.visible_fire((5, 5), 15) == [(5, 20)]   # заданный radius дым не сокращает
