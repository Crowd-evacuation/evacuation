"""Тесты модели для информаторов при пожаре и запрета срезать углы стен."""

from pathlib import Path

import numpy as np
import pytest

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.informer import Informer
from evacuation.model import EvacuationModel
from evacuation.run import summary

ROOT = Path(__file__).resolve().parent.parent


def make_config(**overrides):
    """Базовый конфиг (тестовая комната) с заменой нужных параметров."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return config


def informer_room(positions=([5, 10],), **overrides):
    """Тестовая комната без людей, с информаторами в клетках positions."""
    config = make_config(mechanism="informers", informer_positions=list(positions),
                         fire_spread_prob=0.0, **overrides)
    return EvacuationModel(config, populate=False)


def person(model, pos):
    """Человек, который знает оба выхода тестовой комнаты."""
    cfg = model.config
    agent = Evacuee(model, pos, {"A", "B"}, speed=1.0, k_s=cfg["k_s"], k_d=cfg["k_d"],
                    vision=cfg["vision"])
    model.add_agent(agent)
    return agent


def test_distance_to_fire():
    model = informer_room()
    assert model.distance_to_fire((5, 10)) == np.inf   # огня нет
    model.add_fire((5, 14))
    model.step()
    assert model.distance_to_fire((5, 14)) == 0
    assert model.distance_to_fire((5, 10)) == pytest.approx(4)
    assert model.distance_to_fire((8, 14)) == pytest.approx(3)


def test_distance_to_fire_goes_around_walls():
    model = informer_room()
    model.add_fire((5, 12))   # прямо под стеной в ряду 4 (столбцы 10-15)
    model.step()
    # по прямой 2 клетки, но через стену нельзя, приходится обходить её край
    assert model.distance_to_fire((3, 12)) > 2


def test_evacuate_informer_becomes_guide():
    model = informer_room(block_exit={"exit": "A", "at_step": 0})
    informer = model.informers[0]
    informer.knowledge["A"] = "blocked"
    informer.smoke_dose = 4.0
    guide = model.evacuate_informer(informer)
    assert isinstance(guide, Guide) and guide.is_informer
    assert guide.pos == (5, 10) and model.occupied[(5, 10)] is guide
    assert informer not in model.informers and guide in model.agents
    assert guide.known_exits == {"A", "B"} and "A" in guide.known_blocked
    assert guide.target_exit == "B"   # цель выбрана сразу
    assert guide.smoke_dose == 4.0 and guide.informer_id == informer.id


def test_guide_from_informer_keeps_fire_and_dangerous_exits():
    model = informer_room(positions=([3, 20],))
    informer = model.informers[0]
    model.add_fire((3, 27))   # в 2 клетках от выхода A, информатор видит его по прямой
    informer.step()
    assert informer.dangerous == {"A"} and informer.known_fire
    guide = model.evacuate_informer(informer)
    assert guide.known_fire == informer.known_fire
    assert "A" in guide.known_dangerous
    assert guide.target_exit == "B"   # к опасному выходу не идёт


def test_evacuate_informer_from_occupied_cell():
    model = informer_room()
    person(model, (5, 10))
    guide = model.evacuate_informer(model.informers[0])
    assert guide.pos != (5, 10) and max(abs(guide.pos[0] - 5), abs(guide.pos[1] - 10)) == 1


class LeavingInformer(Informer):
    """Информатор, который умеет уходить и уходит на первом же своём шаге."""

    can_leave = True

    def step(self):
        self.model.evacuate_informer(self)


def test_model_loops_over_copy_of_informers():
    model = informer_room(positions=([5, 10], [5, 20]))
    model.informers = [LeavingInformer(model, i.pos, i.radius) for i in model.informers]
    for i, informer in enumerate(model.informers):
        informer.id, informer.smoke_dose, informer.is_informer = i, 0.0, True
    model.step()
    assert not model.informers   # ушли оба, хотя список менялся во время обхода
    assert sum(a.is_informer for a in model.agents) == 2


def test_run_waits_for_informers_that_can_leave():
    model = informer_room()
    model.informers[0].can_leave = False   # информатор, который уходить не умеет
    assert model.is_finished()   # людей нет, его не ждём
    model.informers[0].can_leave = True
    assert not model.is_finished()
    model.evacuate_informer(model.informers[0])
    assert not model.is_finished()   # бывший информатор ещё идёт к выходу
    while not model.is_finished():
        model.step()
    assert model.step_count < model.config["max_steps"]
    assert model.evacuated[0].is_informer


def test_informer_in_fire_becomes_victim():
    model = informer_room()
    informer = model.informers[0]
    model.add_fire(informer.pos)
    model.step()
    assert informer not in model.informers and informer in model.victims
    assert informer.victim_reason == "fire" and informer.is_informer


def test_informer_in_smoke_becomes_victim():
    model = informer_room(smoke_dose_limit=1.0)
    informer = model.informers[0]
    floor = model.grid == 0
    model.smoke[floor] = 1.0   # дым во всей комнате, отступать некуда
    model.step()
    assert informer.smoke_dose > 0 and informer in model.informers   # доза пока меньше
    model.smoke[floor] = 1.0
    model.step()
    assert informer in model.victims and informer.victim_reason == "smoke"


def test_move_informer_by_id_after_one_left():
    model = informer_room(positions=([5, 10], [5, 20]))
    first, second = model.informers
    model.evacuate_informer(first)
    model.move_informer(second.id, (6, 22))
    assert second.pos == (6, 22)
    with pytest.raises(ValueError, match="Нет информатора"):
        model.move_informer(first.id, (6, 6))


def test_summary_counts_informers_apart():
    model = informer_room()
    model.add_fire(model.informers[0].pos)
    person(model, (2, 2))
    model.step()
    text = summary(model)
    assert "Информаторов вышло: 0, пострадало: 1" in text
    assert "Пострадало:" not in text.replace("Информаторов вышло: 0, пострадало: 1", "")


def test_no_diagonal_step_past_wall_corner():
    model = EvacuationModel(make_config(), populate=False)
    # в ряду 4 стена в столбцах 10-15; шаг (3, 10) -> (4, 9) срезал бы её угол (4, 10)
    assert (4, 9) not in model.neighbors((3, 10))
    assert (4, 9) not in model.neighbors((5, 10))
    assert (3, 10) in model.neighbors((3, 9)) and (4, 9) in model.neighbors((3, 9))
    assert (4, 10) in model.neighbors((3, 10))   # клетка стены остаётся в списке
    assert len(model.neighbors((6, 20))) == 8    # в открытом месте все 8 соседей


def test_no_step_through_diagonal_wall():
    model = EvacuationModel(make_config(), populate=False)
    model.grid[2, 3] = model.grid[3, 2] = 1   # стена наискосок: клетки касаются углами
    assert (3, 3) not in model.neighbors((2, 2))
    assert (2, 2) not in model.neighbors((3, 3))
