"""Тесты метрик и пакетных прогонов (участник 3)."""

import math
import sys
from pathlib import Path

import pytest

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.metrics import MetricsRecorder, coefficient_of_variation, time_for_share
from evacuation.model import EvacuationModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from run_batch import run_once


def config(**overrides):
    """Конфиг тестовой комнаты с заменой параметров."""
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg.update(overrides)
    return cfg


def test_same_seed_same_metrics():
    a, heat_a = run_once(config(n_agents=40), seed=5)
    b, heat_b = run_once(config(n_agents=40), seed=5)
    assert a == b
    assert (heat_a == heat_b).all()


def test_summary_is_consistent():
    result, _ = run_once(config(n_agents=50), seed=3)
    assert result["evacuated"] == 50
    assert 0 < result["t95"] <= result["t100"]
    assert result["mean_exit_time"] <= result["t100"]
    assert result["exit_A"] + result["exit_B"] == 50
    assert result["max_density"] > 0


def test_blocked_exit_is_left_out_of_cv():
    result, _ = run_once(config(n_agents=30, block_exit={"exit": "A", "at_step": 0}), seed=1)
    assert result["exit_A"] == 0
    assert result["exit_cv"] == 0.0       # открыт один выход: неравномерности нет


def test_time_for_share():
    times = [3, 5, 8, 10]
    assert time_for_share(times, 4, 1.0) == 10
    assert time_for_share(times, 4, 0.5) == 5
    assert math.isnan(time_for_share(times, 5, 1.0))   # пятый человек не вышел


@pytest.mark.parametrize("values, expected", [([10, 10], 0.0), ([0, 20], 1.0), ([7], 0.0)])
def test_coefficient_of_variation(values, expected):
    assert coefficient_of_variation(values) == pytest.approx(expected)


def test_new_columns_are_zero_when_features_are_off():
    result, _ = run_once(config(n_agents=30), seed=2)
    for key in ("mean_start_time", "max_panic_share", "rumors_sent", "lies_sent", "victims",
                "mean_smoke_dose", "informers_evacuated", "informers_victims"):
        assert result[key] == 0, key


def test_reaction_time_and_fire_columns():
    result, _ = run_once(config(n_agents=30, premove_min=1, premove_max=3,
                                fire={"cell": [5, 15], "at_step": 0}), seed=4)
    assert 1 <= result["mean_start_time"] <= 3
    assert result["mean_smoke_dose"] > 0
    assert result["evacuated"] + result["victims"] == 30


def test_informers_are_not_counted_as_people():
    model = EvacuationModel(config(mechanism="informers", informer_positions=[[5, 3]]),
                            populate=False)
    person = Evacuee(model, (2, 27), ["A"], speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(person)
    recorder = MetricsRecorder(model)
    guide = model.evacuate_informer(model.informers[0])
    while not model.is_finished():
        model.step()
        recorder.record(model)
    result = recorder.summary(model)
    assert guide in model.evacuated
    assert result["n_agents"] == 1 and result["evacuated"] == 1
    assert result["exit_A"] + result["exit_B"] == 1
    assert result["informers_evacuated"] == 1
    assert result["informers_exit_time"] == guide.exit_time * model.config["step_seconds"]


def test_informers_leave_after_people_and_radio_is_kept():
    cfg = config(n_agents=10, mechanism="informers", informer_positions=[[2, 25], [5, 3]],
                 informer_empty_wait=3, block_exit={"exit": "A", "at_step": 0})
    result, _ = run_once(cfg, seed=1)
    assert result["evacuated"] == 10 and result["n_agents"] == 10
    assert result["informers_evacuated"] == 2
    assert result["informers_exit_time"] >= result["t100"]
    assert result["steps"] < cfg["max_steps"]
    # информаторы ушли с постов, а сообщения по рации остались в счёте
    assert result["radio"] > 0


def test_panic_share_is_recorded():
    model = EvacuationModel(config(n_agents=10), populate=True)
    for agent in model.agents[:4]:
        agent.panic = 0.9
    recorder = MetricsRecorder(model)
    assert recorder.summary(model)["max_panic_share"] == pytest.approx(0.4)
