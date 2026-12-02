"""Тесты метрик и пакетных прогонов (участник 3)."""

import math
import sys
from pathlib import Path

import pytest

from evacuation.config import load_config
from evacuation.metrics import coefficient_of_variation, time_for_share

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
