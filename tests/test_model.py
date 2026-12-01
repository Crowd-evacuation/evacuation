"""Тесты модели среды и шага симуляции."""

from pathlib import Path

import pytest

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.model import EvacuationModel
from evacuation.run import main, summary

ROOT = Path(__file__).resolve().parent.parent


def make_config(**overrides):
    """Базовый конфиг с заменой нужных параметров."""
    config = load_config(ROOT / "configs" / "base.yaml")
    config.update(overrides)
    return config


def run_to_end(model):
    """Прогнать модель до конца эвакуации."""
    while not model.is_finished():
        model.step()
    return model


def write_map(tmp_path, text):
    path = tmp_path / "map.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_interface_basics():
    model = EvacuationModel(make_config(), populate=False)
    assert model.is_free((1, 1))
    assert not model.is_free((0, 0))            # стена
    assert model.is_free((2, 29))               # клетка выхода A
    assert model.distance_to_exit((2, 29), "A") == 0
    assert len(model.neighbors((0, 0))) == 3    # угол карты
    assert len(model.neighbors((5, 5))) == 8


def test_occupied_cell_is_not_free():
    model = EvacuationModel(make_config(), populate=False)
    agent = Evacuee(model, (5, 5), ["A"], speed=1.0, k_s=3.0, k_d=1.0, vision=5)
    model.add_agent(agent)
    assert not model.is_free((5, 5))
    assert model.agents_in_radius((5, 6), 1) == [agent]
    assert model.agents_in_radius((5, 8), 2) == []


def test_populate_places_agents_on_floor():
    model = EvacuationModel(make_config(n_agents=50))
    positions = [a.pos for a in model.agents]
    assert len(positions) == len(set(positions)) == 50
    for pos in positions:
        assert model.grid[pos] == 0 and pos not in model.exit_of_cell


def test_main_exit_known_by_everyone():
    model = EvacuationModel(make_config(n_agents=100, main_exit="A", known_exits_share=0.3))
    assert all("A" in a.known_exits for a in model.agents)
    only_main = [a for a in model.agents if a.known_exits == {"A"}]
    assert 0 < len(only_main) < 100


def test_random_exit_without_main_exit():
    model = EvacuationModel(make_config(n_agents=100, main_exit=None, known_exits_share=0.0))
    known = {next(iter(a.known_exits)) for a in model.agents}
    assert known == {"A", "B"}


def test_unknown_main_exit_raises():
    with pytest.raises(ValueError):
        EvacuationModel(make_config(main_exit="Z"), populate=False)


def test_too_many_agents_raises():
    with pytest.raises(ValueError):
        EvacuationModel(make_config(n_agents=10_000))


def test_no_two_agents_in_one_cell():
    model = EvacuationModel(make_config(n_agents=100))
    for _ in range(30):
        model.step()
        positions = [a.pos for a in model.agents]
        assert len(positions) == len(set(positions))


def test_everyone_evacuates_from_test_room():
    model = run_to_end(EvacuationModel(make_config(n_agents=60)))
    assert not model.agents
    assert len(model.evacuated) == 60
    assert model.step_count < model.config["max_steps"]
    assert all(a.exit_used in ("A", "B") for a in model.evacuated)


def test_same_seed_same_result():
    a = run_to_end(EvacuationModel(make_config(n_agents=40, seed=7)))
    b = run_to_end(EvacuationModel(make_config(n_agents=40, seed=7)))
    assert a.step_count == b.step_count
    assert [x.exit_time for x in a.evacuated] == [x.exit_time for x in b.evacuated]


def test_blocked_exit_is_not_used():
    config = make_config(n_agents=40, block_exit={"exit": "A", "at_step": 0})
    model = run_to_end(EvacuationModel(config))
    assert "A" in model.blocked
    assert not model.is_free((2, 29))
    assert {a.exit_used for a in model.evacuated} == {"B"}


def test_unknown_blocked_exit_raises():
    with pytest.raises(ValueError):
        EvacuationModel(make_config(block_exit={"exit": "Z", "at_step": 0}), populate=False)


def test_exit_behind_wall_is_not_visible(tmp_path):
    path = write_map(tmp_path, "#######\n#..#..A\n#.....#\n#######\n")
    model = EvacuationModel(make_config(map=path), populate=False)
    assert model.visible_exits((1, 1), 10) == []
    assert model.visible_exits((1, 4), 10) == ["A"]


def test_run_headless_prints_summary(capsys):
    main(["--config", str(ROOT / "configs" / "base.yaml"), "--n-agents", "20", "--no-viz"])
    out = capsys.readouterr().out
    assert "Вышло: 20, осталось: 0" in out
    assert "Через выход A" in out and "Через выход B" in out


def test_summary_counts_exits():
    model = run_to_end(EvacuationModel(make_config(n_agents=10)))
    text = summary(model)
    assert "Вышло: 10" in text
