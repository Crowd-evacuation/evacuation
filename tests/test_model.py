"""Тесты модели среды и шага симуляции."""

from pathlib import Path

import pytest

from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.guide import Guide
from evacuation.informer import Informer
from evacuation.model import EvacuationModel
from evacuation.run import main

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


def test_exit_blocked_in_the_middle():
    config = make_config(n_agents=60, block_exit={"exit": "A", "at_step": 10})
    model = EvacuationModel(config)
    for _ in range(9):
        model.step()
    assert "A" not in model.blocked
    model.step()
    assert "A" in model.blocked
    before = sum(a.exit_used == "A" for a in model.evacuated)
    run_to_end(model)
    after = sum(a.exit_used == "A" for a in model.evacuated)
    assert after == before   # после закрытия через A больше никто не вышел


def test_baseline_has_no_informers_or_guides():
    model = EvacuationModel(make_config(n_agents=30))
    assert model.informers == []
    assert not any(isinstance(a, Guide) for a in model.agents)


def test_informers_are_placed_and_called(monkeypatch):
    calls = []
    monkeypatch.setattr(Informer, "step", lambda self: calls.append(self.pos))
    config = make_config(n_agents=20, mechanism="informers",
                         informer_positions=[[2, 10], [7, 20]])
    model = EvacuationModel(config)
    assert [i.pos for i in model.informers] == [(2, 10), (7, 20)]
    assert all(i.radius == config["message_radius"] for i in model.informers)
    model.step()
    model.step()
    assert calls == [(2, 10), (7, 20), (2, 10), (7, 20)]


@pytest.mark.parametrize("positions", [[], [[0, 0]], [[2, 29]], [[50, 50]]])
def test_bad_informer_positions_raise(positions):
    config = make_config(mechanism="informers", informer_positions=positions)
    with pytest.raises(ValueError):
        EvacuationModel(config, populate=False)


def test_guides_replace_share_of_agents():
    model = EvacuationModel(make_config(n_agents=100, mechanism="guides", share_guides=0.1))
    guides = [a for a in model.agents if isinstance(a, Guide)]
    assert len(model.agents) == 100 and len(guides) == 10
    assert all(g.known_exits == {"A", "B"} for g in guides)
    assert all(model.occupied[g.pos] is g for g in guides)


def test_unknown_mechanism_raises():
    with pytest.raises(ValueError):
        EvacuationModel(make_config(mechanism="magic"), populate=False)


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
