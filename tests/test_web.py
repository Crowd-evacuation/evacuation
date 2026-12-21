"""Тесты веб-страницы: состояние страницы (Session) и карта без браузера."""

import numpy as np
import pytest

from evacuation import fire
from evacuation.config import load_config
from evacuation.metrics import MetricsRecorder
from evacuation.web import app as webapp
from evacuation.web import map as webmap
from evacuation.web.app import Session, advanced_groups

BASE = "configs/base.yaml"


def test_advanced_groups_follow_base_yaml():
    groups = dict(advanced_groups())
    assert "k_s" in groups["Движение толпы"] and "seed" in groups["Общее"]
    assert "Прочее" not in groups   # у каждого ключа base.yaml есть своё место
    keys = [key for group in groups.values() for key in group]
    assert "map" not in keys   # карта задаётся конфигом-основой
    assert "fire_spread_prob" in keys
    # основные поля и расстановка кликом в расширенные настройки не попадают
    assert "n_agents" not in keys and "fire" not in keys and "informer_positions" not in keys
    assert "photo_engine" not in keys   # разбор фото выбирается у кнопки загрузки
    assert len(keys) == len(set(keys))


def test_form_keeps_only_changes():
    session = Session(BASE)
    session.apply_form({"n_agents": 50.0, "seed": 42, "k_s": 3.0})
    assert session.overrides == {"n_agents": 50}
    assert isinstance(session.config()["n_agents"], int)


def test_setup_clicks_toggle_placements():
    session = Session(BASE)
    session.click_setup((5, 10), "informer")
    session.click_setup((5, 5), "fire")
    session.click_setup((2, 29), "exit")   # клетка выхода A
    config = session.config()
    assert config["informer_positions"] == [[5, 10]]
    assert config["fire"] == [{"cell": [5, 5], "at_step": 0}]
    assert config["block_exit"] == [{"exit": "A", "at_step": 0}]
    session.click_setup((5, 10), "informer")   # второй клик убирает
    session.click_setup((3, 29), "exit")
    assert session.config()["informer_positions"] == [] and session.config()["block_exit"] is None


def test_setup_click_on_wall_is_an_error():
    session = Session(BASE)
    session.click_setup((0, 0), "fire")
    assert session.error and not session.placements["fire"]
    session.click_setup((5, 5), "exit")
    assert session.error and not session.placements["block_exit"]


def test_bad_config_shows_error_and_stays_in_setup():
    session = Session(BASE)
    session.apply_form({"n_agents": 100000})   # столько людей в комнату не влезет
    assert not session.start()
    assert session.mode == "setup" and session.error


def test_run_steps_pause_and_restart():
    session = Session(BASE)
    session.apply_form({"n_agents": 20})
    assert session.start() and session.mode == "run" and session.running
    session.speed = 5
    session.frame()
    assert session.model.step_count == 5
    session.toggle_pause()
    session.frame()
    assert session.model.step_count == 5   # на паузе шаги не идут
    session.steps(1)
    assert session.model.step_count == 6
    positions = [a.pos for a in session.model.agents]
    session.restart()
    session.steps(6)
    assert [a.pos for a in session.model.agents] == positions   # тот же seed — тот же прогон


def test_run_clicks():
    session = Session(BASE)
    session.placements["informer_positions"] = [[5, 10]]
    session.apply_form({"n_agents": 10})
    session.start()
    model = session.model
    session.click_run((2, 29), "exit")
    assert "A" in model.blocked
    session.click_run((2, 29), "exit")
    assert "A" not in model.blocked
    session.click_run((6, 6), "fire")
    assert model.fire[6, 6]
    session.click_run((7, 7), "smoke")
    assert (7, 7) in model.smoke_sources
    session.click_run((5, 10), "informer")   # выбрать информатора
    session.click_run((6, 20), "informer")   # и перенести
    assert model.informers[0].pos == (6, 20)
    session.click_run((0, 0), "fire")
    assert session.error


def test_inspector_selects_agent_and_keeps_it_after_exit():
    session = Session(BASE)
    session.apply_form({"n_agents": 5})
    session.start()
    agent = session.model.agents[0]
    session.click_run(agent.pos, "inspect")
    assert session.selected() is agent
    while not session.model.is_finished():
        session.steps(5)
    assert session.selected() is agent   # вышел, но инспектор его помнит


def test_inspector_keeps_guide_from_informer_after_death():
    session = Session(BASE)
    session.placements["informer_positions"] = [[5, 10]]
    session.apply_form({"n_agents": 1})
    session.start()
    model = session.model
    guide = model.evacuate_informer(model.informers[0])
    session.click_run(guide.pos, "inspect")
    fire.remove_victim(model, guide, "fire")
    assert session.selected() is guide   # погиб, но инспектор его помнит


def test_save_writes_only_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(webapp, "CUSTOM_DIR", tmp_path)
    session = Session(BASE)
    session.apply_form({"n_agents": 30})
    session.click_setup((5, 5), "smoke")
    path = session.save("мой сценарий!")
    assert path.name == "мой_сценарий_.yaml"
    text = path.read_text(encoding="utf-8")
    assert "extends:" in text and "k_s" not in text
    config = load_config(path)   # extends указывает на основу, конфиг собирается целиком
    assert config["n_agents"] == 30 and config["smoke_sources"] == [{"cell": [5, 5],
                                                                     "at_step": 0}]
    assert config["k_s"] == load_config(webapp.PROJECT_ROOT / BASE)["k_s"]


def test_plan_codes_and_layers():
    session = Session(BASE)
    session.apply_form({"n_agents": 20})
    session.start()
    model = session.model
    model.block_exit("A")
    codes = webmap.plan_codes(model)
    assert codes[2, 29] == 3 and codes[6, 29] == 2 and codes[0, 0] == 1
    session.steps(5)
    trails = webmap.layer_values(model, "trails")
    assert np.isnan(trails[0, 0]) and np.nanmax(trails) > 0
    heat = webmap.layer_values(model, "heatmap", session.recorder)
    assert np.nanmax(heat) >= 1
    assert webmap.layer_values(model, "none") is None
    assert webmap.layer_values(model, "heatmap", MetricsRecorder()) is None


def test_figure_builds():
    pytest.importorskip("plotly")
    session = Session(BASE)
    session.click_setup((5, 5), "fire")
    assert session.figure().data
    session.apply_form({"n_agents": 20})
    session.start()
    session.layer = "trails"
    session.steps(3)
    names = [t.name for t in session.figure().data]
    assert "план" in names and "люди" in names and webmap.LAYERS["trails"] in names


def test_app_builds():
    pytest.importorskip("dash")
    app = webapp.create_app(Session(BASE))
    assert app.layout is not None


def test_view_box_crops_outer_walls():
    session = Session("configs/frkt.yaml")
    model = session.preview
    r0, r1, c0, c1 = webmap.view_box(model)
    inside = model.grid[r0:r1 + 1, c0:c1 + 1]
    assert (model.grid != 1).sum() == (inside != 1).sum()   # весь пол и выходы на виду
    assert (r1 - r0 + 1) * (c1 - c0 + 1) <= model.grid.size
    style = webapp.map_style(session)
    assert "aspectRatio" in style


def test_custom_speed_is_clamped():
    assert webapp.custom_speed(10) == 10
    assert webapp.custom_speed(0) == 1 and webapp.custom_speed(1000) == webapp.MAX_SPEED
    assert webapp.custom_speed(None) == 1 and webapp.custom_speed(3.7) == 3


def test_exit_click_near_exit_counts():
    session = Session("configs/frkt.yaml")
    session.start()
    model = session.model
    session.click_run((19, 43), "exit")   # две клетки ниже выхода A (там стоит информатор)
    assert "A" in model.blocked
    session.click_run((25, 100), "exit")   # далеко от выходов
    assert session.error


def test_all_configs_pass_validation():
    configs = webapp.list_configs()
    assert BASE in configs and "configs/frkt.yaml" in configs
    assert any(c.startswith("configs/experiments/") for c in configs)
    for path in configs:
        config = load_config(webapp.PROJECT_ROOT / path)
        assert webapp.validate_config(config) == [], path


def test_bad_values_are_rejected():
    session = Session(BASE)
    session.apply_form({"share_guides": 1.5, "n_agents": -3, "vision": 2.5, "k_s": -1.0})
    assert not session.start() and session.mode == "setup" and session.error
    errors = webapp.validate_config(session.config())
    text = " ".join(errors)
    assert "Доля проводников: от 0 до 1" in text
    assert "Число людей: не меньше 1" in text
    assert "Обзор, клеток: нужно целое число" in text
    assert "Тяга к выходу: не меньше 0" in text
    session.apply_form({"speed_min": 0.9, "speed_max": 0.8})
    assert "«Минимальная скорость (0–1)» больше" in " ".join(
        webapp.validate_config(session.config()))
    session.apply_form({"k_s": "много"})
    assert "Тяга к выходу: нужно число" in " ".join(
        webapp.validate_config(session.config()))
    session.apply_form({"photo_engine": "magic"})
    assert "Разбор фото плана: classic, net или auto" in " ".join(
        webapp.validate_config(session.config()))


def test_mechanism_follows_placements():
    session = Session(BASE)
    session.apply_form({"share_guides": 0.0})
    assert session.config()["mechanism"] == "baseline"
    session.click_setup((5, 10), "informer")
    assert session.config()["mechanism"] == "informers"
    session.apply_form({"share_guides": 0.1})
    assert session.config()["mechanism"] == "combined"
    session.click_setup((5, 10), "informer")   # убрать информатора
    assert session.config()["mechanism"] == "guides"


def test_base_config_mechanism_sets_placements():
    plain = Session("configs/experiments/blocked_baseline_200.yaml")
    assert plain.config()["mechanism"] == "baseline"
    informers = Session("configs/experiments/blocked_informers_200.yaml")
    assert informers.config()["mechanism"] == "informers"
    assert informers.placements["informer_positions"]
    guides = Session("configs/experiments/blocked_guides_200.yaml")
    assert guides.config()["mechanism"] == "guides"


# стены на странице

def test_line_cells_goes_by_steps():
    assert webapp.line_cells((1, 1), (1, 4)) == [(1, 1), (1, 2), (1, 3), (1, 4)]
    assert webapp.line_cells((1, 1), (3, 3)) == [(1, 1), (2, 2), (3, 3)]
    assert webapp.line_cells((2, 2), (2, 2)) == [(2, 2)]


def test_setup_wall_by_two_clicks_is_kept_on_start_and_restart():
    session = Session(BASE)
    session.click_setup((1, 20), "wall_add")   # начало
    assert session.wall_start == ("wall_add", (1, 20)) and session.preview.grid[1, 20] == 0
    session.click_setup((7, 20), "wall_add")   # конец
    assert session.wall_start is None and not session.error
    assert (session.preview.grid[1:8, 20] == 1).all()
    session.apply_form({"n_agents": 20})
    assert session.start()
    assert (session.model.grid[1:8, 20] == 1).all()
    session.restart()
    assert (session.model.grid[1:8, 20] == 1).all()
    session.to_setup()
    assert session.walls and (session.preview.grid[1:8, 20] == 1).all()


def test_setup_exit_by_two_clicks_is_kept_on_start():
    session = Session(BASE)
    session.click_setup((8, 8), "exit_add")
    session.click_setup((8, 10), "exit_add")
    assert not session.error
    assert (8, 8) in session.preview.exit_of_cell
    assert (8, 10) in session.preview.exit_of_cell
    assert session.preview.exit_of_cell[(8, 8)] == session.preview.exit_of_cell[(8, 10)]
    session.apply_form({"n_agents": 10})
    assert session.start()
    assert (8, 9) in session.model.exit_of_cell
    session.click_run((8, 8), "exit_remove")
    session.click_run((8, 10), "exit_remove")
    assert (8, 8) not in session.model.exit_of_cell


def test_setup_wall_removal_and_errors():
    session = Session(BASE)
    session.click_setup((4, 10), "wall_remove")
    session.click_setup((4, 15), "wall_remove")
    assert (session.preview.grid[4, 10:16] == 0).all()
    session.click_setup((5, 5), "informer")
    session.click_setup((5, 3), "wall_add")
    session.click_setup((5, 7), "wall_add")   # через информатора
    assert session.error and session.preview.grid[5, 4] == 0
    session.clear_flash()
    session.click_setup((1, 20), "wall_add")
    session.click_setup((8, 20), "wall_add")   # запирает левую часть комнаты
    assert session.error and session.preview.grid[1, 20] == 0
    assert len(session.walls) == 1   # в правках только удалённая перегородка


def test_run_wall_click_and_errors():
    session = Session(BASE)
    session.apply_form({"n_agents": 1})
    session.start()
    model = session.model
    session.click_run((1, 25), "wall_add")
    session.click_run((3, 25), "wall_add")
    assert (model.grid[1:4, 25] == 1).all()
    session.click_run((0, 5), "wall_remove")
    session.click_run((0, 6), "wall_remove")   # внешняя стена
    assert session.error and model.grid[0, 5] == 1
    session.click_run((5, 5), "wall_add")
    session.click_run((5, 5), "fire")   # другое действие сбрасывает начало стены
    assert session.wall_start is None
    session.to_setup()
    assert not session.walls   # стены из прогона в подготовку не переносятся
