"""Карта модели для веб-страницы (участник 1).

Карта собирается в фигуру Plotly из нескольких слоёв, снизу вверх:

    план этажа       пол, стены, выходы (зелёный открыт, красный закрыт); ловит клики;
    слой под людьми  нет, следы или где люди задерживались;
    дым и огонь      поверх плана и слоя;
    люди             точки Scattergl, цвет по панике (шкала в легенде страницы);
    проводники       бирюзовые точки;
    информаторы      фиолетовые, крупнее, с обводкой;
    начало стены     крестик после первого клика «поставить / убрать стену».

Точки Scattergl рисуются в WebGL поверх всех тепловых карт, поэтому люди всегда видны,
даже в дыму. Ось y перевёрнута: клетка (row, col) рисуется в точке x = col, y = row.

Функции без Plotly (plan_codes, layer_values, click_cell) можно проверять без браузера.
"""

import numpy as np

# heatmap: сколько шагов за прогон в клетке кто-то стоял (проход даёт 1, пробка — много)
LAYERS = {"none": "только план", "trails": "следы людей", "heatmap": "где люди задерживались"}

GUIDE_COLOR = "#06d6c7"   # яркий бирюзовый
INFORMER_COLOR = "#7b2cbf"
FIRE_COLOR = "#ff6a00"
SMOKE_COLOR = "#555555"   # источник дыма в подготовке и в легенде
WALL_START_COLOR = "#f59e0b"   # начало стены после первого клика

# план: 0 пол, 1 стена, 2 открытый выход, 3 закрытый выход
FLOOR_COLOR = "#fbfbfc"
WALL_COLOR = "#3b4252"
EXIT_COLOR = "#22c55e"
BLOCKED_COLOR = "#ef4444"
PLAN_SCALE = [
    [0.0, FLOOR_COLOR], [1 / 6, FLOOR_COLOR],
    [1 / 6, WALL_COLOR], [0.5, WALL_COLOR],
    [0.5, EXIT_COLOR], [5 / 6, EXIT_COLOR],
    [5 / 6, BLOCKED_COLOR], [1.0, BLOCKED_COLOR],
]
PANIC_SCALE = [[0.0, "#3b82f6"], [0.5, "#f59e0b"], [1.0, "#dc2626"]]
SMOKE_SCALE = [[0.0, "rgba(90, 90, 90, 0.15)"], [1.0, "rgba(30, 30, 30, 0.85)"]]
# «где люди задерживались» — от бледно-сиреневого к тёмно-синему, чтобы не путать с огнём
LINGER_SCALE = [[0.0, "#e0e7ff"], [0.5, "#818cf8"], [1.0, "#312e81"]]
LAYER_SCALES = {"trails": "Blues", "heatmap": LINGER_SCALE}


def plan_codes(model, blocked=None):
    """План этажа кодами 0 пол, 1 стена, 2 открытый выход, 3 закрытый выход.

    Args:
        model: EvacuationModel.
        blocked: какие выходы рисовать закрытыми; по умолчанию model.blocked.
    """
    blocked = model.blocked if blocked is None else blocked
    codes = model.grid.astype(float)
    for exit_id, cells in model.exits.items():
        for cell in cells:
            codes[cell] = 3 if exit_id in blocked else 2
    return codes


def layer_values(model, layer, recorder=None):
    """Значения слоя под людьми; nan там, где рисовать нечего (стены и нули).

    Returns:
        массив формы карты или None, если слой выключен или для него нет данных.
    """
    if layer == "trails":
        values = model.trails.astype(float)
        values[values < 1e-3] = np.nan
    elif layer == "heatmap":
        if recorder is None or recorder.heatmap is None:
            return None
        values = recorder.heatmap.astype(float)
        values[values == 0] = np.nan
    else:
        return None
    values[model.grid == 1] = np.nan
    return values


def view_box(model, pad=1):
    """Границы карты, которые стоит показывать: пол и выходы плюс pad клеток стены вокруг.

    Стена вокруг здания на картах бывает широкой; без обрезки она занимает пол-экрана.

    Returns:
        (row_min, row_max, col_min, col_max) включительно.
    """
    rows, cols = np.nonzero(model.grid != 1)
    if rows.size == 0:
        return 0, model.grid.shape[0] - 1, 0, model.grid.shape[1] - 1
    height, width = model.grid.shape
    return (max(int(rows.min()) - pad, 0), min(int(rows.max()) + pad, height - 1),
            max(int(cols.min()) - pad, 0), min(int(cols.max()) + pad, width - 1))


def click_cell(click_data):
    """Клетка (row, col) из clickData графика; None, если клика нет.

    Кликнуть можно в любую клетку: план этажа это тепловая карта на всю сетку. Если клик
    пришёлся на точку человека, у неё те же x и y, что у его клетки.
    """
    if not click_data or not click_data.get("points"):
        return None
    point = click_data["points"][0]
    return round(point["y"]), round(point["x"])


def _cells_xy(cells):
    """Списки x и y для клеток (row, col)."""
    return [c for _, c in cells], [r for r, _ in cells]


def build_figure(model, layer="none", recorder=None, selected=None, setup=None,
                 wall_start=None):
    """Собрать фигуру карты.

    Args:
        model: EvacuationModel (в режиме подготовки — модель без людей, только план).
        layer: слой под людьми, ключ из LAYERS.
        recorder: MetricsRecorder для тепловой карты.
        selected: агент, выбранный в инспекторе (обводится кольцом).
        setup: в режиме подготовки словарь расстановки {informer_positions, block_exit,
            fire, smoke_sources}; тогда огонь, дым, информаторы и закрытые выходы берутся
            из него, а не из модели.
        wall_start: клетка, где начата стена (после первого клика), или None.
    """
    import plotly.graph_objects as go

    traces = []
    if setup is None:
        blocked = model.blocked
    else:
        blocked = {event["exit"] for event in setup["block_exit"]}
    traces.append(go.Heatmap(
        z=plan_codes(model, blocked), zmin=0, zmax=3, colorscale=PLAN_SCALE, showscale=False,
        hoverinfo="none", name="план",
    ))

    values = layer_values(model, layer, recorder)
    if values is not None:
        traces.append(go.Heatmap(z=values, colorscale=LAYER_SCALES[layer], opacity=0.6,
                                 showscale=False, hoverinfo="none", name=LAYERS[layer]))

    if setup is None:
        smoke = np.where(model.smoke > 0.02, model.smoke, np.nan)
        if np.isfinite(smoke).any():
            traces.append(go.Heatmap(z=smoke, zmin=0, zmax=1, colorscale=SMOKE_SCALE,
                                     showscale=False, hoverinfo="none", name="дым"))
        if model.fire.any():
            fire = np.where(model.fire, 1.0, np.nan)
            traces.append(go.Heatmap(z=fire, zmin=0, zmax=1, showscale=False,
                                     colorscale=[[0, FIRE_COLOR], [1, FIRE_COLOR]],
                                     hoverinfo="none", name="огонь"))
        _add_agents(traces, go, model, selected)
    else:
        _add_setup_marks(traces, go, setup)
    if wall_start is not None:
        traces.append(go.Scattergl(
            x=[wall_start[1]], y=[wall_start[0]], mode="markers", name="начало стены",
            hovertemplate="начало отрезка<extra></extra>",
            marker={"size": 14, "color": WALL_START_COLOR, "symbol": "x",
                    "line": {"width": 1, "color": "#ffffff"}},
        ))

    fig = go.Figure(traces)
    r0, r1, c0, c1 = view_box(model)
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        clickmode="event",
        autosize=True,
        uirevision="map",   # масштаб и сдвиг карты не сбрасываются между кадрами
        hoverdistance=4,    # клик цепляется за точку человека, только если попал прямо в неё
        hoverlabel={"bgcolor": "white", "font": {"size": 12}},
    )
    fig.update_xaxes(visible=False, range=[c0 - 0.5, c1 + 0.5], constrain="domain")
    fig.update_yaxes(visible=False, range=[r1 + 0.5, r0 - 0.5], scaleanchor="x",
                     constrain="domain")
    return fig


def _add_agents(traces, go, model, selected):
    """Люди, проводники, информаторы и кольцо вокруг выбранного агента."""
    people = [a for a in model.agents if not a.is_guide]
    guides = [a for a in model.agents if a.is_guide]
    x, y = _cells_xy([a.pos for a in people])
    traces.append(go.Scattergl(
        x=x, y=y, mode="markers", name="люди", customdata=[a.id for a in people],
        marker={"size": 7, "color": [a.panic for a in people], "cmin": 0, "cmax": 1,
                "colorscale": PANIC_SCALE, "showscale": False,   # шкала паники — в легенде
                "line": {"width": 0.5, "color": "rgba(0,0,0,0.35)"}},
        hovertemplate="человек %{customdata}<extra></extra>",
    ))
    x, y = _cells_xy([a.pos for a in guides])
    traces.append(go.Scattergl(
        x=x, y=y, mode="markers", name="проводники", customdata=[a.id for a in guides],
        marker={"size": 9, "color": GUIDE_COLOR, "line": {"width": 1, "color": "#ffffff"}},
        hovertemplate="проводник %{customdata}<extra></extra>",
    ))
    x, y = _cells_xy([i.pos for i in model.informers])
    traces.append(go.Scattergl(
        x=x, y=y, mode="markers", name="информаторы",
        customdata=[f"i{i.id}" for i in model.informers],
        marker={"size": 13, "color": INFORMER_COLOR, "line": {"width": 2, "color": "#ffffff"}},
        hovertemplate="информатор %{customdata}<extra></extra>",
    ))
    if selected is not None and selected in model.agents:
        traces.append(go.Scattergl(
            x=[selected.pos[1]], y=[selected.pos[0]], mode="markers", hoverinfo="skip",
            marker={"size": 18, "color": "rgba(0,0,0,0)", "line": {"width": 2, "color": "#000"}},
        ))


def _add_setup_marks(traces, go, setup):
    """Расстановка в режиме подготовки: огонь, дым и информаторы значками."""
    marks = [
        ([e["cell"] for e in setup["fire"]], FIRE_COLOR, "square", 11, "огонь"),
        ([e["cell"] for e in setup["smoke_sources"]], SMOKE_COLOR, "square", 11, "дым"),
        (setup["informer_positions"], INFORMER_COLOR, "circle", 13, "информатор"),
    ]
    for cells, color, symbol, size, name in marks:
        x, y = _cells_xy([tuple(c) for c in cells])
        traces.append(go.Scattergl(
            x=x, y=y, mode="markers", name=name, hovertemplate=f"{name}<extra></extra>",
            marker={"size": size, "color": color, "symbol": symbol,
                    "line": {"width": 2, "color": "#ffffff"}},
        ))
