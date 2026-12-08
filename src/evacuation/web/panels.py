"""Полоса с числами и график над картой веб-страницы (участник 3).

Страница (app.py) вызывает render(model, recorder) на каждом кадре прогона и кладёт
результат в полосу над картой. Каждый элемент списка — плитка с классом stat из
assets/style.css (число крупно, подпись мелко). Последняя плитка — график во времени на всю
ширину полосы: сколько людей вышло, сколько паникует и сколько ошибается о выходах.

Все числа про людей не учитывают информаторов (как и метрики в CSV), про информаторов —
отдельная плитка.
"""

import plotly.graph_objects as go
from dash import dcc, html

from evacuation.metrics import all_humans, humans, is_informer

# цвета линий графика: вышло — зелёный, паника — красный, ложные убеждения — оранжевый
LINES = [
    ("evacuated_share", "вышло", "#16a34a"),
    ("panic_share", "паникуют", "#dc2626"),
    ("false_belief_share", "ошибаются о выходах", "#f59e0b"),
]


def tile(value, label, extra=None, kind=""):
    """Плитка: число и подпись под ним (классы stat, value, label из style.css)."""
    children = [html.Div(value, className="value"), html.Div(label, className="label")]
    if extra is not None:
        children.append(extra)
    return html.Div(children, className=f"stat {kind}".strip())


def progress(share):
    """Полоса прогресса (класс progress из style.css), share от 0 до 1."""
    return html.Div(html.Div(style={"width": f"{100 * share:.0f}%"}), className="progress")


def percent(share):
    """Доля строкой в процентах: 0.123 -> «12 %»."""
    return f"{100 * share:.0f} %"


def render(model, recorder):
    """Плитки с числами и график для полосы над картой.

    Args:
        model: модель прогона.
        recorder: её MetricsRecorder (из него берутся доли во времени), может быть None.

    Returns:
        список компонентов Dash.
    """
    dt = model.config["step_seconds"]
    n = len(all_humans(model)) or 1
    inside = humans(model.agents)
    out = len(humans(model.evacuated))
    victims = len(humans(model.victims))
    level = model.config["panic_level"]
    panicking = sum(a.panic >= level for a in inside) / n
    last = recorder.rows[-1] if recorder is not None and recorder.rows else {}

    tiles = [
        html.Div([html.Div(f"шаг {model.step_count}", className="label"),
                  html.Div(f"{model.step_count * dt:.1f} с", className="value")],
                 className="stat time"),
        tile(f"{out} из {n}", "вышло", progress(out / n)),
        tile(str(victims), "жертвы"),
        tile(percent(panicking), "паникуют сейчас"),
        tile(percent(last.get("false_belief_share", 0.0)), "ошибаются о выходах"),
        tile(str(model.messages_sent), "сообщений информаторов"),
        tile(f"{model.rumors_sent} / {model.lies_sent}", "слухов / из них ложь"),
    ]
    informers = informer_tile(model)
    if informers is not None:
        tiles.append(informers)
    if recorder is not None and len(recorder.rows) > 1:
        tiles.append(chart_tile(recorder, n))
    return tiles


def informer_tile(model):
    """Плитка про информаторов: сколько на постах, ушло и погибло; None, если их нет."""
    leaving = sum(is_informer(a) for a in model.agents)
    out = sum(is_informer(a) for a in model.evacuated)
    dead = sum(is_informer(a) for a in model.victims)
    on_posts = len(model.informers)
    if not (on_posts or leaving or out or dead):
        return None
    text = f"{on_posts} / {leaving + out}"
    label = "информаторов на постах / ушли"
    if dead:
        label += f", погибли: {dead}"
    return tile(text, label)


def chart_tile(recorder, n):
    """Плитка на всю ширину полосы с графиком долей людей во времени."""
    rows = recorder.rows
    time = [row["time"] for row in rows]
    fig = go.Figure()
    for key, name, color in LINES:
        if key == "evacuated_share":
            values = [row["evacuated"] / n for row in rows]
        else:
            values = [row.get(key, 0.0) for row in rows]
        fig.add_trace(go.Scatter(x=time, y=[100 * v for v in values], name=name,
                                 mode="lines", line={"color": color, "width": 2}))
    fig.update_layout(
        height=150, margin={"l": 40, "r": 10, "t": 28, "b": 30},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": 1.25, "x": 0, "font": {"size": 11}},
        xaxis={"title": {"text": "время, с", "font": {"size": 11}}, "gridcolor": "#e3e5ea"},
        yaxis={"title": {"text": "% людей", "font": {"size": 11}}, "range": [0, 100],
               "gridcolor": "#e3e5ea"},
        uirevision="panels",   # не сбрасывать масштаб графика на каждом кадре
    )
    graph = dcc.Graph(figure=fig, config={"displayModeBar": False}, style={"height": "150px"})
    return html.Div(graph, className="stat", style={"gridColumn": "1 / -1"})
