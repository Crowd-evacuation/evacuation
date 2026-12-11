"""Полоса с числами над картой веб-страницы (участник 3).

Страница (app.py) вызывает render(model, recorder) на каждом кадре прогона и кладёт
результат в полосу над картой. Каждый элемент списка — плитка с классом stat из
assets/style.css (число крупно, подпись мелко).

Числа про людей не учитывают информаторов, как и метрики в CSV.
"""

from dash import html

from evacuation.metrics import all_humans, humans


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
    """Плитки с числами для полосы над картой.

    Args:
        model: модель прогона.
        recorder: её MetricsRecorder; полосе он пока не нужен, но страница его передаёт.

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

    return [
        html.Div([html.Div(f"шаг {model.step_count}", className="label"),
                  html.Div(f"{model.step_count * dt:.1f} с", className="value")],
                 className="stat time"),
        tile(f"{out} из {n}", "вышло", progress(out / n)),
        tile(str(victims), "жертвы"),
        tile(percent(panicking), "паникуют сейчас"),
        tile(str(model.messages_sent), "сообщений информаторов"),
        tile(f"{model.rumors_sent} / {model.lies_sent}", "слухов / из них ложь"),
    ]
