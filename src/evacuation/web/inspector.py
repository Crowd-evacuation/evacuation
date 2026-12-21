"""Карточка выбранного человека на веб-странице (участник 2).

Страница вызывает render на каждом кадре, пока человек выбран: в здании, вышедший или жертва.
"""

from dash import html

from evacuation import rumors


def row(key, value):
    """Строка «подпись — значение» (класс kv из assets/style.css)."""
    return html.Div([html.Span(key, className="k"), html.Span(value)], className="kv")


def exits_text(exits):
    """Список выходов через запятую или «нет»."""
    return ", ".join(sorted(exits)) or "нет"


def seconds(steps, model):
    """Шаги в секунды для подписи."""
    return f"{steps * model.config['step_seconds']:.1f} с"


def title(agent):
    """Заголовок: кто это."""
    if agent.is_informer:
        who = "Информатор, ушедший с поста"
    elif agent.is_guide:
        who = "Проводник"
    else:
        who = "Человек"
    return html.H3(f"{who} {agent.id}")


def status(agent, model):
    """Где человек сейчас: вышел, стал жертвой, ждёт или идёт."""
    if agent.exit_used is not None:
        return f"вышел через {agent.exit_used} на {seconds(agent.exit_time, model)}"
    if hasattr(agent, "victim_reason"):
        reason = "огонь" if agent.victim_reason == "fire" else "дым"
        return f"жертва ({reason}) на {seconds(agent.victim_step, model)}"
    if not agent.started:
        left = seconds(agent.start_step - model.step_count, model)
        return f"ещё не начал движение, осталось {left}"
    if agent.waiting:
        return "ждёт отставших из группы"
    if agent.regrouping:
        return "догоняет свою группу"
    if agent.target_exit is None:
        return "не знает открытого выхода, ищет"
    return f"идёт к выходу {agent.target_exit}"


def beliefs_text(agent):
    """Что думает о каждом выходе: видел сам или счётчик уверенности «закрыт»."""
    beliefs = agent.beliefs
    parts = []
    for exit_id in sorted(set(beliefs.seen) | set(beliefs.score)):
        if exit_id in beliefs.seen:
            state = "закрыт" if beliefs.seen[exit_id] else "открыт"
            parts.append(f"{exit_id}: видел, {state}")
        else:
            parts.append(f"{exit_id}: {beliefs.score[exit_id]:+.2f}")
    return "; ".join(parts) or "нет"


def lie_text(agent):
    """Какую ложь паникёр может сказать прямо сейчас."""
    lies = [f"{exit_id} {'закрыт' if status == 'blocked' else 'открыт'}"
            for _, exit_id, status in rumors.lie_options(agent)]
    return "врёт: " + ", ".join(lies) if lies else "не врёт"


def traits(agent):
    """Особенности человека: паникёр (и врёт ли сейчас), скептик."""
    found = []
    if agent.is_panicker:
        found.append(f"паникёр, {lie_text(agent)}")
    if agent.is_skeptic:
        found.append("скептик")
    return ", ".join(found) or "нет"


def group_text(agent, model):
    """Группа: номер, сколько в ней осталось, сколько уже ждут."""
    if agent.group_id is None:
        return "нет"
    left = len(model.groups.get(agent.group_id, []))
    text = f"№ {agent.group_id}, в здании {left}"
    if agent.group_wait:
        text += f", растянута {seconds(agent.group_wait, model)}"
    return text


def render(agent, model):
    """Список компонентов Dash про выбранного человека для карточки под картой."""
    in_building = agent in model.agents
    rows = [
        title(agent),
        row("Состояние", status(agent, model)),
        row("Цель", agent.target_exit or "нет"),
        row("Знает выходы", exits_text(agent.known_exits)),
        row("Считает закрытыми", exits_text(agent.known_blocked)),
        row("Считает переполненными", exits_text(agent.known_crowded)),
        row("Считает опасными", exits_text(agent.known_dangerous)),
        row("Видел огонь", f"{len(agent.known_fire)} кл." if agent.known_fire else "нет"),
        row("Уверенность «закрыт»", beliefs_text(agent)),
        row("Паника", f"{agent.panic:.2f}"),
        row("Особенности", traits(agent)),
        row("Начал движение", seconds(agent.start_step, model)),
        row("Группа", group_text(agent, model)),
        row("Доза дыма", f"{agent.smoke_dose:.1f}"),
    ]
    if in_building:
        rows.append(row("Скорость сейчас", f"{agent.effective_speed():.2f}"))
    return rows
