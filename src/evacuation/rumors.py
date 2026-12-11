"""Слухи, паникёры и ложь (участник 3).

Новость — любое изменение того, что человек думает о выходе: стал считать его закрытым или
открытым, или сам увидел. Агент (agents.py) отмечает новость через note_news, а в конце
decide() вызывает share_news и maybe_lie.

Слух. Каждую новость агент пересказывает людям в talk_radius (без стен) не больше
rumor_repeats раз, не чаще раза в rumor_cooldown секунд и только если рядом есть хотя бы
один, кто от него эту новость ещё не слышал. Кто поверил слуху, сам отмечает новость и
пересказывает её дальше — так слух расходится по толпе.

Ложь. Паникёр (is_panicker) с паникой не ниже panic_lie_threshold врёт:
    exaggerate — «мой выход закрыт», если у него есть цель и он в давке;
    deny — «выход открыт» про выход, который он сам считает закрытым (min(known_blocked)).
Ложь уходит как обычный слух, с теми же ограничениями повторов. Собственные убеждения
паникёра не меняются, а правду про этот же выход он, пока врёт, не пересказывает.
Паникёр сам не знает, правда это или нет: если сказанное совпало с model.blocked, это
случайная правда и в lies_sent не считается.

Все счётчики — в agent.rumor_state (создаётся при первом обращении, см. state).
"""

from dataclasses import dataclass, field

from evacuation.messages import BLOCKED, FREE, RUMOR, exit_status

EXAGGERATE = "exaggerate"
DENY = "deny"


@dataclass
class Story:
    """Одна новость, которую агент пересказывает (правда или ложь).

    Attributes:
        told: сколько раз уже пересказана.
        last_step: шаг последнего пересказа, None — ещё не пересказывал.
        heard: id людей, которые уже слышали её от этого агента.
    """

    told: int = 0
    last_step: int | None = None
    heard: set = field(default_factory=set)


@dataclass
class RumorState:
    """Что агент собирается пересказать.

    Attributes:
        news: правдивые (по его мнению) новости, {(id выхода, статус): Story}.
        lies: ложь паникёра, {(id выхода, статус): Story}.
    """

    news: dict = field(default_factory=dict)
    lies: dict = field(default_factory=dict)


def state(agent):
    """Вернуть agent.rumor_state, при первом обращении создать пустое."""
    if getattr(agent, "rumor_state", None) is None:
        agent.rumor_state = RumorState()
    return agent.rumor_state


def note_news(agent, exit_id, status):
    """Отметить, что у агента появилась новость о выходе для пересказа.

    Старая новость о том же выходе выбрасывается: агент передумал, пересказывать старое
    незачем. Если та же новость уже есть, её счётчики не сбрасываются, иначе агент,
    которому повторяют одно и то же, пересказывал бы бесконечно.
    """
    if status not in (BLOCKED, FREE):
        return   # слухами расходится только «закрыт» и «открыт», не толпа и не огонь
    news = state(agent).news
    if (exit_id, status) in news:
        return
    for key in [k for k in news if k[0] == exit_id]:
        del news[key]
    news[(exit_id, status)] = Story()


def share_news(agent):
    """Пересказать соседям свои новости (вызывать в конце decide)."""
    if agent.model.config["rumor_repeats"] <= 0:
        return
    lying_about = {exit_id for _, exit_id, _ in lie_options(agent)}
    for (exit_id, status), story in list(state(agent).news.items()):
        if exit_id not in lying_about and can_tell(agent, story):
            tell(agent, story, exit_id, status)


def maybe_lie(agent):
    """Паникёр врёт, если выполнены условия (вызывать в конце decide).

    Если можно соврать двумя способами, способ выбирается случайно через model.rng.

    Returns:
        "exaggerate", "deny" или None, если агент промолчал.
    """
    if agent.model.config["rumor_repeats"] <= 0:
        return None
    lies = state(agent).lies
    options = []
    for mode, exit_id, status in lie_options(agent):
        story = lies.setdefault((exit_id, status), Story())
        if can_tell(agent, story):
            options.append((mode, exit_id, status, story))
    if not options:
        return None
    i = agent.model.rng.integers(len(options)) if len(options) > 1 else 0
    mode, exit_id, status, story = options[i]
    tell(agent, story, exit_id, status)
    real = BLOCKED if exit_id in agent.model.blocked else FREE
    if status != real:
        agent.model.lies_sent += 1
    return mode


def lie_options(agent):
    """Какие виды лжи сейчас доступны агенту: список (вид, id выхода, статус).

    Пусто, если агент не паникёр или его паника ниже panic_lie_threshold.
    """
    cfg = agent.model.config
    if not getattr(agent, "is_panicker", False) or agent.panic < cfg["panic_lie_threshold"]:
        return []
    modes = cfg["lie_modes"]
    options = []
    if EXAGGERATE in modes and agent.target_exit is not None and in_crowd(agent):
        options.append((EXAGGERATE, agent.target_exit, BLOCKED))
    if DENY in modes and agent.known_blocked:
        options.append((DENY, min(agent.known_blocked), FREE))
    return options


def in_crowd(agent):
    """Агент в давке: не меньше panic_crowd_limit людей в panic_crowd_radius (как для паники)."""
    cfg = agent.model.config
    around = agent.model.agents_in_radius(agent.pos, cfg["panic_crowd_radius"])
    return sum(a is not agent for a in around) >= cfg["panic_crowd_limit"]


def listeners(agent):
    """Люди в talk_radius, которые слышат агента (без стен), кроме него самого."""
    model = agent.model
    return [
        a for a in model.agents_in_radius(agent.pos, model.config["talk_radius"])
        if a is not agent and model.line_of_sight(agent.pos, a.pos)
    ]


def can_tell(agent, story):
    """Можно ли сейчас пересказать новость: повторы не кончились, пауза прошла, есть кому."""
    model = agent.model
    cfg = model.config
    if story.told >= cfg["rumor_repeats"]:
        return False
    cooldown = round(cfg["rumor_cooldown"] / cfg["step_seconds"])
    if story.last_step is not None and model.step_count - story.last_step < cooldown:
        return False
    return any(a.id not in story.heard for a in listeners(agent))


def tell(agent, story, exit_id, status):
    """Отправить новость слухом через model.send_message и отметить, кто её услышал."""
    model = agent.model
    message = exit_status(exit_id, status, model.step_count, agent.id, source=RUMOR)
    recipients = model.send_message(agent, message, model.config["talk_radius"])
    story.heard.update(a.id for a in recipients)
    story.told += 1
    story.last_step = model.step_count
