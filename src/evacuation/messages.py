"""Формат сообщений между агентами (участник 3)."""

from dataclasses import dataclass

EXIT_STATUS = "exit_status"
FREE = "free"
BLOCKED = "blocked"
CROWDED = "crowded"
DANGER = "danger"       # у выхода огонь или густой дым: пройти можно, но опасно
STATUSES = (FREE, BLOCKED, CROWDED, DANGER)
# что важнее, если про выход известно несколько вещей: закрыт > опасен > переполнен > свободен
PRIORITY = (BLOCKED, DANGER, CROWDED, FREE)
INFORMER = "informer"   # сообщение информатора
RUMOR = "rumor"         # слух: пересказ от человека (в том числе ложь паникёра)
SOURCES = (INFORMER, RUMOR)


@dataclass(frozen=True)
class Message:
    """Сообщение о состоянии выхода.

    Сообщение неизменяемое (frozen): одно и то же сообщение получают сразу несколько
    агентов, и никто из них не должен случайно поменять его для остальных.

    Attributes:
        type: тип сообщения, пока только "exit_status".
        exit_id: id выхода.
        status: "free", "blocked", "crowded" или "danger".
        step: шаг, на котором отправлено.
        sender: id отправителя (информатора или человека, вместе с source однозначен).
        source: "informer" или "rumor". Признака «это ложь» нет: слушатель не знает,
            что ему врут.
    """

    type: str
    exit_id: str
    status: str
    step: int
    sender: int
    source: str = INFORMER

    def __post_init__(self):
        """Проверить, что статус выхода из STATUSES, а источник из SOURCES."""
        if self.status not in STATUSES:
            raise ValueError(f"Неизвестный статус выхода {self.status!r}, есть: {STATUSES}")
        if self.source not in SOURCES:
            raise ValueError(f"Неизвестный источник {self.source!r}, есть: {SOURCES}")


def exit_status(exit_id, status, step, sender, source=INFORMER):
    """Создать сообщение о состоянии выхода (по умолчанию от информатора)."""
    return Message(EXIT_STATUS, exit_id, status, step, sender, source)
