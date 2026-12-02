"""Формат сообщений между агентами (участник 3)."""

from dataclasses import dataclass

EXIT_STATUS = "exit_status"
FREE = "free"
BLOCKED = "blocked"
CROWDED = "crowded"
STATUSES = (FREE, BLOCKED, CROWDED)


@dataclass(frozen=True)
class Message:
    """Сообщение о состоянии выхода.

    Сообщение неизменяемое (frozen): одно и то же сообщение получают сразу несколько
    агентов, и никто из них не должен случайно поменять его для остальных.

    Attributes:
        type: тип сообщения, пока только "exit_status".
        exit_id: id выхода.
        status: "free", "blocked" или "crowded".
        step: шаг, на котором отправлено.
        sender: id отправителя.
    """

    type: str
    exit_id: str
    status: str
    step: int
    sender: int

    def __post_init__(self):
        """Проверить, что статус выхода из списка STATUSES."""
        if self.status not in STATUSES:
            raise ValueError(f"Неизвестный статус выхода {self.status!r}, есть: {STATUSES}")


def exit_status(exit_id, status, step, sender):
    """Создать сообщение о состоянии выхода (короткая запись для информатора)."""
    return Message(EXIT_STATUS, exit_id, status, step, sender)
