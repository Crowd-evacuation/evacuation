"""Формат сообщений между агентами (участник 3)."""

from dataclasses import dataclass


@dataclass
class Message:
    """Сообщение о состоянии выхода.

    Attributes:
        type: тип сообщения, например "exit_status".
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
