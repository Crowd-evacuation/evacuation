"""Убеждения человека о выходах и доверие к источникам (участник 3).

Что человек думает о каждом выходе, складывается из двух частей:

* свои глаза (see): если агент сам видел выход, он верит только этому, и никакое сообщение
  его не переубедит, пока он не увидит выход снова;
* сообщения (hear): у каждого выхода есть счётчик уверенности «выход закрыт». Сообщение
  «blocked» прибавляет вес источника, «free» вычитает. Счётчик больше нуля — агент считает
  выход закрытым.

Вес источника — доверие к нему: trust_informer, trust_rumor, trust_group из конфига.
Скептик верит информаторам и слухам в skeptic_trust раз меньше (по умолчанию 0, то есть
не верит совсем), а своей группе верит как все.

При значениях по умолчанию (trust_informer = 1, слухов нет) всё как раньше: одно сообщение
«blocked» закрывает выход, одно «free» открывает.
"""

from evacuation.messages import BLOCKED, FREE

GROUP = "group"   # новость от своей группы (источники informer и rumor — в messages.py)
EPS = 1e-9   # счётчик меньше этого считаем нулём, чтобы 1 - 0.6 - 0.4 не дало «закрыт»


def source_weight(agent, source):
    """Вес сообщения от источника source для этого агента.

    Args:
        agent: человек (нужны model.config и флаг is_skeptic).
        source: "informer", "rumor" или "group".

    Returns:
        число не меньше 0; 0 — сообщение надо пропустить целиком.
    """
    cfg = agent.model.config
    weight = cfg[f"trust_{source}"]
    if source != GROUP and getattr(agent, "is_skeptic", False):
        weight *= cfg["skeptic_trust"]
    return weight


class Beliefs:
    """Что один человек думает о выходах: что видел сам и в чём его убедили сообщения."""

    def __init__(self, model):
        """Создать пустые убеждения: ни одного выхода агент пока не считает закрытым.

        Attributes:
            score: счётчик уверенности «закрыт», {id выхода: число}.
            seen: что агент видел своими глазами, {id выхода: True, если закрыт}.
        """
        self.model = model
        self.score = {}
        self.seen = {}

    def see(self, exit_id, blocked):
        """Агент сам видит выход. Это перебивает любые слухи.

        Returns:
            True, если мнение агента о выходе изменилось (это новость для пересказа).
        """
        before = self.is_blocked(exit_id)
        self.seen[exit_id] = bool(blocked)
        self.score[exit_id] = 0.0   # старые слухи об этом выходе больше не важны
        return self.is_blocked(exit_id) != before

    def hear(self, exit_id, status, weight):
        """Учесть сообщение о выходе с весом источника weight.

        "blocked" прибавляет weight, "free" вычитает, "crowded" на закрытость не влияет.
        Если агент видел выход сам, сообщение ничего не меняет.

        Returns:
            True, если мнение агента о выходе изменилось.
        """
        if exit_id in self.seen or weight <= 0 or status not in (BLOCKED, FREE):
            return False
        before = self.is_blocked(exit_id)
        sign = 1 if status == BLOCKED else -1
        self.score[exit_id] = self.score.get(exit_id, 0.0) + sign * weight
        return self.is_blocked(exit_id) != before

    def decay(self):
        """Раз в шаг ослабить уверенность от сообщений (умножить на 1 - belief_decay).

        Увиденное своими глазами не ослабевает. Затухание само мнение не меняет (знак
        счётчика остаётся), но старые сообщения легче перебить новыми.
        """
        factor = 1 - self.model.config["belief_decay"]
        if factor == 1:
            return
        for exit_id in self.score:
            self.score[exit_id] *= factor

    def is_blocked(self, exit_id):
        """Считает ли агент выход закрытым."""
        if exit_id in self.seen:
            return self.seen[exit_id]
        return self.score.get(exit_id, 0.0) > EPS

    def blocked_exits(self):
        """Множество выходов, которые агент считает закрытыми (из него строится known_blocked)."""
        exits = set(self.seen) | set(self.score)
        return {exit_id for exit_id in exits if self.is_blocked(exit_id)}
