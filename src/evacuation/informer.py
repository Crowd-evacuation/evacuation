"""Агент-информатор (участник 3).

Реактивный агент: стоит на месте, наблюдает выходы в своём радиусе и рассылает людям
рядом сообщения о свободных, заблокированных и перегруженных выходах.

Информаторы связаны между собой рацией: если один заметил, что состояние выхода
изменилось, он сразу передаёт это остальным информаторам. Поэтому информатор в середине
коридора, который сам выходов не видит, тоже может рассказать людям, что лестница закрыта.
Людям информатор передаёт сведения только голосом, в радиусе radius (через send_message),
и через стены его не слышно.
"""

from evacuation.messages import BLOCKED, CROWDED, FREE, exit_status


class Informer:
    """Информатор, стоящий в заданной клетке."""

    def __init__(self, model, pos, radius):
        """Создать информатора в клетке pos с радиусом обзора и рассылки radius.

        Attributes:
            id: номер информатора (порядковый номер в model.informers).
            knowledge: что информатор знает о выходах, {id выхода: статус}.
            told: кому уже сказано, {(id выхода, статус): множество агентов}.
            radio_sent: сколько сообщений передано по рации другим информаторам.
        """
        self.model = model
        self.pos = pos
        self.radius = radius
        # модель добавляет информатора в список после создания, так что это его номер
        self.id = len(model.informers)
        self.knowledge = {}
        self.told = {}
        self.radio_sent = 0

    def step(self):
        """Оценить состояние выходов и разослать сообщения."""
        self.observe()
        self.broadcast()

    def observe(self):
        """Посмотреть на выходы в радиусе и сообщить по рации, если что-то изменилось."""
        for exit_id in self.model.visible_exits(self.pos, self.radius):
            status = self.exit_status(exit_id)
            if self.set_status(exit_id, status):
                self.radio(exit_id, status)

    def exit_status(self, exit_id):
        """Состояние видимого выхода: закрыт, перегружен или свободен.

        Выход перегружен, если хотя бы у одной его клетки толпа: не меньше
        panic_crowd_limit человек в радиусе panic_crowd_radius (то же правило, по которому
        толпу замечают люди).
        """
        model = self.model
        if exit_id in model.blocked:
            return BLOCKED
        radius = model.config["panic_crowd_radius"]
        limit = model.config["panic_crowd_limit"]
        for cell in model.exits[exit_id]:
            if len(model.agents_in_radius(cell, radius)) >= limit:
                return CROWDED
        return FREE

    def set_status(self, exit_id, status):
        """Запомнить статус выхода. Вернуть True, если он изменился.

        При изменении забываем, кому что говорили про этот выход: новость надо
        рассказать всем заново, в том числе тем, кто слышал старую.
        """
        if self.knowledge.get(exit_id) == status:
            return False
        self.knowledge[exit_id] = status
        for key in [k for k in self.told if k[0] == exit_id]:
            del self.told[key]
        return True

    def radio(self, exit_id, status):
        """Передать новость о выходе всем остальным информаторам."""
        for other in self.model.informers:
            if other is not self:
                other.hear(exit_id, status)
                self.radio_sent += 1

    def hear(self, exit_id, status):
        """Получить по рации новость от другого информатора."""
        self.set_status(exit_id, status)

    def broadcast(self):
        """Рассказать людям в радиусе то, чего они от этого информатора ещё не слышали.

        Сообщение о выходе отправляется, только если рядом есть хотя бы один человек,
        которому его ещё не говорили. Так число сообщений показывает, сколько раз
        информатору пришлось заговорить, а не просто число шагов.
        """
        # людей за стеной не считаем: они не услышат, и сообщение повторялось бы каждый шаг
        nearby = [
            agent for agent in self.model.agents_in_radius(self.pos, self.radius)
            if self.model.line_of_sight(self.pos, agent.pos)
        ]
        for exit_id in sorted(self.knowledge):
            status = self.knowledge[exit_id]
            told = self.told.setdefault((exit_id, status), set())
            if any(agent not in told for agent in nearby):
                message = exit_status(exit_id, status, self.model.step_count, self.id)
                told.update(self.model.send_message(self, message, self.radius))
