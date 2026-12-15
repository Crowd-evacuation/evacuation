"""Агент-информатор (участник 3).

Реактивный агент: стоит на месте, наблюдает выходы в своём радиусе и рассылает людям
рядом сообщения о свободных, заблокированных и перегруженных выходах.

Информаторы связаны между собой рацией: если один заметил, что состояние выхода
изменилось, он сразу передаёт это остальным информаторам. Поэтому информатор в середине
коридора, который сам выходов не видит, тоже может рассказать людям, что лестница закрыта.
Людям информатор передаёт сведения только голосом, в радиусе radius (через send_message),
и через стены его не слышно.

Огонь информатор знает только тот, что видел сам (model.visible_fire: радиус fire_vision,
сокращённый дымом, сквозь стены не видно), и копит его в known_fire. При пожаре он не уходит,
а отступает: если известный ему огонь ближе informer_danger_radius или дым в его клетке гуще
informer_smoke_level, он каждый шаг сдвигается на соседнюю клетку пола, где до известного
огня дальше и дым ниже, и продолжает работать. Если вокруг так же плохо, он делает шаг к
ближайшему открытому выходу.

Выход опасный (danger), если известный огонь не дальше fire_exit_radius от клетки выхода или
информатор видит клетку выхода с дымом не меньше exit_smoke_level. Об этом он говорит людям и
передаёт по рации. Огонь не гаснет, поэтому опасный выход остаётся опасным. Если про выход
известно несколько вещей, говорится самое важное: закрыт > опасен > переполнен > свободен.

Все сообщения по рации (новости о выходах, доклады и сигнал уходить) считаются в общем
счётчике model.radio_sent: он не теряется, когда информаторы уходят с постов.

Уходят информаторы только по договорённости, через рацию:
    * информатор, мимо которого прошли люди, сообщает «у меня были люди» (active);
    * если рядом никого нет informer_empty_wait секунд подряд, он докладывает «у меня пусто»;
      появились люди — доклад снимается;
    * когда «пусто» доложили все такие информаторы, все информаторы уходят сразу. Кто людей
      не видел, в опросе не участвует. Уходя, информатор становится проводником
      (model.evacuate_informer) и ведёт к выходу тех, кто ещё встретится по пути.
"""

import math

from evacuation.messages import BLOCKED, CROWDED, DANGER, FREE, exit_status


class Informer:
    """Информатор, стоящий в заданной клетке.

    can_leave = True: информатор умеет уходить, и модель ждёт его в is_finished.
    """

    can_leave = True

    def __init__(self, model, pos, radius):
        """Создать информатора в клетке pos с радиусом обзора и рассылки radius.

        Attributes:
            id: номер информатора (порядковый номер в model.informers).
            knowledge: что информатор знает о выходах, {id выхода: статус}.
            told: кому уже сказано, {(id выхода, статус): множество агентов}.
            had_people: мимо информатора уже проходили люди.
            quiet_steps: сколько шагов подряд рядом никого нет.
            active: id информаторов, у которых были люди (по рации, вместе с собой).
            empty: id информаторов, доложивших «у меня пусто».
            leaving: решено уходить; если клетки для выхода нет, пробуем на следующем шаге.
            known_fire: горящие клетки, которые информатор видел сам.
            dangerous: выходы, которые информатор считает опасными (сам видел или по рации).
        """
        self.model = model
        self.pos = pos
        self.radius = radius
        # модель добавляет информатора в список после создания, так что это его номер
        self.id = len(model.informers)
        self.knowledge = {}
        self.told = {}
        self.had_people = False
        self.quiet_steps = 0
        self.active = set()
        self.empty = set()
        self.leaving = False
        self.known_fire = set()
        self.dangerous = set()

    def step(self):
        """Отойти от огня, оценить выходы, разослать сообщения, решить, не пора ли уходить."""
        if self not in self.model.informers:
            return   # уже ушёл на этом шаге по сигналу другого информатора
        self.look_at_fire()
        self.retreat()
        self.observe()
        people = self.broadcast()
        self.check_empty(people)
        if self.leaving or self.everyone_reported():
            self.leave()

    # огонь: что информатор видит, отступление от огня и дыма

    def look_at_fire(self):
        """Запомнить видимый огонь и отметить выходы, ставшие опасными.

        Радиус не передаём: тогда модель берёт fire_vision, сокращённый дымом в клетке
        информатора, так же, как у людей.
        """
        self.known_fire.update(self.model.visible_fire(self.pos))
        for exit_id in self.model.exits:
            if exit_id not in self.dangerous and self.sees_danger(exit_id):
                self.dangerous.add(exit_id)

    def sees_danger(self, exit_id):
        """Выход опасный по тому, что видел сам информатор: огонь рядом или густой дым.

        Огонь рядом — известная горящая клетка не дальше fire_exit_radius от клетки выхода.
        Густой дым — видимая клетка выхода (в радиусе, без стен) с дымом от exit_smoke_level.
        """
        model = self.model
        cfg = model.config
        cells = model.exits[exit_id]
        if any(self.fire_distance(cell) <= cfg["fire_exit_radius"] for cell in cells):
            return True
        return any(
            model.smoke_at(cell) >= cfg["exit_smoke_level"]
            and math.dist(cell, self.pos) <= self.radius
            and model.line_of_sight(self.pos, cell)
            for cell in cells
        )

    def fire_distance(self, cell):
        """Евклидово расстояние от клетки до ближайшего известного огня; inf, если огня нет."""
        return min((math.dist(cell, f) for f in self.known_fire), default=math.inf)

    def in_danger(self, cell):
        """Опасно ли стоять в клетке: известный огонь ближе informer_danger_radius или дым."""
        cfg = self.model.config
        return (self.fire_distance(cell) < cfg["informer_danger_radius"]
                or self.model.smoke_at(cell) > cfg["informer_smoke_level"])

    def safety(self, cell):
        """Насколько клетка безопасна, для сравнения клеток: (дым ниже порога, до огня, -дым)."""
        model = self.model
        smoke = model.smoke_at(cell)
        smoke_ok = smoke <= model.config["informer_smoke_level"]
        return smoke_ok, self.fire_distance(cell), -smoke

    def retreat(self):
        """Если в клетке опасно, сдвинуться на самую безопасную соседнюю клетку пола.

        Подходят пол, не выход и не огонь; занятая людьми клетка подходит, потому что
        информатор клетку не занимает. Если рядом нет клетки безопаснее (вокруг так же плохо),
        информатор делает шаг к ближайшему открытому выходу (step_to_exit).

        Returns:
            True, если информатор сдвинулся.
        """
        model = self.model
        if not self.in_danger(self.pos):
            return False
        cells = [
            c for c in model.neighbors(self.pos)
            if model.grid[c] == 0 and c not in model.exit_of_cell and not model.fire[c]
        ]
        if not cells:
            return False
        best = max(cells, key=self.safety)
        if self.safety(best) > self.safety(self.pos):
            model.move_informer(self.id, best)
            return True
        return self.step_to_exit(cells)

    def step_to_exit(self, cells):
        """Шагнуть из cells в клетку, где ближе (по статическому полю) ближайший открытый выход.

        Открытый — тот, который информатор не считает закрытым (по knowledge) и до которого
        можно дойти. Сама клетка выхода в cells не входит, поэтому информатор останавливается
        рядом с выходом и продолжает работать.

        Returns:
            True, если информатор сдвинулся.
        """
        model = self.model
        distances = {
            e: model.distance_to_exit(self.pos, e) for e in model.exits
            if self.knowledge.get(e) != BLOCKED
        }
        reachable = [e for e, d in distances.items() if math.isfinite(d)]
        if not reachable:
            return False
        target = min(reachable, key=lambda e: (distances[e], e))
        best = min(cells, key=lambda c: model.distance_to_exit(c, target))
        if model.distance_to_exit(best, target) >= distances[target]:
            return False
        model.move_informer(self.id, best)
        return True

    def observe(self):
        """Посмотреть на выходы в радиусе и сообщить по рации, если что-то изменилось.

        Опасный выход, которого информатор сам не видит (огонь у выхода видно издалека),
        тоже передаётся по рации.
        """
        visible = self.model.visible_exits(self.pos, self.radius)
        for exit_id in visible:
            self.update(exit_id, self.exit_status(exit_id))
        for exit_id in sorted(self.dangerous - set(visible)):
            self.update(exit_id, self.knowledge.get(exit_id, FREE))

    def update(self, exit_id, status):
        """Учесть опасность, запомнить статус и, если он изменился, передать по рации."""
        status = self.combine(exit_id, status)
        if self.set_status(exit_id, status):
            self.radio(exit_id, status)

    def combine(self, exit_id, status):
        """Самый важный статус выхода: закрыт > опасен > переполнен > свободен."""
        if status == BLOCKED:
            return BLOCKED
        if exit_id in self.dangerous:
            return DANGER
        return status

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
                self.model.radio_sent += 1

    def hear(self, exit_id, status):
        """Получить по рации новость от другого информатора.

        «Опасен» запоминается навсегда (огонь не гаснет), поэтому более позднее «свободен»
        от того, кто огня не видел, опасный выход свободным не делает.
        """
        if status == DANGER:
            self.dangerous.add(exit_id)
        self.set_status(exit_id, self.combine(exit_id, status))

    # доклады «пусто» и уход по договорённости

    def check_empty(self, people):
        """Обновить доклады по рации по тому, есть ли рядом люди.

        Args:
            people: сколько людей сейчас рядом (видно и слышно информатора).
        """
        wait = round(self.model.config["informer_empty_wait"] / self.model.config["step_seconds"])
        if people:
            if not self.had_people:
                self.had_people = True
                self.report("active", True)
            self.quiet_steps = 0
            if self.id in self.empty:
                self.report("empty", False)   # люди снова пришли: доклад снимается
            return
        self.quiet_steps += 1
        if self.had_people and self.quiet_steps >= wait and self.id not in self.empty:
            self.report("empty", True)

    def report(self, kind, value):
        """Отметить у себя и передать по рации: kind "active" или "empty", value — да или нет."""
        for informer in self.model.informers:
            informer.hear_report(self.id, kind, value)
            if informer is not self:
                self.model.radio_sent += 1

    def hear_report(self, informer_id, kind, value):
        """Получить доклад по рации (свой доклад информатор тоже записывает себе)."""
        ids = self.active if kind == "active" else self.empty
        if value:
            ids.add(informer_id)
        else:
            ids.discard(informer_id)

    def everyone_reported(self):
        """Все информаторы на постах, у которых были люди, доложили «пусто».

        Погибшие информаторы не докладывают, поэтому их не ждём. Если людей не видел никто,
        уходим, только когда в здании не осталось людей совсем и рядом тихо уже
        informer_empty_wait секунд.
        """
        on_posts = {informer.id for informer in self.model.informers}
        active = self.active & on_posts
        if active:
            return active <= self.empty
        if self.active:
            return True   # все, у кого были люди, уже ушли или погибли
        wait = round(self.model.config["informer_empty_wait"] / self.model.config["step_seconds"])
        nobody = not any(not a.is_informer for a in self.model.agents)
        return nobody and self.quiet_steps >= wait

    def leave(self):
        """Уйти с поста вместе со всеми: сказать остальным по рации и стать проводником."""
        if not self.leaving:
            self.leaving = True
            for informer in self.model.informers:
                if informer is not self:
                    informer.leaving = True
                    self.model.radio_sent += 1
        self.model.evacuate_informer(self)

    def broadcast(self):
        """Рассказать людям в радиусе то, чего они от этого информатора ещё не слышали.

        Сообщение о выходе отправляется, только если рядом есть хотя бы один человек,
        которому его ещё не говорили. Так число сообщений показывает, сколько раз
        информатору пришлось заговорить, а не просто число шагов.

        Returns:
            сколько людей рядом (бывших информаторов не считаем).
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
        return sum(not agent.is_informer for agent in nearby)
