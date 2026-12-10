"""Агент-человек (участник 2).

Гибридная архитектура: верхний уровень (упрощённый BDI) выбирает выход,
нижний уровень (реактивный) выбирает соседнюю клетку по формуле поля пола.
"""

import math
from collections import Counter

import numpy as np

from evacuation import rumors
from evacuation.beliefs import GROUP, Beliefs, source_weight
from evacuation.messages import BLOCKED, CROWDED, EXIT_STATUS, FREE, INFORMER


class Evacuee:
    """Человек, эвакуирующийся из здания."""

    is_guide = False

    def __init__(self, model, pos, known_exits, speed, k_s, k_d, vision):
        """Создать агента.

        Args:
            model: EvacuationModel.
            pos: начальная клетка (row, col).
            known_exits: множество id выходов, которые агент знает.
            speed: вероятность сделать шаг на такте (0-1).
            k_s: чувствительность к статическому полю.
            k_d: чувствительность к следам.
            vision: радиус обзора, клеток.
        """
        self.model = model
        self.pos = pos
        self.known_exits = set(known_exits)
        self.known_blocked = set()
        self.known_crowded = set()
        self.target_exit = None
        self.speed = speed
        self.base_k_s = k_s
        self.base_k_d = k_d
        self.k_s = k_s
        self.k_d = k_d
        self.vision = vision
        self.panic = 0.0
        self.prev_panic = 0.0     # паника на начало шага, её ставит модель
        self.exit_time = None
        self.exit_used = None
        self.visited = Counter()  # клетка -> сколько раз в ней был
        self.group_wait = 0       # сколько шагов подряд ждёт отставших
        self.waiting = False      # ждёт ли отставших на этом шаге
        self.regrouping = False   # оторвался от группы и идёт к её центру
        self.group_center = None
        self.beliefs = Beliefs(model)
        self.rumor_state = None   # заводит rumors.state при первой новости

    @property
    def started(self):
        """True, если время реакции прошло и агент двигается."""
        return self.model.step_count >= self.start_step

    def decide(self):
        """Обновить знания и панику, выбрать целевой выход."""
        self.look_around()
        self.update_panic()
        if self.group_id is not None:
            self.share_with_group()
        self.choose_exit()
        self.follow_guide()
        if self.group_id is not None:
            self.follow_leader()
            self.update_group_wait()
        if not self.started:
            self.notice_signals()
        self.talk()

    def talk(self):
        """Ослабить старые сообщения и пересказать новости соседям (паникёр может соврать)."""
        self.beliefs.decay()
        rumors.share_news(self)
        rumors.maybe_lie(self)

    # восприятие

    def current_vision(self):
        """Радиус обзора с учётом дыма в своей клетке."""
        drop = self.model.config["smoke_vision_drop"]
        return self.vision * (1 - drop * self.model.smoke_at(self.pos))

    def look_around(self):
        """Запомнить выходы в радиусе обзора и заметить, если какой-то закрыт."""
        self.visited[self.pos] += 1
        for exit_id in self.model.visible_exits(self.pos, self.current_vision()):
            new = self.learn_exit(exit_id)
            blocked = exit_id in self.model.blocked
            changed = self.beliefs.see(exit_id, blocked)
            if changed or (exit_id in self.known_blocked) != blocked:
                self.change_mind(exit_id, BLOCKED if blocked else FREE)
            elif new:
                rumors.note_news(self, exit_id, FREE)

    def sees_smoke(self):
        """Видит ли агент в радиусе обзора клетку с заметным дымом."""
        model = self.model
        radius = self.current_vision()
        level = model.config["premove_smoke_level"]
        r0, c0 = self.pos
        k = int(radius)
        top, left = max(r0 - k, 0), max(c0 - k, 0)
        window = model.smoke[top:r0 + k + 1, left:c0 + k + 1]
        for dr, dc in np.argwhere(window >= level):
            cell = (int(top + dr), int(left + dc))
            if math.dist(cell, self.pos) <= radius and model.line_of_sight(self.pos, cell):
                return True
        return False

    def visible(self, other, radius):
        """Агент other не дальше radius и между нами нет стен."""
        return (math.dist(other.pos, self.pos) <= radius
                and self.model.line_of_sight(self.pos, other.pos))

    # паника

    def update_panic(self):
        """Паника заражается от соседей, растёт в толпе и в дыму, спадает, когда свободно."""
        cfg = self.model.config
        crowd = [
            a for a in self.model.agents_in_radius(self.pos, cfg["panic_crowd_radius"])
            if a is not self
        ]
        # считаем по панике на начало шага, чтобы порядок агентов не влиял
        if cfg["panic_contagion"] and crowd:
            mean = sum(a.prev_panic for a in crowd) / len(crowd)
            self.panic += cfg["panic_contagion"] * (mean - self.prev_panic)

        if len(crowd) >= cfg["panic_crowd_limit"]:
            self.panic += cfg["panic_rise"]
        else:
            self.panic -= cfg["panic_decay"]
        self.panic += cfg["smoke_panic_rise"] * self.model.smoke_at(self.pos)
        self.panic = min(max(self.panic, 0.0), 1.0)

        # паника: меньше опираемся на знание здания, больше идём за толпой
        self.k_s = self.base_k_s * (1 - cfg["panic_ks_drop"] * self.panic)
        self.k_d = self.base_k_d * (1 + cfg["panic_kd_gain"] * self.panic)

    # выбор выхода

    def reachable(self, exit_id):
        """Можно ли дойти до выхода из текущей клетки (огонь может его отрезать)."""
        return math.isfinite(self.model.distance_to_exit(self.pos, exit_id))

    def choose_exit(self):
        """Выбрать ближайший открытый выход, по возможности не переполненный."""
        open_exits = {e for e in self.known_exits - self.known_blocked if self.reachable(e)}
        if not open_exits:
            self.target_exit = None
            return
        calm = open_exits - self.known_crowded
        candidates = calm if calm else open_exits
        self.target_exit = min(
            candidates, key=lambda e: self.model.distance_to_exit(self.pos, e)
        )

    def follow_guide(self):
        """Если рядом виден проводник, идти к его выходу. Скептик за проводником не идёт."""
        if self.is_skeptic:
            return
        radius = self.model.config["guide_follow_radius"]
        guides = [
            a for a in self.model.agents_in_radius(self.pos, radius)
            if a.is_guide and a.target_exit is not None
            and a.target_exit not in self.known_blocked
            and self.reachable(a.target_exit)
            and self.model.line_of_sight(self.pos, a.pos)
        ]
        if not guides:
            return
        nearest = min(guides, key=lambda g: math.dist(g.pos, self.pos))
        self.known_exits.add(nearest.target_exit)
        self.target_exit = nearest.target_exit

    # время реакции

    def notice_signals(self):
        """Пока стоит: видимые сигналы каждый шаг сокращают оставшееся ожидание."""
        cfg = self.model.config
        radius = cfg["premove_notice_radius"]
        others = [a for a in self.model.agents_in_radius(self.pos, radius) if a is not self]

        if not self.is_skeptic and any(
            a.is_guide and self.visible(a, cfg["guide_follow_radius"]) for a in others
        ):
            self.shorten_wait(cfg["premove_factor_guide"])
        moving = sum(1 for a in others if a.started and self.visible(a, radius))
        if moving >= cfg["premove_social"]:
            self.shorten_wait(cfg["premove_factor_social"])
        if self.sees_smoke():
            self.shorten_wait(cfg["premove_factor_smoke"])

    def shorten_wait(self, factor):
        """Умножить оставшееся ожидание на factor, но не меньше premove_min_reaction.

        Если ожидание и так короче минимума, оно не меняется. Вся группа трогается вместе,
        поэтому новое время старта получают и остальные члены группы.
        """
        cfg = self.model.config
        now = self.model.step_count
        left = self.start_step - now
        if left <= 0:
            return
        min_left = cfg["premove_min_reaction"] / cfg["step_seconds"]
        self.start_step = now + max(left * factor, min(left, min_left))
        for member in self.group_members():
            member.start_step = min(member.start_step, self.start_step)

    # группы

    def group_members(self):
        """Члены своей группы, которые ещё в здании (вместе с собой)."""
        if self.group_id is None:
            return []
        return self.model.groups.get(self.group_id, [])

    def share_with_group(self):
        """Известные и переполненные выходы в группе общие.

        Закрыт выход или открыт, группа узнаёт через tell_group, когда кто-то передумал.
        """
        for member in self.group_members():
            if member is not self:
                self.known_exits |= member.known_exits
                self.known_crowded |= member.known_crowded

    def tell_group(self, exit_id, status):
        """Сказать своей группе, что думаешь о выходе (вес trust_group)."""
        weight = source_weight(self, GROUP)
        for member in self.group_members():
            if member is not self:
                member.known_exits.add(exit_id)
                if member.beliefs.hear(exit_id, status, weight):
                    member.change_mind(exit_id, status)

    def follow_leader(self):
        """Взять цель лидера группы: кто знает больше выходов, при равенстве меньший id."""
        leader = min(self.group_members(), key=lambda a: (-len(a.known_exits), a.id))
        target = leader.target_exit
        if (leader is not self and target is not None and target not in self.known_blocked
                and self.reachable(target)):
            self.target_exit = target

    def update_group_wait(self):
        """Решить, ждать ли отставших.

        Группа растянулась, если кто-то дальше group_max_dist от её центра. Тогда остальные
        стоят, но не в дверях и не на выходе, и не дольше group_max_wait секунд подряд.
        Кто оторвался (отстал или ушёл вперёд), не ждёт, а идёт к центру группы.
        Собрались — счётчик сбрасывается.
        """
        cfg = self.model.config
        members = self.group_members()
        self.group_center = tuple(np.mean([m.pos for m in members], axis=0))
        far = [m for m in members if math.dist(m.pos, self.group_center) > cfg["group_max_dist"]]
        self.regrouping = self in far
        if not far:
            self.group_wait = 0
            self.waiting = False
            return
        max_wait = cfg["group_max_wait"] / cfg["step_seconds"]
        self.waiting = (self not in far and self.group_wait < max_wait
                        and self.pos not in self.model.exit_of_cell and not self.in_narrow())
        if self.waiting:
            self.group_wait += 1

    def in_narrow(self):
        """Узкое место: среди 8 соседних клеток не меньше 4 стен (край карты — тоже стена)."""
        grid = self.model.grid
        r, c = self.pos
        walls = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nb = (r + dr, c + dc)
                if (dr, dc) != (0, 0) and (not self.model.in_bounds(nb) or grid[nb] == 1):
                    walls += 1
        return walls >= 4

    # движение

    def own_speed(self):
        """Своя скорость с учётом дыма в клетке."""
        drop = self.model.config["smoke_speed_drop"]
        return self.speed * (1 - drop * self.model.smoke_at(self.pos))

    def effective_speed(self):
        """Скорость, которую использует модель: в группе — по самому медленному."""
        members = self.group_members()
        if not members:
            return self.own_speed()
        return min(m.own_speed() for m in members)

    def choose_cell(self):
        """Вернуть клетку, в которую агент хочет шагнуть (сам не двигается).

        До конца времени реакции и пока ждёт отставших агент стоит. Если выход не выбран
        или до него не дойти, агент ищет выход: идёт за толпой по следам и предпочитает
        клетки, где ещё не был. Дымных клеток избегает, в группе держится ближе к центру.
        """
        if not self.started or self.waiting:
            return self.pos
        model = self.model
        cfg = model.config
        cells = [self.pos] + [c for c in model.neighbors(self.pos) if model.is_free(c)]
        scores = np.array([
            self.k_d * model.trail(c) - cfg["k_smoke"] * model.smoke_at(c) for c in cells
        ])

        dist = None
        if self.regrouping:
            # оторвался от группы: идём к её центру, а не к выходу
            dist = np.array([math.dist(c, self.group_center) for c in cells])
        elif self.target_exit is not None:
            dist = np.array([model.distance_to_exit(c, self.target_exit) for c in cells])
        if dist is not None and np.isfinite(dist).any():
            # клетки, откуда до выхода не дойти, не выбираем совсем
            finite = np.isfinite(dist)
            scores = np.where(finite, scores - self.k_s * np.where(finite, dist, 0), -np.inf)
        else:
            visits = np.array([self.visited[c] for c in cells])
            scores -= cfg["explore_visited"] * visits

        if self.group_center is not None and len(self.group_members()) > 1:
            scores -= cfg["k_group"] * np.array([math.dist(c, self.group_center) for c in cells])

        # вычитаем максимум, иначе exp уходит в 0 на больших картах
        weights = np.exp(scores - scores.max())
        i = model.rng.choice(len(cells), p=weights / weights.sum())
        return cells[i]

    # сообщения

    def receive(self, message):
        """Принять сообщение информатора или слух.

        Сообщение с весом 0 (скептик) пропускается целиком: даже о новом выходе агент из
        него не узнаёт. Новое сообщение информатора сокращает время реакции (кроме скептика).
        """
        if message.type != EXIT_STATUS:
            return
        weight = source_weight(self, message.source)
        if weight == 0:
            return
        if not self.started and not self.is_skeptic and message.source == INFORMER:
            self.shorten_wait(self.model.config["premove_factor_informer"])
        exit_id, status = message.exit_id, message.status
        new = self.learn_exit(exit_id)
        if status == CROWDED:
            self.known_crowded.add(exit_id)
        elif status == FREE:
            self.known_crowded.discard(exit_id)
        if self.beliefs.hear(exit_id, status, weight):
            self.change_mind(exit_id, status)
        elif new and not self.beliefs.is_blocked(exit_id):
            rumors.note_news(self, exit_id, FREE)
        self.choose_exit()

    def learn_exit(self, exit_id):
        """Запомнить выход; True, если раньше агент о нём не знал.

        Новый открытый выход — тоже новость: без этого по толпе расходилось бы только
        «B закрыт», а куда идти вместо него — нет.
        """
        new = exit_id not in self.known_exits
        self.known_exits.add(exit_id)
        return new

    def change_mind(self, exit_id, status):
        """Мнение о выходе поменялось: обновить known_blocked, пересказать, выбрать выход.

        known_blocked меняется только по этому выходу: закрытые выходы, которые информатор
        передал ушедшему с поста проводнику (model.evacuate_informer), не теряются.
        """
        if self.beliefs.is_blocked(exit_id):
            self.learn_blocked(exit_id)
        else:
            self.known_blocked.discard(exit_id)
        rumors.note_news(self, exit_id, status)
        self.tell_group(exit_id, status)
        self.choose_exit()

    def learn_blocked(self, exit_id):
        """Отметить выход закрытым; если шли к нему, паника резко растёт."""
        if exit_id in self.known_blocked:
            return
        self.known_blocked.add(exit_id)
        self.known_crowded.discard(exit_id)
        if exit_id == self.target_exit:
            self.panic = min(self.panic + self.model.config["panic_blocked_jump"], 1.0)
