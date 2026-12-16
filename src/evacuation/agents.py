"""Агент-человек (участник 2).

Гибридная архитектура: верхний уровень (упрощённый BDI) выбирает выход,
нижний уровень (реактивный) выбирает соседнюю клетку по формуле поля пола.
"""

import math
from collections import Counter

import numpy as np

from evacuation import rumors
from evacuation.beliefs import GROUP, Beliefs, source_weight
from evacuation.messages import BLOCKED, CROWDED, DANGER, EXIT_STATUS, FREE, INFORMER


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
        self.known_fire = set()       # горящие клетки, которые агент видел (огонь не гаснет)
        self.known_dangerous = set()  # выходы, у которых огонь или густой дым
        self.fire_exits = set()       # выходы рядом с известным огнём, даже ещё незнакомые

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
        """Запомнить выходы и огонь в радиусе обзора, заметить закрытые и опасные выходы."""
        self.visited[self.pos] += 1
        self.see_fire()
        seen = self.model.visible_exits(self.pos, self.current_vision())
        for exit_id in seen:
            new = self.learn_exit(exit_id)
            blocked = exit_id in self.model.blocked
            changed = self.beliefs.see(exit_id, blocked)
            if changed or (exit_id in self.known_blocked) != blocked:
                self.change_mind(exit_id, BLOCKED if blocked else FREE)
            elif new:
                rumors.note_news(self, exit_id, FREE)
        self.see_exit_smoke(seen)

    def see_fire(self):
        """Запомнить горящие клетки, которые видно сейчас (радиус fire_vision, без стен)."""
        new = set(self.model.visible_fire(self.pos)) - self.known_fire
        if new:
            self.add_fire(new)

    def add_fire(self, cells):
        """Добавить горящие клетки в known_fire и отметить выходы, рядом с которыми огонь.

        Выход опасный, если огонь не дальше fire_exit_radius от какой-нибудь его клетки.
        Проверяем только новые клетки, старые уже проверены.
        """
        self.known_fire |= cells
        radius = self.model.config["fire_exit_radius"]
        for exit_id, exit_cells in self.model.exits.items():
            if exit_id in self.fire_exits:
                continue
            if any(math.dist(f, c) <= radius for f in cells for c in exit_cells):
                self.fire_exits.add(exit_id)
                if exit_id in self.known_exits:
                    self.known_dangerous.add(exit_id)

    def see_exit_smoke(self, seen):
        """Выход опасный, если агент видит в его клетке дым не меньше exit_smoke_level."""
        model = self.model
        level = model.config["exit_smoke_level"]
        radius = self.current_vision()
        for exit_id in seen:
            if exit_id in self.known_dangerous:
                continue
            for cell in model.exits[exit_id]:
                if (model.smoke_at(cell) >= level and math.dist(cell, self.pos) <= radius
                        and model.line_of_sight(self.pos, cell)):
                    self.known_dangerous.add(exit_id)
                    break

    def near_fire(self):
        """Известные горящие клетки, от которых может оттолкнуть шаг в соседнюю клетку."""
        if not self.known_fire:
            return []
        k = math.ceil(self.model.config["fire_danger_radius"]) + 1
        r0, c0 = self.pos
        return [
            (r, c) for r in range(r0 - k, r0 + k + 1) for c in range(c0 - k, c0 + k + 1)
            if (r, c) in self.known_fire
        ]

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

    def ignores_fire(self):
        """В сильной панике человек не разбирает, опасен ли выход, и бежит к ближайшему."""
        return self.panic >= self.model.config["panic_ignore_fire"]

    def choose_exit(self):
        """Выбрать ближайший открытый выход: сначала неопасный, по возможности не переполненный.

        К опасному выходу агент идёт, только если других не знает или в сильной панике.
        """
        # выход мог стать известным позже, чем агент увидел огонь рядом с ним
        self.known_dangerous |= self.fire_exits & self.known_exits
        open_exits = {e for e in self.known_exits - self.known_blocked if self.reachable(e)}
        if not open_exits:
            self.target_exit = None
            return
        safe = open_exits - self.known_dangerous
        if safe and not self.ignores_fire():
            open_exits = safe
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
            and not self.has_safer(a.target_exit)
            and self.reachable(a.target_exit)
            and self.model.line_of_sight(self.pos, a.pos)
        ]
        if not guides:
            return
        nearest = min(guides, key=lambda g: math.dist(g.pos, self.pos))
        self.known_exits.add(nearest.target_exit)
        self.target_exit = nearest.target_exit

    def has_safer(self, exit_id):
        """Выход опасный, а у агента уже есть цель без огня: за проводником туда не идём."""
        return (exit_id in self.known_dangerous and not self.ignores_fire()
                and self.target_exit is not None
                and self.target_exit not in self.known_dangerous)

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
        поэтому новое время старта получают и остальные члены группы. Проводник и группа с
        проводником трогаются ровно через guide_start, сигналы их ожидание не сокращают.
        """
        if self.is_guide or any(member.is_guide for member in self.group_members()):
            return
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
        """Известные, переполненные и опасные выходы и увиденный огонь в группе общие.

        Закрыт выход или открыт, группа узнаёт через tell_group, когда кто-то передумал.
        """
        for member in self.group_members():
            if member is not self:
                self.known_exits |= member.known_exits
                self.known_crowded |= member.known_crowded
                self.known_dangerous |= member.known_dangerous
                fire = member.known_fire - self.known_fire
                if fire:
                    self.add_fire(fire)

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
        стоят, но не в дверях и не на выходе, а кто оторвался (отстал или ушёл вперёд), идёт
        к центру группы. group_wait — сколько шагов подряд группа растянута: дольше
        group_max_wait секунд никто не ждёт и не догоняет, все идут к выходу сами (иначе
        оторвавшийся за стеной тянется к центру сквозь неё и группа не выходит никогда).
        Собрались — счётчик сбрасывается.
        """
        cfg = self.model.config
        members = self.group_members()
        self.group_center = tuple(np.mean([m.pos for m in members], axis=0))
        far = [m for m in members if math.dist(m.pos, self.group_center) > cfg["group_max_dist"]]
        if not far:
            self.group_wait = 0
            self.waiting = self.regrouping = False
            return
        self.group_wait += 1
        if self.gave_up_on_group():
            self.waiting = self.regrouping = False
            return
        self.regrouping = self in far
        self.waiting = (self not in far and self.pos not in self.model.exit_of_cell
                        and not self.in_narrow())

    def gave_up_on_group(self):
        """Группа растянута дольше group_max_wait: каждый идёт к выходу сам."""
        cfg = self.model.config
        return self.group_wait >= cfg["group_max_wait"] / cfg["step_seconds"]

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

        if (self.group_center is not None and len(self.group_members()) > 1
                and not self.gave_up_on_group()):
            scores -= cfg["k_group"] * np.array([math.dist(c, self.group_center) for c in cells])

        fire = self.near_fire()
        if fire:
            # отходим от огня ближе fire_danger_radius, даже в панике
            radius = cfg["fire_danger_radius"]
            closest = np.array([min(math.dist(c, f) for f in fire) for c in cells])
            scores -= cfg["k_fire"] * np.maximum(0.0, radius - closest)

        # вычитаем максимум, иначе exp уходит в 0 на больших картах
        weights = np.exp(scores - scores.max())
        i = model.rng.choice(len(cells), p=weights / weights.sum())
        return cells[i]

    # сообщения

    def receive(self, message):
        """Принять сообщение информатора или слух.

        Сообщение с весом 0 (скептик) пропускается целиком: даже о новом выходе агент из
        него не узнаёт. Новое сообщение информатора сокращает время реакции (кроме скептика,
        проводника и группы с проводником, см. shorten_wait).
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
        elif status == DANGER:
            self.known_dangerous.add(exit_id)
        if self.beliefs.hear(exit_id, status, weight):
            self.change_mind(exit_id, status)
        elif new and status != DANGER and not self.beliefs.is_blocked(exit_id):
            # про выход, о котором узнал из «danger», «открыт» не пересказываем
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
