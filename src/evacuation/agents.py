"""Агент-человек (участник 2).

Гибридная архитектура: верхний уровень (упрощённый BDI) выбирает выход,
нижний уровень (реактивный) выбирает соседнюю клетку по формуле поля пола.
"""

import math
from collections import Counter

import numpy as np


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
        self.exit_time = None
        self.exit_used = None
        self.visited = Counter()  # клетка -> сколько раз в ней был

    def decide(self):
        """Обновить знания и панику, выбрать целевой выход."""
        self.look_around()
        self.update_panic()
        self.choose_exit()
        self.follow_guide()

    def look_around(self):
        """Запомнить выходы в радиусе обзора и заметить, если какой-то закрыт."""
        self.visited[self.pos] += 1
        for exit_id in self.model.visible_exits(self.pos, self.vision):
            self.known_exits.add(exit_id)
            if exit_id in self.model.blocked:
                self.learn_blocked(exit_id)

    def update_panic(self):
        """Паника растёт в толпе и спадает, когда вокруг свободно."""
        cfg = self.model.config
        crowd = [
            a for a in self.model.agents_in_radius(self.pos, cfg["panic_crowd_radius"])
            if a is not self
        ]
        if len(crowd) >= cfg["panic_crowd_limit"]:
            self.panic += cfg["panic_rise"]
        else:
            self.panic -= cfg["panic_decay"]
        self.panic = min(max(self.panic, 0.0), 1.0)

        # паника: меньше опираемся на знание здания, больше идём за толпой
        self.k_s = self.base_k_s * (1 - cfg["panic_ks_drop"] * self.panic)
        self.k_d = self.base_k_d * (1 + cfg["panic_kd_gain"] * self.panic)

    def choose_exit(self):
        """Выбрать ближайший открытый выход, по возможности не переполненный."""
        open_exits = self.known_exits - self.known_blocked
        if not open_exits:
            self.target_exit = None
            return
        calm = open_exits - self.known_crowded
        candidates = calm if calm else open_exits
        self.target_exit = min(
            candidates, key=lambda e: self.model.distance_to_exit(self.pos, e)
        )

    def follow_guide(self):
        """Если рядом виден проводник, идти к его выходу."""
        radius = self.model.config["guide_follow_radius"]
        guides = [
            a for a in self.model.agents_in_radius(self.pos, radius)
            if a.is_guide and a.target_exit is not None
            and a.target_exit not in self.known_blocked
            and self.model.line_of_sight(self.pos, a.pos)
        ]
        if not guides:
            return
        nearest = min(guides, key=lambda g: math.dist(g.pos, self.pos))
        self.known_exits.add(nearest.target_exit)
        self.target_exit = nearest.target_exit

    def choose_cell(self):
        """Вернуть клетку, в которую агент хочет шагнуть (сам не двигается).

        Если выход не выбран, агент ищет его: идёт за толпой по следам
        и предпочитает клетки, где ещё не был.
        """
        cells = [self.pos] + [c for c in self.model.neighbors(self.pos) if self.model.is_free(c)]
        scores = np.array([self.k_d * self.model.trail(c) for c in cells])
        if self.target_exit is not None:
            scores -= self.k_s * np.array([
                self.model.distance_to_exit(c, self.target_exit) for c in cells
            ])
        else:
            visits = np.array([self.visited[c] for c in cells])
            scores -= self.model.config["explore_visited"] * visits
        # вычитаем максимум, иначе exp уходит в 0 на больших картах
        weights = np.exp(scores - scores.max())
        i = self.model.rng.choice(len(cells), p=weights / weights.sum())
        return cells[i]

    def receive(self, message):
        """Принять сообщение и обновить список известных выходов."""
        if message.type != "exit_status":
            return
        exit_id = message.exit_id
        self.known_exits.add(exit_id)
        if message.status == "blocked":
            self.learn_blocked(exit_id)
        elif message.status == "crowded":
            self.known_crowded.add(exit_id)
        elif message.status == "free":
            self.known_blocked.discard(exit_id)
            self.known_crowded.discard(exit_id)
        self.choose_exit()

    def learn_blocked(self, exit_id):
        """Отметить выход закрытым; если шли к нему, паника резко растёт."""
        if exit_id in self.known_blocked:
            return
        self.known_blocked.add(exit_id)
        self.known_crowded.discard(exit_id)
        if exit_id == self.target_exit:
            self.panic = min(self.panic + self.model.config["panic_blocked_jump"], 1.0)
