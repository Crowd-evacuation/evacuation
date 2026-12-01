"""Агент-человек (участник 2).

Гибридная архитектура: верхний уровень (упрощённый BDI) выбирает выход,
нижний уровень (реактивный) выбирает соседнюю клетку по формуле поля пола.
"""

import numpy as np


class Evacuee:
    """Человек, эвакуирующийся из здания."""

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
        self.target_exit = None
        self.speed = speed
        self.k_s = k_s
        self.k_d = k_d
        self.vision = vision
        self.panic = 0.0
        self.exit_time = None
        self.exit_used = None

    def decide(self):
        """Обновить знания и панику, выбрать целевой выход."""
        open_exits = self.known_exits - self.model.blocked
        if not open_exits:
            self.target_exit = None
            return
        self.target_exit = min(
            open_exits, key=lambda e: self.model.distance_to_exit(self.pos, e)
        )

    def choose_cell(self):
        """Вернуть клетку, в которую агент хочет шагнуть (сам не двигается)."""
        if self.target_exit is None:
            return self.pos

        cells = [self.pos] + [c for c in self.model.neighbors(self.pos) if self.model.is_free(c)]
        scores = np.array([
            -self.k_s * self.model.distance_to_exit(c, self.target_exit)
            + self.k_d * self.model.trail(c)
            for c in cells
        ])
        # вычитаем максимум, иначе exp уходит в 0 на больших картах
        weights = np.exp(scores - scores.max())
        i = self.model.rng.choice(len(cells), p=weights / weights.sum())
        return cells[i]

    def receive(self, message):
        """Принять сообщение и обновить список известных выходов."""
        raise NotImplementedError
