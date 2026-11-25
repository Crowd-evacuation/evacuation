"""Агент-человек (участник 2).

Гибридная архитектура: верхний уровень (упрощённый BDI) выбирает выход,
нижний уровень (реактивный) выбирает соседнюю клетку по формуле поля пола.
"""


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
        raise NotImplementedError

    def choose_cell(self):
        """Вернуть клетку, в которую агент хочет шагнуть (сам не двигается)."""
        raise NotImplementedError

    def receive(self, message):
        """Принять сообщение и обновить список известных выходов."""
        raise NotImplementedError
