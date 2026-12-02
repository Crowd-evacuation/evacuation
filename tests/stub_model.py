"""Заглушка модели для тестов агентов, пока нет model.py."""

import math
from pathlib import Path

import numpy as np

from evacuation.config import load_config

ROOT = Path(__file__).resolve().parent.parent


class StubModel:
    """Простая модель: карта из txt, расстояние до выхода по прямой."""

    def __init__(self, map_path, seed=0):
        lines = [s for s in Path(map_path).read_text(encoding="utf-8").splitlines() if s]
        self.grid = np.zeros((len(lines), len(lines[0])), dtype=int)
        self.exits = {}
        for r, line in enumerate(lines):
            for c, ch in enumerate(line):
                if ch == "#":
                    self.grid[r, c] = 1
                elif ch != ".":
                    self.exits.setdefault(ch, []).append((r, c))
        self.config = load_config(ROOT / "configs" / "base.yaml")
        self.blocked = set()
        self.agents = []
        self.informers = []
        self.evacuated = []
        self.step_count = 0
        self.rng = np.random.default_rng(seed)

    def distance_to_exit(self, cell, exit_id):
        """Расстояние до ближайшей клетки выхода (без учёта стен)."""
        return min(math.dist(cell, e) for e in self.exits[exit_id])

    def trail(self, cell):
        """Следов в заглушке нет."""
        return 0.0

    def is_free(self, cell):
        """Не стена, не закрытый выход и не занята."""
        r, c = cell
        if self.grid[r, c] == 1:
            return False
        if any(cell in self.exits[e] for e in self.blocked):
            return False
        return all(a.pos != cell for a in self.agents)

    def neighbors(self, cell):
        """Соседние 8 клеток в пределах карты."""
        r, c = cell
        rows, cols = self.grid.shape
        return [
            (r + dr, c + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr, dc) != (0, 0) and 0 <= r + dr < rows and 0 <= c + dc < cols
        ]

    def agents_in_radius(self, cell, radius):
        """Агенты не дальше radius клеток."""
        return [a for a in self.agents if math.dist(a.pos, cell) <= radius]

    def visible_exits(self, cell, radius):
        """Выходы в радиусе, до которых нет стены на прямой."""
        return [
            e for e, cells in self.exits.items()
            if any(math.dist(cell, x) <= radius and self.line_of_sight(cell, x) for x in cells)
        ]

    def line_of_sight(self, a, b):
        """Проверить точки на отрезке a-b: ни одна не должна быть стеной."""
        n = int(max(abs(a[0] - b[0]), abs(a[1] - b[1]))) + 1
        for t in np.linspace(0, 1, n + 1):
            r = round(a[0] + (b[0] - a[0]) * t)
            c = round(a[1] + (b[1] - a[1]) * t)
            if self.grid[r, c] == 1:
                return False
        return True

    def step(self):
        """Упрощённый шаг: решения, выбор клеток, конфликты, выход."""
        self.step_count += 1
        for a in self.agents:
            a.decide()

        wishes = {}
        for a in self.agents:
            if self.rng.random() < a.speed:
                cell = a.choose_cell()
                if cell != a.pos:
                    wishes.setdefault(cell, []).append(a)

        for cell, group in wishes.items():
            if len(group) > 1 and self.rng.random() < self.config["mu"]:
                continue
            group[self.rng.integers(len(group))].pos = cell

        for a in list(self.agents):
            for e, cells in self.exits.items():
                if e not in self.blocked and a.pos in cells:
                    a.exit_time = self.step_count
                    a.exit_used = e
                    self.agents.remove(a)
                    self.evacuated.append(a)
                    break

    def is_finished(self):
        """Все вышли или кончилось время."""
        return not self.agents or self.step_count >= self.config["max_steps"]
