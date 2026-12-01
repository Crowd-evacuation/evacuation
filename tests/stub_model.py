"""Заглушка модели для тестов агентов, пока нет model.py."""

import math
from pathlib import Path

import numpy as np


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
        self.blocked = set()
        self.agents = []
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
