"""Модель среды и шаг симуляции (участник 1).

Клетка везде задаётся кортежем (row, col).
Функции ниже это интерфейс, которым пользуются агенты (участник 2)
и координация (участник 3). Менять имена и смысл только по договорённости.
"""


class EvacuationModel:
    """Модель эвакуации: сетка, выходы, поля, агенты и шаг симуляции."""

    def __init__(self, config):
        """Создать модель по словарю конфигурации (см. configs/base.yaml)."""
        self.config = config
        self.grid = None          # массив, 0 пол, 1 стена
        self.exits = {}           # {id выхода: список клеток}
        self.blocked = set()      # id заблокированных выходов
        self.static_fields = {}   # {id выхода: массив расстояний}
        self.trails = None        # поле следов
        self.step_count = 0
        self.messages_sent = 0
        # TODO (участник 1): загрузить карту, посчитать поля, расставить агентов

    # интерфейс для агентов

    def distance_to_exit(self, cell, exit_id):
        """Значение статического поля выхода exit_id в клетке."""
        raise NotImplementedError

    def trail(self, cell):
        """Значение поля следов в клетке."""
        raise NotImplementedError

    def is_free(self, cell):
        """True, если клетка не стена, не заблокированный выход и не занята."""
        raise NotImplementedError

    def neighbors(self, cell):
        """8 соседних клеток (соседство Мура) в пределах карты."""
        raise NotImplementedError

    def agents_in_radius(self, cell, radius):
        """Агенты на расстоянии не больше radius клеток."""
        raise NotImplementedError

    def visible_exits(self, cell, radius):
        """Выходы, которые видны из клетки в радиусе radius (сквозь стены не видно)."""
        raise NotImplementedError

    # интерфейс для координации (реализует участник 3)

    def send_message(self, sender, message, radius):
        """Доставить сообщение всем агентам в радиусе и учесть его в messages_sent."""
        raise NotImplementedError

    # шаг симуляции

    def step(self):
        """Один шаг: decide, choose_cell, конфликты, движение, следы, выход, метрики."""
        raise NotImplementedError

    def is_finished(self):
        """True, если все эвакуировались или достигнут max_steps."""
        raise NotImplementedError
