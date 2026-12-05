"""Модель среды и шаг симуляции (участник 1).

Клетка везде задаётся кортежем (row, col).
Функции ниже это интерфейс, которым пользуются агенты (участник 2)
и координация (участник 3). Менять имена и смысл только по договорённости.
"""

import math
from pathlib import Path

import numpy as np

from evacuation.agents import Evacuee
from evacuation.fields import static_field, update_trails
from evacuation.floorplan import load_map, validate_map
from evacuation.guide import Guide
from evacuation.informer import Informer

MECHANISMS = ("baseline", "informers", "guides")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path):
    """Найти файл по пути из конфига: от текущей папки, а если нет, от корня проекта."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


class EvacuationModel:
    """Модель эвакуации: сетка, выходы, поля, агенты и шаг симуляции."""

    def __init__(self, config, populate=True):
        """Создать модель по словарю конфигурации (см. configs/base.yaml).

        Args:
            config: словарь параметров.
            populate: расставить n_agents агентов сразу (False удобно для тестов).
        """
        self.config = config
        self.rng = np.random.default_rng(config.get("seed"))

        self.grid, self.exits = load_map(resolve_path(config["map"]))
        validate_map(self.grid, self.exits)
        # обратный словарь: клетка -> id выхода
        self.exit_of_cell = {cell: e for e, cells in self.exits.items() for cell in cells}

        self.static_fields = {e: static_field(self.grid, cells) for e, cells in self.exits.items()}
        self.trails = np.zeros(self.grid.shape)
        self.blocked = set()

        self.agents = []          # кто ещё в здании (люди и проводники)
        self.informers = []       # информаторы стоят на месте и не эвакуируются
        self.evacuated = []       # кто вышел, с exit_time и exit_used
        self.victims = []         # пострадавшие, с victim_step и victim_reason
        self.occupied = {}        # клетка -> агент
        self.groups = {}          # id группы -> список агентов
        self.step_count = 0
        self.messages_sent = 0    # обращения информаторов к людям
        self.rumors_sent = 0      # пересказы слухов людьми
        self.lies_sent = 0        # пересказы, не совпавшие с реальным состоянием выхода
        self.next_agent_id = 0

        # пожар и дым: сами огонь и дым считает fire.py
        self.fire = np.zeros(self.grid.shape, dtype=bool)
        self.smoke = np.zeros(self.grid.shape)
        self.smoke_sources = set()   # клетки, где дым идёт без огня
        self.fire_changed = False    # огонь изменился, статические поля надо пересчитать

        main_exit = config.get("main_exit")
        if main_exit is not None and main_exit not in self.exits:
            raise ValueError(f"В main_exit указан несуществующий выход {main_exit!r}")

        self.mechanism = config.get("mechanism", "baseline")
        if self.mechanism not in MECHANISMS:
            known = ", ".join(MECHANISMS)
            raise ValueError(f"Неизвестный механизм {self.mechanism!r}, есть: {known}")

        self.block_events = self._parse_block_events(config.get("block_exit"))
        self.pending_events = list(self.block_events)   # ещё не наступившие события
        self.apply_events()
        if self.mechanism == "informers":
            self.place_informers()
        if populate:
            self.populate()
            if self.mechanism == "guides":
                self.make_guides()

    # подготовка

    def _parse_block_events(self, value):
        """Привести block_exit из конфига к списку {exit, at_step} и проверить id выходов."""
        if not value:
            return []
        events = value if isinstance(value, list) else [value]
        for event in events:
            if event["exit"] not in self.exits:
                raise ValueError(f"В block_exit указан несуществующий выход {event['exit']!r}")
        return events

    def apply_events(self):
        """Закрыть выходы, время которых пришло (at_step <= текущего шага).

        Каждое событие срабатывает один раз. Иначе выход, открытый кнопкой на веб-странице,
        на следующем шаге снова закрылся бы событием из конфига.
        """
        due = [e for e in self.pending_events if e.get("at_step", 0) <= self.step_count]
        for event in due:
            self.blocked.add(event["exit"])
            self.pending_events.remove(event)

    def populate(self):
        """Расставить n_agents агентов по случайным свободным клеткам пола.

        Доля known_exits_share знает все выходы. Остальные знают только главный выход
        main_exit (обычно вход, через который пришли), а если он не задан, один случайный.
        Скорость каждого агента случайная в диапазоне [speed_min, speed_max].
        """
        cfg = self.config
        n = cfg["n_agents"]
        floor = [
            (int(r), int(c)) for r, c in zip(*np.nonzero(self.grid == 0))
            if (int(r), int(c)) not in self.exit_of_cell
        ]
        if n > len(floor):
            raise ValueError(f"Агентов ({n}) больше, чем свободных клеток пола ({len(floor)})")

        exit_ids = sorted(self.exits)
        main_exit = cfg.get("main_exit")
        speed_min = cfg.get("speed_min", 1.0)
        speed_max = cfg.get("speed_max", 1.0)
        for i in self.rng.choice(len(floor), size=n, replace=False):
            if self.rng.random() < cfg["known_exits_share"]:
                known = exit_ids
            elif main_exit is not None:
                known = [main_exit]
            else:
                known = [exit_ids[self.rng.integers(len(exit_ids))]]
            speed = float(self.rng.uniform(speed_min, speed_max))
            self.add_agent(Evacuee(self, floor[i], known, speed=speed, k_s=cfg["k_s"],
                                   k_d=cfg["k_d"], vision=cfg["vision"]))

    def place_informers(self):
        """Поставить информаторов в клетки из informer_positions.

        Информатор не занимает клетку (люди могут проходить через неё), но стоять он должен
        на полу, не в стене и не в выходе.
        """
        positions = self.config.get("informer_positions") or []
        if not positions:
            raise ValueError("Для механизма informers нужен непустой список informer_positions")
        for raw in positions:
            pos = self._informer_cell(raw)
            self.informers.append(Informer(self, pos, self.config["message_radius"]))

    def _informer_cell(self, raw):
        """Проверить клетку для информатора: пол внутри карты, не выход и не огонь."""
        pos = (int(raw[0]), int(raw[1]))
        if (not self.in_bounds(pos) or self.grid[pos] == 1 or pos in self.exit_of_cell
                or self.fire[pos]):
            raise ValueError(f"Информатор в клетке {pos}: это не пол внутри карты")
        return pos

    def make_guides(self):
        """Сделать проводниками долю share_guides людей (не меньше одного).

        Проводник знает все выходы, остальные параметры берёт от человека, которого заменяет.
        """
        n = max(1, round(self.config["share_guides"] * len(self.agents)))
        exit_ids = sorted(self.exits)
        for i in self.rng.choice(len(self.agents), size=n, replace=False):
            old = self.agents[i]
            guide = Guide(self, old.pos, exit_ids, speed=old.speed, k_s=old.base_k_s,
                          k_d=old.base_k_d, vision=old.vision)
            guide.id = old.id   # проводник занимает место человека и его номер
            self.agents[i] = guide
            self.occupied[guide.pos] = guide

    def add_agent(self, agent):
        """Добавить агента в модель, занять его клетку и выдать ему номер agent.id."""
        if agent.pos in self.occupied:
            raise ValueError(f"Клетка {agent.pos} уже занята")
        agent.id = self.next_agent_id
        self.next_agent_id += 1
        self.agents.append(agent)
        self.occupied[agent.pos] = agent

    def _rebuild_occupied(self):
        """Пересобрать словарь занятых клеток по списку агентов."""
        self.occupied = {a.pos: a for a in self.agents}

    # интерфейс для агентов

    def distance_to_exit(self, cell, exit_id):
        """Значение статического поля выхода exit_id в клетке."""
        return float(self.static_fields[exit_id][cell])

    def trail(self, cell):
        """Значение поля следов в клетке."""
        return float(self.trails[cell])

    def in_bounds(self, cell):
        """True, если клетка внутри карты."""
        r, c = cell
        return 0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]

    def is_free(self, cell):
        """True, если клетка не стена, не заблокированный выход, не горит и не занята."""
        if not self.in_bounds(cell) or self.grid[cell] == 1 or self.fire[cell]:
            return False
        if self.exit_of_cell.get(cell) in self.blocked:
            return False
        return cell not in self.occupied

    def smoke_at(self, cell):
        """Сколько дыма в клетке, от 0 до 1."""
        return float(self.smoke[cell])

    def neighbors(self, cell):
        """8 соседних клеток (соседство Мура) в пределах карты."""
        r, c = cell
        result = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) != (0, 0) and self.in_bounds((r + dr, c + dc)):
                    result.append((r + dr, c + dc))
        return result

    def agents_in_radius(self, cell, radius):
        """Агенты на евклидовом расстоянии не больше radius клеток (включая стоящего в cell).

        Перебираем только клетки квадрата вокруг cell, а не всех агентов, так быстрее.
        """
        r0, c0 = cell
        k = int(radius)
        found = []
        for r in range(r0 - k, r0 + k + 1):
            for c in range(c0 - k, c0 + k + 1):
                agent = self.occupied.get((r, c))
                if agent is not None and math.dist(cell, (r, c)) <= radius:
                    found.append(agent)
        return found

    def visible_exits(self, cell, radius):
        """Выходы, которые видны из клетки в радиусе radius (сквозь стены не видно)."""
        visible = []
        for exit_id, cells in self.exits.items():
            for target in cells:
                if math.dist(cell, target) <= radius and self.line_of_sight(cell, target):
                    visible.append(exit_id)
                    break
        return visible

    def line_of_sight(self, a, b):
        """True, если на отрезке между клетками a и b нет стен."""
        steps = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
        for i in range(steps + 1):
            t = i / steps if steps else 0.0
            r = round(a[0] + (b[0] - a[0]) * t)
            c = round(a[1] + (b[1] - a[1]) * t)
            if self.grid[r, c] == 1:
                return False
        return True

    # интерфейс для координации (реализует участник 3)

    def send_message(self, sender, message, radius):
        """Доставить сообщение всем агентам в радиусе и учесть его в messages_sent.

        Сообщение слышат люди и проводники на евклидовом расстоянии не больше radius клеток
        от отправителя, если между ними нет стен (через стены не слышно). Сам отправитель
        сообщение не получает. Одна рассылка считается одним сообщением, сколько бы людей
        его ни услышало.

        Args:
            sender: отправитель (информатор или агент), нужен только его pos.
            message: messages.Message.
            radius: радиус рассылки, клеток.

        Returns:
            список агентов, которым доставлено сообщение.
        """
        recipients = [
            a for a in self.agents_in_radius(sender.pos, radius)
            if a is not sender and self.line_of_sight(sender.pos, a.pos)
        ]
        for agent in recipients:
            agent.receive(message)
        self.messages_sent += 1
        return recipients

    # управление во время прогона (кнопки и клики веб-страницы)

    def block_exit(self, exit_id):
        """Закрыть выход прямо сейчас."""
        self._check_exit(exit_id)
        self.blocked.add(exit_id)

    def open_exit(self, exit_id):
        """Открыть выход обратно. Выход, у которого горят все клетки, открыть нельзя."""
        self._check_exit(exit_id)
        if all(self.fire[cell] for cell in self.exits[exit_id]):
            raise ValueError(f"Выход {exit_id} горит, открыть его нельзя")
        self.blocked.discard(exit_id)

    def add_fire(self, cell):
        """Поджечь клетку пола. Что огонь делает дальше, считает fire.py."""
        cell = self._floor_cell(cell, "огонь")
        if not self.fire[cell]:
            self.fire[cell] = True
            self.fire_changed = True

    def add_smoke(self, cell):
        """Поставить в клетке пола источник дыма без огня."""
        self.smoke_sources.add(self._floor_cell(cell, "источник дыма"))

    def move_informer(self, i, cell):
        """Перенести информатора номер i в другую клетку (пол, не выход, не огонь)."""
        if not 0 <= i < len(self.informers):
            raise ValueError(f"Нет информатора номер {i}, всего их {len(self.informers)}")
        self.informers[i].pos = self._informer_cell(cell)

    def _check_exit(self, exit_id):
        """Ошибка, если такого выхода на карте нет."""
        if exit_id not in self.exits:
            raise ValueError(f"Нет выхода {exit_id!r}, есть: {', '.join(sorted(self.exits))}")

    def _floor_cell(self, cell, what):
        """Привести клетку к кортежу и проверить, что это пол внутри карты."""
        cell = (int(cell[0]), int(cell[1]))
        if not self.in_bounds(cell) or self.grid[cell] == 1:
            raise ValueError(f"Нельзя поставить {what} в клетку {cell}: это не пол внутри карты")
        return cell

    # шаг симуляции

    def step(self):
        """Один шаг: decide, choose_cell, конфликты, движение, следы, выход."""
        self.step_count += 1
        self.apply_events()
        self._rebuild_occupied()

        # паника на начало шага: заразная паника считается по ней, а не по уже обновлённой
        for agent in self.agents:
            agent.prev_panic = agent.panic

        for agent in list(self.agents):
            agent.decide()

        # информаторы рассылают сообщения до того, как люди выбирают клетку
        for informer in self.informers:
            informer.step()

        # все выбирают клетку одновременно, по состоянию на начало шага
        wishes = {}
        for agent in self.agents:
            if self.rng.random() >= self._speed(agent):
                continue  # медленный агент пропускает такт
            cell = agent.choose_cell()
            if cell != agent.pos:
                wishes.setdefault(cell, []).append(agent)

        vacated = self._resolve_conflicts(wishes)
        self.trails = update_trails(self.trails, vacated, self.grid,
                                    self.config["trail_alpha"], self.config["trail_delta"])
        self._remove_evacuated()

    @staticmethod
    def _speed(agent):
        """Текущая скорость агента: effective_speed() с учётом дыма и группы, если он есть.

        Пока агенты не умеют effective_speed(), берём обычную speed.
        """
        effective = getattr(agent, "effective_speed", None)
        return effective() if effective is not None else agent.speed

    def _resolve_conflicts(self, wishes):
        """Передвинуть агентов; при споре за клетку с вероятностью mu не идёт никто.

        Returns:
            список клеток, которые агенты покинули на этом шаге.
        """
        vacated = []
        for cell, group in wishes.items():
            if len(group) > 1 and self.rng.random() < self.config["mu"]:
                continue
            winner = group[self.rng.integers(len(group))]
            del self.occupied[winner.pos]
            vacated.append(winner.pos)
            winner.pos = cell
            self.occupied[cell] = winner
        return vacated

    def _remove_evacuated(self):
        """Убрать агентов, стоящих на клетке открытого выхода."""
        for agent in list(self.agents):
            exit_id = self.exit_of_cell.get(agent.pos)
            if exit_id is not None and exit_id not in self.blocked:
                agent.exit_time = self.step_count
                agent.exit_used = exit_id
                self.agents.remove(agent)
                del self.occupied[agent.pos]
                self.evacuated.append(agent)

    def is_finished(self):
        """True, если все эвакуировались или достигнут max_steps."""
        return not self.agents or self.step_count >= self.config["max_steps"]
