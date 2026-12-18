"""Модель среды и шаг симуляции (участник 1).

Клетка везде задаётся кортежем (row, col).
Функции ниже это интерфейс, которым пользуются агенты (участник 2)
и координация (участник 3). Менять имена и смысл только по договорённости.
"""

import math
from pathlib import Path

import numpy as np

from evacuation import fire
from evacuation.agents import Evacuee
from evacuation.fields import static_field, update_trails
from evacuation.floorplan import edit_exits, edit_walls, load_map, validate_map
from evacuation.guide import Guide
from evacuation.informer import Informer
from evacuation.messages import BLOCKED, CROWDED, RUMOR

MECHANISMS = ("baseline", "informers", "guides", "combined")   # combined: информаторы и проводники
WITH_INFORMERS = ("informers", "combined")
WITH_GUIDES = ("guides", "combined")

# свойства, которые model.add_agent ставит агенту, если их у него ещё нет
AGENT_DEFAULTS = {
    "start_step": 0,        # шаг, с которого агент начинает двигаться
    "is_panicker": False,
    "is_skeptic": False,
    "group_id": None,
    "smoke_dose": 0.0,
    "is_informer": False,   # True у проводника, который раньше был информатором
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path):
    """Найти файл по пути из конфига: от текущей папки, а если нет, от корня проекта."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


class EvacuationModel:
    """Модель эвакуации: сетка, выходы, поля, агенты и шаг симуляции."""

    def __init__(self, config, populate=True, walls=None, draw=None):
        """Создать модель по словарю конфигурации (см. configs/base.yaml).

        Args:
            config: словарь параметров.
            populate: расставить n_agents агентов сразу (False удобно для тестов).
            walls: правки стен со страницы, список (wall, клетки): wall=True — поставить,
                False — убрать. Применяются к карте до расстановки людей и информаторов.
            draw: те же правки плюс выходы, список (инструмент, клетки). Если список
                передан, walls не используется: важен порядок кликов.
        """
        self.config = config
        self.rng = np.random.default_rng(config.get("seed"))

        self.grid, self.exits = load_map(resolve_path(config["map"]))
        validate_map(self.grid, self.exits)
        self._apply_draw(draw, walls)
        # обратный словарь: клетка -> id выхода
        self.exit_of_cell = {cell: e for e, cells in self.exits.items() for cell in cells}

        self.static_fields = {e: static_field(self.grid, cells) for e, cells in self.exits.items()}
        self.trails = np.zeros(self.grid.shape)
        self.blocked = set()

        self.agents = []          # кто ещё в здании (люди и проводники)
        self.informers = []       # информаторы на постах; уходя, становятся проводниками
        self.evacuated = []       # кто вышел, с exit_time и exit_used
        self.victims = []         # жертвы, с victim_step и victim_reason
        self.occupied = {}        # клетка -> агент
        self.groups = {}          # id группы -> список агентов
        self.step_count = 0
        self.messages_sent = 0    # обращения информаторов к людям
        self.rumors_sent = 0      # пересказы слухов людьми
        self.lies_sent = 0        # пересказы, не совпавшие с реальным состоянием выхода
        self.radio_sent = 0       # сообщения информаторов друг другу по рации
        self.next_agent_id = 0

        # пожар и дым: сами огонь и дым считает fire.py
        self.fire = np.zeros(self.grid.shape, dtype=bool)
        self.smoke = np.zeros(self.grid.shape)
        self.smoke_sources = set()   # клетки, где дым идёт без огня
        self.fire_changed = False    # огонь изменился, статические поля надо пересчитать

        self._check_main_exit(config.get("main_exit"))

        self.mechanism = config.get("mechanism", "baseline")
        if self.mechanism not in MECHANISMS:
            known = ", ".join(MECHANISMS)
            raise ValueError(f"Неизвестный механизм {self.mechanism!r}, есть: {known}")

        # ещё не наступившие события из конфига
        self.pending_events = self._parse_block_events(config.get("block_exit"))
        self.fire_events = self._parse_cell_events(config.get("fire"), "fire")
        self.smoke_events = self._parse_cell_events(config.get("smoke_sources"), "smoke_sources")
        self.apply_events()
        fire.update_fields(self)
        if self.mechanism in WITH_INFORMERS:
            self.place_informers()
        if populate:
            self.populate()
            if self.mechanism in WITH_GUIDES:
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
        return list(events)

    def _parse_cell_events(self, value, name):
        """Привести fire или smoke_sources к списку {cell, at_step} и проверить клетки."""
        if not value:
            return []
        events = value if isinstance(value, list) else [value]
        for event in events:
            self._floor_cell(event["cell"], f"{name} из конфига")
        return list(events)

    def apply_events(self):
        """Выполнить события, время которых пришло (at_step <= текущего шага).

        События: закрыть выход (block_exit), поджечь клетку (fire), включить источник дыма
        (smoke_sources). Каждое событие срабатывает один раз. Иначе выход, открытый кнопкой
        на веб-странице, на следующем шаге снова закрылся бы событием из конфига.
        """
        due = [e for e in self.pending_events if e.get("at_step", 0) <= self.step_count]
        for event in due:
            self.blocked.add(event["exit"])
            self.pending_events.remove(event)
        for event in [e for e in self.fire_events if e.get("at_step", 0) <= self.step_count]:
            self.add_fire(event["cell"])
            self.fire_events.remove(event)
        for event in [e for e in self.smoke_events if e.get("at_step", 0) <= self.step_count]:
            self.add_smoke(event["cell"])
            self.smoke_events.remove(event)

    def populate(self):
        """Расставить n_agents людей и разыграть их свойства.

        Случайность разыгрывается проходами в постоянном порядке: сначала позиции всех людей,
        потом знание выходов, скорость, время реакции, паникёры, скептики, группы. Каждый
        проход тянет случайные числа всегда, даже если доля равна 0. Поэтому включение одной
        возможности (например, паникёров) не сдвигает позиции и скорости остальных людей,
        и серии экспериментов с одним seed сравниваются честно.

        Доля known_exits_share знает все выходы. Остальные знают только главный выход
        main_exit (обычно вход, через который пришли), а если он не задан, один случайный.
        """
        cfg = self.config
        n = cfg["n_agents"]
        floor = [
            (int(r), int(c)) for r, c in zip(*np.nonzero(self.grid == 0))
            if (int(r), int(c)) not in self.exit_of_cell and not self.fire[r, c]
        ]
        if n > len(floor):
            raise ValueError(f"Агентов ({n}) больше, чем свободных клеток пола ({len(floor)})")

        # 1. позиции
        cells = [floor[i] for i in self.rng.choice(len(floor), size=n, replace=False)]

        # 2. знание выходов
        exit_ids = sorted(self.exits)
        main_exit = cfg.get("main_exit")
        knows_all = self.rng.random(n) < cfg["known_exits_share"]
        random_exit = self.rng.integers(len(exit_ids), size=n)

        # 3. скорость
        speeds = self.rng.uniform(cfg.get("speed_min", 1.0), cfg.get("speed_max", 1.0), size=n)

        for i, cell in enumerate(cells):
            if knows_all[i]:
                known = exit_ids
            elif main_exit is not None:
                known = [main_exit]
            else:
                known = [exit_ids[random_exit[i]]]
            self.add_agent(Evacuee(self, cell, known, speed=float(speeds[i]), k_s=cfg["k_s"],
                                   k_d=cfg["k_d"], vision=cfg["vision"]))

        # 4. время реакции: секунды из [premove_min, premove_max] переводим в шаги
        seconds = self.rng.uniform(cfg["premove_min"], cfg["premove_max"], size=n)
        # 5, 6. паникёры и скептики
        panickers = self.rng.random(n) < cfg["share_panickers"]
        skeptics = self.rng.random(n) < cfg["share_skeptics"]
        for agent, sec, panicker, skeptic in zip(self.agents, seconds, panickers, skeptics):
            agent.start_step = round(sec / cfg["step_seconds"])
            agent.is_panicker = bool(panicker)
            agent.is_skeptic = bool(skeptic)

        # 7. группы
        self.make_groups()

    def make_groups(self):
        """Объединить долю share_in_groups людей в группы и поставить членов рядом.

        Размер группы случайный от group_size_min до group_size_max. Лидер группы остаётся на
        своём месте, остальных переставляем в ближайшие свободные клетки пола вокруг него.
        Лидер — тот, кто знает больше выходов (при равенстве меньший id). Группа трогается
        вместе: всем ставится время реакции лидера. Если в конце осталось меньше
        group_size_min людей, они остаются без группы.
        """
        cfg = self.config
        target = round(cfg["share_in_groups"] * len(self.agents))
        order = self.rng.permutation(len(self.agents))
        lo, hi = cfg["group_size_min"], cfg["group_size_max"]
        taken = 0
        while target - taken >= lo:
            size = min(int(self.rng.integers(lo, hi + 1)), target - taken)
            members = [self.agents[i] for i in order[taken:taken + size]]
            taken += size
            group_id = len(self.groups)
            leader = min(members, key=lambda a: (-len(a.known_exits), a.id))
            for agent, cell in zip([m for m in members if m is not leader],
                                   self._free_cells_near(leader.pos, size - 1)):
                del self.occupied[agent.pos]
                agent.pos = cell
                self.occupied[cell] = agent
            for agent in members:
                agent.group_id = group_id
                agent.start_step = leader.start_step
            self.groups[group_id] = members

    def _free_cells_near(self, start, k):
        """Ближайшие к start свободные клетки пола (не выходы), не больше k штук.

        Обход в ширину по полу через 8 соседей, так что клетки идут в порядке удаления.
        """
        found, seen, queue = [], {start}, [start]
        while queue and len(found) < k:
            cell = queue.pop(0)
            for nb in self.neighbors(cell):
                if nb in seen or self.grid[nb] == 1 or nb in self.exit_of_cell or self.fire[nb]:
                    continue
                seen.add(nb)
                queue.append(nb)
                if nb not in self.occupied:
                    found.append(nb)
        return found[:k]

    def place_informers(self):
        """Поставить информаторов в клетки из informer_positions.

        Информатор не занимает клетку (люди могут проходить через неё), но стоять он должен
        на полу, не в стене, не в выходе и не в огне.
        """
        positions = self.config.get("informer_positions") or []
        if not positions:
            raise ValueError("Для механизма informers нужен непустой список informer_positions")
        for raw in positions:
            pos = self._informer_cell(raw)
            informer = Informer(self, pos, self.config["message_radius"])
            informer.is_informer = True
            informer.smoke_dose = 0.0   # дым на посту копится так же, как у людей
            self.informers.append(informer)

    def _informer_cell(self, raw):
        """Проверить клетку для информатора: пол внутри карты, не выход и не огонь."""
        pos = (int(raw[0]), int(raw[1]))
        if not self.in_bounds(pos) or self.grid[pos] == 1:
            raise ValueError(f"Информатор в клетке {pos}: это не пол внутри карты")
        if pos in self.exit_of_cell:
            raise ValueError(f"Информатор в клетке {pos}: это клетка выхода")
        if self.fire[pos]:
            raise ValueError(f"Информатор в клетке {pos}: клетка горит")
        return pos

    def make_guides(self):
        """Сделать проводниками долю share_guides людей (не меньше одного).

        Проводник знает все выходы, остальные параметры берёт от человека, которого заменяет.
        Проводник обучен и трогается ровно через guide_start секунд; если он попал в группу,
        вся группа трогается вместе с ним.
        """
        cfg = self.config
        start = round(cfg["guide_start"] / cfg["step_seconds"])
        n = max(1, round(cfg["share_guides"] * len(self.agents)))
        exit_ids = sorted(self.exits)
        for i in self.rng.choice(len(self.agents), size=n, replace=False):
            old = self.agents[i]
            guide = Guide(self, old.pos, exit_ids, speed=old.speed, k_s=old.base_k_s,
                          k_d=old.base_k_d, vision=old.vision)
            guide.id = old.id   # проводник занимает место человека и его номер
            for name, value in AGENT_DEFAULTS.items():
                setattr(guide, name, value)   # не паникёр и не скептик, доза дыма 0
            guide.start_step = start   # проводник обучен: трогается через guide_start
            guide.group_id = old.group_id
            if old.group_id is not None:
                group = self.groups[old.group_id]
                group[group.index(old)] = guide
                for member in group:
                    member.start_step = start   # группа трогается вместе с проводником
            self.agents[i] = guide
            self.occupied[guide.pos] = guide

    def evacuate_informer(self, informer):
        """Информатор уходит с поста и становится проводником.

        Проводник встаёт в клетку информатора, а если она занята, в ближайшую свободную. Он
        знает все выходы, а закрытые, переполненные и опасные выходы берёт из знаний
        информатора, как и огонь, который информатор видел. Уходит сразу, скорость speed_max
        (информатор обучен), доза дыма переходит от информатора.

        Returns:
            нового проводника или None, если рядом нет ни одной свободной клетки (тогда
            информатор остаётся на посту и может попробовать уйти на следующем шаге).
        """
        cfg = self.config
        cell = informer.pos
        if not self.is_free(cell):
            near = self._free_cells_near(cell, 1)
            if not near:
                return None
            cell = near[0]
        guide = Guide(self, cell, sorted(self.exits), speed=cfg["speed_max"], k_s=cfg["k_s"],
                      k_d=cfg["k_d"], vision=cfg["vision"])
        self.add_agent(guide)
        guide.is_informer = True
        guide.informer_id = informer.id
        guide.smoke_dose = informer.smoke_dose
        for exit_id, status in informer.knowledge.items():
            if status == BLOCKED:
                guide.known_blocked.add(exit_id)
            elif status == CROWDED:
                guide.known_crowded.add(exit_id)
        # опасные выходы информатор помнит и тогда, когда главный статус выхода «закрыт»
        guide.known_dangerous |= informer.dangerous
        if informer.known_fire:
            guide.add_fire(set(informer.known_fire))
        guide.decide()   # цель нужна уже на этом шаге
        self.informers.remove(informer)
        return guide

    def add_agent(self, agent):
        """Добавить агента в модель, занять его клетку и выдать ему номер agent.id."""
        if agent.pos in self.occupied:
            raise ValueError(f"Клетка {agent.pos} уже занята")
        agent.id = self.next_agent_id
        self.next_agent_id += 1
        # свойства по умолчанию, их могут поменять populate и make_groups
        for name, value in AGENT_DEFAULTS.items():
            if not hasattr(agent, name):
                setattr(agent, name, value)
        self.agents.append(agent)
        self.occupied[agent.pos] = agent

    def _rebuild_occupied(self):
        """Пересобрать словарь занятых клеток по списку агентов."""
        self.occupied = {a.pos: a for a in self.agents}

    # интерфейс для агентов

    def distance_to_exit(self, cell, exit_id):
        """Значение статического поля выхода exit_id в клетке; inf, если до выхода не дойти."""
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
        """Соседние клетки (соседство Мура) в пределах карты.

        Из клетки пола диагональная клетка пола не отдаётся, если хотя бы одна из двух клеток
        по бокам от этого шага стена: срезать угол стены нельзя, как и в статическом поле.
        Иначе люди проходили бы сквозь стену, нарисованную наискосок. Клетки стен остаются
        в списке, так что стены вокруг клетки можно посчитать.
        """
        r, c = cell
        from_floor = self.in_bounds(cell) and self.grid[cell] == 0
        result = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nb = (r + dr, c + dc)
                if (dr, dc) == (0, 0) or not self.in_bounds(nb):
                    continue
                if (dr and dc and from_floor and self.grid[nb] == 0
                        and (self.grid[r, c + dc] == 1 or self.grid[r + dr, c] == 1)):
                    continue
                result.append(nb)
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

    def visible_fire(self, cell, radius=None):
        """Горящие клетки не дальше radius от cell, видные из неё без стен.

        Огонь яркий, его видно дальше, чем людей и выходы: если radius не задан, берётся
        fire_vision, сокращённый дымом в cell так же, как обзор человека
        (fire_vision · (1 − smoke_vision_drop · smoke)). Перебираем только горящие клетки
        в квадрате вокруг cell.

        Returns:
            список клеток (row, col), отсортированный по строкам и столбцам.
        """
        if radius is None:
            drop = self.config["smoke_vision_drop"]
            radius = self.config["fire_vision"] * (1 - drop * self.smoke_at(cell))
        r0, c0 = cell
        k = int(radius)
        top, left = max(r0 - k, 0), max(c0 - k, 0)
        window = self.fire[top:r0 + k + 1, left:c0 + k + 1]
        seen = []
        for dr, dc in np.argwhere(window):
            target = (int(top + dr), int(left + dc))
            if math.dist(cell, target) <= radius and self.line_of_sight(cell, target):
                seen.append(target)
        return seen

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
        его ни услышало: сообщение информатора — в messages_sent, слух (source="rumor") —
        в rumors_sent. Ложь отдельно считает rumors.maybe_lie в lies_sent.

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
        if message.source == RUMOR:
            self.rumors_sent += 1
        else:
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

    def move_informer(self, informer_id, cell):
        """Перенести информатора с номером informer_id в другую клетку (пол, не выход, не огонь).

        Ищем по informer.id, а не по месту в списке: информаторы уходят с постов, и места
        в списке сдвигаются.
        """
        for informer in self.informers:
            if informer.id == informer_id:
                informer.pos = self._informer_cell(cell)
                return
        ids = ", ".join(str(x.id) for x in self.informers) or "никого"
        raise ValueError(f"Нет информатора номер {informer_id} на посту, на постах: {ids}")

    def add_exit_cells(self, cells):
        """Поставить выход в клетках cells: пол, не стена, не информатор и не огонь.

        Клетка рядом с уже существующим выходом присоединяется к нему, отдельная —
        становится новым выходом. Если после правки до части пола нельзя дойти,
        правка не применяется.

        Returns:
            клетки, где появился выход.

        Raises:
            ValueError: если правка недопустима; карта тогда не меняется.
        """
        taken = {informer.pos for informer in self.informers}
        for raw in cells:
            cell = (int(raw[0]), int(raw[1]))
            if cell in taken:
                raise ValueError(f"Нельзя поставить выход на информатора: {cell}")
            if self.in_bounds(cell) and self.fire[cell]:
                raise ValueError(f"Нельзя поставить выход в огонь: клетка {cell}")
        exits, changed = edit_exits(self.grid, self.exits, cells, add=True)
        self._adopt_exits(exits)
        return changed

    def remove_exit_cells(self, cells):
        """Убрать выход в клетках cells. Клетки пола и стен пропускаются.

        Выход без клеток исчезает. Люди, которые шли к нему, выбирают выход заново.
        Если после правки карта не проходит проверку, правка не применяется.

        Returns:
            клетки, где выхода больше нет.

        Raises:
            ValueError: если правка недопустима; карта тогда не меняется.
        """
        exits, changed = edit_exits(self.grid, self.exits, cells, add=False)
        self._adopt_exits(exits)
        return changed

    def _apply_draw(self, draw, walls):
        """Применить клики страницы до расстановки людей. draw важнее старого списка стен."""
        if draw is None:
            edits = [("wall_add" if wall else "wall_remove", cells) for wall, cells in walls or ()]
        else:
            edits = list(draw)
        for kind, cells in edits:
            if kind == "wall_add":
                self.grid, _ = edit_walls(self.grid, self.exits, cells, True)
            elif kind == "wall_remove":
                self.grid, _ = edit_walls(self.grid, self.exits, cells, False)
            elif kind == "exit_add":
                self.exits, _ = edit_exits(self.grid, self.exits, cells, True)
            elif kind == "exit_remove":
                self.exits, _ = edit_exits(self.grid, self.exits, cells, False)
            else:
                raise ValueError(f"Неизвестная правка карты {kind!r}")

    def _check_main_exit(self, main_exit):
        """Ошибка, если в конфиге назван выход, которого на карте нет."""
        if main_exit is not None and main_exit not in self.exits:
            raise ValueError(f"В main_exit указан несуществующий выход {main_exit!r}")

    def _adopt_exits(self, exits):
        """Заменить список выходов и забыть у людей выходы, которых больше нет."""
        if not exits:
            return
        gone = set(self.exits) - set(exits)
        self.exits = exits
        self.exit_of_cell = {cell: exit_id for exit_id, group in exits.items() for cell in group}
        self.blocked &= set(exits)
        for exit_id in list(self.static_fields):
            if exit_id not in exits:
                del self.static_fields[exit_id]
        self.fire_changed = True
        fire.update_fields(self)
        for agent in self.agents:
            if agent.target_exit in gone:
                agent.target_exit = None
            agent.known_exits -= gone
            agent.known_blocked -= gone
            agent.known_crowded -= gone
            agent.known_dangerous -= gone
            agent.fire_exits -= gone

    def add_wall(self, cells):
        """Поставить стену в клетках cells во время прогона (например, отрезок со страницы).

        Стена ставится только на пол: не на выход, не на человека, проводника или информатора,
        не в огонь; где стена уже есть, клетка пропускается. Если после правки какой-то выход
        отрезан или часть пола недостижима (например, люди заперты в комнате), правка не
        применяется целиком.

        Returns:
            клетки, где появилась стена.

        Raises:
            ValueError: если правка недопустима; карта тогда не меняется.
        """
        cells = [(int(r), int(c)) for r, c in cells]
        taken = {agent.pos for agent in self.agents} | {i.pos for i in self.informers}
        for cell in cells:
            if not self.in_bounds(cell) or self.grid[cell] == 1:
                continue   # вне карты — ошибку даст edit_walls, стену пропускаем
            if cell in taken:
                raise ValueError(f"Нельзя поставить стену на человека или информатора: {cell}")
            if self.fire[cell]:
                raise ValueError(f"Нельзя поставить стену в огонь: клетка {cell}")
        grid, changed = edit_walls(self.grid, self.exits, cells, wall=True)
        self._set_grid(grid, changed)
        return changed

    def remove_wall(self, cells):
        """Убрать стену в клетках cells во время прогона; клетки пола пропускаются.

        Крайние клетки карты убрать нельзя. Если после правки появились клетки пола, от
        которых не дойти до выхода (например, убрана одна клетка внутри толстой стены),
        правка не применяется.

        Returns:
            клетки, где стены больше нет.

        Raises:
            ValueError: если правка недопустима; карта тогда не меняется.
        """
        grid, changed = edit_walls(self.grid, self.exits, cells, wall=False)
        self._set_grid(grid, changed)
        return changed

    def _set_grid(self, grid, changed):
        """Заменить карту после правки стен и пересчитать всё, что от неё зависит.

        В новых стенах обнуляются следы и дым, источники дыма там пропадают. Статические поля
        пересчитываются так же, как после изменения огня. Видимость (line_of_sight) и соседи
        считаются по self.grid каждый раз, их пересчитывать не надо.
        """
        if not changed:
            return
        self.grid = grid
        walls = grid == 1
        self.trails[walls] = 0.0
        self.smoke[walls] = 0.0
        self.smoke_sources = {cell for cell in self.smoke_sources if grid[cell] == 0}
        self.fire_changed = True
        fire.update_fields(self)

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
        """Один шаг: decide, choose_cell, конфликты, движение, следы, пожар, выход."""
        self.step_count += 1
        self.apply_events()
        fire.update_fields(self)   # огонь мог появиться от события или клика на странице
        self._rebuild_occupied()

        # паника на начало шага: заразная паника считается по ней, а не по уже обновлённой
        for agent in self.agents:
            agent.prev_panic = agent.panic

        for agent in list(self.agents):
            agent.decide()

        # информаторы рассылают сообщения до того, как люди выбирают клетку
        # информатор в горящей клетке замолкает; обходим копию, информатор может уйти с поста
        for informer in list(self.informers):
            if not self.fire[informer.pos]:
                informer.step()

        # все выбирают клетку одновременно, по состоянию на начало шага
        wishes = {}
        for agent in self.agents:
            # скорость с учётом дыма и группы
            if self.rng.random() >= agent.effective_speed():
                continue  # медленный агент пропускает такт
            cell = agent.choose_cell()
            if cell != agent.pos:
                wishes.setdefault(cell, []).append(agent)

        vacated = self._resolve_conflicts(wishes)
        self.trails = update_trails(self.trails, vacated, self.grid,
                                    self.config["trail_alpha"], self.config["trail_delta"])

        # пожар: огонь растёт, поля пересчитываются, дым растекается, люди становятся жертвами
        fire.spread_fire(self)
        fire.update_fields(self)
        fire.update_smoke(self)
        fire.hurt_people(self)

        self._remove_evacuated()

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
                if agent.group_id is not None:
                    self.groups[agent.group_id].remove(agent)
                self.evacuated.append(agent)

    def is_finished(self):
        """True, если в здании никого не осталось или достигнут max_steps.

        Никого — это ни людей и проводников (вышли или стали жертвами), ни информаторов на
        постах, которые умеют уходить (can_leave = True). Информатора без can_leave (например,
        тестового) модель не ждёт, иначе прогон с ним шёл бы до max_steps.
        """
        if self.step_count >= self.config["max_steps"]:
            return True
        if self.agents:
            return False
        return not any(getattr(i, "can_leave", False) for i in self.informers)
