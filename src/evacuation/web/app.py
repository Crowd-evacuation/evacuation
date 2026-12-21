"""Интерактивная веб-страница (участник 1): каркас, режим подготовки и режим прогона.

Запуск: python -m evacuation.web [--config configs/frkt.yaml] [--port 8050]

Модель живёт на сервере в одном экземпляре (страницей пользуется один человек). Всё состояние
страницы хранит класс Session: он не зависит от Dash, поэтому его можно проверять тестами без
браузера. Dash подключается только в create_app.

Режим подготовки: конфиг-основа, основные поля, расстановка кликом (информатор, закрыть /
открыть выход, огонь, дым, поставить / убрать стену), расширенные настройки
(ADVANCED_SECTIONS), проверка значений, сохранение в configs/custom/ и запуск. Механизм
страница выбирает сама (choose_mechanism).
Режим прогона: пауза, шаг, скорость, «Заново», что отобразить на карте и действия по клику
(информация о человеке, выход, огонь, дым, перенос информатора, поставить / убрать стену).
Ошибки показываются красной плашкой рядом с местом клика, других сообщений нет.

Стена ставится и убирается отрезком в два клика: первый клик — начало, второй — конец.
Правки стен из подготовки хранит Session.walls и передаёт модели при каждом запуске; в файл
они не сохраняются.

В режиме прогона полосу с числами рисует panels.py (участник 3), карточку человека —
inspector.py (участник 2); в режиме подготовки полоса показывает расстановку.
"""

import argparse
import os
import re
import threading
import webbrowser
from pathlib import Path

import yaml

from evacuation import plan_photo
from evacuation.agents import Evacuee
from evacuation.config import load_config
from evacuation.metrics import MetricsRecorder
from evacuation.model import (
    PROJECT_ROOT,
    WITH_GUIDES,
    WITH_INFORMERS,
    EvacuationModel,
    resolve_path,
)
from evacuation.web import map as webmap

DEFAULT_CONFIG = "configs/frkt.yaml"
BASE_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"
CUSTOM_DIR = PROJECT_ROOT / "configs" / "custom"

# основные поля режима подготовки: ключ конфига и подпись
BASIC_FIELDS = {
    "n_agents": "Число людей",
    "share_guides": "Доля проводников",
    "share_panickers": "Доля паникёров",
    "known_exits_share": "Доля знающих все выходы",
}
# расстановка кликом; в конфиге это списки
PLACEMENT_KEYS = ("informer_positions", "block_exit", "fire", "smoke_sources")
# ключи, которых нет в расширенных настройках: карта задаётся конфигом-основой
# механизм и разбор фото страница выбирает сама
ADVANCED_SKIP = {"map", "mechanism", "photo_engine"}
PHOTO_ENGINES = (
    ("classic", "Обычный разбор"),
    ("net", "Нейросеть"),
    ("auto", "Авто: сеть, если есть веса"),
)
PHOTO_ENGINE_IDS = {key for key, _ in PHOTO_ENGINES}

SETUP_TOOLS = {"informer": "информатор", "exit": "закрыть / открыть выход",
               "exit_add": "поставить выход", "exit_remove": "убрать выход",
               "fire": "огонь", "smoke": "дым", "wall_add": "поставить стену",
               "wall_remove": "убрать стену"}
RUN_TOOLS = {"inspect": "посмотреть информацию о человеке", "exit": "закрыть / открыть выход",
             "exit_add": "поставить выход", "exit_remove": "убрать выход",
             "fire": "поджечь клетку", "smoke": "пустить дым",
             "informer": "переставить информатора", "wall_add": "поставить стену",
             "wall_remove": "убрать стену"}
WALL_TOOLS = ("wall_add", "wall_remove")
EXIT_TOOLS = ("exit_add", "exit_remove")
STROKE_TOOLS = WALL_TOOLS + EXIT_TOOLS
SPEEDS = (1, 2, 5)     # шагов модели за кадр страницы

# проверка значений перед запуском и сохранением
UNIT_KEYS = {   # доли, вероятности, уровни и множители: от 0 до 1
    "share_guides", "known_exits_share", "share_skeptics", "share_panickers", "share_in_groups",
    "speed_min", "speed_max", "mu", "trail_alpha", "trail_delta", "panic_rise", "panic_decay",
    "panic_blocked_jump", "panic_ks_drop", "premove_factor_informer", "premove_factor_guide",
    "premove_factor_social", "premove_factor_smoke", "premove_smoke_level", "panic_contagion",
    "panic_level", "fire_spread_prob", "smoke_emission", "smoke_alpha", "smoke_delta",
    "smoke_vision_drop", "smoke_speed_drop", "smoke_panic_rise", "trust_informer",
    "trust_rumor", "trust_group", "skeptic_trust", "belief_decay", "panic_lie_threshold",
    "informer_smoke_level", "exit_smoke_level", "panic_ignore_fire",
}
COUNT_KEYS = {   # целые, не меньше 0: радиусы в клетках и счётчики
    "seed", "vision", "message_radius", "guide_follow_radius", "panic_crowd_radius",
    "panic_crowd_limit", "premove_social", "premove_notice_radius", "rumor_repeats",
    "talk_radius", "group_max_dist", "informer_danger_radius", "fire_vision", "fire_exit_radius",
    "fire_danger_radius",
}
MIN_INT = {"n_agents": 1, "max_steps": 1, "group_size_min": 2, "group_size_max": 2}
POSITIVE_KEYS = {"step_seconds", "smoke_dose_limit", "speed_max"}   # строго больше 0
ORDERED = [("speed_min", "speed_max"), ("premove_min", "premove_max"),
           ("group_size_min", "group_size_max")]
MAX_SPEED = 50


# конфиги и поля

def list_configs(root=PROJECT_ROOT):
    """Все конфиги configs/**/*.yaml, пути от корня проекта через «/»."""
    return sorted(p.relative_to(root).as_posix() for p in root.glob("configs/**/*.yaml"))


def is_scalar(value):
    """True для значений, которые можно править одним полем ввода (число, строка, да/нет)."""
    return value is None or isinstance(value, (bool, int, float, str))


# разделы «Расширенных настроек»: заголовок и поля (ключ, подпись, пояснение под подписью)
ADVANCED_SECTIONS = [
    ("Общее", [
        ("seed", "Seed",
         "Начальное число генератора случайностей. Одинаковый seed – одинаковый прогон."),
        ("main_exit", "Выход, который знают все",
         "Буква выхода. Пусто – случайный."),
        ("max_steps", "Предел прогона, шагов",
         "Прогон останавливается, даже если вышли не все."),
        ("step_seconds", "Длительность шага, с",
         "За шаг человек проходит одну клетку 0,4 м, поэтому 0,3 с – это 1,33 м/с."),
    ]),
    ("Люди", [
        ("speed_min", "Минимальная скорость (0–1)",
         ("Вероятность шагнуть за шаг: 1 – каждый шаг. "
          "Каждому скорость разыгрывается между минимумом и максимумом.")),
        ("speed_max", "Максимальная скорость (0–1)",
         "Вероятность шагнуть за шаг."),
        ("vision", "Обзор, клеток",
         "Как далеко человек видит выходы, людей и дым. Сквозь стены не видит."),
        ("explore_visited", "Нежелание возвращаться",
         ("Когда человек ищет выход, клетка, где он уже был, хуже на это число за каждое "
          "посещение. Больше – быстрее обходит этаж.")),
    ]),
    ("Движение толпы", [
        ("k_s", "Тяга к выходу",
         "Насколько человек идёт кратчайшим путём к своему выходу. 0 – путь не важен."),
        ("k_d", "Стадность",
         "Насколько человек идёт по следам других. 0 – следы не важны."),
        ("mu", "Трение в споре за клетку (0–1)",
         ("Когда двое хотят в одну клетку, с этой вероятностью не шагает никто, иначе "
          "проходит один случайный.")),
        ("trail_alpha", "Растекание следов (0–1)",
         "Какая доля следа за шаг расходится на соседние клетки."),
        ("trail_delta", "Затухание следов (0–1)",
         "Какая доля следа исчезает за шаг. Больше – следы короче."),
    ]),
    ("Время реакции", [
        ("premove_min", "Минимальное ожидание, с",
         ("Время от тревоги до начала движения каждому разыгрывается между минимумом и "
          "максимумом.")),
        ("premove_max", "Максимальное ожидание, с", ""),
        ("guide_start", "Проводники трогаются через, с",
         "Проводники обучены: трогаются ровно через это время, сигналы на них не действуют."),
        ("premove_min_reaction", "Наименьшее ожидание после сигналов, с",
         "Сигналы ниже сокращают ожидание, но не меньше этого."),
        ("premove_factor_informer", "Сообщение информатора (0–1)",
         ("Оставшееся ожидание умножается на это число за каждое новое сообщение "
          "информатора. 0,2 – остаётся пятая часть, 1 – не влияет.")),
        ("premove_factor_guide", "Проводник рядом (0–1)",
         "Множитель оставшегося ожидания за каждый шаг, пока виден проводник."),
        ("premove_factor_social", "Идущие люди (0–1)",
         "Множитель оставшегося ожидания за каждый шаг, пока видно достаточно идущих людей."),
        ("premove_social", "Сколько идущих людей нужно увидеть, человек", ""),
        ("premove_notice_radius", "В каком радиусе замечают идущих, клеток", ""),
        ("premove_factor_smoke", "Виден дым (0–1)",
         "Множитель оставшегося ожидания за каждый шаг, пока в обзоре есть заметный дым."),
        ("premove_smoke_level", "Заметный дым (0–1)",
         "С какой густоты дым в клетке человек его замечает. Густота от 0 (нет) до 1."),
    ]),
    ("Паника", [
        ("panic_crowd_radius", "Радиус толпы, клеток",
         "В каком радиусе считаются соседи для паники."),
        ("panic_crowd_limit", "Толпа от, человек",
         "Если соседей в радиусе толпы не меньше этого, паника растёт."),
        ("panic_rise", "Рост паники в толпе (0–1)",
         "На сколько растёт паника за шаг в толпе. Паника от 0 (спокоен) до 1."),
        ("panic_decay", "Спад паники без толпы (0–1)",
         "На сколько падает паника за шаг вне толпы."),
        ("panic_blocked_jump", "Скачок паники при закрытом выходе (0–1)",
         "На сколько сразу растёт паника, когда человек узнаёт, что его выход закрыт."),
        ("panic_ks_drop", "Паника ослабляет тягу к выходу (0–1)",
         "При панике 1 тяга к выходу умножается на (1 − это число)."),
        ("panic_kd_gain", "Паника усиливает стадность",
         "При панике 1 стадность умножается на (1 + это число)."),
        ("panic_contagion", "Заразность паники (0–1)",
         "Какую долю разницы с паникой соседей человек перенимает за шаг. 0 – не заразна."),
        ("panic_level", "Паникующий от (0–1)",
         "С какого уровня паники человек считается паникующим (для подсчётов)."),
    ]),
    ("Пожар и дым", [
        ("fire_spread_prob", "Распространение огня (0–1)",
         "Вероятность за шаг, что горящая клетка подожжёт соседнюю клетку пола."),
        ("smoke_emission", "Дым от очага (0–1)",
         "Сколько дыма за шаг добавляет горящая клетка или источник. Густота от 0 до 1."),
        ("smoke_alpha", "Растекание дыма (0–1)",
         "Какая доля дыма клетки за шаг уходит в соседние клетки пола."),
        ("smoke_delta", "Рассеивание дыма (0–1)",
         "Какая доля дыма исчезает за шаг."),
        ("smoke_vision_drop", "Дым снижает обзор (0–1)",
         "Обзор умножается на (1 − это число × густота дыма)."),
        ("smoke_speed_drop", "Дым снижает скорость (0–1)",
         "Скорость умножается на (1 − это число × густота дыма)."),
        ("smoke_panic_rise", "Дым повышает панику (0–1)",
         "Паника растёт за шаг на это число × густота дыма."),
        ("k_smoke", "Обход дыма",
         "Насколько человек избегает дымных клеток."),
        ("smoke_dose_limit", "Смертельная доза дыма",
         ("Сумма густоты дыма по шагам, после которой человек становится жертвой. 30 – это "
          "30 шагов (9 с) в самом густом дыму или 100 шагов (30 с) при густоте 0,3.")),
    ]),
    ("Сообщения и доверие", [
        ("message_radius", "Голос информатора, клеток",
         "На каком расстоянии люди слышат информатора, если между ними нет стен."),
        ("guide_follow_radius", "Проводника замечают, клеток",
         "На каком расстоянии люди замечают проводника и идут за ним."),
        ("trust_informer", "Доверие информатору (0–1)",
         "Вес сообщения информатора, когда человек решает, закрыт ли выход."),
        ("trust_rumor", "Доверие слуху (0–1)",
         ("Вес слуха. Два слуха перевешивают одно сообщение информатора, если "
          "2 × доверие слуху больше доверия информатору.")),
        ("trust_group", "Доверие своей группе (0–1)", "Вес новостей от своей группы."),
        ("share_skeptics", "Доля скептиков (0–1)",
         ("Скептики верят только своим глазам и группе: не верят информаторам и слухам и "
          "не идут за проводниками.")),
        ("skeptic_trust", "Доверие скептика (0–1)",
         ("Множитель доверия скептика к информаторам и слухам. 0 – не верит совсем, "
          "0,3 – прислушивается.")),
        ("belief_decay", "Забывание новостей о выходах (0–1)",
         ("Какая доля уверенности в услышанном пропадает за шаг. 0 – не забывается. "
          "Увиденное своими глазами не забывается.")),
    ]),
    ("Слухи и ложь", [
        ("rumor_repeats", "Пересказов одной новости",
         "Сколько раз человек пересказывает соседям новость о выходе. 0 – слухов нет."),
        ("rumor_cooldown", "Пауза между пересказами, с", ""),
        ("talk_radius", "Радиус разговора, клеток",
         "На каком расстоянии слух доходит до соседа, если между ними нет стен."),
        ("panic_lie_threshold", "С какого уровня паники паникёр начинает врать (0–1)",
         ("Паникёр врёт о выходах, пока его паника не ниже этого. Ложь идёт как слух, "
          "поэтому нужны пересказы больше 0.")),
    ]),
    ("Группы", [
        ("share_in_groups", "Доля людей в группах (0–1)", ""),
        ("group_size_min", "Минимальный размер группы, человек", ""),
        ("group_size_max", "Максимальный размер группы, человек", ""),
        ("group_max_dist", "Отставший дальше, клеток",
         "Если член группы дальше этого от её центра, остальные его ждут."),
        ("group_max_wait", "Сколько ждать отставших, с", "Дольше не ждут и идут сами."),
        ("k_group", "Притяжение к своей группе",
         "Насколько человек держится рядом со своими. 0 – не держится."),
    ]),
    ("Информаторы при пожаре", [
        ("informer_danger_radius", "Отступает от огня, клеток",
         "Если огонь ближе этого, информатор отходит от огня, но продолжает работать."),
        ("informer_smoke_level", "Отступает от дыма (0–1)",
         "Если дым в его клетке гуще этого, информатор отходит."),
        ("informer_empty_wait", "Доклад «пусто» через, с",
         ("Сколько секунд рядом никого не должно быть, чтобы информатор доложил по рации "
          "«у меня пусто». Когда доложат все, информаторы уходят.")),
    ]),
    ("Реакция на огонь", [
        ("fire_vision", "Огонь видно на, клеток",
         "Огонь видно дальше, чем людей и выходы. Дым сокращает это расстояние."),
        ("fire_exit_radius", "Огонь у выхода ближе, клеток",
         "Если увиденный огонь не дальше этого от выхода, выход считается опасным."),
        ("exit_smoke_level", "Дым у выхода гуще (0–1)",
         "Если в клетке выхода дым не меньше этого, выход считается опасным."),
        ("fire_danger_radius", "Отходит от огня ближе, клеток",
         "Если огонь ближе этого, человек отходит от него."),
        ("k_fire", "Сила отхода от огня",
         "Насколько человек избегает огня рядом. 0 – не избегает."),
        ("panic_ignore_fire", "С какой паники не разбирает опасность (0–1)",
         "Человек с такой паникой идёт к ближайшему выходу, даже если там огонь."),
    ]),
]
ADVANCED_LABELS = {key: label for _, fields in ADVANCED_SECTIONS for key, label, _ in fields}
ADVANCED_HINTS = {key: hint for _, fields in ADVANCED_SECTIONS for key, _, hint in fields}


def advanced_groups(path=BASE_CONFIG):
    """Разделы «Расширенных настроек»: [(заголовок, [ключи])] по ADVANCED_SECTIONS.

    Берутся только ключи из base.yaml с одним значением. Ключ, которого нет в
    ADVANCED_SECTIONS (например, новый), попадает в раздел «Прочее», чтобы его тоже можно
    было поменять со страницы. Основные поля, расстановка кликом и ADVANCED_SKIP сюда не
    попадают.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    def editable(key):
        return (key in data and is_scalar(data[key]) and key not in BASIC_FIELDS
                and key not in PLACEMENT_KEYS and key not in ADVANCED_SKIP)

    groups = []
    for title, fields in ADVANCED_SECTIONS:
        keys = [key for key, *_ in fields if editable(key)]
        if keys:
            groups.append((title, keys))
    other = [key for key in data if editable(key) and key not in ADVANCED_LABELS]
    if other:
        groups.append(("Прочее", other))
    return groups


def is_number(value):
    """True для числа (bool числом не считаем)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def label_of(key):
    """Как поле подписано на странице: русская подпись или сам ключ."""
    return BASIC_FIELDS.get(key) or ADVANCED_LABELS.get(key, key)


def validate_config(config, base=None):
    """Проверить значения конфига; вернуть список ошибок (пустой, если всё верно).

    Доли и вероятности должны быть от 0 до 1, радиусы и счётчики — целыми не меньше 0,
    число людей и max_steps — целыми не меньше 1, остальные числа — не меньше 0.
    Число проверяется у тех ключей, у которых в base (по умолчанию configs/base.yaml)
    значение числовое. photo_engine должен быть classic, net или auto.
    """
    if base is None:
        base = load_config(BASE_CONFIG)
    errors = []
    for key, default in base.items():
        if not is_number(default) or key not in config:
            continue
        value = config[key]
        name = label_of(key)
        if not is_number(value):
            errors.append(f"{name}: нужно число, сейчас «{format_value(value)}»")
            continue
        must_be_int = key in COUNT_KEYS or key in MIN_INT
        if must_be_int and value != int(value):
            errors.append(f"{name}: нужно целое число, сейчас {value}")
        elif key in MIN_INT and value < MIN_INT[key]:
            errors.append(f"{name}: не меньше {MIN_INT[key]}, сейчас {value}")
        elif key in UNIT_KEYS and not 0 <= value <= 1:
            errors.append(f"{name}: от 0 до 1, сейчас {value}")
        elif key in POSITIVE_KEYS and value <= 0:
            errors.append(f"{name}: больше 0, сейчас {value}")
        elif value < 0:
            errors.append(f"{name}: не меньше 0, сейчас {value}")
    for low, high in ORDERED:
        a, b = config.get(low), config.get(high)
        if is_number(a) and is_number(b) and a > b:
            errors.append(f"«{label_of(low)}» больше, чем «{label_of(high)}» ({a} > {b})")
    engine = config.get("photo_engine", "classic")
    if engine not in PHOTO_ENGINE_IDS:
        errors.append(
            f"Разбор фото плана: classic, net или auto, сейчас «{format_value(engine)}»"
        )
    return errors


def format_value(value):
    """Значение конфига в текст поля ввода (как в YAML: true, 0.5; пусто для null)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def parse_value(text):
    """Текст поля ввода в значение (как в YAML); непонятный текст остаётся строкой."""
    if text is None or not str(text).strip():
        return None
    try:
        return yaml.safe_load(str(text))
    except yaml.YAMLError:
        return str(text)


def as_list(value):
    """block_exit, fire, smoke_sources из конфига к списку событий (копии словарей)."""
    if not value:
        return []
    events = value if isinstance(value, list) else [value]
    return [dict(event) for event in events]


def placements_from(config):
    """Расстановка из конфига: информаторы, закрытые выходы, огонь и дым списками."""
    return {
        "informer_positions": [list(cell) for cell in config.get("informer_positions") or []],
        "block_exit": as_list(config.get("block_exit")),
        "fire": as_list(config.get("fire")),
        "smoke_sources": as_list(config.get("smoke_sources")),
    }


# состояние страницы

def exit_near(model, cell, radius=2):
    """Выход в клетке cell или ближайший к ней в пределах radius клеток; None, если нет.

    Выход бывает шириной в одну клетку, а рядом с ним стоят люди и информаторы: клик
    легко попадает в соседнюю клетку. Поэтому для закрытия выхода хватает клика рядом.
    """
    if cell in model.exit_of_cell:
        return model.exit_of_cell[cell]
    r, c = cell
    best = None
    for exit_cell, exit_id in model.exit_of_cell.items():
        dist = max(abs(exit_cell[0] - r), abs(exit_cell[1] - c))
        if dist <= radius and (best is None or dist < best[0]):
            best = (dist, exit_id)
    return best[1] if best else None


def line_cells(a, b):
    """Клетки отрезка от a до b включительно, по тому же правилу, что line_of_sight.

    Наклонный отрезок идёт ступеньками по диагонали; сквозь такую стену не пройти, потому что
    срезать угол стены нельзя (model.neighbors).
    """
    steps = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
    cells = []
    for i in range(steps + 1):
        t = i / steps if steps else 0.0
        cell = (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t))
        if cell not in cells:
            cells.append(cell)
    return cells


def choose_mechanism(config):
    """Механизм по тому, что задано на странице.

    Информаторы на карте и доля проводников больше 0 — combined, только информаторы —
    informers, только проводники — guides, ни того ни другого — baseline.
    """
    informers = bool(config.get("informer_positions"))
    guides = is_number(config.get("share_guides")) and config["share_guides"] > 0
    if informers and guides:
        return "combined"
    if informers:
        return "informers"
    return "guides" if guides else "baseline"


class Session:
    """Всё, что помнит страница: конфиг, расстановка, модель, режим и выбранные кнопки.

    Attributes:
        mode: "setup" (подготовка) или "run" (прогон).
        base_path: конфиг-основа, путь от корня проекта.
        overrides: ключи, изменённые на странице относительно основы.
        placements: расстановка кликом (см. placements_from).
        walls: правки стен из подготовки, список (wall, клетки): True — поставить, False —
            убрать. Нужен старым проверкам; при запуске играет общий список draw.
        draw: правки стен и выходов по порядку кликов, список (инструмент, клетки).
        wall_start: начало отрезка после первого клика, (инструмент, клетка), или None.
        preview: модель без людей, только план этажа, для карты в режиме подготовки.
        model, recorder: модель прогона и её журнал метрик.
        running: идёт ли прогон (False — пауза или прогон закончен).
        message, error: текст последней ошибки и признак, что её надо показать.
    """

    def __init__(self, config_path=DEFAULT_CONFIG):
        self.speed = 1
        self.layer = "none"
        self.load_base(config_path)

    def load_base(self, path):
        """Взять конфиг path как основу, сбросить правки и вернуться в режим подготовки."""
        base_config = load_config(resolve_path(path))   # сначала загрузить: вдруг ошибка
        self.base_path = path
        self.base_config = base_config
        self.overrides = {}
        self.placements = placements_from(self.base_config)
        self.walls = []   # новая основа — может быть другая карта, правки стен сбрасываются
        self.draw = []
        self.wall_start = None
        # расставить то, что подразумевает механизм основы: у серий все информаторы и доля
        # проводников наследуются от frkt.yaml, но baseline их не использует
        mechanism = self.base_config.get("mechanism", "baseline")
        if mechanism not in WITH_INFORMERS:
            self.placements["informer_positions"] = []
        if mechanism not in WITH_GUIDES and self.base_config.get("share_guides"):
            self.overrides["share_guides"] = 0.0
        self.mode = "setup"
        self.drawer_open = False   # настройки под картой открываются кнопкой
        self.model = None
        self.recorder = None
        self.running = False
        self.selected_id = None
        self.moving_informer = None
        self.message, self.error = None, False
        self.saved = False   # кнопка сохранения на время показывает «✓ Сохранено»
        self.saving = False  # открыто ли окошко с именем файла
        self.click_at = None  # клетка последнего клика, рядом с ней показывается ошибка
        self.preview = self._make_preview()

    def config(self):
        """Итоговый конфиг: основа, правки со страницы, расстановка и механизм."""
        config = dict(self.base_config)
        config.update(self.overrides)
        config["informer_positions"] = [list(c) for c in self.placements["informer_positions"]]
        for key in ("block_exit", "fire"):
            config[key] = [dict(e) for e in self.placements[key]] or None
        config["smoke_sources"] = [dict(e) for e in self.placements["smoke_sources"]]
        config["mechanism"] = choose_mechanism(config)
        return config

    def _make_preview(self):
        """Модель без людей и без событий: нужна только карта, чтобы её нарисовать."""
        config = self.config()
        config.update(mechanism="baseline", block_exit=None, fire=None, smoke_sources=[])
        try:
            return EvacuationModel(config, populate=False, draw=self.draw)
        except (ValueError, KeyError, TypeError, OSError) as err:
            self._fail(f"Не удалось открыть карту: {err}")
            return None

    def clear_flash(self):
        """Спрятать ошибку и «✓ Сохранено» (по таймеру или при следующем действии)."""
        self.message, self.error, self.saved = None, False, False

    def default_name(self):
        """Имя файла по умолчанию: <основа>_custom."""
        return f"{Path(self.base_path).stem}_custom"

    def _check(self):
        """Проверить значения перед запуском или сохранением; ошибки показать на странице."""
        errors = validate_config(self.config())
        if errors:
            more = f" и ещё {len(errors) - 3}" if len(errors) > 3 else ""
            self._fail("Неверные значения. " + "; ".join(errors[:3]) + more)
        return not errors

    def _fail(self, text):
        self.message, self.error = text, True

    def apply_form(self, values):
        """Запомнить значения полей; в overrides остаются те, что отличаются от основы.

        Целые ключи (число людей, радиусы, счётчики) из поля ввода приходят как 100.0,
        их приводим к int.
        """
        clean = {}
        for key, value in values.items():
            whole = key in COUNT_KEYS or key in MIN_INT
            if whole and isinstance(value, float) and value.is_integer():
                value = int(value)
            clean[key] = value
        # карту с фото в форме не поменять; main_exit трогаем, только если его правят руками
        sticky = {}
        if "map" in self.overrides:
            sticky["map"] = self.overrides["map"]
        if "photo_engine" in clean:
            value = clean["photo_engine"]
            if value != self.base_config.get("photo_engine"):
                sticky["photo_engine"] = value
        elif "photo_engine" in self.overrides:
            sticky["photo_engine"] = self.overrides["photo_engine"]
        if ("main_exit" in self.overrides
                and clean.get("main_exit") == self.base_config.get("main_exit")):
            sticky["main_exit"] = self.overrides["main_exit"]
        self.overrides = {
            key: value for key, value in clean.items() if self.base_config.get(key) != value
        }
        self.overrides.update(sticky)

    # режим подготовки

    def click_setup(self, cell, tool):
        """Клик по карте в режиме подготовки: поставить или убрать то, что выбрано в tool."""
        model = self.preview
        if model is None:
            return
        if tool in STROKE_TOOLS:
            cells = self._wall_click(cell, tool)
            if cells is not None:
                self._stroke_setup(cells, tool)
            return
        self.wall_start = None
        if tool == "exit":
            exit_id = exit_near(model, cell)
            if exit_id is None:
                self._fail("Чтобы закрыть выход, кликните по клетке выхода")
                return
            events = self.placements["block_exit"]
            same = [e for e in events if e["exit"] == exit_id]
            if same:
                events.remove(same[0])
            else:
                events.append({"exit": exit_id, "at_step": 0})
            return
        if not model.in_bounds(cell) or model.grid[cell] == 1:
            self._fail(f"Клетка {cell} не пол")
            return
        if tool == "informer":
            if cell in model.exit_of_cell:
                self._fail("Информатор не может стоять в клетке выхода")
                return
            positions = self.placements["informer_positions"]
            if list(cell) in positions:
                positions.remove(list(cell))
            else:
                positions.append(list(cell))
        elif tool in ("fire", "smoke"):
            events = self.placements["fire" if tool == "fire" else "smoke_sources"]
            same = [e for e in events if list(e["cell"]) == list(cell)]
            if same:
                events.remove(same[0])
            else:
                events.append({"cell": list(cell), "at_step": 0})

    def _wall_click(self, cell, tool):
        """Стена отрезком в два клика: первый клик запоминает начало, второй — конец.

        Returns:
            клетки отрезка после второго клика; None после первого.
        """
        model = self.preview if self.mode == "setup" else self.model
        if not model.in_bounds(cell):
            self._fail(f"Клетка {cell} вне карты")
            return None
        if self.wall_start is None or self.wall_start[0] != tool:
            self.wall_start = (tool, cell)
            return None
        start = self.wall_start[1]
        self.wall_start = None
        return line_cells(start, cell)

    def _stroke_setup(self, cells, tool):
        """Поставить или убрать стену или выход в подготовке и запомнить клик."""
        if tool == "wall_add":
            placed = {tuple(c) for c in self.placements["informer_positions"]}
            placed |= {tuple(e["cell"]) for key in ("fire", "smoke_sources")
                       for e in self.placements[key]}
            if placed & set(cells):
                self._fail("Нельзя поставить стену на информатора, огонь или дым")
                return
        if tool in WALL_TOOLS:
            if self._edit_walls(self.preview, cells, tool == "wall_add"):
                self.walls.append((tool == "wall_add", cells))
                self.draw.append((tool, cells))
            return
        if self._edit_exits(self.preview, cells, tool == "exit_add"):
            self.draw.append((tool, cells))
            self._sync_main_exit(self.preview)

    def _wall_setup(self, cells, wall):
        """Поставить или убрать стену в подготовке: на карте-превью и в списке правок."""
        self._stroke_setup(cells, "wall_add" if wall else "wall_remove")

    def _edit_walls(self, model, cells, wall):
        """Поставить или убрать стену в модели; ошибку показать на странице. True, если вышло."""
        try:
            if wall:
                model.add_wall(cells)
            else:
                model.remove_wall(cells)
        except ValueError as err:
            what = "Стену поставить нельзя" if wall else "Стену убрать нельзя"
            self._fail(f"{what}: {err}")
            return False
        return True

    def _edit_exits(self, model, cells, add):
        """Поставить или убрать выход; ошибку показать на странице. True, если вышло."""
        try:
            if add:
                model.add_exit_cells(cells)
            else:
                model.remove_exit_cells(cells)
        except ValueError as err:
            what = "Выход поставить нельзя" if add else "Выход убрать нельзя"
            self._fail(f"{what}: {err}")
            return False
        return True

    def _sync_main_exit(self, model):
        """Если правили выход, который конфиг считает главным, выбрать другой."""
        main = self.config().get("main_exit")
        if main in model.exits:
            return
        ids = sorted(model.exits)
        if ids:
            self.overrides["main_exit"] = ids[len(ids) // 2]

    def save(self, name=None):
        """Сохранить настройки в configs/custom/<name>.yaml через extends от основы.

        Без name файл называется по основе: <основа>_custom.yaml (frkt_custom.yaml).

        В файл попадают только правки со страницы и изменённая расстановка.

        Returns:
            путь к сохранённому файлу или None, если значения неверные.
        """
        if not self._check():
            return None
        name = name or self.default_name()
        name = re.sub(r"[^\w-]", "_", name.strip()) or "custom"
        CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
        path = CUSTOM_DIR / f"{name}.yaml"
        base = resolve_path(self.base_path).resolve()
        try:
            extends = Path(os.path.relpath(base, CUSTOM_DIR)).as_posix()
        except ValueError:
            # на Windows путь между разными дисками относительным не записать
            extends = base.as_posix()
        data = {"extends": extends}
        data.update(self.overrides)
        before = placements_from(self.base_config)
        for key in PLACEMENT_KEYS:
            if self.placements[key] != before[key]:
                value = self.placements[key]
                data[key] = value if value or key in ("informer_positions", "smoke_sources") \
                    else None
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        self.saved = True
        return path

    # режим прогона

    def start(self):
        """Создать модель по итоговому конфигу и запустить прогон. False, если конфиг плохой."""
        if not self._check():
            return False
        try:
            self.model = EvacuationModel(self.config(), draw=self.draw)
        except (ValueError, KeyError, TypeError) as err:
            self._fail(f"Ошибка конфига: {err}")
            return False
        self.recorder = MetricsRecorder(self.model)
        self.mode = "run"
        self.running = True
        self.selected_id = None
        self.moving_informer = None
        self.wall_start = None
        self.message, self.error = None, False
        return True

    def restart(self):
        """Начать прогон заново с тем же конфигом (и тем же seed, то есть так же)."""
        return self.start()

    def to_setup(self):
        """Вернуться в режим подготовки; расстановка и правки (и стены) сохраняются.

        Стены, поставленные во время прогона, остаются только в той модели.
        """
        self.mode = "setup"
        self.wall_start = None
        self.running = False
        self.model = None
        self.recorder = None
        self.message, self.error = None, False

    def toggle_pause(self):
        """Пауза или продолжить; законченный прогон не продолжается."""
        if self.model is not None and not self.model.is_finished():
            self.running = not self.running

    def frame(self):
        """Кадр страницы: сделать speed шагов, если прогон идёт."""
        if self.mode == "run" and self.running:
            self.steps(self.speed)

    def steps(self, n):
        """Сделать n шагов модели и записать метрики после каждого."""
        model = self.model
        if model is None:
            return
        for _ in range(n):
            if model.is_finished():
                break
            try:
                model.step()
            except ValueError as err:
                self.running = False
                self._fail(f"Ошибка на шаге {model.step_count}: {err}")
                return
            self.recorder.record(model)
        if model.is_finished():
            self.running = False

    def click_run(self, cell, tool):
        """Клик по карте во время прогона."""
        model = self.model
        if model is None:
            return
        if tool in STROKE_TOOLS:
            cells = self._wall_click(cell, tool)
            if cells is not None:
                if tool in WALL_TOOLS:
                    self._edit_walls(model, cells, tool == "wall_add")
                else:
                    self._edit_exits(model, cells, tool == "exit_add")
                    self._sync_main_exit(model)
            return
        self.wall_start = None
        try:
            if tool == "inspect":
                agent = model.occupied.get(cell)
                self.selected_id = agent.id if agent is not None else None
            elif tool == "exit":
                exit_id = exit_near(model, cell)
                if exit_id is None:
                    self._fail("Кликните по клетке выхода")
                elif exit_id in model.blocked:
                    model.open_exit(exit_id)
                else:
                    model.block_exit(exit_id)
            elif tool == "fire":
                model.add_fire(cell)
            elif tool == "smoke":
                model.add_smoke(cell)
            elif tool == "informer":
                self._move_informer(cell)
        except ValueError as err:
            self._fail(str(err))

    def _informer_at(self, cell):
        """Информатор на посту в клетке cell или None."""
        return next((i for i in self.model.informers if i.pos == cell), None)

    def _move_informer(self, cell):
        """Перенос в два клика: сначала информатор, потом клетка, куда его поставить."""
        if self.moving_informer is None:
            informer = self._informer_at(cell)
            if informer is None:
                self._fail("Сначала кликните по информатору")
            else:
                self.moving_informer = informer.id
            return
        informer_id, self.moving_informer = self.moving_informer, None
        self.model.move_informer(informer_id, cell)

    def selected(self):
        """Агент, выбранный в инспекторе (в здании, вышедший или жертва), или None."""
        if self.model is None or self.selected_id is None:
            return None
        model = self.model
        # информаторы-жертвы не люди и у них свои номера; проводник из информатора — человек
        people = [v for v in model.victims if isinstance(v, Evacuee)]
        for agent in model.agents + model.evacuated + people:
            if agent.id == self.selected_id:
                return agent
        return None

    def figure(self):
        """Фигура карты для текущего режима."""
        wall_start = self.wall_start[1] if self.wall_start else None
        if self.mode == "run":
            return webmap.build_figure(self.model, self.layer, self.recorder, self.selected(),
                                       wall_start=wall_start)
        if self.preview is None:
            return {"data": [], "layout": {}}
        return webmap.build_figure(self.preview, setup=self.placements, wall_start=wall_start)


# полоса с числами и карточка человека

def stat(html, value, label, extra=None):
    """Плитка с числом и подписью (классы stat, value, label из assets/style.css)."""
    children = [html.Div(value, className="value"), html.Div(label, className="label")]
    if extra is not None:
        children.append(extra)
    return html.Div(children, className="stat")


def setup_panel(session, html):
    """Полоса с числами в режиме подготовки: что расставлено на карте."""
    p = session.placements
    closed = ", ".join(e["exit"] for e in p["block_exit"]) or "0"
    return [
        stat(html, str(len(p["informer_positions"])), "информаторов"),
        stat(html, closed, "закрыты выходы"),
        stat(html, str(len(p["fire"])), "очагов огня"),
        stat(html, str(len(p["smoke_sources"])), "источников дыма"),
    ]


def render_side(session, html):
    """Полоса с числами над картой и карточка выбранного человека (или подсказка)."""
    # импорт здесь: panels и inspector тянут dash, а Session проверяется без него
    from evacuation.web import inspector, panels

    if session.mode == "run":
        strip = panels.render(session.model, session.recorder)
    else:
        strip = setup_panel(session, html)
    agent = session.selected() if session.mode == "run" else None
    if agent is None:
        hint = ("Выберите «посмотреть информацию о человеке» в карточке «Действия на карте» "
                "над картой и кликните по точке на карте.")
        return strip, [html.H3("Человек"), html.P(hint, className="hint")]
    return strip, inspector.render(agent, session.model)


def root_class(session):
    """Класс корня страницы по режиму: mode-setup или mode-run (style.css прячет лишнее)."""
    return f"app mode-{session.mode}"


def custom_speed(value):
    """Своя скорость из поля ввода: целое число шагов за кадр от 1 до MAX_SPEED."""
    try:
        return min(max(int(value), 1), MAX_SPEED)
    except (TypeError, ValueError):
        return 1


def visible_ranges(session, relayout):
    """Видимые диапазоны карты (x0, x1, y0, y1) с учётом приближения мышью."""
    model = session.model if session.mode == "run" else session.preview
    r0, r1, c0, c1 = webmap.view_box(model)
    x0, x1, y0, y1 = c0 - 0.5, c1 + 0.5, r0 - 0.5, r1 + 0.5
    relayout = relayout or {}
    if "xaxis.range[0]" in relayout:
        x0, x1 = relayout["xaxis.range[0]"], relayout["xaxis.range[1]"]
    if "yaxis.range[0]" in relayout:
        y1, y0 = relayout["yaxis.range[0]"], relayout["yaxis.range[1]"]   # ось y перевёрнута
    return x0, x1, y0, y1


def toast_style(session, relayout=None):
    """Где показать ошибку: рядом с клеткой последнего клика, иначе вверху по центру карты.

    Положение считается в процентах от размера карты.
    """
    style = {"display": "block"}
    cell = session.click_at
    model = session.model if session.mode == "run" else session.preview
    if cell is None or model is None:
        return {**style, "left": "50%", "top": "12px", "transform": "translateX(-50%)"}
    x0, x1, y0, y1 = visible_ranges(session, relayout)
    left = 100 * (cell[1] - x0) / (x1 - x0)
    top = 100 * (cell[0] - y0) / (y1 - y0)
    shift_x = "-100%" if left > 70 else ("0%" if left < 30 else "-50%")
    shift_y = "16px" if top < 25 else "calc(-100% - 12px)"   # под кликом у верхнего края
    return {**style, "left": f"{left:.1f}%", "top": f"{top:.1f}%",
            "transform": f"translate({shift_x}, {shift_y})"}


def legend(html):
    """Подписи цветов под картой."""
    def item(shape, color, text):
        return html.Span([html.Span(className=shape, style={"background": color}), text])
    return html.Div([
        html.Span(["человек: спокоен", html.Span(className="panic-bar"), "паникует"]),
        item("dot", webmap.GUIDE_COLOR, "проводник"),
        item("dot", webmap.INFORMER_COLOR, "информатор"),
        item("square", webmap.EXIT_COLOR, "выход открыт"),
        item("square", webmap.BLOCKED_COLOR, "выход закрыт"),
        item("square", webmap.FIRE_COLOR, "огонь"),
        item("square", webmap.SMOKE_COLOR, "дым"),
    ], className="legend")


def map_style(session):
    """Размер карты: ширина колонки, высота по пропорциям видимой части плана."""
    model = session.model if session.mode == "run" else session.preview
    if model is None:
        return {"height": "60vh"}
    r0, r1, c0, c1 = webmap.view_box(model)
    return {"width": "100%", "aspectRatio": f"{c1 - c0 + 1} / {r1 - r0 + 1}",
            "maxHeight": "calc(100vh - 230px)"}


# страница

def create_app(session=None):
    """Собрать приложение Dash вокруг session (по умолчанию новой).

    Раскладка: слева одна колонка, справа полоса с числами и под ней карта. В колонке в
    прогоне «Управление» (кнопки, под ними скорость), «Отобразить на карте», «Действия на
    карте» и выбранный человек; в подготовке кнопка «Запустить», «Поставить на карту» и
    «Сценарий», а расширенные настройки открываются под картой.
    """
    from dash import ALL, Dash, Input, Output, State, ctx, dcc, html

    session = session or Session()
    groups = advanced_groups()
    cfg = session.config()

    def field(key, label):
        low, high, step = (0, 1, 0.01) if key in UNIT_KEYS else (MIN_INT.get(key, 0), None, 1)
        control = dcc.Input(id=f"f-{key}", type="number", value=cfg.get(key), min=low,
                            max=high, step=step, debounce=True, style={"width": "100%"})
        return html.Div([html.Label(label), control], className="field")

    def pills(id_, options, value):
        return dcc.RadioItems(id=id_, options=[{"label": v, "value": k} for k, v in options],
                              value=value, className="pills")

    def column(title, *children):
        return html.Div([html.H3(title), *children], className="card control")

    # сценарий в колонке: конфиг-основа, основные поля, сохранение и кнопка расширенных
    scenario = html.Div(className="card control", children=[
        html.H3("Сценарий"),
        html.Div([html.Label("Конфиг-основа"),
                  dcc.Dropdown(id="config-path", options=list_configs(),
                               value=session.base_path, clearable=False, searchable=False)],
                 className="field"),
        *[field(key, label) for key, label in BASIC_FIELDS.items()],
        html.Button("⚙ Расширенные настройки", id="btn-drawer", className="btn wide",
                    style={"marginTop": "4px"}),
        html.Button("Сохранить YAML", id="btn-save", className="btn primary wide"),
        html.Div(id="save-box", className="save-box", style={"display": "none"}, children=[
            html.Label("Имя файла (в configs/custom/)"),
            dcc.Input(id="save-name", type="text", value=session.default_name()),
            html.Div([
                html.Button("Сохранить", id="btn-save-ok", className="btn primary"),
                html.Button("Отмена", id="btn-save-cancel", className="btn"),
            ], className="btn-row"),
        ]),
    ])
    # расширенные настройки открываются под картой
    drawer = html.Div(id="drawer", className="card", children=[
        html.H3("Расширенные настройки"),
        html.Div([
            html.Details([
                html.Summary(title),
                *[html.Div([
                    html.Label(label_of(key)),
                    html.Div(ADVANCED_HINTS.get(key, ""), className="field-hint"),
                    dcc.Input(id={"type": "cfg", "key": key}, type="text", debounce=True,
                              value=format_value(cfg.get(key))),
                ], className="field") for key in keys],
            ], className="section") for title, keys in groups
        ], className="sections-grid"),
    ])

    # фото бланка со стены: разбор в plan_photo.py (участник 4)
    plan_upload = html.Div(className="only-setup", children=[
        dcc.Upload(
            id="plan-upload",
            accept="image/*",
            children=html.Button("Фото плана", className="btn wide"),
            style={"width": "100%", "padding": 0, "border": "none", "marginBottom": "4px"},
        ),
        html.Div([
            html.Label("Разбор фото плана"),
            dcc.Dropdown(
                id="photo-engine",
                options=[{"label": label, "value": key} for key, label in PHOTO_ENGINES],
                value=cfg.get("photo_engine", "classic"),
                clearable=False,
                searchable=False,
            ),
        ], className="field"),
        html.Div("Снимок бланка со стены", className="hint", style={"marginBottom": "8px"}),
    ])
    # первое в левой колонке: кнопка «Запустить» в подготовке, «Управление» в прогоне
    setup_top = html.Button("▶ Запустить", id="btn-run",
                            className="btn primary wide only-setup big")
    run_top = html.Div(className="card control only-run", children=[
        html.H3("Управление"),
        html.Div([
            html.Button("⏸ Пауза", id="btn-pause", className="btn primary"),
            html.Button("⏭ Шаг", id="btn-step", className="btn"),
            html.Button("↺ Заново", id="btn-restart", className="btn"),
            html.Button("⚙ К настройкам", id="btn-setup", className="btn"),
        ], className="btn-grid"),
        html.Div("Скорость, шагов за кадр", className="sub-label"),
        dcc.RadioItems(id="speed", value=1, className="pills",
                       options=[{"label": f"×{s}", "value": s} for s in SPEEDS]
                       + [{"label": "задать свою скорость", "value": "custom"}]),
        dcc.Input(id="speed-custom", type="number", min=1, max=MAX_SPEED, step=1,
                  value=10, debounce=True, className="btn speed-input"),
    ])
    # остальные карточки левой колонки
    setup_bottom = html.Div(className="col-group only-setup", children=[
        column("Поставить на карту", pills("tool-setup", SETUP_TOOLS.items(), "informer")),
        scenario,
    ])
    run_bottom = html.Div(className="col-group only-run", children=[
        html.Div(id="inspector", className="card control"),
    ])
    # над полосой с числами: что показать на карте и что делает клик, две карточки пополам
    map_tools = html.Div(className="map-tools only-run", children=[
        column("Отобразить на карте", pills("layer", webmap.LAYERS.items(), session.layer)),
        column("Действия на карте", pills("tool-run", RUN_TOOLS.items(), "inspect")),
    ])

    app = Dash(__name__, title="Эвакуация")
    app.layout = html.Div(id="root", className=root_class(session), children=[
        html.Div([html.H1("Эвакуация людей из здания")], className="topbar"),
        html.Div([
            html.Div([plan_upload, setup_top, run_top, setup_bottom, run_bottom],
                     className="left-col"),
            html.Div([
                map_tools,
                html.Div(id="panels", className="stats-strip"),
                html.Div([
                    html.Div([
                        dcc.Graph(id="map", figure=session.figure(), style=map_style(session),
                                  config={"scrollZoom": False, "displaylogo": False,
                                          "responsive": True}),
                        html.Div(id="error", className="toast"),
                    ], className="map-wrap"),
                    legend(html),
                ], className="card map-card"),
                drawer,
            ], className="center"),
        ], className="main-row"),
        dcc.Interval(id="tick", interval=1000, disabled=True),
        dcc.Interval(id="flash-timer", interval=4000, disabled=True),   # прячет ошибку и «✓»
        dcc.Store(id="refresh", data=0),
    ])

    basic_ids = [f"f-{key}" for key in BASIC_FIELDS]

    @app.callback(
        *[Output(i, "value") for i in basic_ids],
        Output({"type": "cfg", "key": ALL}, "value"),
        Output("photo-engine", "value"),
        Output("refresh", "data", allow_duplicate=True),
        Input("config-path", "value"),
        State({"type": "cfg", "key": ALL}, "id"),
        State("refresh", "data"),
        prevent_initial_call=True,
    )
    def choose_config(path, ids, refresh):
        """Новый конфиг-основа: заполнить поля его значениями."""
        try:
            session.load_base(path)
        except (OSError, ValueError, KeyError) as err:
            session._fail(f"Не удалось загрузить {path}: {err}")
        config = session.config()
        return (*[config.get(key) for key in BASIC_FIELDS],
                [format_value(config.get(i["key"])) for i in ids],
                config.get("photo_engine", "classic"), (refresh or 0) + 1)

    @app.callback(
        Output("refresh", "data", allow_duplicate=True),
        Input("plan-upload", "contents"),
        State("plan-upload", "filename"),
        State("photo-engine", "value"),
        State("refresh", "data"),
        prevent_initial_call=True,
    )
    def upload_plan(contents, filename, engine, refresh):
        """Фото плана со стены: заменить карту и перерисовать."""
        if not contents:
            return refresh
        session.overrides["photo_engine"] = engine or "classic"
        if session.overrides["photo_engine"] == session.base_config.get("photo_engine"):
            session.overrides.pop("photo_engine")
        try:
            plan_photo.install(session, contents, filename)
        except ValueError as err:
            session._fail(str(err))
        return (refresh or 0) + 1

    @app.callback(
        Output("map", "figure"),
        Output("map", "style"),
        Output("panels", "children"),
        Output("inspector", "children"),
        Output("speed-custom", "style"),
        Output("drawer", "style"),
        Output("error", "children"),
        Output("error", "style"),
        Output("flash-timer", "disabled"),
        Output("btn-save", "children"),
        Output("save-box", "style"),
        Output("save-name", "value"),
        Output("btn-pause", "disabled"),
        Output("tick", "disabled"),
        Output("tick", "interval"),
        Output("root", "className"),
        Output("btn-pause", "children"),
        Output("map", "clickData"),
        Input("tick", "n_intervals"),
        Input("btn-run", "n_clicks"),
        Input("btn-save", "n_clicks"),
        Input("btn-save-ok", "n_clicks"),
        Input("btn-save-cancel", "n_clicks"),
        Input("btn-pause", "n_clicks"),
        Input("btn-step", "n_clicks"),
        Input("btn-restart", "n_clicks"),
        Input("btn-setup", "n_clicks"),
        Input("btn-drawer", "n_clicks"),
        Input("speed", "value"),
        Input("speed-custom", "value"),
        Input("layer", "value"),
        Input("map", "clickData"),
        Input("refresh", "data"),
        Input("flash-timer", "n_intervals"),
        *[State(i, "value") for i in basic_ids],
        State({"type": "cfg", "key": ALL}, "value"),
        State({"type": "cfg", "key": ALL}, "id"),
        State("tool-setup", "value"),
        State("tool-run", "value"),
        State("map", "relayoutData"),
        State("save-name", "value"),
        State("photo-engine", "value"),
    )
    def update(_tick, _run, _save, _save_ok, _save_cancel, _pause, _step, _restart, _setup,
               _drawer, speed, speed_custom, layer, click, _refresh, _flash, *rest):
        """Одна функция на все кнопки и клики: так у каждого выхода один хозяин."""
        n = len(basic_ids)
        basic = dict(zip(BASIC_FIELDS, rest[:n]))
        adv_values, adv_ids, tool_setup, tool_run, relayout, save_name, photo_engine = rest[n:]
        session.speed = custom_speed(speed_custom) if speed == "custom" else speed
        session.layer = layer

        form = dict(basic)
        form.update({i["key"]: parse_value(v) for i, v in zip(adv_ids, adv_values)})
        form["photo_engine"] = photo_engine or "classic"

        trigger = ctx.triggered_id
        # refresh приходит после загрузки фото: ошибку разбора не стирать, её прячет таймер
        if trigger not in ("tick", None, "refresh"):
            session.click_at = None
            session.clear_flash()   # ошибка и «✓ Сохранено» живут до следующего действия
        if trigger == "btn-run":
            session.apply_form(form)
            session.start()
        elif trigger == "btn-save":
            session.saving = True   # сначала спросить имя файла
            save_name = session.default_name()
        elif trigger == "btn-save-ok":
            session.apply_form(form)
            if session.save(save_name) is not None:
                session.saving = False
        elif trigger == "btn-save-cancel":
            session.saving = False
        elif trigger == "btn-drawer":
            session.drawer_open = not session.drawer_open
        elif trigger == "btn-pause":
            session.toggle_pause()
        elif trigger == "btn-step" and session.mode == "run":
            session.running = False
            session.steps(1)
        elif trigger == "btn-restart" and session.mode == "run":
            session.restart()
        elif trigger == "btn-setup":
            session.to_setup()
        elif trigger == "tick":
            session.frame()
        elif trigger == "map":
            cell = webmap.click_cell(click)
            session.click_at = cell   # ошибка клика покажется рядом с этой клеткой
            if cell is not None:
                if session.mode == "setup":
                    session.click_setup(cell, tool_setup)
                else:
                    session.click_run(cell, tool_run)

        strip, inspected = render_side(session, html)
        show, hide = {"display": "block"}, {"display": "none"}
        in_run = session.mode == "run"
        finished = in_run and session.model.is_finished()
        if finished:
            pause_label = "закончен"
        elif in_run and not session.running:
            pause_label = "▶ Продолжить"
        else:
            pause_label = "⏸ Пауза"
        error = session.message if session.error else ""
        return (
            session.figure(), map_style(session), strip,
            inspected, show if speed == "custom" else hide,
            show if not in_run and session.drawer_open else hide,
            error, toast_style(session, relayout) if error else hide,
            not (error or session.saved),
            "✓ Сохранено" if session.saved else "Сохранить YAML",
            show if session.saving and not in_run else hide, save_name,
            finished,
            not (in_run and session.running), int(1000 * session.config()["step_seconds"]),
            root_class(session),
            pause_label,
            None,
        )

    return app


def main(argv=None):
    """Запустить страницу и открыть её в браузере."""
    parser = argparse.ArgumentParser(description="Веб-страница модели эвакуации")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Конфиг-основа")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер")
    args = parser.parse_args(argv)

    app = create_app(Session(args.config))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Страница: {url}")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    app.run(debug=False, port=args.port)
