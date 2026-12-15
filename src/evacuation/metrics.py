"""Сбор метрик (участник 3).

Метрики прогона:
    t100, t95 — время (с), за которое вышли все люди и 95 % людей;
    mean_exit_time — среднее время выхода (с);
    exit_cv — неравномерность загрузки открытых выходов: коэффициент вариации
        (стандартное отклонение / среднее) числа вышедших через каждый выход;
    messages — сколько раз информаторы обратились к людям (model.messages_sent);
    radio — сколько сообщений информаторы передали друг другу по рации (model.radio_sent);
    max_density — наибольшая плотность людей (чел./м^2) за прогон, по окну 3 x 3 клетки;
    mean_start_time — среднее время до начала движения (время реакции), с;
    max_panic_share — наибольшая за прогон доля людей с паникой >= panic_level
        (от числа людей в начале);
    rumors_sent, lies_sent — сколько раз люди пересказали слух и сколько раз прозвучала ложь;
    victims — сколько людей стали жертвами огня или дыма;
    mean_smoke_dose — средняя доза дыма на человека;
    informers_evacuated, informers_victims — сколько информаторов вышло и сколько погибло;
    informers_exit_time — когда вышел последний информатор, с (nan, если вышли не все).
Плюс тепловая карта: сколько шагов в каждой клетке кто-то стоял.

Метрики людей (T95, T100, среднее время, выходы, evacuated, victims) информаторов не
учитывают: информатор, ушедший с поста, становится проводником с is_informer = True,
и его считают только колонки informers_*.
"""

import math

import numpy as np
from scipy import ndimage

CELL_AREA = 0.4 * 0.4   # площадь клетки, м^2
WINDOW = 3              # окно для плотности, клеток (3 x 3 = 1,44 м^2)


class MetricsRecorder:
    """Копит по шагам то, чего нет в конце прогона, и считает итоговые метрики.

    По шагам копятся тепловая карта, наибольшая плотность и наибольшая доля паникующих;
    остальное summary берёт из модели в конце прогона.
    """

    def __init__(self, model=None):
        """Создать пустой журнал. Если передана модель, сразу записать начальное состояние."""
        self.heatmap = None
        self.max_density = 0.0
        self.max_panic_share = 0.0
        if model is not None:
            self.record(model)

    def record(self, model):
        """Учесть текущий шаг: тепловая карта, плотность и доля паникующих."""
        occupancy = np.zeros(model.grid.shape)
        for agent in model.agents:
            occupancy[agent.pos] = 1.0
        if self.heatmap is None:
            self.heatmap = np.zeros(model.grid.shape)
        self.heatmap += occupancy

        self.max_density = max(self.max_density, local_density(occupancy))

        inside = humans(model.agents)
        n = len(all_humans(model))
        level = model.config["panic_level"]
        panic_share = sum(a.panic >= level for a in inside) / n if n else 0.0
        self.max_panic_share = max(self.max_panic_share, panic_share)

    def summary(self, model):
        """Итог прогона: все колонки CSV, кроме series, config, mechanism, seed и blocked."""
        dt = model.config["step_seconds"]
        people = all_humans(model)
        n = len(people)
        evacuated = humans(model.evacuated)
        times = sorted(a.exit_time for a in evacuated)
        counts = exit_counts(model)
        open_counts = [c for e, c in counts.items() if e not in model.blocked]

        # информаторы: на постах, идущие к выходу (проводники с is_informer), вышли, жертвы
        informers_out = [a for a in model.evacuated if is_informer(a)]
        informers_dead = [a for a in model.victims if is_informer(a)]
        n_informers = (len(model.informers) + len(informers_out) + len(informers_dead)
                       + sum(is_informer(a) for a in model.agents))
        informer_times = sorted(a.exit_time for a in informers_out)

        result = {
            "n_agents": n,
            "evacuated": len(evacuated),
            "steps": model.step_count,
            "t100": time_for_share(times, n, 1.0) * dt,
            "t95": time_for_share(times, n, 0.95) * dt,
            "mean_exit_time": float(np.mean(times)) * dt if times else math.nan,
            "exit_cv": coefficient_of_variation(open_counts),
            "messages": model.messages_sent,
            "radio": model.radio_sent,
            "max_density": self.max_density,
            "mean_start_time": mean([getattr(a, "start_step", 0) for a in people]) * dt,
            "max_panic_share": self.max_panic_share,
            "rumors_sent": model.rumors_sent,
            "lies_sent": model.lies_sent,
            "victims": len(humans(model.victims)),
            "mean_smoke_dose": mean([getattr(a, "smoke_dose", 0.0) for a in people]),
            "informers_evacuated": len(informers_out),
            "informers_victims": len(informers_dead),
            "informers_exit_time": time_for_share(informer_times, n_informers, 1.0) * dt,
        }
        for exit_id, count in counts.items():
            result[f"exit_{exit_id}"] = count
        return result


def is_informer(agent):
    """Информатор или проводник, который раньше был информатором."""
    return getattr(agent, "is_informer", False)


def humans(agents):
    """Только люди (и обычные проводники), без информаторов."""
    return [a for a in agents if not is_informer(a)]


def all_humans(model):
    """Все люди прогона: в здании, вышедшие и жертвы (их число не меняется за прогон)."""
    return humans(model.agents) + humans(model.evacuated) + humans(model.victims)


def mean(values):
    """Среднее; 0 для пустого списка."""
    return float(np.mean(values)) if values else 0.0


def exit_counts(model):
    """Сколько людей вышло через каждый выход, {id выхода: число}, по всем выходам карты.

    Информаторы, ушедшие с постов, не считаются.
    """
    counts = {exit_id: 0 for exit_id in sorted(model.exits)}
    for agent in humans(model.evacuated):
        counts[agent.exit_used] += 1
    return counts


def time_for_share(times, n, share):
    """Шаг, к которому вышла доля share из n людей; nan, если столько не вышло.

    Args:
        times: отсортированные шаги выхода вышедших людей.
        n: сколько всего было людей.
        share: доля, например 0.95.
    """
    need = math.ceil(share * n)
    if need == 0:
        return 0
    if len(times) < need:
        return math.nan
    return times[need - 1]


def coefficient_of_variation(values):
    """Стандартное отклонение, делённое на среднее; 0 для одного значения, nan для нулей."""
    if not values:
        return math.nan
    mean = float(np.mean(values))
    if mean == 0:
        return math.nan
    return float(np.std(values)) / mean


def local_density(occupancy):
    """Наибольшая плотность (чел./м^2) по скользящему окну WINDOW x WINDOW клеток."""
    if not occupancy.any():
        return 0.0
    people = ndimage.uniform_filter(occupancy, size=WINDOW, mode="constant") * WINDOW ** 2
    return float(people.max()) / (WINDOW ** 2 * CELL_AREA)
