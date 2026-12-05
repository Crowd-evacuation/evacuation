"""Пожар и дым (участник 1).

Огонь хранится в model.fire (bool-массив), дым в model.smoke (числа от 0 до 1).
Модель вызывает функции этого файла на каждом шаге:

    update_fields(model)   пересчитать поля до выходов и до огня, если огонь изменился;
    spread_fire(model)     огонь перекидывается на соседние клетки пола;
    update_smoke(model)    дым появляется в огне и источниках, растекается и рассеивается;
    hurt_people(model)     доза дыма, жертвы огня и дыма.

Все параметры в configs/base.yaml (раздел «пожар и дым»).
"""

import numpy as np

from evacuation.fields import static_field

# 4 соседа: вверх, вниз, влево, вправо
SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def shifted(array, dr, dc, fill=0):
    """Сдвинуть массив на (dr, dc): в клетке (r, c) окажется значение из (r - dr, c - dc)."""
    out = np.full_like(array, fill)
    rows, cols = array.shape
    src_r = slice(max(0, -dr), rows - max(0, dr))
    dst_r = slice(max(0, dr), rows - max(0, -dr))
    src_c = slice(max(0, -dc), cols - max(0, dc))
    dst_c = slice(max(0, dc), cols - max(0, -dc))
    out[dst_r, dst_c] = array[src_r, src_c]
    return out


def update_fields(model):
    """Если огонь изменился, пересчитать статические поля и закрыть сгоревшие выходы.

    Заодно пересчитывается model.fire_distance (расстояние по полу до ближайшего огня).
    Горящие клетки считаются стенами, поле строится только от негорящих клеток выхода.
    Выход закрывается, когда горят все его клетки; частично горящий выход просто сужается.
    У сгоревшего выхода поле строится от его горящих клеток, как у выхода, закрытого через
    block_exit: кто не знает о пожаре, идёт к нему, пока не увидит, что выход закрыт.
    """
    if not model.fire_changed:
        return
    walls = np.where(model.fire, 1, model.grid)
    for exit_id, cells in model.exits.items():
        alive = [cell for cell in cells if not model.fire[cell]]
        model.static_fields[exit_id] = static_field(walls, alive or cells)
        if not alive:
            model.blocked.add(exit_id)
    burning = [(int(r), int(c)) for r, c in np.argwhere(model.fire)]
    model.fire_distance = (static_field(model.grid, burning) if burning
                           else np.full(model.grid.shape, np.inf))
    model.fire_changed = False


def spread_fire(model):
    """Каждая горящая клетка поджигает соседнюю клетку пола с вероятностью fire_spread_prob.

    Если у клетки k горящих соседей, она загорается с вероятностью 1 − (1 − p)^k.
    """
    p = model.config["fire_spread_prob"]
    if p <= 0 or not model.fire.any():
        return
    burning = model.fire.astype(int)
    neighbours = sum(shifted(burning, dr, dc) for dr, dc in SHIFTS)
    chance = 1 - (1 - p) ** neighbours
    catches = (model.grid == 0) & ~model.fire & (model.rng.random(model.grid.shape) < chance)
    if catches.any():
        model.fire |= catches
        model.fire_changed = True


def update_smoke(model):
    """Дым за шаг: выброс в огне и источниках, растекание по полу, рассеивание.

    В отличие от следов, доля smoke_alpha раздаётся поровну только соседям, которые пол.
    Иначе дым «утекал бы в стены» и в узком коридоре почти не растекался.
    """
    if not (model.fire.any() or model.smoke_sources or model.smoke.any()):
        return
    cfg = model.config
    floor = model.grid == 0
    smoke = model.smoke.copy()

    sources = model.fire.copy()
    for cell in model.smoke_sources:
        sources[cell] = True
    smoke[sources & floor] += cfg["smoke_emission"]

    # сколько соседей-пола у каждой клетки и сколько дыма уходит каждому из них
    floor_int = floor.astype(int)
    n_floor = sum(shifted(floor_int, dr, dc) for dr, dc in SHIFTS)
    share = np.where(n_floor > 0, cfg["smoke_alpha"] * smoke / np.maximum(n_floor, 1), 0.0)
    incoming = sum(shifted(share, dr, dc) for dr, dc in SHIFTS)
    smoke = smoke - share * n_floor + incoming

    smoke *= 1 - cfg["smoke_delta"]
    model.smoke = np.where(floor, np.minimum(smoke, 1.0), 0.0)


def hurt_people(model):
    """Набрать дозу дыма и убрать жертв в model.victims.

    Жертвой становится тот, чья клетка горит, или чья доза дыма (сумма дыма в его клетке по
    шагам) больше smoke_dose_limit. Жертвы не считаются вышедшими. Так же становятся
    жертвами информаторы на постах.
    """
    limit = model.config["smoke_dose_limit"]
    has_smoke = model.smoke.any()
    for agent in list(model.agents) + list(model.informers):
        if model.fire[agent.pos]:
            remove_victim(model, agent, "fire")
            continue
        if has_smoke:
            agent.smoke_dose += model.smoke_at(agent.pos)
            if agent.smoke_dose > limit:
                remove_victim(model, agent, "smoke")


def remove_victim(model, agent, reason):
    """Убрать агента (или информатора с поста) из здания в жертвы и из его группы."""
    agent.victim_step = model.step_count
    agent.victim_reason = reason
    if agent in model.informers:
        model.informers.remove(agent)
    else:
        model.agents.remove(agent)
        if model.occupied.get(agent.pos) is agent:
            del model.occupied[agent.pos]
        if agent.group_id is not None:
            model.groups[agent.group_id].remove(agent)
    model.victims.append(agent)
