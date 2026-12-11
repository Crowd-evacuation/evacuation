"""Сгенерировать конфиги серий экспериментов для карты корпуса в configs/experiments/.

Имя файла: <серия>_<механизм>_<параметр>.yaml, например blocked_informers_200.yaml.
Каждый конфиг наследует configs/frkt.yaml и меняет только нужные ключи.
Точки информаторов для серии coord берутся из informer_candidates в configs/frkt.yaml
(первые 2, 4 или 8), чтобы список точек был в одном месте.

Серии (что меняем — см. раздел «Эксперименты» в CLAUDE.md):
    scale, blocked, coord — базовые;
    knowledge — доля знающих все выходы, B закрыт;
    premove — время реакции выключено / включено;
    contagion — заразная паника, 200 и 400 агентов;
    rumors — слухи, паникёры и виды лжи, B закрыт, 400 человек;
    trust — доверие к слухам и доля скептиков при лжи, B закрыт, 400 человек;
    groups — доля людей в группах и сколько группа ждёт отставших;
    fire — очаг у A, у B или посреди коридора.
Имена вариантов в сериях подобраны так, чтобы по алфавиту шли в разумном порядке
(run_batch.py прогоняет конфиги по алфавиту, plot_results.py рисует варианты в том же
порядке): k000, k030, ... — числа с нулями впереди.

Запуск из корня репозитория:
    python experiments/make_configs.py
"""

from pathlib import Path

import yaml

from evacuation.config import load_config

OUT = Path("configs/experiments")
BASE = "../frkt.yaml"
FRKT = Path("configs/frkt.yaml")
MECHANISMS = ["baseline", "informers", "guides"]
N_AGENTS = [100, 200, 400]
INFORMER_COUNTS = [2, 4, 8]
GUIDE_SHARES = [0.02, 0.05, 0.10]

KNOWN_SHARES = [0.0, 0.3, 0.7, 1.0]
PREMOVE = {"premove_min": 5, "premove_max": 60}   # время реакции, с, когда оно включено
CONTAGION = [0.0, 0.1, 0.2]
# слухи и ложь: без заразной паники паникёры почти не доходят до порога лжи
RUMORS_ON = {"rumor_repeats": 3, "panic_contagion": 0.2}
LIE_MODES = {"ex": ["exaggerate"], "deny": ["deny"], "both": ["exaggerate", "deny"]}
LIARS = {**RUMORS_ON, "share_panickers": 0.2, "lie_modes": ["exaggerate", "deny"]}
# при 200 людях паникёры не доходят до panic_lie_threshold даже с заразной паникой
# (пробный прогон: лжи 0), при 400 доходят, поэтому серии rumors и trust — на 400
LIARS_N_AGENTS = 400
GROUP_SHARES = [0.2, 0.5]
GROUP_WAITS = [10, 20, 30]
# очаги пожара: у лестницы A, в холле у лестницы B, посреди коридора между ними
# (до A и до B от него примерно одинаково, ~80 клеток, огонь делит этаж пополам)
FIRE_CELLS = {"a": [19, 50], "b": [31, 195], "mid": [21, 120]}


def pct(share: float) -> str:
    """Доля в процентах тремя цифрами для имени файла: 0.3 -> 030."""
    return f"{round(share * 100):03d}"


def write(name: str, params: dict) -> None:
    """Записать один конфиг серии."""
    data = {"extends": BASE, **params}
    path = OUT / f"{name}.yaml"
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None)
    path.write_text(text, encoding="utf-8")
    print(f"Записан {path}")


def main() -> None:
    """Создать конфиги всех серий."""
    frkt = load_config(FRKT)
    main_exit = frkt["main_exit"]
    candidates = frkt["informer_candidates"]
    if len(candidates) < max(INFORMER_COUNTS):
        raise SystemExit(f"В {FRKT} нужно не меньше {max(INFORMER_COUNTS)} informer_candidates")
    OUT.mkdir(parents=True, exist_ok=True)
    for mech in MECHANISMS:
        for n in N_AGENTS:
            # масштабируемость: все выходы открыты
            write(f"scale_{mech}_{n}", {"mechanism": mech, "n_agents": n})
            # блокировка главного выхода с самого начала
            write(f"blocked_{mech}_{n}", {
                "mechanism": mech, "n_agents": n,
                "block_exit": {"exit": main_exit, "at_step": 0},
            })
    # доля координаторов, 200 агентов, главный выход закрыт
    for k in INFORMER_COUNTS:
        write(f"coord_informers_{k}", {
            "mechanism": "informers", "n_agents": 200,
            "block_exit": {"exit": main_exit, "at_step": 0},
            "informer_positions": candidates[:k],
        })
    for share in GUIDE_SHARES:
        write(f"coord_guides_{round(share * 100)}", {
            "mechanism": "guides", "n_agents": 200,
            "block_exit": {"exit": main_exit, "at_step": 0},
            "share_guides": share,
        })
    write_new_series(main_exit)


def write_new_series(main_exit: str) -> None:
    """Серии 4-й недели: знание, время реакции, паника, слухи, доверие, группы, пожар."""
    blocked = {"block_exit": {"exit": main_exit, "at_step": 0}}
    for mech in MECHANISMS:
        base = {"mechanism": mech, "n_agents": 200}
        for share in KNOWN_SHARES:
            write(f"knowledge_{mech}_k{pct(share)}",
                  {**base, **blocked, "known_exits_share": share})
        write(f"premove_{mech}_off", base)
        write(f"premove_{mech}_on", {**base, **PREMOVE})
        for n in (200, 400):
            for c in CONTAGION:
                write(f"contagion_{mech}_{n}_c{pct(c)}",
                      {"mechanism": mech, "n_agents": n, "panic_contagion": c})
        write(f"groups_{mech}_g000", {**base, "share_in_groups": 0.0})
        for share in GROUP_SHARES:
            for wait in GROUP_WAITS:
                write(f"groups_{mech}_g{pct(share)}_w{wait}",
                      {**base, "share_in_groups": share, "group_max_wait": wait})
        for name, cell in FIRE_CELLS.items():
            write(f"fire_{mech}_{name}", {**base, "fire": {"cell": cell, "at_step": 0}})

    # слухи: 8 вариантов на механизм
    for mech in ("baseline", "informers"):
        base = {"mechanism": mech, "n_agents": LIARS_N_AGENTS, **blocked,
                "panic_contagion": 0.2}
        write(f"rumors_{mech}_off", {**base, "rumor_repeats": 0})
        write(f"rumors_{mech}_on", {**base, **RUMORS_ON, "share_panickers": 0.0})
        for share in (0.1, 0.2):
            for name, modes in LIE_MODES.items():
                write(f"rumors_{mech}_p{pct(share)}_{name}", {
                    **base, **RUMORS_ON, "share_panickers": share, "lie_modes": modes,
                })

    # доверие: 5 вариантов на механизм, слухи и лжецы включены
    for mech in ("informers", "guides"):
        base = {"mechanism": mech, "n_agents": LIARS_N_AGENTS, **blocked, **LIARS}
        for trust in (0.0, 0.5, 1.0):
            write(f"trust_{mech}_tr{pct(trust)}",
                  {**base, "trust_rumor": trust, "share_skeptics": 0.0})
        for share in (0.2, 0.5):
            write(f"trust_{mech}_sk{pct(share)}",
                  {**base, "trust_rumor": 0.5, "share_skeptics": share})


if __name__ == "__main__":
    main()
