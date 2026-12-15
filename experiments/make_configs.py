"""Сгенерировать конфиги серий экспериментов для карты корпуса в configs/experiments/.

Имя файла: <серия>_<механизм>_<вариант>.yaml, например blocked_informers_200.yaml. От начала
имени до первого «_» зависит колонка series в CSV. Каждый конфиг наследует configs/frkt.yaml
(базовый сценарий: время реакции, заразная паника, слухи) и меняет только то, что изучает
серия. Точки информаторов для серии coord берутся из informer_candidates в configs/frkt.yaml
(первые 2, 4 или 8), чтобы список точек был в одном месте.

Серии (что меняем — см. раздел «Эксперименты» в CLAUDE.md), 116 конфигов:
    scale — все выходы открыты, 100, 200 и 400 человек (12);
    blocked — главный выход закрыт, 100, 200 и 400 человек (12);
    coord — число информаторов и доля проводников, B закрыт; combined в двух видах:
        2/4/8 информаторов при 5 % проводников (i2, i4, i8) и 2/5/10 % проводников при
        4 информаторах (g02, g05, g10); combined_i4 и combined_g05 совпадают (12);
    knowledge — доля знающих все выходы, B закрыт (16);
    groups — доля людей в группах (12);
    fire — очаг у A, у B или посреди коридора (12);
    lies — доля паникёров, B закрыт, 400 человек (16);
    trust — доверие слухам и доля скептиков при 20 % паникёров, B закрыт, 400 человек (24).
Скрипт старые файлы не удаляет: перед запуском папку configs/experiments/ нужно удалить,
иначе run_batch.py прогонит и оставшиеся старые конфиги.

Имена вариантов подобраны так, чтобы по алфавиту шли в разумном порядке (run_batch.py
прогоняет конфиги по алфавиту, plot_results.py рисует варианты в том же порядке): k000,
k030, ... — числа с нулями впереди.

Запуск из корня репозитория:
    python experiments/make_configs.py
"""

from pathlib import Path

import yaml

from evacuation.config import load_config

OUT = Path("configs/experiments")
BASE = "../frkt.yaml"
FRKT = Path("configs/frkt.yaml")
MECHANISMS = ["baseline", "informers", "guides", "combined"]
N_AGENTS = [100, 200, 400]

# coord: число информаторов и доля проводников; в combined второй координатор фиксирован
INFORMER_COUNTS = [2, 4, 8]
GUIDE_SHARES = [0.02, 0.05, 0.10]
COMBINED_GUIDES = 0.05      # доля проводников, когда меняется число информаторов
COMBINED_INFORMERS = 4      # число информаторов, когда меняется доля проводников

KNOWN_SHARES = [0.0, 0.3, 0.65, 1.0]
GROUP_SHARES = [0.0, 0.2, 0.5]
# очаги пожара: у лестницы A, в холле у лестницы B, посреди коридора между ними
# (до A и до B от него примерно одинаково, ~80 клеток, огонь делит этаж пополам)
FIRE_CELLS = {"a": [19, 50], "b": [31, 195], "mid": [21, 120]}
# при 200 людях паникёры не доходят до panic_lie_threshold (пробный прогон: лжи 0),
# при 400 доходят, поэтому lies и trust — на 400
LIARS_N_AGENTS = 400
PANICKER_SHARES = [0.0, 0.1, 0.2, 0.3]
TRUST_PANICKERS = 0.2
# trust: (имя варианта, trust_rumor, share_skeptics); None — значение из base.yaml (0,8)
TRUST_VARIANTS = [
    ("tr000", 0.0, 0.0), ("tr050", 0.5, 0.0), ("tr100", 1.0, 0.0),
    ("sk010", None, 0.1), ("sk030", None, 0.3), ("sk050", None, 0.5),
]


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
    candidates = frkt["informer_candidates"]
    if len(candidates) < max(INFORMER_COUNTS):
        raise SystemExit(f"В {FRKT} нужно не меньше {max(INFORMER_COUNTS)} informer_candidates")
    blocked = {"block_exit": {"exit": frkt["main_exit"], "at_step": 0}}
    OUT.mkdir(parents=True, exist_ok=True)

    for mech in MECHANISMS:
        for n in N_AGENTS:
            write(f"scale_{mech}_{n}", {"mechanism": mech, "n_agents": n})
            write(f"blocked_{mech}_{n}", {"mechanism": mech, "n_agents": n, **blocked})

        base = {"mechanism": mech, "n_agents": 200}
        for share in KNOWN_SHARES:
            write(f"knowledge_{mech}_k{pct(share)}",
                  {**base, **blocked, "known_exits_share": share})
        for share in GROUP_SHARES:
            write(f"groups_{mech}_g{pct(share)}", {**base, "share_in_groups": share})
        for name, cell in FIRE_CELLS.items():
            write(f"fire_{mech}_{name}", {**base, "fire": {"cell": cell, "at_step": 0}})

        liars = {"mechanism": mech, "n_agents": LIARS_N_AGENTS, **blocked}
        for share in PANICKER_SHARES:
            write(f"lies_{mech}_p{pct(share)}", {**liars, "share_panickers": share})
        for name, trust, skeptics in TRUST_VARIANTS:
            params = {**liars, "share_panickers": TRUST_PANICKERS}
            if trust is not None:
                params["trust_rumor"] = trust
            if skeptics:
                params["share_skeptics"] = skeptics
            write(f"trust_{mech}_{name}", params)

    write_coord(candidates, blocked)


def write_coord(candidates: list, blocked: dict) -> None:
    """Серия coord: 200 человек, B закрыт, меняется число координаторов."""
    base = {"n_agents": 200, **blocked}
    for k in INFORMER_COUNTS:
        write(f"coord_informers_i{k}", {
            "mechanism": "informers", **base, "informer_positions": candidates[:k],
        })
        write(f"coord_combined_i{k}", {
            "mechanism": "combined", **base, "informer_positions": candidates[:k],
            "share_guides": COMBINED_GUIDES,
        })
    for share in GUIDE_SHARES:
        name = f"g{round(share * 100):02d}"
        write(f"coord_guides_{name}", {"mechanism": "guides", **base, "share_guides": share})
        write(f"coord_combined_{name}", {
            "mechanism": "combined", **base,
            "informer_positions": candidates[:COMBINED_INFORMERS], "share_guides": share,
        })


if __name__ == "__main__":
    main()
