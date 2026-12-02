"""Сгенерировать конфиги серий экспериментов для карты корпуса в configs/experiments/.

Имя файла: <серия>_<механизм>_<параметр>.yaml, например blocked_informers_200.yaml.
Каждый конфиг наследует configs/frkt.yaml и меняет только нужные ключи.

Запуск из корня репозитория:
    python experiments/make_configs.py
"""

from pathlib import Path

import yaml

OUT = Path("configs/experiments")
BASE = "../frkt.yaml"
MECHANISMS = ["baseline", "informers", "guides"]
N_AGENTS = [100, 200, 400]
MAIN_EXIT = "B"

# информаторы для серии «доля координаторов»: первые 2, 4 или 8 точек списка
INFORMER_POINTS = [
    [20, 43], [26, 189],     # у лестниц A и B (B видна только из холла)
    [20, 111], [20, 236],    # середина и восточный конец коридора
    [20, 9], [20, 76],       # западный конец, западное крыло
    [20, 151], [20, 211],    # перед лифтовым холлом, восточное крыло
]
GUIDE_SHARES = [0.02, 0.05, 0.10]


def write(name: str, params: dict) -> None:
    """Записать один конфиг серии."""
    data = {"extends": BASE, **params}
    path = OUT / f"{name}.yaml"
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None)
    path.write_text(text, encoding="utf-8")
    print(f"Записан {path}")


def main() -> None:
    """Создать конфиги всех серий."""
    OUT.mkdir(parents=True, exist_ok=True)
    for mech in MECHANISMS:
        for n in N_AGENTS:
            # масштабируемость: все выходы открыты
            write(f"scale_{mech}_{n}", {"mechanism": mech, "n_agents": n})
            # блокировка главного выхода с самого начала
            write(f"blocked_{mech}_{n}", {
                "mechanism": mech, "n_agents": n,
                "block_exit": {"exit": MAIN_EXIT, "at_step": 0},
            })
    # доля координаторов, 200 агентов, главный выход закрыт
    for k in (2, 4, 8):
        write(f"coord_informers_{k}", {
            "mechanism": "informers", "n_agents": 200,
            "block_exit": {"exit": MAIN_EXIT, "at_step": 0},
            "informer_positions": INFORMER_POINTS[:k],
        })
    for share in GUIDE_SHARES:
        write(f"coord_guides_{round(share * 100)}", {
            "mechanism": "guides", "n_agents": 200,
            "block_exit": {"exit": MAIN_EXIT, "at_step": 0},
            "share_guides": share,
        })


if __name__ == "__main__":
    main()
