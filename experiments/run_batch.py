"""Пакетные прогоны экспериментов и сохранение результатов в results/ (участник 3).

Каждый конфиг прогоняется с несколькими seed. Одна строка CSV — один прогон:
series, config, mechanism, n_agents, seed, blocked, t100, t95, mean_exit_time, exit_cv,
messages, radio, max_density, steps, evacuated, mean_start_time, max_panic_share,
rumors_sent, lies_sent, victims, mean_smoke_dose, informers_evacuated, informers_victims,
informers_exit_time, exit_<id> (что значит каждая колонка — в CLAUDE.md и metrics.py).
Серия (series) — начало имени конфига до первого «_»: scale_informers_200 -> scale.
Тепловая карта (сколько шагов в среднем за прогон в клетке стоял человек) сохраняется
для каждого конфига в results/heatmaps/<config>.npy.

Примеры:
    python experiments/run_batch.py --config configs/frkt.yaml --seeds 3
    python experiments/run_batch.py --config "configs/experiments/*.yaml" --out results/runs.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from evacuation.config import load_config
from evacuation.metrics import MetricsRecorder
from evacuation.model import EvacuationModel

FIRST_COLUMNS = [
    "series", "config", "mechanism", "n_agents", "seed", "blocked", "t100", "t95",
    "mean_exit_time", "exit_cv", "messages", "radio", "max_density", "steps", "evacuated",
    "mean_start_time", "max_panic_share", "rumors_sent", "lies_sent", "victims",
    "mean_smoke_dose", "informers_evacuated", "informers_victims", "informers_exit_time",
]


def find_configs(patterns):
    """Развернуть пути, шаблоны (*.yaml) и папки в отсортированный список файлов конфигов.

    Шаблоны раскрываем сами, потому что в Windows оболочка этого не делает.
    """
    files = []
    for pattern in patterns:
        path = Path(pattern)
        if path.is_dir():
            files += sorted(path.glob("*.yaml"))
        elif any(ch in pattern for ch in "*?["):
            files += sorted(Path().glob(pattern))
        else:
            files.append(path)
    if not files:
        raise SystemExit(f"Не найдено ни одного конфига по {patterns}")
    return files


def run_once(config, seed):
    """Прогнать модель до конца с данным seed. Вернуть (итог прогона, тепловую карту)."""
    config = {**config, "seed": seed}
    model = EvacuationModel(config)
    recorder = MetricsRecorder(model)
    while not model.is_finished():
        model.step()
        recorder.record(model)
    result = recorder.summary(model)
    result["blocked"] = ",".join(sorted(model.blocked))
    return result, recorder.heatmap


def run_config(path, seeds):
    """Прогнать один конфиг со всеми seed. Вернуть строки CSV и среднюю тепловую карту."""
    config = load_config(path)
    rows, heat = [], None
    for seed in seeds:
        result, heatmap = run_once(config, seed)
        heat = heatmap if heat is None else heat + heatmap
        rows.append({
            "series": path.stem.split("_")[0],
            "config": path.stem,
            "mechanism": config.get("mechanism", "baseline"),
            "seed": seed,
            **result,
        })
    return rows, heat / len(seeds)


def describe(name, rows):
    """Строка для печати: T95 (среднее +- std) и сколько людей вышло в среднем."""
    share = np.mean([r["evacuated"] / r["n_agents"] for r in rows])
    t95 = [r["t95"] for r in rows if not np.isnan(r["t95"])]
    text = f"{name}: {len(rows)} прогонов, вышло {share:.0%}"
    if len(t95) == len(rows):
        text += f", T95 = {np.mean(t95):.1f} +- {np.std(t95):.1f} с"
    else:
        text += f", 95 % вышли только в {len(t95)} из {len(rows)} прогонов"
    return text


def write_csv(rows, out):
    """Записать строки в CSV; столбцы exit_<id> идут в конце, по алфавиту."""
    exit_columns = sorted({k for row in rows for k in row if k.startswith("exit_")
                           and k != "exit_cv"})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIRST_COLUMNS + exit_columns, restval=0)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Прогнать все конфигурации с несколькими seed и сохранить CSV."""
    parser = argparse.ArgumentParser(description="Пакетные прогоны")
    parser.add_argument("--config", nargs="+", default=["configs/base.yaml"],
                        help="конфиги, шаблоны вида configs/experiments/*.yaml или папки")
    parser.add_argument("--seeds", type=int, default=10, help="сколько прогонов на конфиг")
    parser.add_argument("--first-seed", type=int, default=1, help="seed первого прогона")
    parser.add_argument("--out", type=Path, default=Path("results/runs.csv"))
    args = parser.parse_args(argv)

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    heat_dir = args.out.parent / "heatmaps"
    heat_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in find_configs(args.config):
        try:
            config_rows, heat = run_config(path, seeds)
        except NotImplementedError as err:
            # например, механизм guides, пока проводник не готов
            print(f"Пропущен {path.name}: не реализовано ({err or 'NotImplementedError'})")
            continue
        rows += config_rows
        np.save(heat_dir / f"{path.stem}.npy", heat)
        print(describe(path.stem, config_rows))
    if not rows:
        raise SystemExit("Ни один конфиг не прогнан")
    write_csv(rows, args.out)
    print(f"Записано {len(rows)} строк в {args.out}")


if __name__ == "__main__":
    main()
