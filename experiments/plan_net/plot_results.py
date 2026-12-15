"""Графики оценки: среднее и стандартное отклонение по seed.

    python experiments/plan_net/plot_results.py --csv results/plan_net/evaluate.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

METRICS = (
    ("wall_f1", "F1 границы стен"),
    ("door_recall", "Полнота дверей"),
    ("walkable_iou", "IoU проходимого пола"),
    ("seconds", "Время разбора, с"),
)


def plot(csv_path, out_dir):
    """Один файл png на метрику. Пустые ячейки пропускаются."""
    with Path(csv_path).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for key, title in METRICS:
        grouped = defaultdict(list)
        for row in rows:
            raw = row.get(key, "")
            if raw == "":
                continue
            grouped[row["engine"]].append(float(raw))
        if not grouped:
            continue
        names = sorted(grouped)
        means = [sum(grouped[name]) / len(grouped[name]) for name in names]
        stds = [_std(grouped[name]) for name in names]
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.bar(names, means, yerr=stds, capsize=4, color=["#4c78a8", "#f58518"][: len(names)])
        axis.set_title(title)
        axis.set_ylabel(title)
        axis.set_xlabel("Разбор")
        figure.tight_layout()
        path = out_dir / f"{key}.png"
        figure.savefig(path)
        plt.close(figure)
        written.append(path)
    return written


def _std(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((item - mean) ** 2 for item in values) / (len(values) - 1)) ** 0.5


def main():
    """Построить графики по CSV оценки."""
    parser = argparse.ArgumentParser(description="Графики сравнения разбора")
    parser.add_argument("--csv", type=Path, default=Path("results/plan_net/evaluate.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/plan_net/figures"))
    args = parser.parse_args()
    for path in plot(args.csv, args.out):
        print(path)


if __name__ == "__main__":
    main()
