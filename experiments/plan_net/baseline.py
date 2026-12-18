"""Классический разбор фото: размер сетки, выходы и время.

Эталонных масок ещё нет, поэтому здесь нет F1 и IoU. Считается то, что
photo_to_map отдаёт модели: клетки, метры при 0,4 м, выходы, доля стен, время.
Папка data/bgu_plans/image подхватывается, если она есть.

    python experiments/plan_net/baseline.py
    python experiments/plan_net/baseline.py --tag head --append ~/Downloads/plan.jpg
"""

import argparse
import csv
import time
from pathlib import Path

from PIL import Image

from evacuation.floorplan import load_png_map
from evacuation.plan_photo import CELL_M, photo_to_map

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "plan_net" / "baseline.csv"
MAPS = ROOT / "results" / "plan_net" / "maps"
COLUMNS = (
    "code",
    "group",
    "image",
    "rows",
    "cols",
    "height_m",
    "width_m",
    "floor_m2",
    "n_exits",
    "exits",
    "wall_fraction",
    "seconds",
    "ok",
    "error",
)
SUFFIXES = {".jpg", ".jpeg", ".png"}


def sources(extra):
    """Контрольный снимок, планы из data/bgu_plans и пути, переданные в команду."""
    found = [("holdout", ROOT / "tests" / "fixtures" / "plan_holdout.jpg")]
    image_dir = ROOT / "data" / "bgu_plans" / "image"
    folder = image_dir if image_dir.is_dir() else ROOT / "data" / "bgu_plans"
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in SUFFIXES:
                found.append(("bgu", path))
    for raw in extra:
        found.append(("extra", Path(raw).expanduser()))
    return found


def measure(path, code, group):
    """Один прогон photo_to_map. Ошибка не роняет всю таблицу."""
    row = {name: "" for name in COLUMNS}
    row["code"] = code
    row["group"] = group
    row["image"] = path.name
    started = time.perf_counter()
    try:
        image = photo_to_map(path)
    except (OSError, ValueError) as exc:
        row["seconds"] = f"{time.perf_counter() - started:.3f}"
        row["ok"] = "0"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    MAPS.mkdir(parents=True, exist_ok=True)
    saved = MAPS / f"{code}_{path.stem}.png"
    Image.fromarray(image).save(saved)
    grid, exits = load_png_map(saved)
    rows, cols = grid.shape
    floor_cells = int((grid == 0).sum())
    row.update(
        {
            "rows": str(rows),
            "cols": str(cols),
            "height_m": f"{rows * CELL_M:.1f}",
            "width_m": f"{cols * CELL_M:.1f}",
            "floor_m2": f"{floor_cells * CELL_M * CELL_M:.1f}",
            "n_exits": str(len(exits)),
            "exits": ",".join(exits),
            "wall_fraction": f"{float(grid.mean()):.3f}",
            "seconds": f"{time.perf_counter() - started:.3f}",
            "ok": "1",
            "error": "",
        }
    )
    return row


def write_table(rows, append):
    """Дописать прогоны в baseline.csv. Новый файл получает заголовок."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new_file = not (append and OUT.exists())
    with OUT.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main():
    """Собрать таблицу классического разбора."""
    parser = argparse.ArgumentParser(description="Базовая линия классического разбора фото")
    parser.add_argument("--tag", default="worktree", help="метка кода в колонке code")
    parser.add_argument("--append", action="store_true", help="дописать в существующий CSV")
    parser.add_argument("images", nargs="*", help="дополнительные снимки, группа extra")
    args = parser.parse_args()
    rows = []
    for group, path in sources(args.images):
        if not path.is_file():
            missing = measure(path, args.tag, group)
            missing["error"] = "файл не найден"
            missing["ok"] = "0"
            missing["seconds"] = "0"
            rows.append(missing)
            print(f"{args.tag} {path.name}: нет файла")
            continue
        row = measure(path, args.tag, group)
        rows.append(row)
        size = f"{row['rows']}x{row['cols']}" if row["ok"] == "1" else "fail"
        print(f"{args.tag} {group} {path.name} {size} exits {row['exits']} {row['seconds']}s")
    write_table(rows, args.append)


if __name__ == "__main__":
    main()
