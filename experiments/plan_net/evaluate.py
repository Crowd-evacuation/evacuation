"""Сравнение классики и сети на тестовом сплите CubiCasa.

Ручных масок нет. Эталон — маска, собранная из SVG и прогнанная через тот же
стилизатор, что и обучение. Тестовый сплит в train.py не читается.

Метрики: F1 границы стен с допуском 2 пикселя, полнота дверей, IoU проходимого
пола, число выходов, время. Классика двери не размечает, её полнота дверей — 0.

    python experiments/plan_net/evaluate.py
"""

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from evacuation.floorplan import load_png_map
from evacuation.plan_net.config import load_config
from evacuation.plan_photo import photo_to_map

WALL, DOOR, CLUTTER = 1, 2, 4
TOLERANCE = 2


def evaluate(poster_dir, out, seeds, limit=None):
    """Посчитать таблицу по бланкам тестового сплита."""
    masks = _poster_pairs(poster_dir)
    if limit is not None:
        masks = masks[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not masks:
        out.write_text(
            "plan,engine,seed,wall_f1,door_recall,walkable_iou,exits_pred,exits_true,seconds\n",
            encoding="utf-8",
        )
        print("Нет тестовых бланков: оценка не посчитана")
        return []
    rows = []
    for image_path, mask_path in masks:
        gold = np.array(Image.open(mask_path))
        exits_true = _exit_truth(mask_path)
        for engine in ("classic", "net"):
            for seed in seeds:
                rows.append(_one(image_path, gold, engine, seed, exits_true))
    _write(out, rows)
    return rows


def boundary_f1(pred_wall, true_wall, tolerance=TOLERANCE):
    """F1 контуров. Совпадение, если граница попала в допуск tolerance пикселей."""
    pred_edge = _edge(pred_wall)
    true_edge = _edge(true_wall)
    if not pred_edge.any() and not true_edge.any():
        return 1.0
    if not pred_edge.any() or not true_edge.any():
        return 0.0
    near_true = ndimage.binary_dilation(true_edge, iterations=tolerance)
    near_pred = ndimage.binary_dilation(pred_edge, iterations=tolerance)
    precision = float((pred_edge & near_true).sum()) / float(pred_edge.sum())
    recall = float((true_edge & near_pred).sum()) / float(true_edge.sum())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def door_recall(pred_door, true_door, tolerance=TOLERANCE):
    """Доля эталонных дверей, которых касается предсказание с допуском."""
    marks, count = ndimage.label(true_door)
    if count == 0:
        return 1.0
    near = ndimage.binary_dilation(pred_door, iterations=tolerance)
    found = 0
    for index in range(1, count + 1):
        if (near & (marks == index)).any():
            found += 1
    return found / count


def walkable_iou(pred_floor, true_floor):
    """IoU проходимых пикселей."""
    intersection = np.logical_and(pred_floor, true_floor).sum()
    union = np.logical_or(pred_floor, true_floor).sum()
    if union == 0:
        return 1.0
    return float(intersection) / float(union)


def _one(image_path, gold, engine, seed, exits_true):
    started = time.perf_counter()
    error = ""
    exits_pred = ""
    try:
        image = photo_to_map(image_path, engine=engine)
        _grid, exits = load_png_map(_save_temp(image))
        exits_pred = len(exits)
    except (OSError, ValueError) as exc:
        error = str(exc)
        image = None
    seconds = time.perf_counter() - started
    if image is None:
        return _row(image_path, engine, seed, "", "", "", exits_pred, exits_true, seconds, error)
    map_wall = _resize_labels(_walls_from_map(image), gold.shape)
    pred_wall, pred_door = _class_view(image_path, engine, gold.shape, map_wall)
    return _row(
        image_path, engine, seed,
        f"{boundary_f1(pred_wall, gold == WALL):.4f}",
        f"{door_recall(pred_door, gold == DOOR):.4f}",
        f"{walkable_iou(~map_wall, (gold == 0) | (gold == CLUTTER)):.4f}",
        exits_pred, exits_true, f"{seconds:.3f}", error,
    )


def _class_view(image_path, engine, shape, map_wall):
    if engine != "net":
        return map_wall, np.zeros(shape, dtype=bool)
    from evacuation.plan_net.grid import label_mask

    labels = label_mask(image_path)
    if labels is None:
        return map_wall, np.zeros(shape, dtype=bool)
    resized = np.array(
        Image.fromarray(labels).resize((shape[1], shape[0]), Image.Resampling.NEAREST),
    )
    return (resized == WALL) | (resized == 3), resized == DOOR


def _walls_from_map(image):
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return (red < 80) & (green < 80) & (blue < 80)


def _resize_labels(mask, shape):
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    image = image.resize((shape[1], shape[0]), Image.Resampling.NEAREST)
    return np.array(image) > 0


def _edge(mask):
    eroded = ndimage.binary_erosion(mask)
    return mask & ~eroded


def _poster_pairs(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    pairs = []
    for mask_path in sorted(folder.glob("*_mask.png")):
        image_path = mask_path.with_name(mask_path.name.replace("_mask.png", ".png"))
        if image_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def _exit_truth(mask_path):
    meta = mask_path.with_suffix(".json")
    if not meta.is_file():
        return ""
    payload = json.loads(meta.read_text(encoding="utf-8"))
    if "exits" not in payload:
        return ""
    return payload["exits"]


def _save_temp(image):
    path = Path(tempfile.gettempdir()) / "plan_net_eval.png"
    Image.fromarray(image).save(path)
    return path


def _row(image_path, engine, seed, wall_f1, door_recall_value, iou, exits_pred, exits_true,
         seconds, error):
    return {
        "plan": Path(image_path).name,
        "engine": engine,
        "seed": seed,
        "wall_f1": wall_f1,
        "door_recall": door_recall_value,
        "walkable_iou": iou,
        "exits_pred": exits_pred,
        "exits_true": exits_true,
        "seconds": seconds,
        "error": error,
    }


def _write(path, rows):
    fields = list(rows[0]) if rows else [
        "plan", "engine", "seed", "wall_f1", "door_recall", "walkable_iou",
        "exits_pred", "exits_true", "seconds", "error",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main():
    """Сравнить classic и net на удержанных планах."""
    parser = argparse.ArgumentParser(description="Оценка разбора планов")
    parser.add_argument("--posters", type=Path, default=Path("data/plan_net/posters/test"))
    parser.add_argument("--out", type=Path, default=Path("results/plan_net/evaluate.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    load_config()
    evaluate(args.posters, args.out, args.seeds, args.limit)


if __name__ == "__main__":
    main()
