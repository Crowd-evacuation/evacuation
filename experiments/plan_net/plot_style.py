"""Примеры реалистичных бланков и сравнение стиля с фото без меток.

Пишет results/plan_net/style_metrics.csv и рисунки в results/plan_net/figures/.

    python experiments/plan_net/plot_style.py
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evacuation.plan_net.config import load_config
from evacuation.plan_net.grid import classes_to_walls

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "results" / "plan_net" / "style_metrics.csv"
FIGURES = ROOT / "results" / "plan_net" / "figures"
COLUMNS = (
    "source",
    "name",
    "thickness_p50",
    "floor_fraction",
    "ink_fraction",
    "share_floor",
    "share_wall",
    "share_door",
    "share_window",
    "share_clutter",
    "clutter_as_wall",
)
COLORS = np.array(
    [[255, 255, 255], [0, 0, 0], [0, 170, 255], [255, 150, 0], [190, 0, 160]],
    dtype=np.uint8,
)
BAR_COLORS = ["#d0d0d0", "#222222", "#00aee0", "#ff9600", "#be00a0"]
SHARE_KEYS = ("share_floor", "share_wall", "share_door", "share_window", "share_clutter")
SHARE_NAMES = ("пол", "стена", "дверь", "окно", "не стена")


def main():
    """Собрать таблицу, примеры обеих раскладок и столбчатые графики."""
    module = _load_stylize()
    cfg = load_config()
    style = cfg["stylize"]
    seed = int(style["seed"])
    count = int(style["examples"])
    look = module.load_style(cfg)
    rows = [_photo_row(frame) for frame in look["frames"]]
    posters = []
    for index in range(count):
        mask = module.synthetic_mask(seed + index * 17)
        poster, labels = module.stylize(mask, seed + index, cfg)
        posters.append((poster, labels))
        rows.append(_poster_row(cfg, module, poster, labels, f"seed_{seed + index}"))
    _write_csv(rows)
    FIGURES.mkdir(parents=True, exist_ok=True)
    _save_pair(
        FIGURES / "style_left.png",
        *_forced(module, cfg, seed, 1.0),
        "Легенда слева. Справа метка: малиновый — не стена",
    )
    _save_pair(
        FIGURES / "style_bottom.png",
        *_forced(module, cfg, seed + 1, 0.0),
        "Легенда снизу. Справа метка: малиновый — не стена",
    )
    _save_sheet(FIGURES / "style_examples.png", posters[:4])
    _plot(rows)
    _report(look, rows)


def _load_stylize():
    path = Path(__file__).resolve().parent / "stylize.py"
    spec = importlib.util.spec_from_file_location("plan_stylize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _photo_row(frame):
    row = {name: "" for name in COLUMNS}
    row.update({
        "source": "фото",
        "name": frame["name"],
        "thickness_p50": f"{frame['thickness_p50']:.5f}",
        "floor_fraction": f"{frame['floor_fraction']:.4f}",
        "ink_fraction": f"{frame['ink_fraction']:.4f}",
    })
    return row


def _poster_row(cfg, module, poster, labels, name):
    stats = module.frame_stats(poster, cfg)
    shares = _shares(labels)
    only = np.where(labels == 4, np.uint8(4), np.uint8(0))
    walls = classes_to_walls(
        only, 1, float(cfg["cell_fill_fraction"]), float(cfg["speck_fraction"]),
    )
    row = {key: "" for key in COLUMNS}
    row.update({
        "source": "бланк",
        "name": name,
        "thickness_p50": f"{stats['thickness_p50']:.5f}",
        "floor_fraction": f"{stats['floor_fraction']:.4f}",
        "ink_fraction": f"{stats['ink_fraction']:.4f}",
        "clutter_as_wall": str(int(walls.sum())),
    })
    row.update(shares)
    return row


def _shares(labels):
    total = max(1, labels.size)
    keys = (0, 1, 2, 3, 4)
    return {
        name: f"{float((labels == class_id).sum()) / total:.4f}"
        for name, class_id in zip(SHARE_KEYS, keys)
    }


def _forced(module, cfg, seed, probability):
    forced = {key: value for key, value in cfg.items()}
    forced["stylize"] = dict(cfg["stylize"])
    forced["stylize"]["legend_left_prob"] = probability
    poster, labels = module.stylize(module.synthetic_mask(seed), seed, forced)
    return poster, labels


def _write_csv(rows):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _save_pair(path, poster, labels, title):
    swatch = COLORS[np.clip(labels, 0, 4)]
    gap = 12
    canvas = Image.new(
        "RGB",
        (poster.shape[1] + swatch.shape[1] + gap, poster.shape[0] + 28),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title, fill=(20, 20, 20), font=_font(16))
    canvas.paste(Image.fromarray(poster), (0, 28))
    canvas.paste(Image.fromarray(swatch), (poster.shape[1] + gap, 28))
    canvas.save(path)


def _save_sheet(path, posters):
    tiles = []
    for poster, labels in posters:
        left = Image.fromarray(poster)
        right = Image.fromarray(COLORS[np.clip(labels, 0, 4)])
        left.thumbnail((420, 260))
        right.thumbnail((420, 260))
        tile = Image.new("RGB", (left.width + right.width + 8, 260), (255, 255, 255))
        tile.paste(left, (0, 0))
        tile.paste(right, (left.width + 8, 0))
        tiles.append(tile)
    width = max(tile.width for tile in tiles) + 12
    height = sum(tile.height + 8 for tile in tiles) + 8
    sheet = Image.new("RGB", (width, height), (230, 230, 230))
    top = 6
    for tile in tiles:
        sheet.paste(tile, (6, top))
        top += tile.height + 8
    sheet.save(path)


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    posters = [row for row in rows if row["source"] == "бланк"]
    photos = [row for row in rows if row["source"] == "фото"]
    means = [float(np.mean([float(row[key]) for row in posters])) for key in SHARE_KEYS]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(SHARE_NAMES, means, color=BAR_COLORS)
    axis.set_ylim(0, 1)
    axis.set_ylabel("доля пикселей метки")
    axis.set_title("Классы на бланках")
    figure.tight_layout()
    figure.savefig(FIGURES / "style_class_share.png", dpi=120)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    _grouped(axes[0], photos, posters, "thickness_p50", "Толщина штриха, доля стороны")
    _grouped(axes[1], photos, posters, "floor_fraction", "Доля светлого")
    figure.tight_layout()
    figure.savefig(FIGURES / "style_thickness.png", dpi=120)
    plt.close(figure)


def _grouped(axis, photos, posters, key, title):
    if photos:
        photo = np.array([float(row[key]) for row in photos], dtype=float)
    else:
        photo = np.array([0.0])
    poster = np.array([float(row[key]) for row in posters], dtype=float)
    axis.bar(
        ["фото", "бланк"],
        [float(photo.mean()), float(poster.mean())],
        yerr=[float(photo.std()), float(poster.std())],
        color=["#4c78a8", "#f58518"],
        capsize=4,
    )
    axis.set_title(title)


def _report(look, rows):
    photos = [row for row in rows if row["source"] == "фото"]
    posters = [row for row in rows if row["source"] == "бланк"]
    paper = ", ".join(str(channel) for channel in look["paper"])
    ink = ", ".join(str(channel) for channel in look["ink"])
    red = ", ".join(str(channel) for channel in look["red"])
    green = ", ".join(str(channel) for channel in look["green"])
    print(f"Источник стиля: {look['source']}, фото: {look['n_photos']}")
    if look.get("palette"):
        centers = "; ".join(
            f"{color} {weight:.2f}" for color, weight in zip(look["palette"], look["weights"])
        )
        print(f"k-means: {centers}")
    print(f"Рисунок: бумага {paper}; чернила {ink}; красный {red}; зелёный {green}")
    print("источник  n  толщина p50  светлый пол  пол  стена  дверь  окно  не стена")
    _line("фото", photos, False)
    _line("бланк", posters, True)
    leaked = sum(int(row["clutter_as_wall"]) for row in posters)
    print(f"Класс «не стена» в клетки не попадает: лишних стен {leaked}.")
    train = ROOT / "data" / "plan_net" / "posters" / "train"
    masks = sorted(train.glob("*_mask.png")) if train.is_dir() else []
    if masks:
        sample = np.array(Image.open(masks[0]))
        print(f"Уже записанные бланки: максимальный класс {int(sample.max())} ({masks[0].name}).")
    print(f"Таблица: {CSV_PATH}")
    print(f"Рисунки: {FIGURES}")


def _line(name, rows, with_shares):
    if not rows:
        print(f"{name}  0")
        return
    thick = _mean_std(rows, "thickness_p50")
    light = _mean_std(rows, "floor_fraction")
    if not with_shares:
        print(f"{name}  {len(rows)}  {thick}  {light}")
        return
    shares = "  ".join(_mean_std(rows, key) for key in SHARE_KEYS)
    print(f"{name}  {len(rows)}  {thick}  {light}  {shares}")


def _mean_std(rows, key):
    values = np.array([float(row[key]) for row in rows], dtype=float)
    return f"{values.mean():.4f}±{values.std():.4f}"


def _font(size):
    from matplotlib import font_manager

    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size=size)


if __name__ == "__main__":
    main()
