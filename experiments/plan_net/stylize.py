"""Бланк эвакуации: стиль с реальных фото, без ручных меток.

Класс 4 — «не стена»: штриховка, текст, легенда, таблица, стрелки, маршруты, значки.
Он гнётся вместе с планом. Шум, JPEG и свет портят только картинку.
Один seed даёт один и тот же бланк. Тексты — шрифтом DejaVu из matplotlib.

    python experiments/plan_net/stylize.py --sheet results/plan_net/style_sheet.png
"""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

from evacuation.plan_net.config import load_config

WALL, DOOR, WINDOW, CLUTTER = 1, 2, 3, 4
_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_CACHE = {}


def stylize(mask, seed, cfg=None):
    """Бланк и метка того же размера. Геометрия общая, фотопомехи только у бланка."""
    full = cfg or load_config()
    style = full["stylize"]
    rng = np.random.default_rng(int(seed))
    look = _cached_style(full)
    poster, labels = _compose(np.asarray(mask), rng, style, look)
    poster, labels = _warp_pair(poster, labels, rng, style)
    return _photograph(poster, rng, style), labels


def synthetic_mask(seed):
    """Простой этаж, чтобы показать стиль без скачанного CubiCasa."""
    rng = np.random.default_rng(int(seed))
    height = int(rng.integers(280, 420))
    width = int(rng.integers(480, 700))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[16:height - 16, 16:width - 16] = WALL
    mask[24:height - 24, 24:width - 24] = 0
    corridor_y = int(height * float(rng.uniform(0.42, 0.58)))
    mask[corridor_y:corridor_y + 22, 24:width - 24] = WALL
    mask[corridor_y + 5:corridor_y + 17, 32:width - 32] = 0
    for index, col in enumerate(range(70, width - 80, int(rng.integers(70, 110)))):
        mask[24:corridor_y, col:col + 6] = WALL
        mask[corridor_y + 22:height - 24, col:col + 6] = WALL
        gap = corridor_y + 5
        mask[gap:gap + 12, col:col + 6] = DOOR
        if index % 2 == 0:
            mask[16:24, col + 16:col + 48] = WINDOW
    return mask


def load_style(cfg=None):
    """Стиль бланка из фото в конфиге. Повторный вызов в том же процессе берёт кэш."""
    return _cached_style(cfg or load_config())


def extract_style(folder, seed, cfg):
    """Палитра k-means, толщина длинных тёмных штрихов и доля светлого пола.

    folder — папка фото без меток. Пустая папка даёт запасной стиль из конфига.
    """
    rng = np.random.default_rng(int(seed))
    paths = _images(folder)
    if not paths:
        return _fallback(cfg, rng)
    pixels = []
    frames = []
    chunks = []
    per_image = max(80, int(cfg["palette_samples"]) // len(paths))
    for path in paths:
        try:
            rgb = np.asarray(Image.open(path).convert("RGB"))
        except OSError:
            continue
        pixels.append(_sample_pixels(_small(rgb, int(cfg["style_side"])), rng, per_image))
        measured = _measure(_stride(rgb, int(cfg["thickness_side"])), cfg)
        chunks.append(measured["samples"])
        frames.append({
            "name": path.name,
            "thickness_p50": float(np.median(measured["samples"])),
            "floor_fraction": measured["floor_fraction"],
            "ink_fraction": measured["ink_fraction"],
            "paper": measured["paper"],
            "ink": measured["ink"],
            "red": measured["red"],
            "green": measured["green"],
            "blue": measured["blue"],
        })
    if not frames:
        return _fallback(cfg, rng)
    centers, weights = _kmeans(
        np.concatenate(pixels), int(cfg["palette_k"]), rng, int(cfg["kmeans_steps"]),
    )
    thickness = np.concatenate(chunks)
    if thickness.size > 3000:
        thickness = thickness[rng.choice(thickness.size, size=3000, replace=False)]
    p25, p50, p75 = (float(value) for value in np.percentile(thickness, [25, 50, 75]))
    return {
        "paper": _median_named(frames, "paper", cfg["fallback_paper"]),
        "ink": _median_named(frames, "ink", cfg["fallback_ink"]),
        "red": _median_named(frames, "red", cfg["fallback_red"]),
        "green": _median_named(frames, "green", cfg["fallback_green"]),
        "blue": _median_named(frames, "blue", cfg["fallback_blue"]),
        "palette": [_as_rgb(row) for row in centers],
        "weights": [float(value) for value in weights],
        "thickness": thickness.astype(np.float32),
        "thickness_p25": p25,
        "thickness_p50": p50,
        "thickness_p75": p75,
        "floor_fraction": float(np.mean([row["floor_fraction"] for row in frames])),
        "ink_fraction": float(np.mean([row["ink_fraction"] for row in frames])),
        "frames": frames,
        "source": "photos",
        "n_photos": len(frames),
    }


def frame_stats(rgb, cfg):
    """Толщина длинных тёмных штрихов и доля светлого на одном кадре, без меток."""
    style = cfg["stylize"] if "palette_k" not in cfg else cfg
    measured = _measure(_stride(np.asarray(rgb), int(style["thickness_side"])), style)
    return {
        "thickness_p50": float(np.median(measured["samples"])),
        "floor_fraction": measured["floor_fraction"],
        "ink_fraction": measured["ink_fraction"],
        "samples": measured["samples"],
    }


def save_sheet(path, count, seed, prepared=None, holdout=None):
    """Лист: бланк и его метка. Если есть подготовленный CubiCasa, берутся его маски."""
    cfg = load_config()
    masks = _prepared_masks(prepared, count, seed) if prepared else []
    while len(masks) < count:
        masks.append(synthetic_mask(seed + len(masks) * 17))
    tiles = []
    for index, mask in enumerate(masks[:count]):
        poster, labels = stylize(mask, seed + index, cfg)
        tiles.append(_pair_tile(poster, labels))
    sheet = _stack(tiles)
    if holdout and Path(holdout).is_file():
        photo = Image.open(holdout).convert("RGB")
        photo.thumbnail((sheet.width, sheet.height // 3))
        canvas = Image.new("RGB", (sheet.width, sheet.height + photo.height + 16), (240, 240, 240))
        canvas.paste(sheet, (0, 0))
        canvas.paste(photo, ((sheet.width - photo.width) // 2, sheet.height + 8))
        sheet = canvas
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def apply_tree(source, destination, seed, plan_side):
    """Сделать бланк и метку для каждого плана в train, val и test."""
    cfg = load_config()
    written = 0
    for split in ("train", "val", "test"):
        folder = Path(source) / split
        if not folder.is_dir():
            continue
        out = Path(destination) / split
        out.mkdir(parents=True, exist_ok=True)
        for mask_path in sorted(folder.glob("*_mask.png")):
            stem = mask_path.name.replace("_mask.png", "")
            mask = np.array(Image.open(mask_path))
            mask = _fit_mask(mask, plan_side)
            file_seed = seed + sum(stem.encode("utf-8")) % 100000
            poster, labels = stylize(mask, file_seed, cfg)
            Image.fromarray(poster).save(out / f"{stem}.png")
            Image.fromarray(labels).save(out / f"{stem}_mask.png")
            written += 1
            if written % 50 == 0:
                print(f"бланков: {written}")
    return written


def _cached_style(full):
    style = full["stylize"]
    folder = _resolve(full["root"], style["photos"])
    key = (str(folder), int(style["seed"]), _stamp(folder))
    if key not in _CACHE:
        _CACHE[key] = extract_style(folder, int(style["seed"]), style)
    return _CACHE[key]


def _resolve(root, raw):
    path = Path(raw)
    if path.is_absolute():
        return path
    return Path(root) / path


def _images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in _SUFFIXES
    )


def _stamp(folder):
    found = []
    for path in _images(folder):
        stat = path.stat()
        found.append((path.name, stat.st_size, stat.st_mtime_ns))
    return tuple(found)


def _fallback(cfg, rng):
    p50 = float(cfg["fallback_thickness"])
    spread = float(cfg["fallback_spread"])
    samples = rng.uniform(p50 - spread, p50 + spread, size=64).astype(np.float32)
    return {
        "paper": _as_rgb(cfg["fallback_paper"]),
        "ink": _as_rgb(cfg["fallback_ink"]),
        "red": _as_rgb(cfg["fallback_red"]),
        "green": _as_rgb(cfg["fallback_green"]),
        "blue": _as_rgb(cfg["fallback_blue"]),
        "palette": [],
        "weights": [],
        "thickness": samples,
        "thickness_p25": p50 - spread,
        "thickness_p50": p50,
        "thickness_p75": p50 + spread,
        "floor_fraction": float(cfg["fallback_floor"]),
        "ink_fraction": 0.0,
        "frames": [],
        "source": "fallback",
        "n_photos": 0,
    }


def _small(rgb, side):
    height, width = rgb.shape[:2]
    scale = side / max(height, width)
    if scale >= 1:
        return rgb
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))


def _stride(rgb, side):
    factor = max(1, int(max(rgb.shape[:2]) // int(side)))
    if factor == 1:
        return rgb
    return rgb[::factor, ::factor]


def _sample_pixels(rgb, rng, count):
    flat = rgb.reshape(-1, 3)
    count = min(int(count), len(flat))
    return flat[rng.choice(len(flat), size=count, replace=False)]


def _kmeans(pixels, k, rng, steps):
    pixels = pixels.astype(np.float32)
    k = min(int(k), len(pixels))
    centers = pixels[rng.choice(len(pixels), size=k, replace=False)].copy()
    labels = np.zeros(len(pixels), dtype=np.int32)
    for _ in range(int(steps)):
        distance = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distance.argmin(axis=1)
        for index in range(k):
            chosen = labels == index
            if not np.any(chosen):
                centers[index] = pixels[int(rng.integers(0, len(pixels)))]
                continue
            centers[index] = pixels[chosen].mean(axis=0)
    weights = np.bincount(labels, minlength=k).astype(np.float32)
    weights /= max(1.0, float(weights.sum()))
    return centers, weights


def _median_named(frames, name, fallback):
    rows = [frame[name] for frame in frames if frame.get(name)]
    if not rows:
        return _as_rgb(fallback)
    return _as_rgb(np.median(np.asarray(rows, dtype=np.float32), axis=0))


def _as_rgb(color):
    return [int(np.clip(round(float(channel)), 0, 255)) for channel in color]


def _measure(rgb, cfg):
    values = rgb.astype(np.float32)
    mean = values.mean(axis=2)
    paper = float(np.percentile(mean, float(cfg["paper_percentile"])))
    saturation = values.max(axis=2) - values.min(axis=2)
    ink = (mean < paper - float(cfg["ink_drop"])) & (saturation < float(cfg["ink_sat_max"]))
    ref = max(rgb.shape[:2])
    span = max(8, int(float(cfg["wall_span_fraction"]) * ref))
    span = min(span, max(8, ref // 4))
    horizontal = ndimage.binary_opening(ink, structure=np.ones((1, span), dtype=bool))
    vertical = ndimage.binary_opening(ink, structure=np.ones((span, 1), dtype=bool))
    parts = [part for part in (_column_runs(horizontal), _column_runs(vertical.T)) if part.size]
    lengths = np.concatenate(parts) if parts else np.array([], dtype=np.int32)
    cap = max(1, int(float(cfg["thickness_max_fraction"]) * ref))
    lengths = lengths[(lengths >= 1) & (lengths <= cap)]
    if lengths.size == 0:
        samples = np.full(32, float(cfg["fallback_thickness"]), dtype=np.float32)
    else:
        samples = (lengths / float(ref)).astype(np.float32)
    dark = float(np.percentile(mean, 8))
    mid = 0.5 * (paper + min(paper - float(cfg["ink_drop"]), dark))
    height, width = mean.shape
    row0, row1 = int(height * 0.1), max(int(height * 0.9), 1)
    col0, col1 = int(width * 0.1), max(int(width * 0.9), 1)
    crop = mean[row0:row1, col0:col1]
    floor_fraction = float((crop >= mid).mean()) if crop.size else 0.0
    return {
        "samples": samples,
        "floor_fraction": floor_fraction,
        "ink_fraction": float(ink.mean()),
        "paper": _tone(values, saturation, "paper", cfg),
        "ink": _tone(values, saturation, "ink", cfg),
        "red": _tone(values, saturation, "red", cfg),
        "green": _tone(values, saturation, "green", cfg),
        "blue": _tone(values, saturation, "blue", cfg),
    }


def _tone(values, saturation, name, cfg):
    luminance = values @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    gap = float(cfg["color_gap"])
    if name == "paper":
        mask = (luminance >= np.percentile(luminance, float(cfg["paper_percentile"])))
        mask &= saturation < float(cfg["ink_sat_max"])
        fallback = cfg["fallback_paper"]
    elif name == "ink":
        mask = luminance <= np.percentile(luminance, float(cfg["ink_percentile"]))
        mask &= saturation < float(cfg["ink_sat_max"])
        fallback = cfg["fallback_ink"]
    elif name == "red":
        mask = values[:, :, 0] > values[:, :, 1] + gap
        mask &= values[:, :, 0] > values[:, :, 2] + gap
        fallback = cfg["fallback_red"]
    elif name == "green":
        mask = (values[:, :, 1] >= values[:, :, 0]) & (values[:, :, 1] >= values[:, :, 2])
        mask &= saturation >= gap
        fallback = cfg["fallback_green"]
    else:
        mask = (values[:, :, 2] >= values[:, :, 0]) & (values[:, :, 2] >= values[:, :, 1])
        mask &= saturation >= gap
        fallback = cfg["fallback_blue"]
    minimum = 0.0 if name in ("paper", "ink") else float(cfg["accent_min_fraction"])
    if float(mask.mean()) < minimum or not np.any(mask):
        return _as_rgb(fallback)
    return _as_rgb(np.median(values[mask], axis=0))


def _column_runs(mask):
    found = []
    for line in mask.T:
        if not line.any():
            continue
        cuts = np.diff(np.concatenate([[False], line, [False]]).astype(np.int8))
        found.append(np.nonzero(cuts == -1)[0] - np.nonzero(cuts == 1)[0])
    if not found:
        return np.array([], dtype=np.int32)
    return np.concatenate(found)


def _compose(mask, rng, cfg, look):
    side = max(mask.shape)
    thickness = _wall_px(look, rng, side, cfg)
    colors = _jitter_colors(look, rng, cfg)
    plan = _thin_plan(mask, thickness, colors["ink"], colors["paper"])
    left_legend = float(rng.random()) < float(cfg["legend_left_prob"])
    if left_legend:
        margin_left = int(plan.shape[1] * float(cfg["margin_left"]))
        margin_bottom = int(plan.shape[0] * float(cfg["margin_bottom"]))
    else:
        margin_left = int(plan.shape[1] * float(cfg["margin_stamp"]))
        margin_bottom = int(plan.shape[0] * float(cfg["margin_bottom_wide"]))
    margin_top = int(plan.shape[0] * float(cfg["margin_top"]))
    margin_left = max(margin_left, 8)
    margin_top = max(margin_top, 16)
    margin_bottom = max(margin_bottom, 24)
    height = plan.shape[0] + margin_top + margin_bottom
    width = plan.shape[1] + margin_left + 12
    poster = np.empty((height, width, 3), dtype=np.uint8)
    poster[:] = colors["paper"]
    labels = np.zeros((height, width), dtype=np.uint8)
    poster[margin_top:margin_top + plan.shape[0], margin_left:margin_left + plan.shape[1]] = plan
    labels[margin_top:margin_top + plan.shape[0], margin_left:margin_left + plan.shape[1]] = mask
    _draw_overlay(
        poster, labels, rng, cfg, colors, margin_left, margin_top, margin_bottom, left_legend,
    )
    return poster, labels


def _wall_px(look, rng, side, cfg):
    samples = np.asarray(look["thickness"], dtype=np.float32)
    fraction = float(samples[int(rng.integers(0, samples.size))])
    pixels = round(fraction * side)
    return int(np.clip(pixels, int(cfg["wall_px_min"]), int(cfg["wall_px_max"])))


def _jitter_colors(look, rng, cfg):
    frames = [frame for frame in look["frames"] if frame.get("paper")]
    base = frames[int(rng.integers(0, len(frames)))] if frames else look
    amount = float(cfg["color_shift"]) * 255.0
    colors = {}
    for name in ("paper", "ink", "red", "green", "blue"):
        shift = rng.normal(0, amount, size=3)
        colors[name] = _as_rgb(np.asarray(base[name], dtype=np.float32) + shift)
    return colors


def _thin_plan(mask, thickness, ink, paper):
    wall = mask == WALL
    core = ndimage.binary_erosion(wall, iterations=max(1, int(thickness)))
    edge = wall & ~core if core.any() else wall
    image = np.empty((*mask.shape, 3), dtype=np.uint8)
    image[:] = paper
    image[edge] = ink
    image[mask == WINDOW] = ink
    return image


def _draw_overlay(poster, labels, rng, cfg, colors, left, top, bottom, left_legend):
    height, width = poster.shape[:2]
    image = Image.fromarray(poster)
    clutter = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    pen = ImageDraw.Draw(clutter)
    title = _font(max(10, min(width // 48, max(10, top - 4))))
    body = _font(max(9, width // 70))
    _header(draw, pen, width, top, colors, title)
    plan_box = (top, left, poster.shape[0] - bottom - top, width - left - 12)
    if left_legend:
        legend = (2, top, max(3, left - 2), height - bottom)
        table = (2, height - bottom, width - 2, height - 2)
    else:
        band = int(bottom * float(cfg["legend_band"]))
        legend = (2, height - bottom, width - 2, height - bottom + band)
        table = (2, height - bottom + band, width - 2, height - 2)
        if left > 16:
            _text(draw, pen, (2, top + 2), "БГУ", colors["ink"], body)
    _legend(draw, pen, legend, colors, body, left_legend)
    _table(draw, pen, table, colors, body, int(cfg["table_rows"]))
    rooms = _rooms(labels, plan_box)
    _numbers(draw, pen, rooms, rng, colors, body, width)
    _floor_name(draw, pen, rooms, rng, colors, title)
    _route(draw, pen, labels, plan_box, colors, cfg)
    _hatch(draw, pen, labels, rooms, colors, cfg, plan_box[2])
    _icons(draw, pen, rooms, rng, colors, cfg, max(height, width))
    poster[:] = np.asarray(image)
    mask = np.asarray(clutter) > 0
    labels[mask & (labels == 0)] = CLUTTER


def _header(draw, pen, width, header, colors, font):
    draw.rectangle((0, 0, width, header), fill=_rgb(colors["red"]))
    _text(draw, pen, (8, max(1, header // 2 - 8)), "ПЛАН ЭВАКУАЦИИ", (255, 255, 255), font)


def _legend(draw, pen, box, colors, font, left_side):
    x0, y0, x1, y1 = box
    if x1 - x0 < 24 or y1 - y0 < 20:
        return
    ink, red = colors["ink"], colors["red"]
    _text(draw, pen, (x0 + 2, y0 + 1), "ОБОЗНАЧЕНИЯ", ink, font)
    rows = (
        ("solid", "основной путь"),
        ("dash", "запасный путь"),
        ("hatch", "лестница"),
        ("exit", "выход"),
        ("tri", "огнетушитель"),
        ("phone", "телефон"),
    )
    if left_side:
        step = max(14, (y1 - y0 - 16) // len(rows))
        for index, (kind, caption) in enumerate(rows):
            y = y0 + 16 + index * step
            if y > y1 - 10:
                break
            _symbol(draw, pen, kind, x0 + 4, y, x0 + 28, colors)
            _text(draw, pen, (x0 + 32, y - 6), caption, ink, font)
        _chip(draw, pen, x0 + 4, y1 - 22, min(x1 - 4, x0 + 70), red, font)
        return
    slot = max(36, (x1 - x0) // len(rows))
    for index, (kind, caption) in enumerate(rows):
        x = x0 + index * slot
        _symbol(draw, pen, kind, x + 4, y0 + 16, x + min(28, slot - 8), colors)
        _text(draw, pen, (x + 4, y0 + 24), caption.split()[0], ink, font)


def _symbol(draw, pen, kind, x, y, x2, colors):
    ink, green, red, blue = colors["ink"], colors["green"], colors["red"], colors["blue"]
    if kind == "solid":
        _line(draw, pen, (x, y, x2, y), green, 3)
    elif kind == "dash":
        cursor = x
        while cursor < x2:
            _line(draw, pen, (cursor, y, min(cursor + 6, x2), y), green, 2)
            cursor += 10
    elif kind == "hatch":
        for offset in range(0, 10, 3):
            _line(draw, pen, (x, y - 4 + offset, x2, y - 4 + offset), ink, 1)
    elif kind == "exit":
        _rect(draw, pen, (x, y - 6, x + 12, y + 6), green, 2)
    elif kind == "tri":
        _poly(draw, pen, [(x + 6, y - 7), (x, y + 6), (x + 12, y + 6)], red)
    else:
        _ellipse(draw, pen, (x, y - 6, x + 12, y + 6), blue)


def _chip(draw, pen, x, y, x2, red, font):
    if x2 - x < 16:
        return
    draw.rectangle((x, y, x2, y + 18), fill=_rgb(red))
    pen.rectangle((x, y, x2, y + 18), fill=255)
    _text(draw, pen, (x + 4, y + 2), "101  112", (255, 255, 255), font)


def _table(draw, pen, box, colors, font, rows):
    x0, y0, x1, y1 = box
    if x1 - x0 < 40 or y1 - y0 < 24:
        return
    ink = colors["ink"]
    _rect(draw, pen, (x0, y0, x1, y1), colors["red"], 2)
    _text(draw, pen, (x0 + 6, y0 + 2), "ИНСТРУКЦИЯ", ink, font)
    top = y0 + 16
    _line(draw, pen, (x0, top, x1, top), ink, 1)
    _line(draw, pen, (x0 + int(0.08 * (x1 - x0)), top, x0 + int(0.08 * (x1 - x0)), y1), ink, 1)
    split = x0 + int(0.72 * (x1 - x0))
    _line(draw, pen, (split, top, split, y1), ink, 1)
    words = ("выйти к лестнице", "сообщить", "ждать расчёт", "проверить выход")
    gap = max(8, (y1 - top) // (rows + 1))
    for index in range(rows):
        y = top + gap * (index + 1)
        if y >= y1 - 2:
            break
        _line(draw, pen, (x0, y, x1, y), ink, 1)
        _text(draw, pen, (x0 + 4, y - gap + 2), str(index + 1), ink, font)
        _text(draw, pen, (x0 + int(0.1 * (x1 - x0)), y - gap + 2), words[index % 4], ink, font)
        _text(draw, pen, (split + 4, y - gap + 2), "пост", ink, font)


def _rooms(labels, box):
    top, left, height, width = box
    if height < 8 or width < 8:
        return []
    view = labels[top:top + height, left:left + width]
    free = view == 0
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
    marks, count = ndimage.label(free)
    found = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(marks == index)
        if ys.size < 40:
            continue
        found.append((
            int(ys.size),
            int(ys.mean()) + top,
            int(xs.mean()) + left,
            int(ys.min()) + top,
            int(ys.max()) + top,
            int(xs.min()) + left,
            int(xs.max()) + left,
        ))
    found.sort(reverse=True)
    return found


def _numbers(draw, pen, rooms, rng, colors, font, width):
    radius = max(6, width // 80)
    for room in rooms[:12]:
        _area, row, col = room[:3]
        _ellipse(
            draw, pen, (col - radius, row - radius, col + radius, row + radius), colors["ink"],
        )
        _text(draw, pen, (col - 4, row - 6), str(int(rng.integers(1, 18))), colors["ink"], font)


def _floor_name(draw, pen, rooms, rng, colors, font):
    if not rooms:
        return
    _area, row, col = rooms[0][:3]
    _text(draw, pen, (col - 8, row - 22), f"{int(rng.integers(1, 7))} ЭТАЖ", colors["ink"], font)


def _route(draw, pen, labels, box, colors, cfg):
    top, left, height, width = box
    if height < 8 or width < 8:
        return
    view = labels[top:top + height, left:left + width]
    open_space = (view == 0) | (view == DOOR)
    best = None
    for row, flags in enumerate(open_space):
        for start, end in _true_runs(flags):
            if best is None or end - start > best[0]:
                best = (end - start, row, start, end)
    if best is None or best[0] < float(cfg["route_min_fraction"]) * width:
        return
    _length, row, start, end = best
    y = top + row
    x0 = left + start
    x1 = left + end - 1
    thick = max(2, int(float(cfg["route_width_fraction"]) * max(labels.shape)))
    green = colors["green"]
    _line(draw, pen, (x0, y, x1, y), green, thick)
    dash_y = min(labels.shape[0] - 2, y + thick + 3)
    mark = max(4, int(0.02 * max(1, x1 - x0)))
    cursor = x0
    while cursor < x1:
        stop = min(cursor + mark, x1)
        _line(draw, pen, (cursor, dash_y, stop, dash_y), green, max(1, thick - 1))
        cursor += mark + max(3, mark // 2)
    step = max(mark * 2, (x1 - x0) // 8)
    for x in range(x0 + step, x1 - 4, step):
        _poly(draw, pen, [(x + mark, y), (x, y - mark // 2), (x, y + mark // 2)], green)
    size = max(4, int(float(cfg["icon_fraction"]) * max(labels.shape)))
    _exit_mark(draw, pen, x0 + 2, y, size, green)
    _exit_mark(draw, pen, max(x0 + 2, x1 - size * 2), y, size, green)


def _exit_mark(draw, pen, x, y, size, color):
    _rect(draw, pen, (x, y - size, x + size, y + size), color, max(1, size // 4))
    _poly(draw, pen, [(x + size - 2, y), (x + 2, y - size // 2), (x + 2, y + size // 2)], color)


def _hatch(draw, pen, labels, rooms, colors, cfg, plan_h):
    side = max(8, int(float(cfg["hatch_side_fraction"]) * max(plan_h, 1)))
    gap = max(2, int(float(cfg["hatch_gap_fraction"]) * max(plan_h, 1)))
    drawn = 0
    for room in rooms:
        if drawn >= int(cfg["hatch_count"]):
            break
        _area, _cy, _cx, y0, y1, x0, x1 = room
        if min(y1 - y0, x1 - x0) < side // 2:
            continue
        top = min(y0 + 2, max(y0, y1 - side))
        left = min(x0 + 2, max(x0, x1 - side))
        patch = labels[top:top + side, left:left + side]
        if patch.size == 0 or float((patch == 0).mean()) < 0.7:
            continue
        for y in range(top + 2, top + side - 1, gap):
            _line(draw, pen, (left + 2, y, left + side - 2, y), colors["ink"], 1)
        drawn += 1


def _icons(draw, pen, rooms, rng, colors, cfg, side):
    size = max(4, int(float(cfg["icon_fraction"]) * side))
    picks = rooms[:int(cfg["icon_count"])]
    for index, room in enumerate(picks):
        row, col = room[1], room[2]
        color = colors["red"] if rng.random() < 0.5 else colors["blue"]
        shift = size * 2 * (1 if index % 2 == 0 else -1)
        cx, cy = col + shift, row + size
        _poly(draw, pen, [(cx, cy - size), (cx - size, cy + size), (cx + size, cy + size)], color)


def _text(draw, pen, xy, text, fill, font):
    draw.text(xy, text, fill=_rgb(fill), font=font)
    pen.text(xy, text, fill=255, font=font)


def _line(draw, pen, xy, fill, width):
    draw.line(xy, fill=_rgb(fill), width=int(width))
    pen.line(xy, fill=255, width=int(width))


def _rect(draw, pen, box, fill, width):
    draw.rectangle(box, outline=_rgb(fill), width=int(width))
    pen.rectangle(box, outline=255, width=int(width))


def _poly(draw, pen, points, fill):
    draw.polygon(points, fill=_rgb(fill))
    pen.polygon(points, fill=255)


def _ellipse(draw, pen, box, fill):
    draw.ellipse(box, outline=_rgb(fill))
    pen.ellipse(box, outline=255)


def _rgb(color):
    return tuple(int(channel) for channel in color)


def _true_runs(flags):
    if not flags.any():
        return
    cuts = np.diff(np.concatenate([[False], flags, [False]]).astype(np.int8))
    starts = np.nonzero(cuts == 1)[0]
    ends = np.nonzero(cuts == -1)[0]
    for start, end in zip(starts, ends):
        yield int(start), int(end)


def _warp_pair(poster, labels, rng, cfg):
    height, width = poster.shape[:2]
    jitter = float(cfg["perspective"]) * max(height, width)
    source = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], float)
    shift = rng.normal(0, jitter, size=source.shape)
    target = source + shift
    if not _quad_ok(target):
        target = source + shift * 0.35
    if not _quad_ok(target):
        target = source
    fill = tuple(int(channel) for channel in poster[height // 2, width // 2])
    matrix = _homography(source, target)
    warped = _resample(poster, matrix, order=1, cval=fill)
    moved = _resample(labels, matrix, order=0, cval=0)
    angle = float(rng.uniform(-float(cfg["rotation_deg"]), float(cfg["rotation_deg"])))
    poster_image = Image.fromarray(warped).rotate(
        angle, expand=True, fillcolor=fill, resample=Image.Resampling.BICUBIC,
    )
    label_image = Image.fromarray(moved).rotate(
        angle, expand=True, fillcolor=0, resample=Image.Resampling.NEAREST,
    )
    return np.array(poster_image), np.array(label_image)


def _photograph(poster, rng, cfg):
    radius = _span(rng, cfg["blur_sigma"])
    image = Image.fromarray(poster)
    if radius > 0.05:
        image = image.filter(ImageFilter.GaussianBlur(radius=radius))
    array = np.asarray(image).astype(np.float32) / 255.0
    shadow = _span(rng, cfg["shadow"])
    height, width = array.shape[:2]
    horizontal = np.linspace(1 - shadow, 1.0, width, dtype=np.float32)
    cross = float(rng.uniform(float(cfg["shadow_cross"]), 1.0))
    vertical = np.linspace(1 - shadow * cross, 1.0, height, dtype=np.float32)
    if rng.random() < 0.5:
        horizontal = horizontal[::-1]
    if rng.random() < 0.5:
        vertical = vertical[::-1]
    array *= horizontal[None, :, None]
    array *= vertical[:, None, None]
    row = int(rng.integers(0, height))
    col = int(rng.integers(0, width))
    yy, xx = np.ogrid[:height, :width]
    sigma = float(cfg["glare_radius"]) * max(height, width)
    spot = np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2 * sigma ** 2))
    array += float(cfg["glare"]) * spot[..., None]
    gain = rng.uniform(1 - float(cfg["color_gain"]), 1 + float(cfg["color_gain"]), size=3)
    bias = rng.normal(0, float(cfg["color_shift"]), size=3)
    array = array * gain.astype(np.float32) + bias.astype(np.float32)
    array += rng.normal(0, _span(rng, cfg["noise_std"]), size=array.shape).astype(np.float32)
    array = np.clip(array, 0, 1)
    picture = Image.fromarray((array * 255).astype(np.uint8))
    quality = int(np.clip(round(_span(rng, cfg["jpeg_quality"])), 40, 95))
    buffer = BytesIO()
    picture.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"))


def _span(rng, value):
    if isinstance(value, (list, tuple)):
        low, high = float(value[0]), float(value[1])
        if high < low:
            low, high = high, low
        return float(rng.uniform(low, high))
    return float(value)


def _quad_ok(points):
    signs = []
    for index in range(4):
        start = points[index]
        middle = points[(index + 1) % 4]
        end = points[(index + 2) % 4]
        cross = (middle[0] - start[0]) * (end[1] - middle[1])
        cross -= (middle[1] - start[1]) * (end[0] - middle[0])
        signs.append(cross)
    signs = np.asarray(signs)
    return bool(np.all(signs > 0) or np.all(signs < 0))


def _homography(source, target):
    rows = []
    for (x_src, y_src), (x_dst, y_dst) in zip(source, target):
        rows.append([-x_src, -y_src, -1, 0, 0, 0, x_src * x_dst, y_src * x_dst, x_dst])
        rows.append([0, 0, 0, -x_src, -y_src, -1, x_src * y_dst, y_src * y_dst, y_dst])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    matrix = vt[-1].reshape(3, 3)
    return matrix / matrix[2, 2]


def _resample(image, matrix, order, cval):
    height, width = image.shape[:2]
    inverse = np.linalg.inv(matrix)
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    destination = np.stack([grid_x.ravel(), grid_y.ravel(), np.ones(grid_x.size)], axis=0)
    source = inverse @ destination
    source = source[:2] / source[2]
    coords = np.stack([source[1].reshape(height, width), source[0].reshape(height, width)])
    fills = cval if isinstance(cval, tuple) else (cval, cval, cval)
    if image.ndim == 2:
        sampled = ndimage.map_coordinates(image, coords, order=order, cval=cval, mode="constant")
        return sampled.astype(image.dtype)
    channels = [
        ndimage.map_coordinates(
            image[..., channel], coords, order=order, cval=fills[channel], mode="constant",
        )
        for channel in range(3)
    ]
    return np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)


def _font(size):
    path = font_manager.findfont("DejaVu Sans")
    return ImageFont.truetype(path, size=int(size))


def _prepared_masks(folder, count, seed):
    paths = sorted(Path(folder).glob("*/*_mask.png"))
    if not paths:
        paths = sorted(Path(folder).glob("*_mask.png"))
    rng = np.random.default_rng(seed)
    if not paths:
        return []
    chosen = rng.choice(len(paths), size=min(count, len(paths)), replace=False)
    return [np.array(Image.open(paths[int(index)])) for index in chosen]


def _pair_tile(poster, labels):
    colors = np.array(
        [[255, 255, 255], [0, 0, 0], [0, 170, 255], [255, 150, 0], [190, 0, 160]],
        dtype=np.uint8,
    )
    swatch = colors[np.clip(labels, 0, 4)]
    poster_image = Image.fromarray(poster)
    swatch_image = Image.fromarray(swatch)
    height = 220
    poster_image.thumbnail((360, height))
    swatch_image.thumbnail((360, height))
    tile = Image.new("RGB", (poster_image.width + swatch_image.width + 8, height), (255, 255, 255))
    tile.paste(poster_image, (0, 0))
    tile.paste(swatch_image, (poster_image.width + 8, 0))
    return tile


def _stack(tiles):
    width = max(tile.width for tile in tiles)
    height = sum(tile.height + 6 for tile in tiles) + 6
    sheet = Image.new("RGB", (width + 12, height), (230, 230, 230))
    top = 6
    for tile in tiles:
        sheet.paste(tile, (6, top))
        top += tile.height + 6
    return sheet


def _fit_mask(mask, side):
    height, width = mask.shape[:2]
    longest = max(height, width)
    if longest <= side:
        return mask
    scale = side / longest
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return np.array(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))


def main():
    """Собрать лист примеров или все бланки для обучения."""
    parser = argparse.ArgumentParser(description="Бланк эвакуации из маски плана")
    parser.add_argument("--sheet", type=Path, default=None)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prepared", type=Path, default=Path("data/plan_net/cubicasa"))
    parser.add_argument("--holdout", type=Path, default=Path("tests/fixtures/plan_holdout.jpg"))
    parser.add_argument("--apply", action="store_true", help="бланки для train, val и test")
    parser.add_argument("--out", type=Path, default=Path("data/plan_net/posters"))
    parser.add_argument("--plan-side", type=int, default=720)
    args = parser.parse_args()
    if args.apply:
        count = apply_tree(args.prepared, args.out, args.seed, args.plan_side)
        print(f"Записано бланков: {count}")
        return
    prepared = args.prepared if args.prepared.is_dir() else None
    path = save_sheet(
        args.sheet or Path("results/plan_net/style_sheet.png"),
        args.count, args.seed, prepared, args.holdout,
    )
    print(path)


if __name__ == "__main__":
    main()
