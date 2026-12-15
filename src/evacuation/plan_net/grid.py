"""Кадр плана в сетку модели: рамка, масштаб, классы сети, выходы прежним способом.

Символы и текст сеть не читает. Выходы берутся из зелёных путей и штриховки лестниц.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from evacuation.floorplan import validate_map
from evacuation.plan_net import segment
from evacuation.plan_net.config import load_config
from evacuation.plan_photo import (
    _carve_stairs,
    _close_cracks,
    _close_diagonals,
    _content_rows,
    _drop_unreachable,
    _exits_at_route_ends,
    _exits_like_loader,
    _level,
    _masks,
    _open_sealed,
    _paint,
    _raster_mask,
    _read,
    _resize,
    _restore_exits,
    _routes,
    _seal_outside,
    _stair_boxes,
)

FLOOR, WALL, DOOR, WINDOW, CLUTTER = 0, 1, 2, 3, 4


def cell_from_length(span_px, length_m, cell_m):
    """Пикселей маски на одну клетку, если известна длина здания в метрах."""
    cells = length_m / cell_m
    return max(1, round(span_px / cells))


def cell_from_scale(scale_m_per_px, cell_m):
    """Пикселей маски на клетку при известном масштабе снимка, м/пиксель."""
    return max(1, round(cell_m / scale_m_per_px))


def cell_from_doors(widths_px, door_m, cell_m):
    """Пикселей на клетку по медианной ширине дверей. None, если дверей нет."""
    if len(widths_px) == 0:
        return None
    width = float(np.median(np.asarray(widths_px, dtype=float)))
    return max(1, round(width / (door_m / cell_m)))


def classes_to_walls(labels, cell, fill_fraction, speck_fraction):
    """Стена и окно непроходимы, дверь — проём, «не стена» считается полом."""
    labels = np.array(labels, copy=True)
    labels[labels == CLUTTER] = FLOOR
    blocked = (labels == WALL) | (labels == WINDOW)
    opened = labels == DOOR
    wall_count = _counts(blocked, cell)
    door_count = _counts(opened, cell)
    need = max(1, round(fill_fraction * cell * cell))
    walls = wall_count >= need
    walls[door_count >= need] = False
    _drop_specks(walls, speck_fraction)
    return walls


def network_map(source, length_m, scale_m_per_px, debug_dir, engine):
    """Карта из сети. None — вызывающему коду вернуться к классике.

    Raises:
        ValueError: engine='net', а весов нет или карта не собралась.
    """
    cfg = load_config()
    if engine == "auto" and not segment.weights_ready(cfg):
        return None
    if not segment.weights_ready(cfg) and engine == "net":
        raise ValueError(
            "Нет файла весов сети. Обучите модель или запустите с engine=classic"
        )
    try:
        return _build(source, length_m, scale_m_per_px, debug_dir, cfg)
    except (OSError, ValueError, ImportError) as exc:
        if engine == "net":
            if isinstance(exc, ImportError):
                raise ValueError("Для сети нужен пакет onnxruntime") from exc
            raise ValueError(str(exc)) from exc
        return None


def label_mask(source):
    """Классы сети на вырезанном чертеже. None, если файла весов нет."""
    cfg = load_config()
    if not segment.weights_ready(cfg):
        return None
    _rgb, crop, _green, _ink = _prepared(source, cfg)
    return segment.segment_image(crop, cfg)


def _build(source, length_m, scale_m_per_px, debug_dir, cfg):
    rgb, crop, green, ink = _prepared(source, cfg)
    if crop.size == 0:
        raise ValueError("На снимке не нашлась область чертежа")
    labels = segment.segment_image(crop, cfg)
    labels = _keep_long_strokes(labels, float(cfg["stroke_fraction"]))
    labels = _cut_below_gap(labels, float(cfg["gap_row_fraction"]))
    if float(((labels == WALL) | (labels == WINDOW)).mean()) < float(cfg["min_wall_fraction"]):
        raise ValueError("Сеть не нашла стен")
    cell, estimated = _choose_cell(labels, length_m, scale_m_per_px, cfg)
    if cell is None:
        raise ValueError("Не задан масштаб и на плане не нашлись двери")
    walls = classes_to_walls(
        labels, cell, float(cfg["cell_fill_fraction"]), float(cfg["speck_fraction"]),
    )
    if not walls.any():
        raise ValueError("Сеть не нашла стен")
    origin = (0, 0)
    route = _routes(green)
    route_cells = _raster_mask(route, origin, cell, walls.shape)
    corridor_px = cell * (float(cfg["corridor_m"]) / float(cfg["cell_m"]))
    wall_px = (labels == WALL) | (labels == WINDOW)
    boxes = _stair_boxes(ink, wall_px, route, corridor_px)
    exits = _carve_stairs(walls, boxes, route_cells, origin, cell)
    if not exits:
        exits = _exits_at_route_ends(walls, route_cells)
    if not exits:
        raise ValueError("Не нашлись лестницы")
    _close_cracks(walls, gap=int(cfg["gap_cells"]))
    _close_diagonals(walls)
    _seal_outside(walls, exits, route_cells)
    _open_sealed(walls, exits)
    _restore_exits(walls, exits)
    exits = _drop_unreachable(walls, exits)
    _restore_exits(walls, exits)
    if not exits:
        raise ValueError("Не нашлись лестницы")
    image = _paint(walls, exits)
    _grid, checked = _exits_like_loader(image)
    validate_map(_grid, checked)
    if debug_dir:
        _write_debug(debug_dir, rgb, labels, image, estimated)
    return image


def straighten(rgb, cfg):
    """Выпрямить плакат по красной рамке. Если рамки нет, вернуть кадр как был."""
    red, _, _ = _masks(rgb)
    corners = _frame_corners(red, cfg)
    if corners is None:
        return rgb, False
    width = max(_distance(corners[0], corners[1]), _distance(corners[3], corners[2]))
    height = max(_distance(corners[0], corners[3]), _distance(corners[1], corners[2]))
    width, height = round(width), round(height)
    limit = float(cfg["frame_max_scale"])
    if width < rgb.shape[1] / limit or height < rgb.shape[0] / limit:
        return rgb, False
    if width > rgb.shape[1] * limit or height > rgb.shape[0] * limit:
        return rgb, False
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float64,
    )
    matrix = _homography(corners, target)
    warped = _warp(rgb, matrix, height, width)
    return warped, True


def _prepared(source, cfg):
    rgb = _resize(_read(source), int(cfg["work_side"]))
    rgb = _level(rgb)
    straightened, ok = straighten(rgb, cfg)
    if ok:
        rgb = straightened
    red, green, ink = _masks(rgb)
    top, bottom = _content_rows(red)
    left, right = _plan_columns(ink, top, bottom, cfg)
    view = (slice(top, bottom), slice(left, right))
    return rgb, rgb[view], green[view], ink[view]


def _keep_long_strokes(labels, fraction):
    """Буквы короче стены. Остаются только длинные штрихи и двери у них."""
    wall = (labels == WALL) | (labels == WINDOW)
    length = max(8, int(float(fraction) * max(labels.shape)))
    structural = ndimage.binary_opening(wall, structure=np.ones((1, length), dtype=bool))
    structural |= ndimage.binary_opening(wall, structure=np.ones((length, 1), dtype=bool))
    door = (labels == DOOR) & ndimage.binary_dilation(structural, iterations=max(2, length // 8))
    cleaned = np.zeros_like(labels)
    cleaned[structural] = WALL
    cleaned[door] = DOOR
    return cleaned


def _cut_below_gap(labels, gap_fraction):
    """Срезать таблицу под большим пустым промежутком в нижней части кадра."""
    wall = (labels == WALL) | (labels == WINDOW)
    occupied = wall.mean(axis=1) > 0.004
    height = labels.shape[0]
    gaps = _empty_spans(~occupied)
    best = None
    for start, end in gaps:
        if end - start < gap_fraction * height or start < 0.4 * height:
            continue
        if best is None or end - start > best[1] - best[0]:
            best = (start, end)
    if best is None:
        return labels
    cleaned = labels.copy()
    cleaned[best[0] :] = FLOOR
    return cleaned


def _empty_spans(empty):
    if not empty.any():
        return []
    cuts = np.diff(np.concatenate([[False], empty, [False]]).astype(np.int8))
    starts = np.nonzero(cuts == 1)[0]
    ends = np.nonzero(cuts == -1)[0]
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _choose_cell(labels, length_m, scale_m_per_px, cfg):
    span = _span(labels)
    cell_m = float(cfg["cell_m"])
    if length_m:
        return cell_from_length(span, float(length_m), cell_m), False
    if scale_m_per_px:
        return cell_from_scale(float(scale_m_per_px), cell_m), False
    widths = _door_widths(labels)
    cell = cell_from_doors(widths, float(cfg["door_width_m"]), cell_m)
    if cell is None:
        return None, True
    return cell, True


def _span(labels):
    ys, xs = np.nonzero((labels == WALL) | (labels == WINDOW) | (labels == DOOR))
    if ys.size == 0:
        return max(labels.shape)
    return max(int(ys.max() - ys.min()), int(xs.max() - xs.min()), 1)


def _door_widths(labels):
    door = labels == DOOR
    labels_id, _count = ndimage.label(door)
    widths = []
    for index, box in enumerate(ndimage.find_objects(labels_id), start=1):
        if box is None:
            continue
        height = box[0].stop - box[0].start
        width = box[1].stop - box[1].start
        if min(height, width) < 2:
            continue
        widths.append(min(height, width))
    return widths


def _counts(mask, cell):
    height = int(np.ceil(mask.shape[0] / cell))
    width = int(np.ceil(mask.shape[1] / cell))
    return _raster_mask(mask, (0, 0), cell, (height, width))


def _drop_specks(walls, speck_fraction):
    limit = float(speck_fraction) * walls.size
    if limit < 1:
        return
    labels, count = ndimage.label(walls)
    if count == 0:
        return
    areas = np.bincount(labels.ravel())
    small = areas < limit
    small[0] = False
    walls[small[labels]] = False


def _plan_columns(ink, top, bottom, cfg):
    band = ink[top:bottom]
    if band.size == 0:
        return 0, ink.shape[1]
    density = band.mean(axis=0)
    present = np.nonzero(density > float(cfg["crop_ink_fraction"]))[0]
    if present.size < 8:
        return 0, ink.shape[1]
    pad = max(1, int(0.01 * ink.shape[1]))
    left = max(0, int(present.min()) - pad)
    right = min(ink.shape[1], int(present.max()) + pad + 1)
    return left, right


def _frame_corners(red, cfg):
    height, width = red.shape
    ys, xs = np.nonzero(red)
    if ys.size < max(height, width):
        return None
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())
    if bottom - top < float(cfg["frame_min_side_fraction"]) * height:
        return None
    if right - left < float(cfg["frame_min_side_fraction"]) * width:
        return None
    band = max(2, int(float(cfg["frame_band_fraction"]) * max(height, width)))
    need = int(float(cfg["frame_side_coverage"]) * min(height, width))
    groups = {
        "top": (xs[ys <= top + band], ys[ys <= top + band], False),
        "bottom": (xs[ys >= bottom - band], ys[ys >= bottom - band], False),
        "left": (xs[xs <= left + band], ys[xs <= left + band], True),
        "right": (xs[xs >= right - band], ys[xs >= right - band], True),
    }
    lines = {}
    for name, (col, row, vertical) in groups.items():
        if col.size < need:
            return None
        line = _fit_line(col.astype(float), row.astype(float))
        if line is None or _is_vertical(line) != vertical:
            return None
        lines[name] = line
    corners = [
        _intersect(lines["top"], lines["left"]),
        _intersect(lines["top"], lines["right"]),
        _intersect(lines["bottom"], lines["right"]),
        _intersect(lines["bottom"], lines["left"]),
    ]
    if any(point is None for point in corners):
        return None
    return np.asarray(corners, dtype=np.float64)


def _fit_line(col, row):
    design = np.stack([col, row, np.ones(col.size)], axis=1)
    _, _, vt = np.linalg.svd(design, full_matrices=False)
    return vt[-1]


def _is_vertical(line):
    return abs(line[0]) > abs(line[1])


def _intersect(first, second):
    matrix = np.array([first[:2], second[:2]], dtype=np.float64)
    if abs(np.linalg.det(matrix)) < 1e-8:
        return None
    point = np.linalg.solve(matrix, -np.array([first[2], second[2]]))
    return point


def _homography(source, target):
    rows = []
    for (x_src, y_src), (x_dst, y_dst) in zip(source, target):
        rows.append([-x_src, -y_src, -1, 0, 0, 0, x_src * x_dst, y_src * x_dst, x_dst])
        rows.append([0, 0, 0, -x_src, -y_src, -1, x_src * y_dst, y_src * y_dst, y_dst])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    matrix = vt[-1].reshape(3, 3)
    return matrix / matrix[2, 2]


def _warp(rgb, matrix, height, width):
    inverse = np.linalg.inv(matrix)
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    ones = np.ones(grid_x.size, dtype=np.float64)
    destination = np.stack([grid_x.ravel(), grid_y.ravel(), ones], axis=0)
    source = inverse @ destination
    source = source[:2] / source[2]
    coords = np.stack([
        source[1].reshape(height, width),
        source[0].reshape(height, width),
    ])
    channels = [
        ndimage.map_coordinates(rgb[..., channel], coords, order=1, cval=255, mode="constant")
        for channel in range(3)
    ]
    return np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)


def _distance(start, end):
    return float(np.hypot(*(start - end)))


def _write_debug(folder, rgb, labels, image, estimated):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path / "net_frame.jpg", quality=80)
    colors = np.array(
        [[255, 255, 255], [0, 0, 0], [0, 180, 255], [255, 160, 0], [190, 0, 160]],
        dtype=np.uint8,
    )
    Image.fromarray(colors[np.clip(labels, 0, 4)]).save(path / "net_classes.png")
    Image.fromarray(image.repeat(4, axis=0).repeat(4, axis=1)).save(path / "net_map.png")
    note = "оценка по ширине дверей" if estimated else "масштаб задан явно"
    (path / "scale.txt").write_text(note + "\n", encoding="utf-8")
