"""Фото плана эвакуации (со стены) в карту модели (участник 4).

Бланк такого плана устроен одинаково (ГОСТ 12.2.143 и такие же планы БГУ):
красная шапка, чёрные прямые стены, зелёные пути эвакуации, лестницы штриховкой,
ниже или сбоку легенда и инструкция. Размеры на бланке обычно не подписаны.

На выходе картинка как maps/frkt_floor6.png: 1 пиксель = клетка 0,4 м,
чёрный — стена, белый — пол, зелёный — выход (вход на лестницу).
Её принимает load_map и validate_map, дальше модель работает как с обычной картой.

Пороги ниже — доли размера снимка, не пиксели конкретного этажа.
Проверочный снимок (tests/fixtures/plan_holdout.jpg, 1-й этаж) при подборе не использовался.

Запуск из корня репозитория, те же зависимости, что у остального проекта:

    python -m evacuation.plan_photo фото.jpg карта.png

На странице та же функция вызывается кнопкой «Фото плана».
"""

import argparse
import base64
import itertools
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from evacuation.floorplan import load_map, validate_map

CELL_M = 0.4
# просвет коридора, где нарисованы зелёные стрелки; на бланке масштаба нет
CORRIDOR_M = 2.4
# длинная сторона, на которой ищем линии: и телефонный снимок, и скан
WORK_SIDE = 1800
# зелёный штрих короче этой доли длинной стороны — образец в легенде, не путь
ROUTE_FRAC = 0.07
ROOT = Path(__file__).resolve().parents[2]


def photo_to_map(source, corridor_m=CORRIDOR_M, debug_dir=None):
    """Собрать карту модели из фото плана эвакуации.

    Args:
        source: путь к файлу, байты, data-URL страницы или RGB-массив.
        corridor_m: какой ширины считать коридор со стрелками, в метрах.
        debug_dir: папка для промежуточных картинок, чтобы видеть каждый шаг.

    Returns:
        RGB uint8, 1 пиксель = одна клетка.

    Raises:
        ValueError: на снимке не разобрать план или готовая карта не проходит проверку.
    """
    rgb = _resize(_read(source), WORK_SIDE)
    rgb = _level(rgb)
    red, green, ink = _masks(rgb)
    y0, y1 = _content_rows(red)
    ink[:y0] = False
    ink[y1:] = False
    green[:y0] = False
    green[y1:] = False

    lines = _wall_lines(ink)
    routes = _routes(green)
    if not routes.any():
        # стрелки на бледном снимке почти серые: их видно только как «зеленее бумаги рядом»
        routes = _pale_routes(rgb, y0, y1)
    if not routes.any():
        raise ValueError(
            "Не видно зелёных путей эвакуации. Нужен цветной снимок бланка, без сильного блика"
        )
    building = _building(lines, routes)
    if not building.any():
        raise ValueError("Не удалось выделить стены. Снимите план прямо и при ровном свете")

    corridor_px = _corridor_px(routes, building)
    if corridor_px is None:
        ys, xs = np.nonzero(building)
        corridor_px = 0.12 * min(int(ys.max() - ys.min()), int(xs.max() - xs.min()))
    cell = _cell_px(corridor_px, corridor_m, building)

    walls, origin = _raster_walls(building, cell)
    route_cells = _raster_mask(routes, origin, cell, walls.shape)
    boxes = _stair_boxes(ink, building, routes, corridor_px)
    exits = _carve_stairs(walls, boxes, route_cells, origin, cell)
    if not exits:
        exits = _exits_at_route_ends(walls, route_cells)
    if not exits:
        raise ValueError(
            "Не нашлись лестницы. Снимите чертёж крупнее: штриховка лестницы должна быть видна"
        )

    _close_cracks(walls)
    _close_diagonals(walls)
    _open_sealed(walls, exits)
    _seal_outside(walls, exits)
    _restore_exits(walls, exits)
    _close_diagonals(walls)
    _restore_exits(walls, exits)
    exits = _drop_unreachable(walls, exits)
    if not exits:
        raise ValueError(
            "Не нашлись лестницы. Снимите чертёж крупнее: штриховка лестницы должна быть видна"
        )

    image = _paint(walls, exits)
    # буквы выходов — как их потом прочитает load_png_map, иначе проверка разойдётся с файлом
    grid, exits = _exits_like_loader(image)
    validate_map(grid, exits)
    if debug_dir:
        _debug(Path(debug_dir), rgb, lines, routes, building, image)
    return image


def install(session, source, filename="photo"):
    """Подставить карту из фото в сессию страницы вместо карты из конфига.

    Файл пишется в maps/uploads/ (папка в .gitignore). Чужие точки на старой карте
    (информаторы, огонь, дым, закрытый выход) убираются, если на новой карте им некуда
    встать. main_exit меняется, только если такого выхода на новой карте нет.

    Raises:
        ValueError: снимок не разобрался.
    """
    image = photo_to_map(source)
    folder = ROOT / "maps" / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w-]", "_", Path(filename or "photo").stem) or "photo"
    path = folder / f"{stem}.png"
    Image.fromarray(image, "RGB").save(path)

    session.overrides["map"] = path.relative_to(ROOT).as_posix()
    session.walls = []
    session.wall_start = None
    session.mode = "setup"
    session.model = None
    session.recorder = None
    session.running = False

    _, exits = load_map(path)
    main = session.config().get("main_exit")
    if main not in exits:
        ids = sorted(exits)
        session.overrides["main_exit"] = ids[len(ids) // 2]
    session.preview = session._make_preview()
    if session.preview is None:
        return
    _drop_stale(session, session.preview)
    session.message, session.error = None, False


def _read(source):
    """Открыть снимок с учётом поворота телефона и вернуть RGB uint8."""
    if isinstance(source, np.ndarray):
        rgb = source
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        return np.ascontiguousarray(rgb[..., :3].astype(np.uint8))
    if isinstance(source, str) and source.startswith("data:"):
        source = base64.b64decode(source.split(",", 1)[1])
    if isinstance(source, (bytes, bytearray)):
        image = Image.open(__import__("io").BytesIO(source))
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.array(image)


def _resize(rgb, side):
    """Уменьшить снимок, чтобы длинная сторона была не больше side."""
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= side:
        return rgb
    scale = side / longest
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return np.array(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS))


def _hsv(rgb):
    """HSV: тон в градусах, насыщенность и яркость 0..1."""
    arr = rgb.astype(np.float32) / 255.0
    red, green, blue = arr[..., 0], arr[..., 1], arr[..., 2]
    bright = arr.max(axis=2)
    dark = arr.min(axis=2)
    delta = bright - dark
    hue = np.zeros_like(bright)
    mask = delta > 1e-6
    on_red = mask & (bright == red)
    on_green = mask & (bright == green) & ~on_red
    on_blue = mask & ~on_red & ~on_green
    hue[on_red] = np.mod((green[on_red] - blue[on_red]) / delta[on_red], 6.0)
    hue[on_green] = (blue[on_green] - red[on_green]) / delta[on_green] + 2.0
    hue[on_blue] = (red[on_blue] - green[on_blue]) / delta[on_blue] + 4.0
    hue *= 60.0
    sat = np.where(bright == 0, 0.0, delta / np.maximum(bright, 1e-6))
    return hue, sat, bright


def _masks(rgb):
    """Красная шапка и плашки, зелёные пути, тёмные линии стен и текста."""
    hue, sat, bright = _hsv(rgb)
    red = ((hue < 18) | (hue > 345)) & (sat > 0.4) & (bright > 0.3)
    green = (
        (hue > 55) & (hue < 170) & (sat > 0.15) & (bright > 0.15)
        & (rgb[..., 1].astype(int) > rgb[..., 0].astype(int) + 8)
        & (rgb[..., 1].astype(int) > rgb[..., 2].astype(int) + 8)
    )
    gray = bright
    local = ndimage.uniform_filter(gray, size=41)
    ink = (gray + 0.1 < local) & (gray < 0.62) & ~red & ~green
    return red, green, ink


def _bands(row_is_red):
    """Сплошные горизонтальные красные полосы: (начало, конец) по строкам."""
    bands = []
    start = None
    for index, flag in enumerate(row_is_red):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start > 4:
                bands.append((start, index))
            start = None
    if start is not None and len(row_is_red) - start > 4:
        bands.append((start, len(row_is_red)))
    return bands


def _level(rgb):
    """Повернуть снимок так, чтобы красная шапка стала горизонтальной и сверху."""
    red, _, _ = _masks(rgb)
    bands = _bands(red.mean(axis=1) > 0.4)
    if not bands:
        return rgb
    height = rgb.shape[0]
    if (bands[0][0] + bands[0][1]) / 2 > height * 0.6:
        rgb = np.ascontiguousarray(np.rot90(rgb, 2))
        red, _, _ = _masks(rgb)
        bands = _bands(red.mean(axis=1) > 0.4)
        if not bands:
            return rgb
    top, bottom = bands[0]
    xs, ys = [], []
    for col in range(0, rgb.shape[1], 4):
        rows = np.nonzero(red[top:bottom, col])[0]
        if rows.size:
            xs.append(col)
            ys.append(top + int(rows.max()))
    if len(xs) < 8:
        return rgb
    slope = np.polyfit(np.array(xs, float), np.array(ys, float), 1)[0]
    angle = float(np.degrees(np.arctan(slope)))
    if not 0.4 < abs(angle) < 15:
        return rgb
    # y растёт вниз: положительный наклон — правый край ниже, его поднимает поворот CCW
    turned = Image.fromarray(rgb).rotate(
        angle, expand=True, fillcolor=(255, 255, 255), resample=Image.Resampling.BICUBIC,
    )
    return np.array(turned)


def _content_rows(red):
    """Строки между красной шапкой и следующей красной плашкой (инструкция)."""
    bands = _bands(red.mean(axis=1) > 0.4)
    if not bands:
        return 0, red.shape[0]
    top = bands[0][1]
    bottom = red.shape[0]
    for start, _end in bands[1:]:
        if start > top + 15:
            bottom = start
            break
    return top, bottom


def _wall_lines(ink):
    """Длинные горизонтальные и вертикальные линии: стены, не цифры и не значки."""
    length = max(12, int(0.012 * ink.shape[1]))
    horizontal = ndimage.binary_opening(ink, structure=np.ones((1, length), dtype=bool))
    vertical = ndimage.binary_opening(ink, structure=np.ones((length, 1), dtype=bool))
    lines = horizontal | vertical
    lines[:4, :] = lines[-4:, :] = lines[:, :4] = lines[:, -4:] = False
    return lines


def _routes(green):
    """Длинные зелёные линии — пути на чертеже. Короткие штрихи легенды отбрасываются."""
    labels, count = ndimage.label(green)
    if count == 0:
        return np.zeros(green.shape, dtype=bool)
    limit = ROUTE_FRAC * max(green.shape)
    slices = ndimage.find_objects(labels)
    keep = np.zeros(count + 1, dtype=bool)
    for index, box in enumerate(slices, start=1):
        if box is None:
            continue
        height = box[0].stop - box[0].start
        width = box[1].stop - box[1].start
        if max(height, width) >= limit:
            keep[index] = True
    if not keep.any():
        # на мелком снимке путь мог порваться на куски чуть короче порога
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        areas[0] = 0
        keep[int(np.argmax(areas))] = areas.max() > 40
    return keep[labels]


def _pale_routes(rgb, y0, y1):
    """Пути на бледном снимке: тёмная черта с зелёным оттенком, даже если она пунктир.

    Сплошная стрелка на таком фото рвётся на точки. Короткое замыкание вдоль строки
    и вдоль столбца снова собирает путь и не закрашивает комнаты.
    """
    hue, sat, bright = _hsv(rgb)
    local = ndimage.uniform_filter(bright, size=31)
    red = rgb[..., 0].astype(np.int16)
    green_ch = rgb[..., 1].astype(np.int16)
    blue = rgb[..., 2].astype(np.int16)
    ink = (
        (bright + 0.025 < local) & (hue > 55) & (hue < 175) & (sat > 0.025)
        & (green_ch + 4 >= red) & (green_ch >= blue + 2)
    )
    ink[:y0] = False
    ink[y1:] = False
    margin = max(8, int(0.015 * min(rgb.shape[:2])))
    ink[:margin] = ink[-margin:] = ink[:, :margin] = ink[:, -margin:] = False
    join = max(5, int(0.004 * max(rgb.shape[:2])))
    linked = ndimage.binary_closing(ink, structure=np.ones((1, join), dtype=bool))
    linked |= ndimage.binary_closing(ink, structure=np.ones((join, 1), dtype=bool))
    labels, count = ndimage.label(linked)
    if count == 0:
        return linked
    limit = ROUTE_FRAC * max(rgb.shape[:2])
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    keep = np.zeros(count + 1, dtype=bool)
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None or areas[index] < 40:
            continue
        height = box[0].stop - box[0].start
        width = box[1].stop - box[1].start
        if max(height, width) >= limit:
            keep[index] = True
    return keep[labels]


def _building(lines, routes):
    """Стены чертежа: куски линий, которые доходят до зелёных путей, вместе с комнатами.

    Легенда и таблица инструкции путей не касаются, поэтому в карту не попадают.
    Углы комнат иногда разорваны на пару пикселей — перед склейкой линии чуть утолщаются.
    """
    span = max(6, int(0.008 * lines.shape[1]))
    near = ndimage.binary_dilation(routes, iterations=span)
    joined = ndimage.binary_dilation(lines, iterations=2)
    labels, count = ndimage.label(joined)
    if count == 0:
        return np.zeros(lines.shape, dtype=bool)
    hit = np.bincount(labels[near & (labels > 0)].ravel(), minlength=count + 1)
    keep = hit > 0
    keep[0] = False
    return np.isin(labels, np.nonzero(keep)[0]) & lines


def _corridor_px(routes, lines):
    """Просвет коридора в пикселях: расстояние между стенами поперёк зелёного пути.

    Замеры, в которых стена не нашлась и линейка уехала через весь чертёж, отбрасываются.
    Иначе одна дыра в стене делает клетку размером с комнату.
    """
    samples = np.array(_gaps(routes, lines, along="x") + _gaps(routes, lines, along="y"), float)
    if samples.size == 0:
        return None
    cap = 0.18 * min(routes.shape)
    samples = samples[(samples > 6) & (samples < cap)]
    if samples.size < 5:
        return None
    low, high = np.percentile(samples, [5, 95])
    if high <= low + 1:
        return float(np.median(samples))
    hist, edges = np.histogram(samples, bins=12, range=(float(low), float(high)))
    # узкий пик — двойная линия одной стены, широкий и почти такой же частый — сам коридор
    strong = np.nonzero(hist >= 0.6 * hist.max())[0]
    chosen = int(strong[-1])
    return float((edges[chosen] + edges[chosen + 1]) / 2)


def _gaps(routes, lines, along):
    """Зазоры между ближайшими стенами. along='x' — путь горизонтальный, ширина по вертикали."""
    if along == "y":
        return _gaps(routes.T, lines.T, along="x")
    samples = []
    columns = np.nonzero(routes.any(axis=0))[0]
    if columns.size == 0:
        return samples
    step = max(3, int(columns.size / 50))
    height = routes.shape[0]
    for col in columns[::step]:
        rows = np.nonzero(routes[:, col])[0]
        if rows.size == 0:
            continue
        row = int(np.median(rows))
        left, right = max(0, col - 8), min(lines.shape[1], col + 9)
        wall_rows = np.nonzero(lines[:, left:right].any(axis=1))[0]
        above = wall_rows[wall_rows < row]
        below = wall_rows[wall_rows > row]
        if above.size == 0 or below.size == 0:
            continue
        gap = int(below[0] - above[-1])
        if 8 < gap < 0.45 * height:
            samples.append(gap)
    return samples


def _cell_px(corridor_px, corridor_m, building):
    """Сколько пикселей снимка приходится на клетку 0,4 м."""
    cell = max(2, round(corridor_px / (corridor_m / CELL_M)))
    ys, xs = np.nonzero(building)
    longest = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()))
    if longest / cell > 450:
        cell = int(np.ceil(longest / 450))
    return cell


def _raster_walls(lines, cell):
    """Перевести линии в сетку клеток. Клетка — стена, если линия занимает заметную долю."""
    ys, xs = np.nonzero(lines)
    y0, x0 = int(ys.min()), int(xs.min())
    y1, x1 = int(ys.max()) + 1, int(xs.max()) + 1
    pad = cell * 2
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1 = min(lines.shape[0], y1 + pad)
    x1 = min(lines.shape[1], x1 + pad)
    height = max(3, int(np.ceil((y1 - y0) / cell)))
    width = max(3, int(np.ceil((x1 - x0) / cell)))
    count = _raster_mask(lines, (y0, x0), cell, (height, width))
    row_h = np.minimum(cell, (y1 - y0) - np.arange(height) * cell).clip(1, cell)
    col_w = np.minimum(cell, (x1 - x0) - np.arange(width) * cell).clip(1, cell)
    area = row_h[:, None] * col_w[None, :]
    # доля площади, не «линия пересекла клетку»: иначе шум на крупной клетке становится стеной
    walls = count >= np.maximum(2, (0.12 * area).astype(int))
    return walls, (y0, x0)


def _raster_mask(mask, origin, cell, shape):
    """Сколько пикселей маски попало в каждую клетку."""
    y0, x0 = origin
    height, width = shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros(shape, dtype=np.int32)
    rows = ((ys - y0) / cell).astype(int)
    cols = ((xs - x0) / cell).astype(int)
    ok = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    count = np.zeros(shape, dtype=np.int32)
    np.add.at(count, (rows[ok], cols[ok]), 1)
    return count


def _stair_boxes(ink, building, routes, corridor_px):
    """Прямоугольники штриховки лестниц рядом с путями.

    Ступень — несколько параллельных линий короче стены коридора. Кружок с номером
    комнаты такой пачки линий не даёт, поэтому выходом не становится.
    """
    short = max(6, int(corridor_px * 0.4))
    long = max(short + 2, int(corridor_px * 4.0))
    horizontal = ndimage.binary_opening(ink, structure=np.ones((1, short), bool))
    horizontal &= ~ndimage.binary_opening(ink, structure=np.ones((1, long), bool))
    vertical = ndimage.binary_opening(ink, structure=np.ones((short, 1), bool))
    vertical &= ~ndimage.binary_opening(ink, structure=np.ones((long, 1), bool))
    strokes = horizontal | vertical
    strokes &= ndimage.binary_dilation(routes, iterations=max(4, int(corridor_px * 2)))
    labels, count = ndimage.label(strokes)
    boxes = []
    low, high = corridor_px * 0.45, corridor_px * 5.0
    near_building = ndimage.binary_dilation(building, iterations=2)
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labels == index)
        if ys.size < 30:
            continue
        top, bot = int(ys.min()), int(ys.max()) + 1
        left, right = int(xs.min()), int(xs.max()) + 1
        height, width = bot - top, right - left
        if min(height, width) < low or max(height, width) > high:
            continue
        n_treads = _treads(strokes[top:bot, left:right])
        # длинный ящик — лестничная клетка из нескольких маршей, а не комната:
        # у комнаты нет пачки параллельных ступеней
        if n_treads < 6:
            continue
        if max(height, width) > 2.8 * min(height, width) and n_treads < 8:
            continue
        if not near_building[top:bot, left:right].any():
            continue
        if routes[top:bot, left:right].mean() > 0.35:
            continue
        boxes.append((top, bot, left, right))
    merged = _merge_boxes(boxes, pad=max(2, int(corridor_px * 0.2)))
    return [box for box in merged if max(box[1] - box[0], box[3] - box[2]) <= high]


def _treads(patch):
    """Сколько строк или столбцов закрашено хотя бы на четверть — столько ступеней видно."""
    if patch.size == 0:
        return 0
    rows = int(np.count_nonzero(patch.mean(axis=1) > 0.25))
    cols = int(np.count_nonzero(patch.mean(axis=0) > 0.25))
    return max(rows, cols)


def _merge_boxes(boxes, pad):
    """Склеить штриховки одной лестницы, если они почти соприкасаются."""
    boxes = [list(box) for box in boxes]
    changed = True
    while changed:
        changed = False
        result = []
        used = [False] * len(boxes)
        for i, box in enumerate(boxes):
            if used[i]:
                continue
            top, bot, left, right = box
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                other = boxes[j]
                close = (
                    top <= other[1] + pad and other[0] <= bot + pad
                    and left <= other[3] + pad and other[2] <= right + pad
                )
                if close:
                    top, bot = min(top, other[0]), max(bot, other[1])
                    left, right = min(left, other[2]), max(right, other[3])
                    used[j] = True
                    changed = True
            result.append([top, bot, left, right])
        boxes = result
    return [tuple(box) for box in boxes]


def _carve_stairs(walls, boxes, route_cells, origin, cell):
    """Лестница непроходима, вход в неё со стороны пути — клетки выхода."""
    exits = []
    height, width = walls.shape
    y0, x0 = origin
    route = route_cells > 0
    for top, bot, left, right in boxes:
        r0 = int((top - y0) / cell)
        r1 = int(np.ceil((bot - y0) / cell))
        c0 = int((left - x0) / cell)
        c1 = int(np.ceil((right - x0) / cell))
        r0, c0 = max(1, r0), max(1, c0)
        r1, c1 = min(height - 1, max(r0 + 1, r1)), min(width - 1, max(c0 + 1, c1))
        if r1 <= r0 or c1 <= c0:
            continue
        walls[r0:r1, c0:c1] = True
        door = _door_cells(r0, r1, c0, c1, route, walls.shape)
        if not door:
            continue
        for cell_rc in door:
            walls[cell_rc] = False
        exits.append(door)
    return exits


def _door_cells(r0, r1, c0, c1, route, shape):
    """Клетки входа: сторона лестницы, которая ближе к зелёному пути. Ширина около 1,2 м."""
    height, width = shape
    if not route.any():
        return []
    # вход с той стороны, где рядом зелёный путь, а не «к центру всего чертежа»
    band = 4
    scores = {
        "n": int(route[max(0, r0 - band):r0, c0:c1].sum()),
        "s": int(route[r1:min(height, r1 + band), c0:c1].sum()),
        "w": int(route[r0:r1, max(0, c0 - band):c0].sum()),
        "e": int(route[r0:r1, c1:min(width, c1 + band)].sum()),
    }
    if max(scores.values()) == 0:
        rows, cols = np.nonzero(route)
        center = np.array([rows.mean(), cols.mean()])
        sides = {
            "n": np.array([r0 - 1, (c0 + c1) / 2.0]),
            "s": np.array([r1, (c0 + c1) / 2.0]),
            "w": np.array([(r0 + r1) / 2.0, c0 - 1]),
            "e": np.array([(r0 + r1) / 2.0, c1]),
        }
        side = min(sides, key=lambda name: np.linalg.norm(sides[name] - center))
    else:
        side = max(scores, key=scores.get)
    door_w = min(3, max(1, (c1 - c0) if side in ("n", "s") else (r1 - r0)))
    if side in ("n", "s"):
        row = max(1, r0 - 1) if side == "n" else min(height - 2, r1)
        mid = (c0 + c1) // 2
        half = door_w // 2
        cells = [(row, col) for col in range(mid - half, mid - half + door_w)]
    else:
        col = max(1, c0 - 1) if side == "w" else min(width - 2, c1)
        mid = (r0 + r1) // 2
        half = door_w // 2
        cells = [(row, col) for row in range(mid - half, mid - half + door_w)]
    return [(r, c) for r, c in cells if 0 < r < height - 1 and 0 < c < width - 1]


def _exits_at_route_ends(walls, route_cells):
    """Если штриховки не видно: выход у каждого конца зелёного пути."""
    route = route_cells > 0
    if not route.any():
        return []
    labels, count = ndimage.label(route)
    exits = []
    for index in range(1, count + 1):
        rows, cols = np.nonzero(labels == index)
        if rows.size < 3:
            continue
        if rows.max() - rows.min() >= cols.max() - cols.min():
            ends = (rows.argmin(), rows.argmax())
        else:
            ends = (cols.argmin(), cols.argmax())
        for end in ends:
            door = _block_at(walls, int(rows[end]), int(cols[end]))
            if door:
                for cell in door:
                    walls[cell] = False
                exits.append(door)
    return exits


def _block_at(walls, row, col):
    """Три клетки пола вокруг точки, не на рамке карты."""
    height, width = walls.shape
    cells = []
    for dr in (-1, 0, 1):
        r, c = row + dr, col
        if 0 < r < height - 1 and 0 < c < width - 1:
            cells.append((r, c))
    return cells


def _close_cracks(walls):
    """Щель в одну клетку — разрыв линии на снимке, не дверь (дверь около трёх клеток)."""
    crack = walls[:, :-2] & ~walls[:, 1:-1] & walls[:, 2:]
    walls[:, 1:-1] |= crack
    crack = walls[:-2, :] & ~walls[1:-1, :] & walls[2:, :]
    walls[1:-1, :] |= crack


def _close_diagonals(walls):
    """Закрыть диагональную щель: через угол стены в модели ходить нельзя, но щель путает поле."""
    a = walls[:-1, :-1]
    b = walls[:-1, 1:]
    c = walls[1:, :-1]
    d = walls[1:, 1:]
    walls[:-1, 1:] |= a & d & ~b & ~c
    walls[:-1, :-1] |= b & c & ~a & ~d


def _open_sealed(walls, exits, width=3):
    """Комната без видимой двери получает проход к коридору, иначе validate_map её не примет.

    На бланке дверь часто короткая дуга, и после отбора прямых линий проём затягивается.
    """
    exit_set = {cell for group in exits for cell in group}
    for _ in range(10):
        labels, count = ndimage.label(~walls)
        main = _main_label(labels, exits)
        if main == 0:
            return
        changed = False
        for index in range(1, count + 1):
            if index == main:
                continue
            cells = np.argwhere(labels == index)
            if cells.shape[0] < 4:
                for r, c in cells:
                    if (int(r), int(c)) not in exit_set:
                        walls[int(r), int(c)] = True
                changed = True
                continue
            door = _door_toward(walls, labels, index, main, width)
            if not door:
                # дырка в линии, а не комната: к коридору не примыкает, людям там нечего делать
                if cells.shape[0] < 25:
                    for r, c in cells:
                        if (int(r), int(c)) not in exit_set:
                            walls[int(r), int(c)] = True
                    changed = True
                continue
            for r, c in door:
                walls[r, c] = False
            changed = True
            break
        if not changed:
            return


def _main_label(labels, exits):
    """Компонента пола, в которой стоят выходы (если их несколько — самая большая)."""
    best, size = 0, 0
    seen = set()
    for group in exits:
        for r, c in group:
            label = int(labels[r, c])
            if label == 0 or label in seen:
                continue
            seen.add(label)
            area = int((labels == label).sum())
            if area > size:
                best, size = label, area
    return best


def _door_toward(walls, labels, room, main, width):
    """Проём в стене между комнатой и уже достижимым полом, по самому длинному контакту."""
    height, width_px = walls.shape
    groups = {}
    rows, cols = np.nonzero(labels == room)
    for r, c in zip(rows.tolist(), cols.tolist()):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            wall_cells = []
            rr, cc = r + dr, c + dc
            while (
                0 < rr < height - 1 and 0 < cc < width_px - 1
                and walls[rr, cc] and len(wall_cells) < 3
            ):
                wall_cells.append((rr, cc))
                rr += dr
                cc += dc
            if not wall_cells:
                continue
            if 0 <= rr < height and 0 <= cc < width_px and int(labels[rr, cc]) == main:
                groups[wall_cells[0]] = wall_cells
    if not groups:
        return []
    run = _longest_run(list(groups))
    if len(run) > width:
        start = (len(run) - width) // 2
        run = run[start:start + width]
    door = []
    for cell in run:
        door.extend(groups[cell])
    return door


def _longest_run(cells):
    """Самая длинная непрерывная цепочка клеток по строке или по столбцу."""
    by_row = {}
    by_col = {}
    for r, c in cells:
        by_row.setdefault(r, []).append(c)
        by_col.setdefault(c, []).append(r)
    best = []
    for row, cols in by_row.items():
        best = _longer(best, [(row, col) for col in _contiguous(sorted(set(cols)))])
    for col, rows in by_col.items():
        best = _longer(best, [(row, col) for row in _contiguous(sorted(set(rows)))])
    return best


def _contiguous(values):
    """Самый длинный кусок подряд идущих чисел."""
    if not values:
        return []
    best = cur = [values[0]]
    for prev, value in itertools.pairwise(values):
        if value == prev + 1:
            cur.append(value)
        else:
            best = cur if len(cur) > len(best) else best
            cur = [value]
    return cur if len(cur) > len(best) else best


def _longer(best, run):
    return run if len(run) > len(best) else best


def _seal_outside(walls, exits):
    """Пол снаружи здания (белый фон бланка) становится стеной, как на карте корпуса.

    Если выход уже соединён с этим фоном, щель в наружной стене есть и фон не закрашивается:
    иначе закрасился бы и коридор.
    """
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    labels, _ = ndimage.label(~walls)
    exit_ids = set()
    for group in exits:
        for r, c in group:
            exit_ids.add(int(labels[r, c]))
    exit_ids.discard(0)
    border = np.concatenate([labels[1, :], labels[-2, :], labels[:, 1], labels[:, -2]])
    kill = set(np.unique(border)) - {0} - exit_ids
    if kill:
        walls[np.isin(labels, list(kill))] = True


def _drop_unreachable(walls, exits):
    """Убрать пол, с которого нельзя дойти до выхода, и выходы, к которым нельзя подойти.

    Иначе validate_map не примет карту из-за пары клеток, застрявших в разрыве линии.
    """
    from evacuation.fields import static_field

    exits = [list(group) for group in exits]
    for group in exits:
        if not _touches_floor(walls, group):
            _dig_to_floor(walls, group)
    for _ in range(4):
        grid = np.where(walls, 1, 0)
        for group in exits:
            for r, c in group:
                grid[r, c] = 0
                walls[r, c] = False
        alive = []
        nearest = np.full(grid.shape, np.inf)
        for group in exits:
            field = static_field(grid, group)
            approach = (grid == 0) & np.isfinite(field)
            for r, c in group:
                approach[r, c] = False
            if not approach.any():
                continue
            alive.append(group)
            nearest = np.minimum(nearest, field)
        exits = alive
        if not exits:
            break
        lost = (grid == 0) & np.isinf(nearest)
        for group in exits:
            for r, c in group:
                lost[r, c] = False
        if not lost.any():
            break
        walls[lost] = True
    return exits


def _touches_floor(walls, group):
    """Есть ли у выхода соседняя клетка пола, не из этого же выхода."""
    height, width = walls.shape
    own = set(group)
    for r, c in group:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < height and 0 <= cc < width and not walls[rr, cc] and (rr, cc) not in own:
                return True
    return False


def _dig_to_floor(walls, group, limit=6):
    """Пробить короткий проход от замурованного выхода до ближайшего пола."""
    height, width = walls.shape
    start = set(group)
    queue = [(cell, 0) for cell in group]
    previous = {}
    seen = set(start)
    while queue:
        (r, c), dist = queue.pop(0)
        if dist >= limit:
            continue
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if not (0 < rr < height - 1 and 0 < cc < width - 1) or (rr, cc) in seen:
                continue
            seen.add((rr, cc))
            previous[(rr, cc)] = (r, c)
            if not walls[rr, cc]:
                cur = (r, c)
                while cur not in start:
                    walls[cur] = False
                    cur = previous[cur]
                return True
            queue.append(((rr, cc), dist + 1))
    return False


def _restore_exits(walls, exits):
    """Клетки выхода оставляем полом, даже если их задела ремонт стен."""
    for group in exits:
        for r, c in group:
            walls[r, c] = False


def _paint(walls, exits):
    """Картинка для load_png_map: чёрный стена, белый пол, зелёный выход."""
    image = np.full((*walls.shape, 3), 255, dtype=np.uint8)
    image[walls] = (0, 0, 0)
    for group in exits:
        for r, c in group:
            image[r, c] = (0, 255, 0)
    return image


def _exits_like_loader(image):
    """Прочитать только что собранную картинку теми же правилами, что load_png_map."""
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    wall = (red < 80) & (green < 80) & (blue < 80)
    exit_px = (green > 150) & (red < 120) & (blue < 120)
    grid = wall.astype(int)
    labels, count = ndimage.label(exit_px, structure=np.ones((3, 3), dtype=int))
    exits = {}
    for index in range(1, count + 1):
        cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(labels == index))]
        if cells and len(exits) < 26:
            exits[chr(ord("A") + len(exits))] = cells
    for cells in exits.values():
        for r, c in cells:
            grid[r, c] = 0
    return grid, exits


def _drop_stale(session, model):
    """Убрать с новой карты точки, которые попали в стену, на выход или за край."""
    def floor(cell):
        cell = (int(cell[0]), int(cell[1]))
        return model.in_bounds(cell) and model.grid[cell] == 0 and cell not in model.exit_of_cell

    session.placements["informer_positions"] = [
        list(cell) for cell in session.placements["informer_positions"] if floor(cell)
    ]
    for key in ("fire", "smoke_sources"):
        session.placements[key] = [
            event for event in session.placements[key] if floor(event["cell"])
        ]
    session.placements["block_exit"] = [
        event for event in session.placements["block_exit"] if event["exit"] in model.exits
    ]


def _debug(folder, rgb, lines, routes, building, image):
    """Сохранить шаги разбора: выровненный снимок, линии, пути, итоговую карту."""
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(folder / "1_level.jpg", quality=80)
    Image.fromarray(lines.astype(np.uint8) * 255).save(folder / "2_lines.png")
    both = np.zeros((*lines.shape, 3), dtype=np.uint8)
    both[building] = (255, 255, 255)
    both[routes] = (0, 180, 0)
    Image.fromarray(both).save(folder / "3_routes.png")
    big = image.repeat(4, axis=0).repeat(4, axis=1)
    Image.fromarray(big).save(folder / "4_map.png")


def main(argv=None):
    """Собрать карту из фото и напечатать размер и выходы."""
    parser = argparse.ArgumentParser(description="Фото плана эвакуации в карту модели")
    parser.add_argument("photo", type=Path, help="снимок бланка со стены")
    parser.add_argument("out", type=Path, help="куда сохранить PNG, 1 пиксель = клетка")
    parser.add_argument("--corridor-m", type=float, default=CORRIDOR_M,
                        help="просвет коридора в метрах, если на плане нет масштаба")
    parser.add_argument("--debug", type=Path, default=None,
                        help="папка с промежуточными картинками")
    args = parser.parse_args(argv)
    image = photo_to_map(args.photo, corridor_m=args.corridor_m, debug_dir=args.debug)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, "RGB").save(args.out)
    grid, exits = load_map(args.out)
    print(f"Карта {grid.shape[0]} x {grid.shape[1]} клеток "
          f"({grid.shape[0] * CELL_M:.1f} x {grid.shape[1] * CELL_M:.1f} м)")
    for exit_id, cells in exits.items():
        print(f"Выход {exit_id}: {len(cells)} клеток, первая {cells[0]}")


if __name__ == "__main__":
    main()
