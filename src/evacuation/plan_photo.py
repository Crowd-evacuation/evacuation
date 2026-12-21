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
Какой разбор брать, задаёт ключ photo_engine в конфиге: classic, net или auto.
"""

import argparse
import base64
import itertools
import re
from pathlib import Path

import cv2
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


def photo_to_map(
    source, corridor_m=CORRIDOR_M, debug_dir=None, engine="auto", length_m=None,
    scale_m_per_px=None,
):
    """Собрать карту модели из фото плана эвакуации.

    Args:
        source: путь к файлу, байты, data-URL страницы или RGB-массив.
        corridor_m: какой ширины считать коридор со стрелками, в метрах.
        debug_dir: папка для промежуточных картинок, чтобы видеть каждый шаг.
        engine: auto, net или classic. auto берёт сеть, если есть файл весов,
            иначе прежний разбор. classic сеть не вызывает.
        length_m: известная длина здания в метрах, только для сети.
        scale_m_per_px: метров на пиксель выровненного кадра, только для сети.

    Returns:
        RGB uint8, 1 пиксель = одна клетка.

    Raises:
        ValueError: на снимке не разобрать план или готовая карта не проходит проверку.
    """
    if engine not in {"auto", "net", "classic"}:
        raise ValueError("engine должен быть auto, net или classic")
    if engine != "classic":
        mapped = _from_network(source, length_m, scale_m_per_px, debug_dir, engine)
        if mapped is not None:
            return mapped
    rgb = _resize(_read(source), WORK_SIDE)
    raw_lines, routes, ink = _cv_plan(rgb)
    building = _walls_of_plan(raw_lines, routes)
    building = _recover_void_walls(rgb, building, routes)
    if not building.any():
        raise ValueError("Не удалось выделить стены. Снимите план прямо и при ровном свете")

    ys, xs = np.nonzero(building)
    longest = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()))
    # около 250 клеток по длинной стороне: мельче — шум, крупнее — соседние стены слипаются
    # размер клетки от длины чертежа. Узкий зазор между двумя штрихами одной стены
    # не используем: он меньше настоящего коридора и дробит карту
    cell = max(4, round(longest / 250))
    corridor_px = _corridor_px(routes, building) if routes.any() else None
    # щель двойного штриха меньше коридора: по ней лестница не находится
    if not corridor_px or corridor_px < cell * 3.5:
        corridor_px = cell * (corridor_m / CELL_M)

    stair_ink = ink
    if routes.any():
        stair_ink = ink & ~ndimage.binary_dilation(routes, iterations=1)
    boxes = _stair_boxes(stair_ink, building, routes, corridor_px)
    # крупная шахта: только стереть ступени, прямоугольником не закрашивать
    large_boxes = _large_stair_boxes(stair_ink, building, routes)
    bare = _without_hatches(building, boxes)
    bare = _erase_inner_treads(bare, large_boxes)
    bare = _bridge_lines(bare)
    walls, origin = _raster_walls(bare, cell)
    _drop_wall_specks(walls)
    _drop_text_blobs(walls)
    route_cells = _raster_mask(routes, origin, cell, walls.shape)
    exits = _carve_stairs(walls, boxes, route_cells, origin, cell)
    if not exits:
        exits = _exits_at_route_ends(walls, route_cells)
    if not exits:
        exits = _exits_at_corridor_ends(walls)
    if not exits:
        raise ValueError(
            "Не нашлись лестницы. Снимите чертёж крупнее: штриховка лестницы должна быть видна"
        )

    _close_cracks(walls)
    _close_offroute_gaps(walls, route_cells)
    _join_junctions(walls)
    _drop_spurs(walls)
    _close_diagonals(walls)
    _clear_route_symbols(walls, route_cells)
    _erase_route_spine(walls, route_cells)
    # снаружи здания раньше дверей: иначе проём пробьётся на белое поле бланка
    _seal_outside(walls, exits, route_cells)
    _close_double_lines(walls)
    _open_sealed(walls, exits)
    for group in exits:
        _dig_to_floor(walls, group, limit=4)
    _restore_exits(walls, exits)
    exits = _drop_unreachable(walls, exits)
    _link_lost(walls, exits)
    _open_sealed(walls, exits)
    exits = _trim_blank_tail(walls, exits)
    _restore_exits(walls, exits)
    if not exits:
        raise ValueError(
            "Не нашлись лестницы. Снимите чертёж крупнее: штриховка лестницы должна быть видна"
        )

    _square_bangs(walls)
    _wall_unreachable(walls, exits)
    _restore_exits(walls, exits)
    image = _paint(walls, exits)
    # буквы выходов — как их потом прочитает load_png_map, иначе проверка разойдётся с файлом
    grid, exits = _exits_like_loader(image)
    validate_map(grid, exits)
    if debug_dir:
        _debug(Path(debug_dir), rgb, building, routes, building, image)
    return image


def _from_network(source, length_m, scale_m_per_px, debug_dir, engine):
    """Сеть. None значит, что auto возвращается к классическому разбору."""
    from evacuation.plan_net.grid import network_map

    return network_map(source, length_m, scale_m_per_px, debug_dir, engine)


def _cv_plan(rgb):
    """Стены чертежа и зелёные пути через OpenCV.

    Адаптивный порог и длинные горизонтальные и вертикальные линии. Короткие штрихи
    легенды и цифры комнат отпадают. Кусок с наибольшим числом линий — сам план,
    таблица инструкции и наклейка «101» остаются за просветом.
    """
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 80, 70), (12, 255, 255))
    red = cv2.bitwise_or(red, cv2.inRange(hsv, (168, 80, 70), (180, 255, 255)))
    row = (red > 0).mean(axis=1)
    # нижняя красная плашка инструкции тоже яркая, из-за неё лист не переворачиваем
    top = float(row[:max(1, len(row) // 4)].max()) if row.size else 0
    bottom = float(row[3 * len(row) // 4:].max()) if row.size else 0
    if top < 0.3 and bottom > 0.6:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 80, 70), (12, 255, 255))
        red = cv2.bitwise_or(red, cv2.inRange(hsv, (168, 80, 70), (180, 255, 255)))
        row = (red > 0).mean(axis=1)
    bands = _bands(row > 0.55)
    y0 = bands[0][1] + 2 if bands else 0
    y1 = bgr.shape[0] - 2
    for start, _end in bands[1:]:
        if start > y0 + 30:
            y1 = start - 2
            break

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    arrows = cv2.inRange(hsv, (40, 60, 40), (100, 255, 255))
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11,
    )
    ink[:y0] = 0
    ink[y1:] = 0
    # стена комнаты на снимке короткая: слишком длинное ядро её стирает
    length = max(10, int(0.006 * bgr.shape[1]))
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)),
    )
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)),
    )
    lines = (horizontal > 0) | (vertical > 0)
    lines[:4, :] = lines[-4:, :] = lines[:, :4] = lines[:, -4:] = False
    lines = _drop_short_marks(lines)
    lines = _drop_page_frame(lines)
    full = lines
    lines = _plan_band(lines)

    routes = arrows > 0
    routes[:y0] = False
    routes[y1:] = False
    if not routes.any():
        routes = _pale_routes(rgb, y0, y1)
    # нижнее крыло уже полосы длинных стен, но зелёные пути по нему продолжаются
    lines = _attach_lower_wing(full, lines, routes)
    return lines, routes, ink > 0


def _walls_of_plan(lines, routes):
    """Стены чертежа без зелёных стрелок и без легенды.

    Стрелка нарисована по коридору и темнее бумаги, поэтому адаптивный порог
    принимает её за стену и перегораживает проход. Легенда и подписи путей
    не касаются, их связная компонента отпадает.
    """
    cleaned = lines.copy()
    if routes.any():
        arrow = ndimage.binary_dilation(routes, iterations=1)
        cleaned = lines & ~arrow
        # длинная стена, с которой сняли только зелёные пиксели: её возвращаем, пунктир стрелки нет
        bare = lines & ~routes
        length = max(36, int(0.03 * lines.shape[1]))
        structural = ndimage.binary_opening(bare, structure=np.ones((1, length), dtype=bool))
        structural |= ndimage.binary_opening(bare, structure=np.ones((length, 1), dtype=bool))
        cleaned |= structural
    cleaned = _bridge_lines(cleaned)
    cleaned = _drop_page_frame(cleaned)
    if not routes.any() or not cleaned.any():
        return cleaned
    kept = _building(cleaned, routes)
    return kept if kept.any() else cleaned


def _recover_void_walls(rgb, building, routes):
    """Вернуть длинную прямую на границе пустого холла, если порог её не увидел.

    Берётся только отрезок внутри чертежа, не на уже найденной стене и не из пачки
    линий подписи. Коридор между двумя стенами и легенда слева так не проходят.
    """
    if building is None or not building.any():
        return building
    rows_b, cols_b = np.nonzero(building)
    top, bot = int(rows_b.min()), int(rows_b.max())
    left, right = int(cols_b.min()), int(cols_b.max())
    height, width = building.shape
    # Кэнни только по чертежу: легенда и шапка линии холла не дают и дольше считаются
    y0, y1 = max(0, top - 4), min(rgb.shape[0], bot + 64)
    x0, x1 = max(0, left - 4), min(rgb.shape[1], right + 28)
    gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 55, minLineLength=80, maxLineGap=12)
    if found is None:
        return building
    known = ndimage.binary_dilation(building, iterations=6)
    raw = []
    for x1, y1, x2, y2 in found.reshape(-1, 4):
        x1, y1, x2, y2 = int(x1) + x0, int(y1) + y0, int(x2) + x0, int(y2) + y0
        horizontal = abs(y1 - y2) <= 2
        if not horizontal and abs(x1 - x2) > 2:
            continue
        length = max(abs(x2 - x1), abs(y2 - y1))
        if length < 80:
            continue
        if min(y1, y2) < top or max(y1, y2) > bot or min(x1, x2) < left or max(x1, x2) > right:
            continue
        count = max(length, 1)
        rows = np.linspace(y1, y2, count).astype(int)
        cols = np.linspace(x1, x2, count).astype(int)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows, cols = rows[inside], cols[inside]
        if rows.size < 40 or float(known[rows, cols].mean()) > 0.45:
            continue
        near, far = _void_sides(building, y1, x1, y2, x2, horizontal)
        # только длинная граница пустоты внизу чертежа: линия вдоль коридора
        # с одной стороны упирается в стену и перегораживает проход
        mid_y = (y1 + y2) / 2
        # низ чертежа, но не самая кромка: там подпись легенды
        in_hall = top + 0.45 * (bot - top) < mid_y < bot - 40
        hall_edge = (
            near >= 26 and far >= 34 and length >= 150 and in_hall
            and min(x1, x2) > left + 0.45 * (right - left)
        )
        if hall_edge:
            raw.append((y1, x1, y2, x2, horizontal))
    kept = _without_bundles(raw)
    if kept:
        kept = _grow_hall(edges, building, known, kept, top, bot, left, right, x0, y0)
    if not kept:
        return building
    extra = np.zeros((height, width), np.uint8)
    for y1, x1, y2, x2, _horizontal in kept:
        cv2.line(extra, (x1, y1), (x2, y2), 255, 2)
    # не растягивать карту ниже уже найденного этажа: там пустое поле бланка
    extra[:top] = extra[bot + 1 :] = 0
    extra[:, :left] = extra[:, right + 1 :] = 0
    return building | (extra > 0)


def _grow_hall(edges, building, known, seeds, top, bot, left, right, x0, y0):
    """Добрать стороны холла, которые упираются в уже найденную границу пустоты."""
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=45, maxLineGap=16)
    if found is None:
        return seeds
    height, width = building.shape
    lower_limit = top + 0.45 * (bot - top)
    grown = list(seeds)
    seen = {(sy1, sx1, sy2, sx2) for sy1, sx1, sy2, sx2, _horizontal in seeds}
    for _ in range(2):
        added = False
        for x1, y1, x2, y2 in found.reshape(-1, 4):
            x1, y1, x2, y2 = int(x1) + x0, int(y1) + y0, int(x2) + x0, int(y2) + y0
            key = (y1, x1, y2, x2)
            if key in seen:
                continue
            horizontal = abs(y1 - y2) <= 2
            if not horizontal and abs(x1 - x2) > 2:
                continue
            if (y1 + y2) / 2 <= lower_limit:
                continue
            # сторона холла может чуть выходить за низ уже найденных стен
            if min(y1, y2) < top or max(y1, y2) > bot + 60:
                continue
            if min(x1, x2) < left or max(x1, x2) > right + 25:
                continue
            if not _touches_seed(grown, x1, y1, x2, y2):
                continue
            length = max(abs(x2 - x1), abs(y2 - y1))
            count = max(length, 1)
            rows = np.linspace(y1, y2, count).astype(int)
            cols = np.linspace(x1, x2, count).astype(int)
            inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            rows, cols = rows[inside], cols[inside]
            if rows.size < 20 or float(known[rows, cols].mean()) > 0.5:
                continue
            seen.add(key)
            grown.append((y1, x1, y2, x2, horizontal))
            added = True
        if not added:
            break
    return grown


def _touches_seed(seeds, x1, y1, x2, y2, gap=36):
    """Конец отрезка подходит к уже принятой границе холла."""
    for sy1, sx1, sy2, sx2, _horizontal in seeds:
        y_lo, y_hi = min(sy1, sy2) - gap, max(sy1, sy2) + gap
        x_lo, x_hi = min(sx1, sx2) - gap, max(sx1, sx2) + gap
        for x, y in ((x1, y1), (x2, y2)):
            if x_lo <= x <= x_hi and y_lo <= y <= y_hi:
                return True
    return False


def _void_sides(walls, y1, x1, y2, x2, horizontal):
    """Медианное расстояние до стены по обе стороны отрезка, не дальше 40 пикселей."""
    height, width = walls.shape
    count = max(abs(y2 - y1), abs(x2 - x1), 1)
    rows = np.linspace(y1, y2, max(count // 8, 2)).astype(int)
    cols = np.linspace(x1, x2, max(count // 8, 2)).astype(int)
    offsets = np.arange(1, 40)

    def first_hit(sample_rows, sample_cols):
        ok = (
            (sample_rows >= 0) & (sample_rows < height)
            & (sample_cols >= 0) & (sample_cols < width)
        )
        hit = np.zeros(sample_rows.shape, dtype=bool)
        hit[ok] = walls[sample_rows[ok], sample_cols[ok]]
        found = hit.argmax(axis=1)
        missed = ~hit.any(axis=1)
        found[missed] = 39
        return found + 1

    if horizontal:
        up = first_hit(rows[:, None] - offsets, np.broadcast_to(cols[:, None], (rows.size, 39)))
        down = first_hit(rows[:, None] + offsets, np.broadcast_to(cols[:, None], (rows.size, 39)))
    else:
        west = first_hit(np.broadcast_to(rows[:, None], (rows.size, 39)), cols[:, None] - offsets)
        east = first_hit(np.broadcast_to(rows[:, None], (rows.size, 39)), cols[:, None] + offsets)
        up, down = west, east
    pair = sorted((float(np.median(up)), float(np.median(down))))
    return pair[0], pair[1]


def _without_bundles(segments):
    """Пачка из трёх и больше параллельных линий — подпись, не стена."""
    drop = set()
    horizontals = [(index, seg) for index, seg in enumerate(segments) if seg[4]]
    for index, seg in horizontals:
        if index in drop:
            continue
        row = (seg[0] + seg[2]) // 2
        x0, x1 = sorted((seg[1], seg[3]))
        bundle = [index]
        for other_index, other in horizontals:
            if other_index == index:
                continue
            other_row = (other[0] + other[2]) // 2
            ox0, ox1 = sorted((other[1], other[3]))
            overlap = min(x1, ox1) - max(x0, ox0)
            short = min(x1 - x0, ox1 - ox0)
            if abs(row - other_row) <= 18 and short > 0 and overlap > 0.5 * short:
                bundle.append(other_index)
        if len(bundle) >= 3:
            drop.update(bundle)
    return [seg for index, seg in enumerate(segments) if index not in drop]


def _drop_short_marks(lines):
    """Цифры и значки легенды короче перегородки."""
    labels, count = ndimage.label(lines)
    if count == 0:
        return lines
    cleaned = lines.copy()
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        height = box[0].stop - box[0].start
        width = box[1].stop - box[1].start
        if height < 16 and width < 16:
            cleaned[labels == index] = False
    return cleaned


def _drop_page_frame(lines):
    """Убрать рамку листа по краю снимка. Длинные стены этажа в середине не трогать."""
    height, width = lines.shape
    margin = max(8, int(0.02 * min(height, width)))
    cleaned = lines.copy()
    col_span = cleaned.sum(axis=0)
    row_span = cleaned.sum(axis=1)
    edge_cols = np.zeros(width, dtype=bool)
    edge_cols[:margin] = True
    edge_cols[-margin:] = True
    edge_rows = np.zeros(height, dtype=bool)
    edge_rows[:margin] = True
    edge_rows[-margin:] = True
    cleaned[:, edge_cols & (col_span > 0.45 * height)] = False
    cleaned[edge_rows & (row_span > 0.45 * width), :] = False
    return cleaned


def _plan_band(lines):
    """Полоса чертежа: длинные горизонтальные стены этажа, без шапки и без легенды.

    Разрывы в стене (двери, стрелки) сначала смыкаются, иначе куски короче легенды
    и выбирается таблица внизу бланка.
    """
    if not lines.any():
        return lines
    closed = ndimage.binary_closing(lines, structure=np.ones((1, 60), dtype=bool))
    width = lines.shape[1]
    need = 0.22 * width
    rows = [row for row in range(lines.shape[0]) if _longest_true_run(closed[row]) >= need]
    if len(rows) < 2:
        return lines
    clusters = [[rows[0]]]
    for prev, nxt in itertools.pairwise(rows):
        if nxt - prev > 105:
            clusters.append([nxt])
        else:
            clusters[-1].append(nxt)
    tall = [cluster for cluster in clusters if cluster[-1] - cluster[0] >= 80]
    if not tall:
        return lines
    best = tall[0]
    # слишком тонкая полоса — это не этаж, оставляем все линии между красными плашками
    if best[-1] - best[0] < 0.12 * lines.shape[0]:
        return lines
    # нижняя стена иногда отрывается: между ней и коридором только вертикальные
    # перегородки, длинной горизонтали нет. Плотная легенда ниже в полосу не входит.
    y_bot = best[-1]
    seen = False
    for cluster in clusters:
        if cluster is best:
            seen = True
            continue
        if not seen:
            continue
        gap = cluster[0] - y_bot
        span = cluster[-1] - cluster[0]
        if gap > 160 or span > 40:
            break
        if not _partitions_between(lines, y_bot, cluster[0]):
            break
        y_bot = cluster[-1]
    pad = 16
    y0 = max(0, best[0] - pad)
    y1 = min(lines.shape[0], y_bot + pad + 8)
    kept = np.zeros_like(lines)
    kept[y0:y1] = lines[y0:y1]
    return kept


def _attach_lower_wing(full, band, routes):
    """Вернуть нижнее крыло этажа, если пути идут ниже полосы длинных стен.

    На первом этаже крыло уже листа: его стены короче порога полосы, и чертёж
    обрывается на верхнем коридоре. Продолжение берётся, только пока пути идут
    без разрыва. Зелёные значки легенды ниже пустого зазора не подхватываются.
    """
    if full is None or band is None or not band.any() or not routes.any():
        return band
    band_bottom = int(np.nonzero(band.any(axis=1))[0].max())
    wing_bottom = _route_continues_to(routes, band_bottom)
    if wing_bottom < band_bottom + 40:
        return band
    wing_routes = routes[band_bottom:wing_bottom]
    span = _main_route_span(wing_routes.sum(axis=0))
    if span is None:
        return band
    pad_x = max(36, int(0.06 * full.shape[1]))
    x0 = _wing_left(full, band_bottom, wing_bottom, span[0])
    x1 = min(full.shape[1], span[1] + pad_x + 1)
    y1 = min(full.shape[0], wing_bottom + 16)
    extra = np.zeros_like(band)
    extra[band_bottom:y1, x0:x1] = full[band_bottom:y1, x0:x1]
    if int(extra.sum()) < 80:
        return band
    # под левой частью верхнего этажа крыла нет: закрыть низ, иначе бумага легенды
    # становится комнатой
    _close_wing_underside(extra, band_bottom, y1, x0)
    return band | extra


def _main_route_span(counts):
    """Столбцы путей крыла. Отдельный зелёный значок легенды слева не входит."""
    cols = np.nonzero(counts >= 3)[0]
    if cols.size < 8:
        return None
    cuts = list(np.where(np.diff(cols) > 80)[0] + 1) + [len(cols)]
    best = None
    start = 0
    for end in cuts:
        group = cols[start:end]
        weight = int(counts[group].sum())
        if best is None or weight > best[0]:
            best = (weight, int(group.min()), int(group.max()))
        start = end
    return best[1], best[2]


def _wing_left(full, top, bottom, core):
    """Левый край крыла: от путей налево по стенам, пока не кончится просвет до легенды."""
    lines = full[top:bottom]
    limit = max(0, core - int(0.28 * full.shape[1]))
    edge = core
    gap = 0
    for col in range(core, limit, -1):
        if int(lines[:, col].sum()) > 6:
            gap = 0
            edge = col
        else:
            gap += 1
            if gap > 40:
                break
    return max(0, edge - 8)


def _close_wing_underside(extra, band_bottom, wing_bottom, wing_left):
    """Бумага слева от крыла и ниже верхнего этажа — стена, не пустая комната."""
    if wing_left < 8 or band_bottom >= wing_bottom:
        return
    extra[band_bottom:wing_bottom, :wing_left] = True


def _route_continues_to(routes, start):
    """Нижняя строка, до которой пути идут от start без пустого разрыва."""
    step = 24
    missed = 0
    last = start
    y = start
    height = routes.shape[0]
    while y + step <= height:
        if int(routes[y:y + step].sum()) < 40:
            missed += 1
            if missed >= 2:
                break
        else:
            missed = 0
            last = y + step
        y += step
    return last


def _partitions_between(lines, top, bottom):
    """Между двумя горизонтальными стенами несколько перегородок, а не одна рамка."""
    if bottom <= top + 2:
        return True
    patch = lines[top:bottom]
    if patch.size == 0:
        return False
    need = 0.4 * patch.shape[0]
    return int((patch.sum(axis=0) >= need).sum()) >= 4


def _longest_true_run(row):
    """Длина самой длинной непрерывной линии в строке."""
    if not row.any():
        return 0
    cuts = np.diff(np.concatenate([[False], row, [False]]).astype(np.int8))
    starts = np.nonzero(cuts == 1)[0]
    ends = np.nonzero(cuts == -1)[0]
    if starts.size == 0:
        return 0
    return int((ends - starts).max())


def install(session, source, filename="photo"):
    """Подставить карту из фото в сессию страницы вместо карты из конфига.

    Файл пишется в maps/uploads/ (папка в .gitignore). Чужие точки на старой карте
    (информаторы, огонь, дым, закрытый выход) убираются, если на новой карте им некуда
    встать. main_exit меняется, только если такого выхода на новой карте нет.
    Разбор берётся из session.config()["photo_engine"]: classic, net или auto.

    Raises:
        ValueError: снимок не разобрался или photo_engine неизвестен.
    """
    engine = session.config().get("photo_engine", "classic")
    image = photo_to_map(source, engine=engine)
    folder = ROOT / "maps" / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w-]", "_", Path(filename or "photo").stem) or "photo"
    path = folder / f"{stem}.png"
    Image.fromarray(image, "RGB").save(path)

    session.overrides["map"] = path.relative_to(ROOT).as_posix()
    session.walls = []
    session.draw = []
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


def _line_thickness(lines):
    """Толщина штриха стены в пикселях: сколько раз эрозия ещё оставляет линии."""
    left = lines
    thickness = 1
    total = max(1, int(lines.sum()))
    for step in range(1, 10):
        left = ndimage.binary_erosion(left)
        if int(left.sum()) < 0.2 * total:
            return step
        thickness = step + 1
    return thickness


def _corridor_px(routes, lines):
    """Просвет коридора в пикселях: зазор между стенами поперёк зелёного пути.

    Узже нескольких толщин линии — это двойной контур одной стены.
    Шире ~25 толщин — холл или двор, не коридор. Иначе клетка становится
    размером с комнату и тонкие стены в неё не попадают.
    """
    samples = np.array(_gaps(routes, lines, along="x") + _gaps(routes, lines, along="y"), float)
    if samples.size == 0:
        return None
    thickness = _line_thickness(lines)
    band = samples[(samples >= 4 * thickness) & (samples <= 25 * thickness)]
    if band.size < 5:
        band = samples[(samples > 6) & (samples < 0.12 * min(routes.shape))]
    if band.size < 5:
        return None
    low, high = np.percentile(band, [5, 95])
    if high <= low + 1:
        return float(np.median(band))
    hist, edges = np.histogram(band, bins=10, range=(float(low), float(high)))
    chosen = int(np.argmax(hist))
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
    # линия на бланке тоньше клетки: стена, если штрих клетку пересёк
    walls = count >= 2
    return walls, (y0, x0)


def _erase_inner_treads(lines, boxes):
    """Убрать ступени внутри крупной шахты, контур шахты оставить.

    Иначе частые штрихи слипаются в сплошную стену и отрезают комнаты за лестницей.
    """
    if not boxes:
        return lines
    cleaned = lines.copy()
    frame = 4
    for top, bot, left, right in boxes:
        if bot - top <= 2 * frame or right - left <= 2 * frame:
            continue
        inner = cleaned[top + frame:bot - frame, left + frame:right - frame]
        horizontal = ndimage.binary_opening(inner, structure=np.ones((1, 12), dtype=bool))
        vertical = ndimage.binary_opening(inner, structure=np.ones((12, 1), dtype=bool))
        treads = horizontal | vertical
        cleaned[top + frame:bot - frame, left + frame:right - frame] = inner & ~treads
    return cleaned


def _without_hatches(lines, boxes):
    """Убрать штрихи ступеней, иначе лестница превращается в решётку, а не в стену."""
    cleaned = lines.copy()
    for top, bot, left, right in boxes:
        cleaned[top:bot, left:right] = False
    return cleaned


def _bridge_lines(lines):
    """Склеить разрыв линии в несколько пикселей. Дверной проём шире и остаётся."""
    horizontal = ndimage.binary_closing(lines, structure=np.ones((1, 5), dtype=bool))
    vertical = ndimage.binary_closing(lines, structure=np.ones((5, 1), dtype=bool))
    return horizontal | vertical


def _drop_text_blobs(walls):
    """Компактное пятно — буква или значок, а не стена. Стена — длинная линия."""
    labels, count = ndimage.label(walls)
    if count == 0:
        return
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        height = box[0].stop - box[0].start
        width = box[1].stop - box[1].start
        if min(height, width) < 3 or max(height, width) > 14:
            continue
        if max(height, width) > 2.2 * min(height, width):
            continue
        comp = labels[box] == index
        if int(comp.sum()) > 40:
            continue
        walls[box][comp] = False


def _join_junctions(walls, reach=2):
    """Продлить конец длинной стены на пару клеток до соседней стены.

    Так перегородка доходит до коридора, если на снимке линия оборвалась.
    Проём шире reach клеток не закрывается, короткий штрих значка не наращивается.
    """
    height, width = walls.shape
    extra = np.zeros_like(walls)
    rows, cols = np.nonzero(walls)
    for row, col in zip(rows.tolist(), cols.tolist()):
        neighbors = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = row + dr, col + dc
            if 0 <= rr < height and 0 <= cc < width and walls[rr, cc]:
                neighbors.append((dr, dc))
        if len(neighbors) != 1:
            continue
        back_r, back_c = neighbors[0]
        run = 1
        rr, cc = row + back_r, col + back_c
        while 0 <= rr < height and 0 <= cc < width and walls[rr, cc] and run < 6:
            run += 1
            rr += back_r
            cc += back_c
        if run < 4:
            continue
        dr, dc = -back_r, -back_c
        for step in range(1, reach + 1):
            rr, cc = row + dr * step, col + dc * step
            if not (0 < rr < height - 1 and 0 < cc < width - 1):
                break
            if walls[rr, cc] or extra[rr, cc]:
                for done in range(1, step):
                    extra[row + dr * done, col + dc * done] = True
                break
            side = (
                walls[rr - 1, cc] or walls[rr + 1, cc]
                if dc else walls[rr, cc - 1] or walls[rr, cc + 1]
            )
            if side:
                for done in range(1, step + 1):
                    extra[row + dr * done, col + dc * done] = True
                break
    walls |= extra


def _drop_spurs(walls, maxlen=3):
    """Убрать короткий штрих, торчащий из стены: дуга двери и значок, не перегородка.

    Конец длинной стены не трогается: от него до развилки больше maxlen клеток.
    """
    height, width = walls.shape
    drop = []
    rows, cols = np.nonzero(walls)
    occupied = {(int(r), int(c)) for r, c in zip(rows, cols)}

    def neighbors(cell):
        row, col = cell
        found = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (row + dr, col + dc)
            if nxt in occupied:
                found.append(nxt)
        return found

    for cell in list(occupied):
        if len(neighbors(cell)) != 1:
            continue
        path = [cell]
        previous = None
        current = cell
        hit_junction = False
        while len(path) <= maxlen:
            nxt = [item for item in neighbors(current) if item != previous]
            if len(nxt) != 1:
                hit_junction = len(nxt) > 1
                break
            previous = current
            current = nxt[0]
            if len(neighbors(current)) > 2:
                hit_junction = True
                break
            path.append(current)
        if hit_junction and path:
            drop.extend(path)
    for row, col in drop:
        if 0 <= row < height and 0 <= col < width:
            walls[row, col] = False


def _drop_wall_specks(walls):
    """Одинокие клетки стены — шум линий, не перегородка."""
    labels, count = ndimage.label(walls)
    if count == 0:
        return
    sizes = np.bincount(labels.ravel())
    speck = sizes < 3
    speck[0] = False
    walls[speck[labels]] = False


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

    На снимке ступень рвётся на точки. Короткое смыкание вдоль штриха собирает
    её обратно, длинная стена комнаты при этом длиннее порога и отпадает.
    Пачка из нескольких таких штрихов с ровным шагом — лестница, дуга двери — нет.
    """
    if routes.any():
        ink = ink & ~ndimage.binary_dilation(routes, iterations=1)
    long = max(36, int(corridor_px * 2.0))
    boxes = _hatch_stacks(ink, long, horizontal=True)
    boxes += _hatch_stacks(ink, long, horizontal=False)
    if not boxes:
        return []
    near_route = (
        ndimage.binary_dilation(routes, iterations=max(8, int(corridor_px * 1.6)))
        if routes.any() else np.ones(ink.shape, dtype=bool)
    )
    near_building = ndimage.binary_dilation(building, iterations=4)
    kept = []
    for top, bot, left, right in boxes:
        if not near_route[top:bot, left:right].any():
            continue
        if not near_building[top:bot, left:right].any():
            continue
        kept.append((top, bot, left, right))
    merged = _merge_boxes(kept, pad=max(10, int(corridor_px * 0.4)))
    high = max(corridor_px * 4.0, 80)
    return [box for box in merged if max(box[1] - box[0], box[3] - box[2]) <= high]


def _hatch_stacks(ink, long, horizontal):
    """Прямоугольники одной пачки ступеней: горизонтальных или вертикальных."""
    if horizontal:
        closed = ndimage.binary_closing(ink, structure=np.ones((1, 3), dtype=bool))
        strokes = ndimage.binary_opening(closed, structure=np.ones((1, 16), dtype=bool))
        strokes &= ~ndimage.binary_opening(closed, structure=np.ones((1, long), dtype=bool))
        grouped = ndimage.binary_closing(strokes, structure=np.ones((6, 1), dtype=bool))
        axis = 1
    else:
        closed = ndimage.binary_closing(ink, structure=np.ones((3, 1), dtype=bool))
        strokes = ndimage.binary_opening(closed, structure=np.ones((16, 1), dtype=bool))
        strokes &= ~ndimage.binary_opening(closed, structure=np.ones((long, 1), dtype=bool))
        grouped = ndimage.binary_closing(strokes, structure=np.ones((1, 6), dtype=bool))
        axis = 0
    labels, count = ndimage.label(grouped)
    boxes = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labels == index)
        if ys.size < 30:
            continue
        top, bot = int(ys.min()), int(ys.max()) + 1
        left, right = int(xs.min()), int(xs.max()) + 1
        height, width = bot - top, right - left
        if min(height, width) < 12 or max(height, width) > 160:
            continue
        if max(height, width) > 3.2 * min(height, width):
            continue
        n_treads, median_gap = _tread_period(strokes[top:bot, left:right], axis)
        if n_treads < 5 or not 2 <= median_gap <= 8:
            continue
        boxes.append((top, bot, left, right))
    return boxes


def _tread_period(patch, axis):
    """Число ступеней и шаг между ними. Ось 1 — ступени горизонтальные."""
    if patch.size == 0:
        return 0, 0.0
    means = patch.mean(axis=axis)
    idx = np.nonzero(means > 0.35)[0]
    if idx.size < 5:
        return 0, 0.0
    centers = []
    start = prev = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value > prev + 1:
            centers.append(0.5 * (start + prev))
            start = value
        prev = value
    centers.append(0.5 * (start + prev))
    if len(centers) < 5:
        return 0, 0.0
    gaps = np.diff(centers)
    median_gap = float(np.median(gaps))
    if gaps.std() > 0.55 * median_gap + 1:
        return 0, median_gap
    return len(centers), median_gap


def _large_stair_boxes(ink, building, routes):
    """Шахты со широким шагом ступеней. Обычный поиск их не видит.

    Такие шахты не становятся сплошной стеной: вызывающий код стирает только штрихи.
    Соседние шахты в один прямоугольник не склеиваются.
    """
    if not routes.any():
        return []
    near_route = ndimage.binary_dilation(routes, iterations=16)
    found = []
    for horizontal, axis, shape in (
        (True, 1, (12, 1)),
        (False, 0, (1, 12)),
    ):
        if horizontal:
            closed = ndimage.binary_closing(ink, structure=np.ones((1, 3), dtype=bool))
            strokes = ndimage.binary_opening(closed, structure=np.ones((1, 16), dtype=bool))
            strokes &= ~ndimage.binary_opening(closed, structure=np.ones((1, 110), dtype=bool))
        else:
            closed = ndimage.binary_closing(ink, structure=np.ones((3, 1), dtype=bool))
            strokes = ndimage.binary_opening(closed, structure=np.ones((16, 1), dtype=bool))
            strokes &= ~ndimage.binary_opening(closed, structure=np.ones((110, 1), dtype=bool))
        grouped = ndimage.binary_closing(strokes, structure=np.ones(shape, dtype=bool))
        labels, count = ndimage.label(grouped)
        for index in range(1, count + 1):
            ys, xs = np.nonzero(labels == index)
            if ys.size < 80:
                continue
            top, bot = int(ys.min()), int(ys.max()) + 1
            left, right = int(xs.min()), int(xs.max()) + 1
            height, width = bot - top, right - left
            side = max(height, width)
            if side <= 90 or side > 260 or min(height, width) < 40:
                continue
            if side > 3.2 * min(height, width):
                continue
            if float(building[top:bot, left:right].mean()) > 0.55:
                continue
            n_treads, median_gap = _tread_period(strokes[top:bot, left:right], axis)
            if n_treads < 6 or not 8 < median_gap <= 14:
                continue
            if not near_route[top:bot, left:right].any():
                continue
            found.append((top, bot, left, right))
    # оставить каждую шахту отдельно
    found.sort(key=lambda box: (box[2], box[0]))
    kept = []
    for box in found:
        if any(_boxes_overlap(box, other) for other in kept):
            continue
        kept.append(box)
    return kept


def _boxes_overlap(a, b):
    """Прямоугольники делят и строки, и столбцы."""
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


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
        if (r1 - r0) * (c1 - c0) > 0.06 * walls.size:
            continue
        walls[r0:r1, c0:c1] = True
        door = _door_cells(r0, r1, c0, c1, route, walls)
        if not door:
            continue
        for cell_rc in door:
            walls[cell_rc] = False
        exits.append(door)
    return exits


def _door_cells(r0, r1, c0, c1, route, walls):
    """Клетки входа: сторона лестницы, которая ближе к зелёному пути. Ширина около 1,2 м."""
    height, width = walls.shape
    # вход с той стороны, где рядом зелёный путь, а не «к центру всего чертежа»
    band = 4
    scores = {
        "n": int(route[max(0, r0 - band):r0, c0:c1].sum()) if route.any() else 0,
        "s": int(route[r1:min(height, r1 + band), c0:c1].sum()) if route.any() else 0,
        "w": int(route[r0:r1, max(0, c0 - band):c0].sum()) if route.any() else 0,
        "e": int(route[r0:r1, c1:min(width, c1 + band)].sum()) if route.any() else 0,
    }
    if max(scores.values()) == 0 and route.any():
        rows, cols = np.nonzero(route)
        center = np.array([rows.mean(), cols.mean()])
        sides = {
            "n": np.array([r0 - 1, (c0 + c1) / 2.0]),
            "s": np.array([r1, (c0 + c1) / 2.0]),
            "w": np.array([(r0 + r1) / 2.0, c0 - 1]),
            "e": np.array([(r0 + r1) / 2.0, c1]),
        }
        side = min(sides, key=lambda name: np.linalg.norm(sides[name] - center))
    elif max(scores.values()) == 0:
        # стрелок нет: вход там, где за лестницей уже пол, а не стена
        outside = {
            "n": ~walls[max(0, r0 - 2):r0, c0:c1],
            "s": ~walls[r1:min(height, r1 + 2), c0:c1],
            "w": ~walls[r0:r1, max(0, c0 - 2):c0],
            "e": ~walls[r0:r1, c1:min(width, c1 + 2)],
        }
        side = max(outside, key=lambda name: int(outside[name].sum()) if outside[name].size else 0)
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
    """Если штриховки не видно: два выхода по концам самого длинного пути.

    Пунктир стрелки сначала смыкается, иначе каждый штрих стал бы своим выходом.
    """
    route = route_cells > 0
    if not route.any():
        return []
    linked = ndimage.binary_closing(route, structure=np.ones((1, 4), dtype=bool))
    linked |= ndimage.binary_closing(route, structure=np.ones((4, 1), dtype=bool))
    labels, count = ndimage.label(linked)
    best_span, best_index = 0, 0
    for index in range(1, count + 1):
        rows, cols = np.nonzero(labels == index)
        span = max(int(rows.max() - rows.min()), int(cols.max() - cols.min()))
        if span > best_span:
            best_span, best_index = span, index
    if best_index == 0 or best_span < 0.2 * max(walls.shape):
        return []
    rows, cols = np.nonzero(labels == best_index)
    if rows.max() - rows.min() >= cols.max() - cols.min():
        ends = (int(np.argmin(rows)), int(np.argmax(rows)))
    else:
        ends = (int(np.argmin(cols)), int(np.argmax(cols)))
    exits = []
    for end in ends:
        door = _block_at(walls, int(rows[end]), int(cols[end]))
        if door:
            for cell in door:
                walls[cell] = False
            exits.append(door)
    return exits


def _exits_at_corridor_ends(walls):
    """Два выхода по концам самого длинного просвета, если штриховку лестницы не разобрали."""
    height, width = walls.shape
    best = None
    for row in range(1, height - 1):
        floor = ~walls[row]
        cols = np.nonzero(floor)[0]
        if cols.size < 8:
            continue
        splits = np.nonzero(np.diff(cols) > 1)[0]
        start = cols[0]
        segments = []
        for cut in splits:
            segments.append((int(start), int(cols[cut])))
            start = cols[cut + 1]
        segments.append((int(start), int(cols[-1])))
        for left, right in segments:
            if best is None or right - left > best[0]:
                best = (right - left, row, left, right)
    if best is None:
        return []
    _length, row, left, right = best
    exits = []
    for col in (left, right):
        door = []
        for dc in range(3):
            c = col + dc if col == left else col - dc
            if 0 < c < width - 1 and not walls[row, c]:
                door.append((row, c))
        if door:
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


def _close_cracks(walls, gap=1):
    """Щель в gap клеток — разрыв линии на снимке, не дверь.

    Дверь на плане около трёх клеток, поэтому gap больше двух не закрываем.
    """
    span = gap + 2
    if walls.shape[1] > span:
        left = walls[:, : walls.shape[1] - span + 1]
        right = walls[:, span - 1 :]
        hole = left & right
        for offset in range(1, gap + 1):
            hole &= ~walls[:, offset : walls.shape[1] - span + 1 + offset]
        for offset in range(1, gap + 1):
            walls[:, offset : walls.shape[1] - span + 1 + offset] |= hole
    if walls.shape[0] > span:
        top = walls[: walls.shape[0] - span + 1, :]
        bottom = walls[span - 1 :, :]
        hole = top & bottom
        for offset in range(1, gap + 1):
            hole &= ~walls[offset : walls.shape[0] - span + 1 + offset, :]
        for offset in range(1, gap + 1):
            walls[offset : walls.shape[0] - span + 1 + offset, :] |= hole


def _erase_route_spine(walls, route_cells):
    """Снять стену, которая идёт по стрелке посреди коридора.

    Настоящая стена рядом со стрелкой продолжается вбок, в пол с обеих сторон
    такая линия не упирается, поэтому её убираем.
    """
    route = route_cells >= 2
    if not route.any():
        return
    padded = np.pad(walls, 1, constant_values=False)
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    horizontal = walls & route & ~up & ~down & (left | right)
    vertical = walls & route & ~left & ~right & (up | down)
    walls[horizontal | vertical] = False


def _wall_unreachable(walls, exits):
    """Закрасить пол, который после выравнивания стен больше не ведёт к выходу."""
    from evacuation.fields import static_field

    grid = np.where(walls, 1, 0)
    nearest = np.full(grid.shape, np.inf)
    for group in exits:
        nearest = np.minimum(nearest, static_field(grid, group))
    lost = (grid == 0) & np.isinf(nearest)
    for group in exits:
        for row, col in group:
            lost[row, col] = False
    walls[lost] = True


def _square_bangs(walls):
    """Срезать чёлку: выступ в одну клетку на длинной прямой стене."""
    _shave_bangs(walls)
    turned = np.ascontiguousarray(walls.T)
    _shave_bangs(turned)
    walls[:] = turned.T


def _shave_bangs(walls):
    """Срезать выступы под длинной горизонтальной стеной и над ней."""
    height = walls.shape[0]
    remove = np.zeros_like(walls)
    for row in range(1, height - 1):
        _mark_fringe(walls, remove, row, walls[row - 1], walls[row + 1])
        _mark_fringe(walls, remove, row, walls[row + 1], walls[row - 1])
    inside = remove.copy()
    inside[0, :] = inside[-1, :] = inside[:, 0] = inside[:, -1] = False
    walls[inside] = False


def _mark_fringe(walls, remove, row, spine, outer):
    """Отметить клетки ряда row, которые торчат из длинной стены spine в пустоту."""
    fringe = walls[row] & spine & ~outer
    if not fringe.any():
        return
    for start, end in _true_runs(spine):
        if end - start < 8:
            continue
        tuft = fringe[start:end]
        if not tuft.any() or float(tuft.mean()) > 0.8:
            continue
        remove[row, start:end] = tuft


def _true_runs(flags):
    """Пары (начало, конец) непрерывных True в строке."""
    if not np.any(flags):
        return []
    cuts = np.diff(np.concatenate([[False], flags, [False]]).astype(np.int8))
    starts = np.nonzero(cuts == 1)[0]
    ends = np.nonzero(cuts == -1)[0]
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _clear_route_symbols(walls, route_cells):
    """Короткий обрывок стены на зелёной стрелке — значок, не перегородка.

    Сама стена коридора длинная и по стрелке не идёт, поэтому остаётся.
    """
    route = route_cells > 0
    if not route.any() or not walls.any():
        return
    labels, count = ndimage.label(walls)
    if count == 0:
        return
    sizes = np.bincount(labels.ravel())
    for index in range(1, count + 1):
        if sizes[index] > 8:
            continue
        comp = labels == index
        if int((comp & route).sum()) * 2 >= sizes[index]:
            walls[comp] = False


def _close_offroute_gaps(walls, route_cells, gap=3, min_run=6):
    """Щель в длинной стене не на зелёном пути — разрыв линии, не дверь.

    Дверь, через которую идёт стрелка, остаётся открытой.
    """
    route = route_cells > 0
    height, width = walls.shape
    extra = np.zeros_like(walls)
    _fill_offroute(walls, route, extra, gap, min_run, horizontal=True, height=height)
    _fill_offroute(walls, route, extra, gap, min_run, horizontal=False, height=width)
    walls |= extra


def _fill_offroute(walls, route, extra, gap, min_run, horizontal, height):
    """Закрасить короткие разрывы одной линии, если рядом нет зелёного пути."""
    for index in range(height):
        wall_line = walls[index] if horizontal else walls[:, index]
        for start, end in _bounded_spans(~wall_line, gap):
            if _run_len(wall_line, start - 1, -1) < min_run:
                continue
            if _run_len(wall_line, end, 1) < min_run:
                continue
            if horizontal:
                row0, row1 = max(0, index - 1), min(walls.shape[0], index + 2)
                if route[row0:row1, start:end].any():
                    continue
                extra[index, start:end] = True
            else:
                col0, col1 = max(0, index - 1), min(walls.shape[1], index + 2)
                if route[start:end, col0:col1].any():
                    continue
                extra[start:end, index] = True


def _run_len(line, start, step):
    """Сколько клеток стены подряд от start в сторону step."""
    count = 0
    index = start
    while 0 <= index < line.size and line[index] and count < 40:
        count += 1
        index += step
    return count


def _trim_blank_tail(walls, exits):
    """Срезать пустую полосу бланка под этажом и толстую чёрную кромку под ней.

    Под последней настоящей стеной иногда остаётся поле листа: почти без
    перегородок, а ниже — сплошная заливка. Комнаты этажа там не лежат.
    """
    height, width = walls.shape
    if height < 24 or width < 10:
        return exits
    density = walls[:, 2:-2].mean(axis=1)
    structural = np.nonzero((density > 0.22) & (density < 0.98))[0]
    if structural.size == 0:
        return exits
    last = int(structural[-1])
    tail = density[last + 1: height - 1]
    if tail.size < 8:
        return exits
    empty = float((tail < 0.18).mean())
    solid = float((tail > 0.9).mean())
    if empty < 0.35 or solid < 0.25:
        return exits
    for group in exits:
        if any(row > last for row, _col in group):
            return exits
    new_height = last + 2
    cropped = np.ones((new_height, width), dtype=bool)
    cropped[:-1] = walls[: new_height - 1]
    cropped[-1] = True
    cropped[:, 0] = cropped[:, -1] = True
    walls.resize(cropped.shape, refcheck=False)
    walls[:] = cropped
    kept = []
    for group in exits:
        cells = [(row, col) for row, col in group if row < new_height - 1]
        if cells:
            kept.append(cells)
            for row, col in cells:
                walls[row, col] = False
    return kept


def _close_double_lines(walls, gap=2, min_run=12):
    """Закрасить длинный зазор между двумя штрихами одной стены.

    На бланке наружная стена часто двойная, и между штрихами остаётся полоска
    в одну-две клетки во всю длину этажа. Короткий проём (дверь) короче min_run
    и не закрашивается.
    """
    vertical = _narrow_gaps(walls, gap, along_rows=False)
    horizontal = _narrow_gaps(walls, gap, along_rows=True)
    walls |= _long_runs(vertical, min_run, along_rows=True)
    walls |= _long_runs(horizontal, min_run, along_rows=False)


def _narrow_gaps(walls, gap, along_rows):
    """Клетки пола, зажатые стенами ближе чем gap клеток."""
    mask = np.zeros_like(walls)
    if along_rows:
        for index in range(walls.shape[0]):
            for start, end in _bounded_spans(~walls[index], gap):
                mask[index, start:end] = True
    else:
        for index in range(walls.shape[1]):
            for start, end in _bounded_spans(~walls[:, index], gap):
                mask[start:end, index] = True
    return mask


def _bounded_spans(floor, gap):
    """Отрезки True короче gap+1, не у края линии."""
    if not floor.any():
        return []
    cuts = np.diff(np.concatenate([[False], floor, [False]]).astype(np.int8))
    starts = np.nonzero(cuts == 1)[0]
    ends = np.nonzero(cuts == -1)[0]
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends)
        if 0 < start and end < floor.size and end - start <= gap
    ]


def _long_runs(mask, min_run, along_rows):
    """Оставить только непрерывные куски маски длиннее min_run."""
    kept = np.zeros_like(mask)
    lines = range(mask.shape[0] if along_rows else mask.shape[1])
    for index in lines:
        line = mask[index] if along_rows else mask[:, index]
        if not line.any():
            continue
        cuts = np.diff(np.concatenate([[False], line, [False]]).astype(np.int8))
        starts = np.nonzero(cuts == 1)[0]
        ends = np.nonzero(cuts == -1)[0]
        for start, end in zip(starts, ends):
            if end - start < min_run:
                continue
            if along_rows:
                kept[index, start:end] = True
            else:
                kept[start:end, index] = True
    return kept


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
    for _ in range(80):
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
                and walls[rr, cc] and len(wall_cells) < 6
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


def _seal_outside(walls, exits, route_cells=None):
    """Поле бланка за контуром стен становится стеной, коридор не закрашивается.

    Всё, что снаружи прямоугольника стен, — бумага. Угол этого прямоугольника,
    который не связан со стрелками (двор на листе, не комната), тоже стена.
    Коридор со стрелками не трогаем, даже если в наружной стене есть щель.
    """
    if not walls.any():
        return
    ys, xs = np.nonzero(walls)
    outside = np.ones(walls.shape, dtype=bool)
    outside[int(ys.min()): int(ys.max()) + 1, int(xs.min()): int(xs.max()) + 1] = False
    walls[outside] = True
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    labels, _ = ndimage.label(~walls)
    keep = set()
    if route_cells is not None:
        for label in labels[route_cells > 0]:
            keep.add(int(label))
    for group in exits:
        for row, col in group:
            keep.add(int(labels[row, col]))
    keep.discard(0)
    border = np.concatenate([labels[1, :], labels[-2, :], labels[:, 1], labels[:, -2]])
    kill = {int(label) for label in np.unique(border)} - {0} - keep
    if kill:
        walls[np.isin(labels, list(kill))] = True
    _restore_exits(walls, exits)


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
        labels, count = ndimage.label(lost)
        sizes = np.bincount(labels.ravel())
        speck = sizes < 12
        speck[0] = False
        if count == 0 or not speck.any():
            break
        walls[speck[labels]] = True
    return exits


def _crop_to_floor(walls, exits):
    """Обрезать карту по полу, до которого можно дойти. Рамка легенды остаётся снаружи."""
    floor = ~walls
    for group in exits:
        for r, c in group:
            floor[r, c] = True
    ys, xs = np.nonzero(floor)
    if ys.size == 0:
        return exits
    y0 = max(0, int(ys.min()) - 1)
    x0 = max(0, int(xs.min()) - 1)
    y1 = min(walls.shape[0], int(ys.max()) + 2)
    x1 = min(walls.shape[1], int(xs.max()) + 2)
    cropped = walls[y0:y1, x0:x1].copy()
    cropped[0, :] = cropped[-1, :] = cropped[:, 0] = cropped[:, -1] = True
    walls.resize(cropped.shape, refcheck=False)
    walls[:] = cropped
    shifted = []
    for group in exits:
        cells = [(r - y0, c - x0) for r, c in group
                 if 0 < r - y0 < cropped.shape[0] - 1 and 0 < c - x0 < cropped.shape[1] - 1]
        if cells:
            shifted.append(cells)
            for r, c in cells:
                walls[r, c] = False
    return shifted


def _link_lost(walls, exits, limit=14):
    """Пробить дверь из отрезанной комнаты, если до коридора не больше пары клеток стены.

    Длинный прокол через несколько стен не делается: так сносился коридор.
    Совсем мелкий карман, до которого проём не находится, закрашивается стеной.
    """
    from evacuation.fields import static_field

    grid = np.where(walls, 1, 0)
    for group in exits:
        for r, c in group:
            grid[r, c] = 0
    nearest = np.full(grid.shape, np.inf)
    for group in exits:
        nearest = np.minimum(nearest, static_field(grid, group))
    lost = (grid == 0) & np.isinf(nearest)
    labels, count = ndimage.label(lost)
    height, width = walls.shape
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labels == index)
        if ys.size == 0 or ys.size > 8000:
            continue
        opened = False
        step = max(1, ys.size // 16)
        for r, c in zip(ys[::step], xs[::step]):
            r0, r1 = max(0, int(r) - limit), min(height, int(r) + limit + 1)
            c0, c1 = max(0, int(c) - limit), min(width, int(c) + limit + 1)
            window = nearest[r0:r1, c0:c1]
            if not np.isfinite(window).any():
                continue
            local = np.where(np.isfinite(window), window, np.inf)
            rr, cc = np.unravel_index(int(np.argmin(local)), local.shape)
            segment = _segment(int(r), int(c), r0 + int(rr), c0 + int(cc))
            crossing = [(pr, pc) for pr, pc in segment
                        if 0 < pr < height - 1 and 0 < pc < width - 1 and walls[pr, pc]]
            if len(crossing) > 4:
                continue
            for pr, pc in crossing:
                walls[pr, pc] = False
            opened = True
            break
        if opened or ys.size >= 20:
            continue
        for r, c in zip(ys.tolist(), xs.tolist()):
            if 0 < r < height - 1 and 0 < c < width - 1:
                walls[r, c] = True
    for group in exits:
        for r, c in group:
            walls[r, c] = False


def _segment(r0, c0, r1, c1):
    """Клетки отрезка между двумя точками."""
    points = []
    steps = max(abs(r1 - r0), abs(c1 - c0), 1)
    for step in range(steps + 1):
        r = round(r0 + (r1 - r0) * step / steps)
        c = round(c0 + (c1 - c0) * step / steps)
        points.append((r, c))
    return points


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
    parser.add_argument("--engine", default="auto", choices=("auto", "net", "classic"))
    parser.add_argument("--length-m", type=float, default=None,
                        help="длина здания в метрах, для сети")
    parser.add_argument("--scale-m-per-px", type=float, default=None,
                        help="метров на пиксель выровненного кадра, для сети")
    args = parser.parse_args(argv)
    image = photo_to_map(
        args.photo, corridor_m=args.corridor_m, debug_dir=args.debug, engine=args.engine,
        length_m=args.length_m, scale_m_per_px=args.scale_m_per_px,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, "RGB").save(args.out)
    grid, exits = load_map(args.out)
    print(f"Карта {grid.shape[0]} x {grid.shape[1]} клеток "
          f"({grid.shape[0] * CELL_M:.1f} x {grid.shape[1] * CELL_M:.1f} м)")
    for exit_id, cells in exits.items():
        print(f"Выход {exit_id}: {len(cells)} клеток, первая {cells[0]}")


if __name__ == "__main__":
    main()
