"""Сборка карты 6-го этажа корпуса ФРКТ (maps/frkt_floor6.png) из плана Visio.

Конвейер:
1. LibreOffice переводит .vsd в SVG (масштаб чертежа 1:200, 1 м ~ 499 единиц SVG);
2. из SVG удаляются подписи, размеры, значки связи (всё, кроме серых и чёрных стен);
3. SVG растеризуется (5 единиц SVG на пиксель), стены = непрозрачные пиксели;
4. тонкие линии (дуги дверей, кабели) снимаются морфологическим открытием;
5. маска пересчитывается в клетки 0,4 x 0,4 м: клетка — стена, если стена занимает
   больше 15 % её площади (так тонкая перегородка на границе клеток не даёт щели);
6. лестничные марши заделываются стеной, вход на лестничную клетку красится зелёным;
7. замкнутые пустоты в стенах становятся стеной; всё снаружи здания — тоже стена
   (validate_map требует, чтобы любая белая клетка была достижима из выхода).
   С ключом --white-outside снаружи будет белый фон: такая картинка только для записки,
   модель её не примет.

Запуск (нужны LibreOffice и rsvg-convert):
    python maps/build_frkt_floor6.py path/to/этаж_6.vsd maps/frkt_floor6.png
"""

import argparse
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SVG_NS = "{http://www.w3.org/2000/svg}"
# цвета подписей и размеров на плане: тёмно-синий, красный, оранжевый, синий
ANNOTATION_COLORS = ("rgb(0,0,128)", "rgb(255,0,0)", "rgb(248,100,0)", "rgb(0,0,255)")
UNITS_PER_M = 50205 / 100.64  # размер «100,64» на чертеже занимает 50205 единиц SVG
SVG_UNITS_PER_PX = 5
CELL_M = 0.4
WALL_SHARE = 0.15
# начало сетки в единицах SVG (на 1 клетку левее и выше здания)
GRID_X0, GRID_Y0 = 4885.46, 14820.46

# клетки задаются в координатах сетки до обрезки полей (строка, столбец)
STAIR_A_FILL = (slice(2, 18), slice(42, 48))       # западная лестница, марши
EXIT_A = [(18, c) for c in range(43, 46)]           # проём из коридора, 1,2 м
STAIR_B_FILL = (slice(27, 39), slice(173, 184))    # центральная лестница, марши
EXIT_B = [(r, 184) for r in range(27, 39)]          # открытая сторона в холл, 4,8 м
NOT_WALLS = [(22, 230), (23, 230), (24, 230)]       # значок wi-fi в коридоре
# обрывки линий под южной стеной у лестницы B (снаружи здания) -> фон
OUTSIDE_FIX = (slice(43, None), slice(180, 215))
# зазор между двумя линиями наружной стены лифтового холла -> стена
WALL_FIX = (slice(1, 3), slice(190, 206))


def vsd_to_svg(vsd: Path, workdir: Path) -> Path:
    """Перевести .vsd в .svg через LibreOffice."""
    src = workdir / "plan.vsd"
    shutil.copy(vsd, src)
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "svg", "--outdir", str(workdir), str(src)],
        check=True, capture_output=True,
    )
    return workdir / "plan.svg"


def keep_walls(svg: Path, out: Path) -> None:
    """Оставить в SVG только стены: убрать текст, размеры, значки и подложки подписей."""
    ET.register_namespace("", SVG_NS[1:-1])
    tree = ET.parse(svg)
    parent = {child: par for par in tree.iter() for child in par}
    for el in list(tree.iter()):
        if el not in parent:
            continue
        is_text = el.tag in (SVG_NS + "text", SVG_NS + "tspan") or el.get("class") == "TextShape"
        is_note = el.get("stroke") in ANNOTATION_COLORS or el.get("fill") in ANNOTATION_COLORS
        d = el.get("d") or ""
        # скруглённые белые подложки под номерами комнат и чёрные значки
        is_label = el.tag == SVG_NS + "path" and (
            (el.get("fill") == "rgb(255,255,255)" and "C" in d) or el.get("fill") == "rgb(0,0,0)"
        )
        if is_text or is_note or is_label:
            parent[el].remove(el)
    tree.write(out)


def wall_mask(svg: Path, workdir: Path) -> np.ndarray:
    """Растеризовать SVG и вернуть маску стен без тонких линий."""
    png = workdir / "walls.png"
    width = 59400 // SVG_UNITS_PER_PX  # лист A2 = 59400 единиц
    subprocess.run(["rsvg-convert", "-w", str(width), str(svg), "-o", str(png)], check=True)
    Image.MAX_IMAGE_PIXELS = None
    mask = np.array(Image.open(png))[..., 3] > 0
    return ndimage.binary_opening(mask, structure=np.ones((7, 7)))


def to_cells(mask: np.ndarray) -> np.ndarray:
    """Пересчитать маску пикселей в сетку клеток 0,4 м (True — стена)."""
    step = CELL_M * UNITS_PER_M / SVG_UNITS_PER_PX
    x0, y0 = GRID_X0 / SVG_UNITS_PER_PX, GRID_Y0 / SVG_UNITS_PER_PX
    ys, xs = np.nonzero(mask)
    rows = int(np.ceil((ys.max() - y0) / step)) + 2
    cols = int(np.ceil((xs.max() - x0) / step)) + 2
    walls = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        ya, yb = round(y0 + r * step), round(y0 + (r + 1) * step)
        for c in range(cols):
            xa, xb = round(x0 + c * step), round(x0 + (c + 1) * step)
            block = mask[ya:yb, xa:xb]
            walls[r, c] = block.size > 0 and block.mean() > WALL_SHARE
    return walls


def finish(walls: np.ndarray) -> tuple[np.ndarray, dict]:
    """Заделать лестницы, отметить выходы, убрать всё вне здания, обрезать поля."""
    walls = walls.copy()
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    for cell in NOT_WALLS:
        walls[cell] = False
    walls[OUTSIDE_FIX] = False
    walls[WALL_FIX] = True
    walls[STAIR_A_FILL] = True
    walls[STAIR_B_FILL] = True
    exits = {"A": EXIT_A, "B": EXIT_B}
    for cells in exits.values():
        for cell in cells:
            walls[cell] = False

    # области свободных клеток: внутри здания (связана с выходами), снаружи (касается
    # края карты) и замкнутые пустоты внутри стен
    labels, _ = ndimage.label(~walls)
    inside = labels[EXIT_A[0]]
    if labels[EXIT_B[0]] != inside:
        raise ValueError("Выходы A и B не связаны между собой")
    edge = np.concatenate([labels[1, :], labels[-2, :], labels[:, 1], labels[:, -2]])
    outer = [lab for lab in np.unique(edge) if lab not in (0, inside)]
    # пустоты в стенах -> стена; снаружи пока считаем свободным
    walls = ~np.isin(labels, [inside, *outer])

    # закрыть диагональные щели (в соседстве Мура через них можно пройти)
    for r in range(walls.shape[0] - 1):
        for c in range(walls.shape[1] - 1):
            b = walls[r:r + 2, c:c + 2]
            if b[0, 0] and b[1, 1] and not (b[0, 1] or b[1, 0]):
                walls[r, c + 1] = True
            elif b[0, 1] and b[1, 0] and not (b[0, 0] or b[1, 1]):
                walls[r, c] = True

    # снаружи здания (вместе с рамкой карты) — белый фон, не стена
    outside = np.isin(labels, outer) & ~walls
    outside[0, :] = outside[-1, :] = outside[:, 0] = outside[:, -1] = True
    walls &= ~outside

    # здание не должно сообщаться с улицей, в том числе по диагонали
    free8, _ = ndimage.label(~walls, structure=np.ones((3, 3)))
    if np.isin(free8[outside], free8[EXIT_A[0]]).any():
        raise ValueError("Есть проход из здания наружу")

    # обрезать по контуру здания
    rows = np.nonzero((~outside).any(axis=1))[0]
    cols = np.nonzero((~outside).any(axis=0))[0]
    r0, c0 = rows[0], cols[0]
    walls = walls[r0:rows[-1] + 1, c0:cols[-1] + 1]
    exits = {k: [(int(r - r0), int(c - c0)) for r, c in v] for k, v in exits.items()}
    outside = outside[r0:rows[-1] + 1, c0:cols[-1] + 1]
    return walls, outside, exits


def save_png(walls: np.ndarray, outside: np.ndarray, exits: dict, out: Path,
             white_outside: bool = False, scale: int = 1) -> None:
    """Сохранить карту: чёрный — стена, белый — пол, зелёный — выход, без сглаживания.

    Снаружи здания чёрный (стена), с white_outside — белый фон. scale увеличивает картинку
    (scale > 1 только для просмотра: для модели 1 пиксель = 1 клетка).
    """
    img = np.full((*walls.shape, 3), 255, dtype=np.uint8)
    img[walls] = (0, 0, 0)
    if not white_outside:
        img[outside] = (0, 0, 0)
    for cells in exits.values():
        for r, c in cells:
            img[r, c] = (0, 255, 0)
    img = img.repeat(scale, axis=0).repeat(scale, axis=1)
    Image.fromarray(img, "RGB").save(out)


def main() -> None:
    """Собрать карту из .vsd и напечатать координаты выходов."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("vsd", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--white-outside", action="store_true",
                        help="белый фон снаружи здания (картинка для записки, не для модели)")
    parser.add_argument("--scale", type=int, default=1, help="увеличение, только для просмотра")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        svg = vsd_to_svg(args.vsd, work)
        clean = work / "walls.svg"
        keep_walls(svg, clean)
        walls, outside, exits = finish(to_cells(wall_mask(clean, work)))
    save_png(walls, outside, exits, args.out, args.white_outside, args.scale)
    print(f"Карта {walls.shape[0]} x {walls.shape[1]} клеток "
          f"({walls.shape[0] * CELL_M:.1f} x {walls.shape[1] * CELL_M:.1f} м)")
    for exit_id, cells in exits.items():
        print(f"Выход {exit_id}: {len(cells)} клеток, от {cells[0]} до {cells[-1]}")


if __name__ == "__main__":
    main()
