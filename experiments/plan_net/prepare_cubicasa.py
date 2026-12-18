"""Слой 1: SVG CubiCasa5k в картинку и маску стен, дверей и окон.

Парсер написан здесь, код репозитория CubiCasa не копируется.
Лицензия датасета CC BY-NC 4.0, для учебного проекта. Каталог data/ не коммитится.

    python experiments/plan_net/prepare_cubicasa.py --root data/cubicasa5k
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WALL, DOOR, WINDOW = 1, 2, 3
ORDER = (WALL, WINDOW, DOOR)
NAMES = {"wall": WALL, "door": DOOR, "window": WINDOW}


def class_of(element):
    """Класс элемента SVG: дверь важнее окна, окно важнее стены."""
    raw = f"{element.attrib.get('class', '')} {element.attrib.get('id', '')}"
    tokens = raw.lower().replace("-", " ").split()
    for name in ("door", "window", "wall"):
        if name in tokens:
            return NAMES[name]
    return None


def polygons_of(path):
    """Многоугольники стен, дверей и окон в координатах SVG."""
    root = ET.parse(path).getroot()
    found = []

    def walk(node, inherited):
        current = class_of(node) or inherited
        if node.tag.split("}")[-1] in {"polygon", "polyline"} and current is not None:
            points = _points(node.attrib.get("points", ""))
            if len(points) >= 3:
                found.append((current, points))
        for child in list(node):
            walk(child, current)

    walk(root, None)
    return found


def rasterize(polygons, shape):
    """Маска uint8 того же размера, что снимок плана. Дверь закрывает стену."""
    mask = np.zeros(shape, dtype=np.uint8)
    for kind in ORDER:
        canvas = Image.new("L", (shape[1], shape[0]), 0)
        draw = ImageDraw.Draw(canvas)
        for item_kind, points in polygons:
            if item_kind != kind:
                continue
            draw.polygon([(float(x), float(y)) for x, y in points], fill=1)
        mask[np.asarray(canvas) > 0] = kind
    return mask


def prepare(root, out, limit=None):
    """Разложить сплиты train, val и test. Возвращает число записанных планов."""
    root = Path(root)
    out = Path(out)
    written = 0
    for split, folder in _listed(root):
        if limit is not None and written >= limit:
            break
        svg_path = folder / "model.svg"
        if not svg_path.is_file():
            continue
        root_svg = ET.parse(svg_path).getroot()
        width = max(1, round(float(root_svg.get("width", "1"))))
        height = max(1, round(float(root_svg.get("height", "1"))))
        mask = rasterize(polygons_of(svg_path), (height, width))
        if not (mask == WALL).any():
            continue
        destination = out / split
        destination.mkdir(parents=True, exist_ok=True)
        stem = folder.name
        Image.fromarray(mask).save(destination / f"{stem}_mask.png")
        written += 1
    return written


def _listed(root):
    for split in ("train", "val", "test"):
        list_file = root / f"{split}.txt"
        if not list_file.is_file():
            continue
        for line in list_file.read_text(encoding="utf-8").splitlines():
            line = line.strip().strip("/")
            if line:
                yield split, root / line


def _points(text):
    numbers = [float(item) for item in text.replace(",", " ").split()]
    return list(zip(numbers[0::2], numbers[1::2]))


def main():
    """Собрать data/plan_net/cubicasa из распакованного CubiCasa5k."""
    parser = argparse.ArgumentParser(description="Маски CubiCasa5k")
    parser.add_argument("--root", type=Path, default=Path("data/cubicasa5k"))
    parser.add_argument("--out", type=Path, default=Path("data/plan_net/cubicasa"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    count = prepare(args.root, args.out, args.limit)
    print(f"Записано планов: {count}")


if __name__ == "__main__":
    main()
