"""Черновик стен классическим разбором. В обучении и оценке не используется.

Ручных масок нет: сеть учится только на CubiCasa. Этот скрипт нужен, если понадобится
посмотреть, какие стены находит классика, и ничего не правит само.

    python experiments/plan_net/make_draft_mask.py фото.jpg --out data/bgu_plans
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from evacuation.plan_photo import WORK_SIDE, _content_rows, _cv_plan, _masks, _read, _resize


def draft(source, out, stem=None):
    """Сохранить image/ и mask/ для одной фотографии. Возвращает пути."""
    rgb = _resize(_read(source), WORK_SIDE)
    red, _green, ink = _masks(rgb)
    top, bottom = _content_rows(red)
    lines, _routes, _ink = _cv_plan(rgb)
    crop_lines = lines[top:bottom]
    density = crop_lines.mean(axis=0) if crop_lines.size else ink[top:bottom].mean(axis=0)
    present = np.nonzero(density > 0)[0]
    left = int(present.min()) if present.size else 0
    right = int(present.max()) + 1 if present.size else rgb.shape[1]
    image = rgb[top:bottom, left:right]
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[lines[top:bottom, left:right]] = 1
    out = Path(out)
    name = stem or Path(source).stem
    image_path = out / "image" / f"{name}.png"
    mask_path = out / "mask" / f"{name}_mask.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return image_path, mask_path


def main():
    """Положить черновик в data/bgu_plans."""
    parser = argparse.ArgumentParser(description="Черновая маска плана")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/bgu_plans"))
    args = parser.parse_args()
    image_path, mask_path = draft(args.photo, args.out)
    print(image_path)
    print(mask_path)


if __name__ == "__main__":
    main()
