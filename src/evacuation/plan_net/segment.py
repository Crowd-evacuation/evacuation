"""Тайловый инференс U-Net через onnxruntime.

Сеть учится отдельно (experiments/plan_net/train.py) и сюда попадает файлом ONNX.
Torch в этом модуле не импортируется: демонстрация работает без него.
"""

from pathlib import Path

import numpy as np

from evacuation.plan_net.config import load_config


def weights_ready(cfg=None):
    """True, если файл ONNX на месте."""
    cfg = cfg or load_config()
    return Path(cfg["onnx"]).is_file()


def blend_tiles(rgb, predict, tile, overlap):
    """Собрать логиты по тайлам. predict(tile_rgb) -> массив (классы, высота, ширина).

    На перекрытии логиты складываются с линейным весом и делятся на сумму весов,
    поэтому шов не голосует одним тайлом. Край кадра дополняется белым до размера тайла
    и в ответ не входит.
    """
    height, width = rgb.shape[:2]
    stride = max(1, tile - overlap)
    ys = _starts(height, tile, stride)
    xs = _starts(width, tile, stride)
    window = _ramp(tile, overlap)
    accumulated = None
    cover = np.zeros((height, width), dtype=np.float32)
    for top in ys:
        for left in xs:
            bottom = min(top + tile, height)
            right = min(left + tile, width)
            patch = np.full((tile, tile, 3), 255, dtype=np.uint8)
            patch[: bottom - top, : right - left] = rgb[top:bottom, left:right]
            logits = np.asarray(predict(patch), dtype=np.float32)
            if accumulated is None:
                accumulated = np.zeros((logits.shape[0], height, width), dtype=np.float32)
            part_h = bottom - top
            part_w = right - left
            weight = window[:part_h, :part_w]
            accumulated[:, top:bottom, left:right] += logits[:, :part_h, :part_w] * weight
            cover[top:bottom, left:right] += weight
    return accumulated / np.maximum(cover, 1e-6)


def segment_image(rgb, cfg=None, predict=None):
    """Классы пикселя: 0 пол, 1 стена, 2 дверь, 3 окно, 4 не стена."""
    cfg = cfg or load_config()
    if predict is None:
        predict = _onnx_predict(cfg)
    logits = blend_tiles(rgb, predict, int(cfg["tile"]), int(cfg["overlap"]))
    return logits.argmax(axis=0).astype(np.uint8)


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def _ramp(tile, overlap):
    window = np.ones((tile, tile), dtype=np.float32)
    if overlap <= 0:
        return window
    slope = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
    window[:overlap, :] *= slope[:, None]
    window[-overlap:, :] *= slope[::-1, None]
    window[:, :overlap] *= slope
    window[:, -overlap:] *= slope[::-1]
    return window


def _normalize(rgb, cfg):
    image = rgb.astype(np.float32) / 255.0
    mean = np.asarray(cfg["imagenet_mean"], dtype=np.float32)
    std = np.asarray(cfg["imagenet_std"], dtype=np.float32)
    image = (image - mean) / std
    return np.transpose(image, (2, 0, 1))


def _onnx_predict(cfg):
    import onnxruntime as ort

    path = cfg["onnx"]
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def predict(tile):
        batch = _normalize(tile, cfg)[None].astype(np.float32)
        logits = session.run(None, {input_name: batch})[0]
        return logits[0]

    return predict
