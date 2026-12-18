"""Экспорт лучшего чекпоинта в ONNX для onnxruntime.

Вход демонстрации — float32. Если export_fp16 в конфиге, веса хранятся в float16,
чтобы файл был меньше 50 МБ. ResNet34 в float32 весит около 98 МБ, ResNet18 около 57 МБ.

    python experiments/plan_net/export_onnx.py --checkpoint results/plan_net/checkpoints/seed_1.pt
"""

import argparse
import json
from pathlib import Path

import torch

from evacuation.plan_net.config import load_config


def export(checkpoint, cfg):
    """Записать models/plan_net.onnx и models/plan_net.json."""
    model = _build(cfg)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    tile = int(cfg["tile"])
    dummy = torch.zeros(1, 3, tile, tile)
    onnx_path = Path(cfg["onnx"])
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, onnx_path, input_names=["image"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )
    if cfg.get("export_fp16", False):
        _float16(onnx_path)
    meta = {
        "classes": cfg["classes"],
        "tile": tile,
        "overlap": cfg["overlap"],
        "mean": cfg["imagenet_mean"],
        "std": cfg["imagenet_std"],
        "work_side": cfg["work_side"],
        "encoder": cfg["encoder"],
    }
    Path(cfg["meta"]).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"{onnx_path} {size_mb:.1f} МБ")
    return size_mb


def _build(cfg):
    import segmentation_models_pytorch as smp

    weights = cfg["encoder_weights"]
    if weights in (None, "none", "null"):
        weights = None
    return smp.Unet(
        encoder_name=cfg["encoder"],
        encoder_weights=weights,
        in_channels=3,
        classes=len(cfg["classes"]),
    )


def _float16(path):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = convert_float_to_float16(onnx.load(path), keep_io_types=True)
    onnx.save(model, path)


def main():
    """Экспортировать чекпоинт, путь к которому передан в команде."""
    parser = argparse.ArgumentParser(description="ONNX для разбора плана")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, load_config())


if __name__ == "__main__":
    main()
