"""Обучение U-Net только на синтетике CubiCasa, уже превращённой в бланки.

Ручных масок нет. Проверка — официальный test-сплит CubiCasa, он в обучение не входит
и записывается в results/plan_net/heldout.txt. Валидация — сплит val.

Устройство выбирается само: CUDA, иначе MPS на Mac, иначе CPU.

На CPU torch и torchvision ставятся одной связкой. Если взять torchvision с обычного
PyPI, а torch с индекса CPU, появится ошибка «operator torchvision::nms does not exist»:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

На машине с GPU или MPS обычный PyPI подходит. Затем
pip install -r experiments/plan_net/requirements-train.txt, не переустанавливая torch.

Энкодер ResNet из segmentation-models-pytorch. Веса ImageNet можно отключить
ключом encoder_weights: none в configs/plan_net.yaml. Энкодеры MiT не используются:
их веса под некоммерческой лицензией NVIDIA.

    python experiments/plan_net/train.py --seeds 1 2 3 --max-minutes 120
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from evacuation.plan_net.config import load_config

WALL = 1


def build_model(cfg):
    """U-Net с энкодером из конфига."""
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


def main():
    """Обучить и сохранить лучшие веса по F1 стен на валидации."""
    parser = argparse.ArgumentParser(description="Обучение сети плана")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--synthetic", type=Path, default=Path("data/plan_net/posters"))
    parser.add_argument("--out", type=Path, default=Path("results/plan_net"))
    parser.add_argument("--encoder", default=None, help="resnet34 или resnet18, иначе из конфига")
    parser.add_argument("--limit", type=int, default=None, help="сколько планов train брать")
    args = parser.parse_args()
    cfg = load_config()
    if args.encoder:
        cfg["encoder"] = args.encoder
    device = _device()
    print(f"Устройство: {device}, энкодер: {cfg['encoder']}")
    minutes = args.max_minutes
    if minutes is None:
        minutes = float(cfg["train"].get("max_minutes", 0) or 0)
    args.out.mkdir(parents=True, exist_ok=True)
    train_synth = _pairs(args.synthetic, "train") or _pairs(args.synthetic, None)
    val_synth = _pairs(args.synthetic, "val") or train_synth[:1]
    held = [path.stem.replace("_mask", "") for _image, path in _pairs(args.synthetic, "test")]
    (args.out / "heldout.txt").write_text("\n".join(held) + "\n", encoding="utf-8")
    if args.limit:
        train_synth = train_synth[: args.limit]
    if not train_synth:
        raise SystemExit("Нет бланков в data/plan_net/posters. Сначала prepare и stylize.")
    rows = []
    for seed in args.seeds:
        metrics = _run_seed(seed, train_synth, val_synth, cfg, device, minutes, args.out)
        rows.extend(metrics)
    _write_csv(args.out / "train.csv", rows)


class PlanTiles(Dataset):
    """Случайный тайл плана. Аугментации только отражения и поворот на 90."""

    def __init__(self, pairs, tile, seed):
        self.pairs = pairs
        self.tile = tile
        self.seed = seed

    def __len__(self):
        return max(1, len(self.pairs))

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index % len(self.pairs)]
        rng = np.random.default_rng(self.seed + index * 997)
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))
        image, mask = _crop(image, mask, self.tile, rng)
        return _tensor(image), torch.from_numpy(mask.astype(np.int64))


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_seed(seed, train_synth, val_synth, cfg, device, minutes, out):
    torch.manual_seed(seed)
    train_cfg = cfg["train"]
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    started = time.perf_counter()
    checkpoint = out / "checkpoints" / f"seed_{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    return _stage(
        model, optimizer, train_synth, val_synth, cfg, device, minutes, started, seed,
        "synthetic", -1.0, checkpoint, None,
    )


def _stage(model, optimizer, train_pairs, val_pairs, cfg, device, minutes, started, seed, name,
           best, checkpoint, mix=None):
    train_cfg = cfg["train"]
    epochs = int(train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    patience = int(train_cfg["patience"])
    stale = 0
    rows = []
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    tile = int(train_cfg["tile"])
    for epoch in range(epochs):
        if minutes and (time.perf_counter() - started) / 60 >= minutes:
            print(f"Стоп по времени, seed {seed}, этап {name}")
            break
        loss = _epoch(model, optimizer, scaler, train_pairs, mix, cfg, device, tile, seed + epoch)
        scheduler.step()
        score = _wall_f1(model, val_pairs, tile, device)
        rows.append({
            "seed": seed, "stage": name, "epoch": epoch, "split": "val",
            "loss": round(loss, 5), "wall_f1": round(score, 5),
        })
        print(f"seed {seed} {name} эпоха {epoch} loss {loss:.4f} F1 стен {score:.4f}")
        if score > best:
            best = score
            stale = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= patience:
                break
    return rows


def _epoch(model, optimizer, scaler, pairs, mix, cfg, device, tile, seed):
    model.train()
    batch = int(cfg["train"]["batch"])
    fraction = float(cfg["train"]["real_fraction"]) if mix else 0.0
    steps = max(1, len(pairs) // batch)
    losses = []
    weights = torch.tensor(cfg["train"]["class_weights"], dtype=torch.float32, device=device)
    dice_weight = float(cfg["train"]["dice_weight"])
    for step in range(steps):
        images, masks = _mixed_batch(pairs, mix, batch, fraction, tile, seed + step, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = _loss(logits, masks, weights, dice_weight)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    return float(np.mean(losses)) if losses else 0.0


def _mixed_batch(pairs, mix, batch, fraction, tile, seed, device):
    rng = np.random.default_rng(seed)
    n_real = round(batch * fraction) if mix else 0
    n_real = min(n_real, batch)
    chosen = []
    if n_real and mix:
        pick = rng.choice(len(mix), size=n_real, replace=len(mix) < n_real)
        chosen.extend(mix[int(index)] for index in np.atleast_1d(pick))
    n_rest = batch - len(chosen)
    if pairs and n_rest:
        pick = rng.choice(len(pairs), size=n_rest, replace=len(pairs) < n_rest)
        chosen.extend(pairs[int(index)] for index in np.atleast_1d(pick))
    images, masks = [], []
    for index, pair in enumerate(chosen):
        image, mask = PlanTiles([pair], tile, seed + index)[0]
        images.append(image)
        masks.append(mask)
    return torch.stack(images).to(device), torch.stack(masks).to(device)


def _loss(logits, target, weights, dice_weight):
    ce = F.cross_entropy(logits, target, weight=weights)
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dims)
    denom = probs.sum(dims) + one_hot.sum(dims)
    dice = (1 - (2 * intersection + 1) / (denom + 1)).mean()
    return ce + dice_weight * dice


def _wall_f1(model, pairs, tile, device):
    if not pairs:
        return 0.0
    model.eval()
    true_positive = 0
    predicted = 0
    truth = 0
    loader = DataLoader(PlanTiles(pairs, tile, seed=0), batch_size=1, shuffle=False)
    with torch.no_grad():
        for image, mask in loader:
            logits = model(image.to(device))
            pred = logits.argmax(1).cpu() == WALL
            gold = mask == WALL
            true_positive += int((pred & gold).sum())
            predicted += int(pred.sum())
            truth += int(gold.sum())
    if predicted == 0 or truth == 0:
        return 0.0
    precision = true_positive / predicted
    recall = true_positive / truth
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _pairs(folder, split):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    pattern = "*_mask.png" if split is None else f"{split}/*_mask.png"
    pairs = []
    for mask_path in sorted(folder.glob(pattern)):
        image_path = mask_path.with_name(mask_path.name.replace("_mask.png", ".png"))
        if image_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def _crop(image, mask, tile, rng):
    if image.shape[0] < tile or image.shape[1] < tile:
        height = max(tile, image.shape[0])
        width = max(tile, image.shape[1])
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        labels = np.zeros((height, width), dtype=np.uint8)
        canvas[: image.shape[0], : image.shape[1]] = image
        labels[: mask.shape[0], : mask.shape[1]] = mask
        image, mask = canvas, labels
    top = int(rng.integers(0, image.shape[0] - tile + 1))
    left = int(rng.integers(0, image.shape[1] - tile + 1))
    image = image[top:top + tile, left:left + tile]
    mask = mask[top:top + tile, left:left + tile]
    turns = int(rng.integers(0, 4))
    image = np.rot90(image, turns)
    mask = np.rot90(mask, turns)
    if rng.random() < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def _tensor(image):
    cfg = load_config()
    array = image.astype(np.float32) / 255.0
    mean = np.asarray(cfg["imagenet_mean"], dtype=np.float32)
    std = np.asarray(cfg["imagenet_std"], dtype=np.float32)
    array = (array - mean) / std
    return torch.from_numpy(np.transpose(array, (2, 0, 1)).copy())


def _write_csv(path, rows):
    import csv

    if not rows:
        print("Нет эпох: нет подготовленной синтетики в data/plan_net/cubicasa")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
