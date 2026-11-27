"""Semantic segmentation (a class for EVERY pixel): medical scans, satellite/land cover, road/crack/defect masks...

Data: data/seg/images/*.png|jpg  and  data/seg/masks/<same stem>.png  (mask pixel value = class id, 0..K-1;
binary masks with values 0/255 are converted to 0/1 automatically). Optional --classes "background,road,building".

  python dl/segmentation.py train --data data/seg --model segformer_b0 --epochs 20 --size 512
  python dl/segmentation.py predict --img some.png          # -> mask png + overlay
  python dl/segmentation.py list

Model: SegFormer (transformer encoder + light MLP decoder; ADE20K-pretrained, b0 = 3.7M params, b2 = 27M).
AdamW + poly LR decay, flips/scale augmentation, AMP on GPU, early stopping on val mIoU, time budget.
Metrics: mean IoU (Jaccard), per-class IoU, mean Dice, pixel accuracy. (For instance segmentation use
dl/object_detection.py --model yolo11s_seg.)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {"segformer_b0": ("nvidia/segformer-b0-finetuned-ade-512-512", 3.7, "fast, CPU-friendly"),
          "segformer_b1": ("nvidia/segformer-b1-finetuned-ade-512-512", 13.7, "balanced"),
          "segformer_b2": ("nvidia/segformer-b2-finetuned-ade-512-512", 27.4, "accurate, GPU")}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def pairs(root: Path):
    imgs = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in EXTS)
    masks = {p.stem: p for p in (root / "masks").iterdir() if p.suffix.lower() in EXTS}
    out = [(i, masks[i.stem]) for i in imgs if i.stem in masks]
    if not out:
        raise FileNotFoundError(f"No image/mask pairs with matching names in {root}/images and {root}/masks")
    return out


def read_mask(p) -> np.ndarray:
    m = np.array(Image.open(p).convert("L"))
    if set(np.unique(m)) <= {0, 255}:
        m = (m > 127).astype(np.uint8)
    return m


class SegData(Dataset):
    def __init__(self, items, size, train):
        self.items, self.size, self.train = items, size, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        img = Image.open(ip).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        mask = Image.fromarray(read_mask(mp)).resize((self.size, self.size), Image.NEAREST)
        x, y = np.asarray(img, dtype=np.float32) / 255.0, np.asarray(mask, dtype=np.int64)
        if self.train:
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x, y = x[::-1], y[::-1]
            x = np.clip(x * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.1, 0.1), 0, 1)
        x = (x - MEAN) / STD
        return torch.tensor(x.transpose(2, 0, 1).copy(), dtype=torch.float32), torch.tensor(y.copy())


def confusion(pred, gt, k):
    idx = gt.flatten() * k + pred.flatten()
    return torch.bincount(idx, minlength=k * k).reshape(k, k)


def scores(cm: torch.Tensor, classes) -> dict:
    cm = cm.double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
    dice = 2 * tp / (cm.sum(0) + cm.sum(1)).clamp(min=1)
    present = cm.sum(1) > 0
    return {"mIoU": float(iou[present].mean()), "mDice": float(dice[present].mean()),
            "pixel_accuracy": float(tp.sum() / cm.sum()),
            "per_class_IoU": {c: round(float(v), 4) for c, v in zip(classes, iou)}}


@torch.no_grad()
def evaluate(model, dl, k, classes):
    model.eval()
    cm = torch.zeros(k, k, dtype=torch.long, device=DEVICE)
    for x, y in dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            logits = model(pixel_values=x).logits
        pred = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
        cm += confusion(pred, y, k)
    return scores(cm.cpu(), classes)


def train(a):
    from sklearn.model_selection import train_test_split
    from transformers import SegformerForSemanticSegmentation
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()
    items = pairs(Path(a.data))
    k = max(int(read_mask(m).max()) for _, m in items[:200]) + 1
    classes = a.classes.split(",") if a.classes else [f"class_{i}" for i in range(k)]
    k = max(k, len(classes))
    tr, va = train_test_split(items, test_size=0.2, random_state=42)
    dl_tr = DataLoader(SegData(tr, a.size, True), a.bs, shuffle=True, num_workers=0, drop_last=len(tr) > a.bs)
    dl_va = DataLoader(SegData(va, a.size, False), a.bs, num_workers=0)
    name = MODELS[a.model][0] if a.model in MODELS else a.model
    model = SegformerForSemanticSegmentation.from_pretrained(
        name, num_labels=k, id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)},
        ignore_mismatched_sizes=True).to(DEVICE)
    print(f"{len(tr)} train / {len(va)} val | {k} classes {classes} | {name} | device={DEVICE}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = max(1, a.epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - min(s, total) / total) ** 0.9)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    deadline = t0 + a.time_budget_min * 60
    best, bad, hist, stopped = -1.0, 0, [], False
    for ep in range(a.epochs):
        te = time.time()
        if hist and time.time() + (time.time() - t0) / len(hist) > deadline:
            print(f"TIME BUDGET: stopping before epoch {ep}")
            stopped = True
            break
        model.train()
        tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = model(pixel_values=x, labels=y).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        s = evaluate(model, dl_va, k, classes)
        hist.append({"epoch": ep, "train_loss": tot / max(1, len(dl_tr)), **{x: s[x] for x in ("mIoU", "mDice", "pixel_accuracy")}})
        print(f"ep{ep:02d} loss {hist[-1]['train_loss']:.4f} | val mIoU {s['mIoU']:.4f} Dice {s['mDice']:.4f} "
              f"acc {s['pixel_accuracy']:.4f} | {time.time() - te:.0f}s")
        if s["mIoU"] > best:
            best, bad, best_scores = s["mIoU"], 0, s
            model.save_pretrained(ART / "seg_model")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break
    json.dump({"model": name, "classes": classes, "size": a.size, "best_val": best_scores, "history": hist,
               "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
               "stopped_for_time": stopped, "train_minutes": round((time.time() - t0) / 60, 2)},
              open(ART / "seg_metrics.json", "w"), indent=2)
    print(f"best val mIoU {best:.4f} -> artifacts/seg_model")


class SegPredictor:
    def __init__(self):
        from transformers import SegformerForSemanticSegmentation
        if not (ART / "seg_model").exists():
            raise FileNotFoundError("No segmentation model. Run: python dl/segmentation.py train ...")
        self.meta = json.load(open(ART / "seg_metrics.json"))
        self.model = SegformerForSemanticSegmentation.from_pretrained(ART / "seg_model").to(DEVICE).eval()
        self.classes = self.meta["classes"]
        rng = np.random.default_rng(3)
        self.palette = np.vstack([[0, 0, 0], rng.integers(40, 255, (max(1, len(self.classes) - 1), 3))]).astype(np.uint8)

    @torch.no_grad()
    def predict(self, pil: Image.Image):
        """-> (mask HxW int array at original size, RGB overlay, {class: % of pixels})"""
        img = pil.convert("RGB")
        x = np.asarray(img.resize((self.meta["size"],) * 2, Image.BILINEAR), dtype=np.float32) / 255.0
        x = torch.tensor(((x - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32, device=DEVICE)
        logits = self.model(pixel_values=x).logits
        mask = F.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy()
        overlay = (0.55 * np.asarray(img) + 0.45 * self.palette[mask % len(self.palette)]).astype(np.uint8)
        frac = {c: round(float((mask == i).mean() * 100), 2) for i, c in enumerate(self.classes)}
        return mask, overlay, frac


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict", "list"])
    ap.add_argument("--data", default="data/seg")
    ap.add_argument("--classes", default=None)
    ap.add_argument("--model", default="segformer_b0")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--time_budget_min", type=float, default=30)
    ap.add_argument("--img")
    a = ap.parse_args()
    if a.cmd == "list":
        for k, (n, p, note) in MODELS.items():
            print(f"{k:<14}{p:>6}M  {note}   [{n}]")
    elif a.cmd == "train":
        train(a)
    else:
        mask, overlay, frac = SegPredictor().predict(Image.open(a.img))
        Image.fromarray(overlay).save("seg_overlay.png")
        print(frac, "-> seg_overlay.png")
