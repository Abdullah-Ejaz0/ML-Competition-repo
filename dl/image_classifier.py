"""Image classification: CNNs, Vision Transformers, and frozen foundation-model features.

Data layout (either):
  * ImageFolder:  data/images/train/<class>/*.jpg   (optional data/images/val/<class>/...)
  * CSV:          --csv data/labels.csv --img_dir data/images   (columns: filename,label — or pass --fname_col/--label_col)

Three modes (pick by time budget; all auto-use the GPU if present):
  embed       Frozen pretrained backbone -> embeddings -> LogisticRegression (C tuned by 5-fold CV).
              Minutes, very strong with DINOv2 / CLIP features, almost impossible to overfit. START HERE.
                python dl/image_classifier.py embed --data data/images --arch dinov2_small
  train       Fine-tune any backbone (two-phase: head, then full network with a lower LR; AdamW + one-cycle,
              label smoothing, class-weighted loss, augmentation, AMP on GPU, early stopping on val macro-F1).
                python dl/image_classifier.py train --data data/images --arch convnext_nano --epochs 10
  predict     python dl/image_classifier.py predict --img some.jpg
  export-onnx python dl/image_classifier.py export-onnx   -> artifacts/model.onnx for the web MVP (fine-tuned model)
  list        python dl/image_classifier.py list           -> backbone menu with sizes

--arch takes an alias from ARCHS below OR any timm model name (timm.list_models('*vit*', pretrained=True)).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# alias -> (timm name, params M, family, note). Ordered roughly by size.
ARCHS = {
    "mobilenetv3":     ("mobilenetv3_large_100.ra_in1k", 5.5, "CNN", "fastest; CPU-friendly"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", 5.3, "CNN", "best small CNN baseline"),
    "convnext_nano":   ("convnext_nano.in12k_ft_in1k", 15.6, "CNN", "modern CNN, great accuracy/size"),
    "efficientnetv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", 21.5, "CNN", "strong + efficient"),
    "resnet50":        ("resnet50.tv2_in1k", 25.6, "CNN", "classic, robust"),
    "convnext_tiny":   ("convnext_tiny.fb_in22k_ft_in1k", 28.6, "CNN", "top CNN for fine-tuning"),
    "vit_tiny":        ("vit_tiny_patch16_224.augreg_in21k_ft_in1k", 5.7, "ViT", "smallest Vision Transformer"),
    "deit_small":      ("deit_small_patch16_224.fb_in1k", 22.1, "ViT", "data-efficient ViT"),
    "vit_small":       ("vit_small_patch16_224.augreg_in21k_ft_in1k", 22.1, "ViT", "ViT-S/16, IN-21k pretrained"),
    "swin_tiny":       ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", 28.3, "ViT", "hierarchical transformer"),
    "vit_base":        ("vit_base_patch16_224.augreg2_in21k_ft_in1k", 86.6, "ViT", "big; only with GPU + enough data"),
    "dinov2_small":    ("vit_small_patch14_dinov2.lvd142m", 22.1, "Foundation", "best frozen features (embed mode)"),
    "dinov2_base":     ("vit_base_patch14_dinov2.lvd142m", 86.6, "Foundation", "stronger frozen features, GPU"),
    "clip_b16":        ("vit_base_patch16_clip_224.openai", 86.2, "Foundation", "CLIP image tower; semantic features"),
}


def _retire(*names):
    """After a SUCCESSFUL run, remove artifacts of the other image variant so nothing stale gets served."""
    import shutil
    for n in names:
        p = ART / n
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()


def resolve(arch: str) -> str:
    return ARCHS[arch][0] if arch in ARCHS else arch


# ------------------------------------------------------------------ data
def load_items(a):
    """-> (paths, labels:int, classes, has_val_dir, val_items)."""
    if a.csv:
        import pandas as pd
        df = pd.read_csv(a.csv)
        fc, lc = a.fname_col or df.columns[0], a.label_col or df.columns[1]
        classes = sorted(df[lc].astype(str).unique())
        idx = {c: i for i, c in enumerate(classes)}
        paths = [str(Path(a.img_dir) / str(f)) for f in df[fc]]
        return paths, [idx[str(v)] for v in df[lc]], classes, None
    from torchvision import datasets
    root = Path(a.data)
    tr = datasets.ImageFolder(root / "train" if (root / "train").exists() else root)
    val = None
    if (root / "val").exists():
        v = datasets.ImageFolder(root / "val")
        val = ([p for p, _ in v.samples], [tr.class_to_idx[v.classes[y]] for _, y in v.samples])
    return [p for p, _ in tr.samples], [y for _, y in tr.samples], tr.classes, val


class ImageList(Dataset):
    def __init__(self, paths, labels, tf):
        from PIL import Image
        self.Image, self.paths, self.labels, self.tf = Image, list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(self.Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def split(paths, labels, val, seed=42):
    if val is not None:
        return (paths, labels), val
    from sklearn.model_selection import train_test_split
    tp, vp, ty, vy = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=seed)
    return (tp, ty), (vp, vy)


# ------------------------------------------------------------------ models
def create(arch: str, n_classes: int, pretrained=True, img_size=None):
    """timm model (num_classes=0 -> feature extractor). Returns (model, data_cfg)."""
    import timm
    kw = {"img_size": img_size} if (img_size and ("vit" in resolve(arch) or "deit" in resolve(arch))) else {}
    m = timm.create_model(resolve(arch), pretrained=pretrained, num_classes=n_classes, **kw)
    cfg = timm.data.resolve_data_config({}, model=m)
    if img_size:
        cfg["input_size"] = (3, img_size, img_size)
    return m, cfg


def transforms_for(cfg, train: bool):
    from torchvision import transforms as T
    size = cfg["input_size"][-1]
    norm = T.Normalize(cfg["mean"], cfg["std"])
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                          T.RandomRotation(10), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
    return T.Compose([T.Resize(int(size / cfg.get("crop_pct", 0.875))), T.CenterCrop(size), T.ToTensor(), norm])


FOUNDATION_KEYS = ("dinov2", "clip", "eva", "siglip", "sam")          # self-/weakly-supervised giants: tiny LR
FULL_LR_KEYS = ("efficientnet", "mobilenet", "resnet", "resnext", "regnet", "ghostnet", "mnasnet", "densenet")


def backbone_lr_mult(arch: str) -> float:
    """Backbone LR relative to the head LR in the full fine-tuning phase, MEASURED on a 10-class benchmark
    (sklearn digits, 480 train imgs, 2+6 epochs; val macro-F1 at the chosen value):
      x1.0  EfficientNet-B0 0.95, EfficientNetV2-S 0.99, MobileNetV3 0.90, ResNet50(tv2) 0.96  (0.1 gave 0.37-0.57)
      x0.1  ConvNeXt-nano 0.95, ConvNeXt-tiny 0.97, ViT-S 0.90, DeiT-S 0.92, Swin-T 0.89, ViT-Ti 0.87
      x1/30 DINOv2-B 0.96, CLIP-B/16 0.96, ViT-B 0.97 at x0.1
      x1/100 DINOv2-S 0.85-0.89 stable over reruns (at x1/30 it collapsed to 0.04 in one of two runs; x0.1: 0.02)
    Frozen-feature "embed" mode beat most fine-tunes here (DINOv2-S 0.94, CLIP 0.93) in 7 s.
    Override with --backbone_lr_mult."""
    name = resolve(arch).lower()
    if "dinov2" in name and "small" in name:
        return 1 / 100
    if any(k in name for k in FOUNDATION_KEYS):
        return 1 / 30
    if any(k in name for k in FULL_LR_KEYS):
        return 1.0
    return 1 / 10


def _freeze_bn(model, frozen: bool):
    """Keep BatchNorm running stats fixed while the backbone is frozen (head-only phase)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval() if frozen else m.train()
            for prm in m.parameters():
                prm.requires_grad = not frozen


def n_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


# ------------------------------------------------------------------ mode: embed (linear probe)
@torch.no_grad()
def extract(model, paths, tf, bs, workers):
    dl = DataLoader(ImageList(paths, [0] * len(paths), tf), bs, num_workers=workers)
    model.eval().to(DEVICE)
    out = []
    for x, _ in dl:
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            f = model(x.to(DEVICE))
        out.append(f.float().cpu().numpy())
    return np.concatenate(out)


def embed(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    import joblib
    paths, labels, classes, val = load_items(a)
    (tp, ty), (vp, vy) = split(paths, labels, val)
    model, cfg = create(a.arch, 0, img_size=a.size)
    tf = transforms_for(cfg, False)
    t0 = time.time()
    Etr, Eva = extract(model, tp, tf, a.bs, a.workers), extract(model, vp, tf, a.bs, a.workers)
    print(f"embedded {len(tp)}+{len(vp)} images with {a.arch} ({n_params(model):.1f}M params) in {time.time() - t0:.0f}s")
    gs = GridSearchCV(LogisticRegression(max_iter=5000, class_weight="balanced"), {"C": np.logspace(-3, 2, 11)},
                      scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=4)  # >4 workers each load torch -> RAM/pagefile blowup
    gs.fit(Etr, ty)
    p = gs.predict(Eva)
    tr_f1 = f1_score(ty, gs.predict(Etr), average="macro")
    m = {"mode": "embed", "arch": a.arch, "timm_name": resolve(a.arch), "params_millions": round(n_params(model), 2),
         "best_C": float(gs.best_params_["C"]), "cv_f1_macro": float(gs.best_score_), "train_f1_macro": float(tr_f1),
         "best_val_f1_macro": float(f1_score(vy, p, average="macro")), "val_acc": float(accuracy_score(vy, p)),
         "classes": classes, "report": classification_report(vy, p, target_names=classes, output_dict=True, zero_division=0)}
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=gs.best_params_["C"]).fit(
        np.vstack([Etr, Eva]), list(ty) + list(vy))  # refit on all data for deployment
    joblib.dump({"arch": a.arch, "size": a.size, "clf": clf, "classes": classes, "data_cfg": cfg}, ART / "image_embed_model.joblib")
    json.dump(m, open(ART / "image_metrics.json", "w"), indent=2)
    _retire("image_model.pt", "model.onnx", "model.onnx.data", "vision_metadata.json")
    print(f"C={m['best_C']:.3g} | CV macro-F1 {m['cv_f1_macro']:.4f} | train {tr_f1:.4f} | val {m['best_val_f1_macro']:.4f} "
          f"-> artifacts/image_embed_model.joblib")


# ------------------------------------------------------------------ mode: train (fine-tune)
def run_epoch(model, loader, crit, opt=None, sched=None, scaler=None, deadline=None, bn_frozen=False):
    train = opt is not None
    model.train(train)
    if train and bn_frozen:
        _freeze_bn(model, True)
    tot, preds, ys = 0.0, [], []
    for x, y in loader:
        if train and deadline is not None and time.time() > deadline and preds:
            break  # time budget hit mid-epoch: stop training, still validate + keep the best checkpoint
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(train), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            out = model(x)
            loss = crit(out, y)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        tot += loss.item() * len(y)
        preds.append(out.argmax(1).cpu())
        ys.append(y.cpu())
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return tot / len(y), accuracy_score(y, p), f1_score(y, p, average="macro"), p, y


def train(a):
    torch.manual_seed(42)
    paths, labels, classes, val = load_items(a)
    (tp, ty), (vp, vy) = split(paths, labels, val)
    model, cfg = create(a.arch, len(classes), img_size=a.size)
    model.to(DEVICE)
    dl_tr = DataLoader(ImageList(tp, ty, transforms_for(cfg, True)), a.bs, shuffle=True, num_workers=a.workers,
                       pin_memory=DEVICE == "cuda", drop_last=len(tp) > a.bs)
    dl_va = DataLoader(ImageList(vp, vy, transforms_for(cfg, False)), a.bs, num_workers=a.workers)
    print(f"{len(classes)} classes | train={len(tp)} val={len(vp)} | {a.arch} ({n_params(model):.1f}M) | device={DEVICE}")

    cnt = np.bincount(np.asarray(ty), minlength=len(classes))
    w = torch.tensor(len(ty) / (len(classes) * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=w if cnt.max() / max(cnt.min(), 1) > 3 else None, label_smoothing=0.1)
    head = model.get_classifier()
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best, bad, hist, best_report = -1.0, 0, [], {}
    budget = getattr(a, "time_budget_min", None)
    t_start = time.time()
    deadline = t_start + budget * 60 if budget else None
    stopped_for_time = False
    mult = getattr(a, "backbone_lr_mult", None) or backbone_lr_mult(a.arch)
    head_ids = {id(p) for p in head.parameters()}
    print(f"LR: head {a.lr:g}, backbone {a.lr * mult:g} (x{mult:.3g}) in the full phase")
    for phase, epochs in (("head", a.head_epochs), ("full", a.epochs)):
        if epochs <= 0:
            continue
        for p in model.parameters():
            p.requires_grad = phase == "full"
        for p in head.parameters():
            p.requires_grad = True
        if phase == "head":
            groups = [{"params": list(head.parameters()), "lr": a.lr}]
        else:
            _freeze_bn(model, False)
            groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": a.lr * mult},
                      {"params": list(head.parameters()), "lr": a.lr}]
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                    total_steps=max(1, epochs * len(dl_tr)), pct_start=0.1)
        bad = 0  # patience counts per phase
        for ep in range(epochs):
            t0 = time.time()
            if deadline and hist and time.time() + (time.time() - t_start) / len(hist) > deadline:
                print(f"TIME BUDGET: stopping before epoch {ep} of '{phase}' ({budget} min budget)")
                stopped_for_time = True
                break
            tl, ta, tf1, _, _ = run_epoch(model, dl_tr, crit, opt, sched, scaler, deadline=deadline,
                                          bn_frozen=phase == "head")
            vl, va, vf1, vp_, vy_ = run_epoch(model, dl_va, crit)
            hist.append({"phase": phase, "epoch": ep, "train_loss": tl, "train_f1": tf1, "val_loss": vl, "val_acc": va, "val_f1": vf1})
            print(f"[{phase}] ep{ep:02d} train loss {tl:.3f} f1 {tf1:.3f} | val loss {vl:.3f} acc {va:.3f} f1 {vf1:.3f} | {time.time() - t0:.0f}s")
            if vf1 > best:
                best, bad = vf1, 0
                torch.save({"state_dict": model.state_dict(), "arch": a.arch, "classes": classes, "size": a.size,
                            "data_cfg": cfg}, ART / "image_model.pt")
                best_report = classification_report(vy_, vp_, target_names=classes, output_dict=True, zero_division=0)
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stopping")
                    break
        if stopped_for_time:
            break
    json.dump({"mode": "finetune", "best_val_f1_macro": best, "time_budget_min": budget,
               "stopped_for_time": stopped_for_time, "train_minutes": round((time.time() - t_start) / 60, 2), "arch": a.arch, "timm_name": resolve(a.arch),
               "params_millions": round(n_params(model), 2), "history": hist, "report": best_report, "classes": classes},
              open(ART / "image_metrics.json", "w"), indent=2)
    _plot_history(hist)
    _retire("image_embed_model.joblib", "model.onnx", "model.onnx.data", "vision_metadata.json")  # re-export ONNX
    print(f"best val macro-F1 {best:.4f} -> artifacts/image_model.pt  (run export-onnx again for the web MVP)")


def _plot_history(hist):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, t in (("loss", "loss"), ("f1", "macro F1")):
        i = 0 if k == "loss" else 1
        ax[i].plot([h[f"train_{k}"] for h in hist], label="train")
        ax[i].plot([h[f"val_{k}"] for h in hist], label="val")
        ax[i].set_title(t)
        ax[i].legend()
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "reports" / "figures" / "image_training.png", bbox_inches="tight")


# ------------------------------------------------------------------ inference
class ImagePredictor:
    """Loads the fine-tuned model if present, else the embed (linear-probe) model."""

    def __init__(self):
        import joblib
        ft, em = ART / "image_model.pt", ART / "image_embed_model.joblib"
        if not ft.exists() and not em.exists():
            raise FileNotFoundError("No image model in artifacts/. Run: python dl/image_classifier.py embed|train ...")
        use_ft = ft.exists() and (not em.exists() or ft.stat().st_mtime >= em.stat().st_mtime)  # newest wins
        if use_ft:
            ck = torch.load(ART / "image_model.pt", map_location=DEVICE, weights_only=False)
            self.kind, self.classes = "finetune", ck["classes"]
            self.model, cfg = create(ck["arch"], len(self.classes), pretrained=False, img_size=ck["size"])
            self.model.load_state_dict(ck["state_dict"])
            cfg = ck.get("data_cfg", cfg)
        else:
            b = joblib.load(ART / "image_embed_model.joblib")
            self.kind, self.classes, self.clf = "embed", b["classes"], b["clf"]
            self.model, cfg = create(b["arch"], 0, img_size=b["size"])
        self.model.to(DEVICE).eval()
        self.tf = transforms_for(cfg, False)

    @torch.no_grad()
    def predict(self, pil_image) -> dict:
        x = self.tf(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
        out = self.model(x).float()
        if self.kind == "finetune":
            p = torch.softmax(out, 1)[0].cpu().numpy()
        else:
            p = self.clf.predict_proba(out.cpu().numpy())[0]
        return {"prediction": self.classes[int(p.argmax())], "probabilities": dict(zip(self.classes, p.round(4).tolist()))}


def export_onnx():
    ck = torch.load(ART / "image_model.pt", map_location="cpu", weights_only=False)
    model, cfg = create(ck["arch"], len(ck["classes"]), pretrained=False, img_size=ck["size"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    cfg = ck.get("data_cfg", cfg)
    size = cfg["input_size"][-1]
    torch.onnx.export(model, torch.randn(1, 3, size, size), str(ART / "model.onnx"), input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    meta = {"model_name": ck["arch"], "class_names": ck["classes"], "img_size": size, "mean": list(cfg["mean"]),
            "std": list(cfg["std"]), "crop_pct": cfg.get("crop_pct", 0.875),
            "size_mb": round((ART / "model.onnx").stat().st_size / 1e6, 2)}
    json.dump(meta, open(ART / "vision_metadata.json", "w"), indent=2)
    print(f"exported artifacts/model.onnx ({meta['size_mb']} MB) + vision_metadata.json")


def list_archs():
    print(f"{'alias':<17}{'params':>8}  {'family':<11}note")
    for k, (n, p, f, note) in ARCHS.items():
        print(f"{k:<17}{p:>7.1f}M  {f:<11}{note}   [{n}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "embed", "predict", "export-onnx", "list"])
    ap.add_argument("--data", default="data/images")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--img_dir", default="data/images")
    ap.add_argument("--fname_col", default=None)
    ap.add_argument("--label_col", default=None)
    ap.add_argument("--arch", default="convnext_nano")
    ap.add_argument("--backbone_lr_mult", type=float, default=None, help="default: measured per family (1.0 EfficientNet/MobileNet/ResNet, 0.1 ConvNeXt/ViT/Swin, 1/30 DINOv2/CLIP)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head_epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--time_budget_min", type=float, default=30, help="hard cap; best checkpoint is kept")
    ap.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 4)
    ap.add_argument("--img", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "embed":
        embed(a)
    elif a.cmd == "export-onnx":
        export_onnx()
    elif a.cmd == "list":
        list_archs()
    else:
        from PIL import Image
        print(ImagePredictor().predict(Image.open(a.img)))
