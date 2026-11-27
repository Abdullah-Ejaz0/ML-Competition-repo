"""Object detection / instance segmentation / pose with Ultralytics (YOLO11, RT-DETR).

Data: YOLO format with a data.yaml:
    path: data/det            # root
    train: images/train       # labels in labels/train/*.txt  (class cx cy w h, normalised)
    val: images/val
    names: {0: car, 1: person}
(Roboflow / CVAT export "YOLOv8/YOLO11" produces exactly this. COCO JSON -> use ultralytics' converter:
 from ultralytics.data.converter import convert_coco; convert_coco("annotations/", use_segments=False))

  python dl/object_detection.py train   --data data/det/data.yaml --model yolo11n --epochs 50 --imgsz 640
  python dl/object_detection.py val     # mAP50, mAP50-95, precision, recall on the val split
  python dl/object_detection.py predict --source some.jpg        (image / folder / video / webcam 0)
  python dl/object_detection.py export  # ONNX for CPU demo
  python dl/object_detection.py list

Model menu (pretrained on COCO; pick the smallest that meets the metric — rubric: no unnecessarily large models):
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)

MODELS = {
    "yolo11n":     ("yolo11n.pt", 2.6, "detect", "fastest; CPU real-time"),
    "yolo11s":     ("yolo11s.pt", 9.4, "detect", "best default on a laptop GPU"),
    "yolo11m":     ("yolo11m.pt", 20.1, "detect", "more accuracy, GPU"),
    "rtdetr_l":    ("rtdetr-l.pt", 32.0, "detect", "transformer detector (DETR family), GPU"),
    "yolo11n_seg": ("yolo11n-seg.pt", 2.9, "segment", "instance segmentation"),
    "yolo11s_seg": ("yolo11s-seg.pt", 10.1, "segment", "instance segmentation, better"),
    "yolo11n_pose": ("yolo11n-pose.pt", 2.9, "pose", "keypoints"),
    "yolo11n_cls": ("yolo11n-cls.pt", 1.6, "classify", "tiny image classifier (folder dataset)"),
}
__doc__ += "\n".join(f"  {k:<13}{p:>5.1f}M  {t:<9}{n}" for k, (_, p, t, n) in MODELS.items())


WEIGHTS = ROOT / "weights"  # pretrained checkpoints are cached here (gitignored) so they download once


def _load(name):
    if name in MODELS:
        WEIGHTS.mkdir(exist_ok=True)
        name = str(WEIGHTS / MODELS[name][0])  # ultralytics downloads the asset to this path if missing
    if Path(name).name.startswith("rtdetr"):
        from ultralytics import RTDETR
        return RTDETR(name)
    from ultralytics import YOLO
    return YOLO(name)


def best_weights() -> Path:
    p = ART / "detector.pt"
    if not p.exists():
        raise FileNotFoundError("Train first: python dl/object_detection.py train --data data.yaml")
    return p


def train(a):
    import time as _t
    m = _load(a.model)
    budget = getattr(a, "time_budget_min", None)
    if budget:
        t_start = _t.time()

        def _stop_if_over(trainer):  # after each epoch: stop if another epoch would exceed the budget
            done = trainer.epoch + 1
            per_epoch = (_t.time() - t_start) / max(1, done)
            if _t.time() + per_epoch > t_start + budget * 60:
                print(f"TIME BUDGET: stopping after epoch {done} ({budget} min budget)")
                trainer.stop = True
        m.add_callback("on_fit_epoch_end", _stop_if_over)
    # Ultralytics handles augmentation (mosaic, HSV, flips), AdamW/SGD auto, cosine LR, EMA, early stopping (patience)
    r = m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.bs, patience=a.patience, project=str(ART / "yolo_runs"),
                name="train", exist_ok=True, seed=42, deterministic=True, plots=True, verbose=False,
                workers=getattr(a, "workers", 4))  # Windows: each worker is a full process -> keep it modest
    best = Path(r.save_dir) / "weights" / "best.pt"
    shutil.copy(best, ART / "detector.pt")
    val(a, model_path=ART / "detector.pt")
    figs = ROOT / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for f in ("results.png", "confusion_matrix_normalized.png", "PR_curve.png", "BoxPR_curve.png", "MaskPR_curve.png"):
        if (Path(r.save_dir) / f).exists():
            shutil.copy(Path(r.save_dir) / f, figs / f"det_{f}")


def val(a, model_path=None):
    m = _load(str(model_path or best_weights()))
    r = m.val(data=a.data, imgsz=a.imgsz, verbose=False, project=str(ART / "yolo_runs"), name="val", exist_ok=True)
    metrics = {"model": a.model, "params_millions": round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2),
               "speed_ms": r.speed}
    if getattr(r, "box", None) is not None and hasattr(r.box, "map50"):  # detect / segment / pose
        box = r.box
        metrics |= {"mAP50": float(box.map50), "mAP50_95": float(box.map), "precision": float(box.mp),
                    "recall": float(box.mr), "per_class_mAP50_95": dict(zip(r.names.values(), map(float, box.maps)))}
    if getattr(r, "seg", None) is not None and hasattr(r.seg, "map50"):
        metrics |= {"mask_mAP50": float(r.seg.map50), "mask_mAP50_95": float(r.seg.map)}
    if getattr(r, "pose", None) is not None and hasattr(r.pose, "map50"):
        metrics |= {"pose_mAP50": float(r.pose.map50), "pose_mAP50_95": float(r.pose.map)}
    if hasattr(r, "top1"):  # classify
        metrics |= {"top1_acc": float(r.top1), "top5_acc": float(r.top5)}
    json.dump(metrics, open(ART / "detector_metrics.json", "w"), indent=2)
    print({k: v for k, v in metrics.items() if k != "per_class_mAP50_95"})
    return metrics


class Detector:
    """For apps: Detector().predict(pil_or_path) -> (annotated RGB ndarray, list of detections)."""

    def __init__(self, path=None, conf=0.25):
        self.m, self.conf = _load(str(path or best_weights())), conf

    def predict(self, img):
        r = self.m.predict(img, conf=self.conf, verbose=False)[0]
        dets = []
        if getattr(r, "probs", None) is not None:  # classification model
            dets.append({"class": r.names[int(r.probs.top1)], "confidence": round(float(r.probs.top1conf), 4), "box_xyxy": None})
        if r.boxes is not None:
            for b in r.boxes:
                dets.append({"class": r.names[int(b.cls)], "confidence": round(float(b.conf), 4),
                             "box_xyxy": [round(float(v), 1) for v in b.xyxy[0].tolist()]})
        return r.plot()[:, :, ::-1], dets


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "val", "predict", "export", "list"])
    ap.add_argument("--data", default="data/det/data.yaml")
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--time_budget_min", type=float, default=45, help="hard cap; best.pt so far is kept")
    ap.add_argument("--workers", type=int, default=4, help="data-loader processes (lower if RAM is tight)")
    ap.add_argument("--source", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    if a.cmd == "list":
        print(__doc__.split("Model menu")[1])
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "val":
        val(a)
    elif a.cmd == "export":
        print("exported:", _load(str(best_weights())).export(format="onnx", imgsz=a.imgsz, simplify=True))
    else:
        _, dets = Detector(conf=a.conf).predict(a.source)
        print(json.dumps(dets, indent=2))
