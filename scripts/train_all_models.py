"""Train EVERY model in the template once on small synthetic/sample data -> reports/model_matrix.md

  python scripts/train_all_models.py                 # everything (downloads + caches all pretrained weights)
  python scripts/train_all_models.py --only tabular image
  python scripts/train_all_models.py --skip-big      # skip >300MB checkpoints (vit_base, labse, xlm-r, ...)

Purpose: prove every model trains + predicts on THIS machine, and pre-download all weights before the competition.
Everything is written to a temp dir; the real artifacts/ is never touched. Each model is isolated: a failure is recorded
and the run continues. Results are saved after every model, so partial progress is visible.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
import traceback
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dl"))
OUT_JSON = ROOT / "reports" / "model_matrix.json"
OUT_MD = ROOT / "reports" / "model_matrix.md"
NEW_FAMILIES = ("multilabel", "ner", "segmentation", "forecasting", "recommender", "rag", "unsupervised")
BIG = {"vit_base", "dinov2_base", "clip_b16", "labse", "e5_base", "mpnet", "xlm_roberta_base", "mdeberta_v3_base",
       "deberta_v3_base", "roberta_base", "bert_base", "modernbert_base", "ast", "wav2vec2", "hubert"}
RESULTS: list[dict] = []


def save():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
    ok = sum(r["status"] == "PASS" for r in RESULTS)
    L = [f"# Model matrix ({ok}/{len(RESULTS)} passed) — {time.strftime('%Y-%m-%d %H:%M')}", "",
         "| family | model | mode | status | sec | metric | note |", "|---|---|---|---|---|---|---|"]
    for r in RESULTS:
        L.append(f"| {r['family']} | {r['model']} | {r['mode']} | {'✅' if r['status'] == 'PASS' else '❌ FAIL'} | "
                 f"{r['sec']} | {r.get('metric', '')} | {str(r.get('note', ''))[:160].replace('|', '/')} |")
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


def run(family, model, mode, fn):
    t0 = time.time()
    print(f"\n=== [{family}] {model} ({mode}) ===", flush=True)
    rec = {"family": family, "model": model, "mode": mode}
    try:
        metric = fn()
        rec |= {"status": "PASS", "metric": metric}
    except Exception as e:
        rec |= {"status": "FAIL", "note": f"{type(e).__name__}: {e}"}
        traceback.print_exc()
    rec["sec"] = round(time.time() - t0, 1)
    RESULTS.append(rec)
    save()
    print(f"--> {rec['status']} in {rec['sec']}s {rec.get('metric', '')} {rec.get('note', '')}", flush=True)
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _fmt(d: dict, keys):
    return ", ".join(f"{k}={d[k]:.3f}" if isinstance(d.get(k), float) else f"{k}={d.get(k)}" for k in keys if k in d)


# =============================================================================== tabular
def tabular(tmp: Path):
    import pandas as pd
    from src import models as Z
    from src.inference import Predictor
    from src.train import train
    from tests.test_smoke import _cfg

    def one(kind, cands, tune=1, ensemble=False, label=None):
        def fn():
            d = tmp / f"tab_{kind}_{label or cands[0]}"
            cfg = _cfg(kind, d)
            cfg["models"].update({"candidates": cands, "tune_top_k": tune, "n_trials": 3, "ensemble": ensemble})
            cfg["explain"]["shap"] = True
            r = train(cfg)
            P = Predictor(Path(cfg.paths.artifacts) / "model.joblib")
            test = pd.read_csv(ROOT / "data" / f"demo_{kind}_test.csv")
            assert P.predict(test)["prediction"].notna().all()
            from src.explain import explain_row  # the app's "why?" panel (non-fatal there; recorded here)
            note = ""
            try:
                explain_row(P.pipeline, P._prepare(test.head(1)), P._prepare(test.head(50)))
            except Exception as e:
                note = f" (per-row SHAP unavailable: {type(e).__name__})"
            return f"{r['selected_model']} {r['metric']} holdout={r['holdout_score']:.4f}{note}"
        return fn

    for kind in ("clf", "reg"):
        for m in Z.MODELS:
            if kind == "reg" and m == "naive_bayes":
                continue
            run("tabular", m, f"{kind} train+tune", one(kind, [m]))
    run("tabular", "ALL + weighted ensemble", "clf full", one("clf", list(Z.MODELS), tune=2, ensemble=True, label="all"))
    run("tabular", "ALL + weighted ensemble", "reg full",
        one("reg", [m for m in Z.MODELS if m != "naive_bayes"], tune=2, ensemble=True, label="all"))
    run("tabular", "text columns (TF-IDF)", "clf", one("text", ["dummy", "linear", "lightgbm"], label="text"))


# =============================================================================== image
def _shapes(root: Path, n=20, val=False):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0)
    for split in (("train", "val") if val else ("train",)):
        for cls in ("circle", "square"):
            (root / split / cls).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                im = Image.fromarray((rng.random((96, 96, 3)) * 60 + 100).astype("uint8"))
                x, y, s = (int(v) for v in rng.integers(10, 50, 3))
                d = ImageDraw.Draw(im)
                (d.ellipse if cls == "circle" else d.rectangle)([x, y, x + s, y + s], fill=(200, 30, 30))
                im.save(root / split / cls / f"{i}.png")


def image(tmp: Path, skip_big: bool):
    import image_classifier as ic
    from PIL import Image
    ic.ART = tmp / "img_art"
    ic.ART.mkdir(parents=True, exist_ok=True)
    data = tmp / "shapes"
    _shapes(data)
    base = dict(data=str(data), csv=None, img_dir=None, fname_col=None, label_col=None, size=224, bs=8, lr=1e-3,
                head_epochs=1, epochs=1, patience=3, workers=0)
    test_img = data / "train" / "square" / "0.png"
    order = sorted(ic.ARCHS, key=lambda k: ic.ARCHS[k][1])  # small first
    for arch in order:
        if skip_big and arch in BIG:
            continue

        def ft(arch=arch):
            ic.train(Namespace(arch=arch, **base))
            m = json.loads((ic.ART / "image_metrics.json").read_text())
            p = ic.ImagePredictor().predict(Image.open(test_img))
            return f"val_f1={m['best_val_f1_macro']:.3f} params={m['params_millions']}M pred={p['prediction']}"
        run("image", arch, "fine-tune", ft)

        def em(arch=arch):
            ic.embed(Namespace(arch=arch, **base))
            m = json.loads((ic.ART / "image_metrics.json").read_text())
            p = ic.ImagePredictor().predict(Image.open(test_img))
            return f"cv_f1={m['cv_f1_macro']:.3f} val_f1={m['best_val_f1_macro']:.3f} pred={p['prediction']}"
        run("image", arch, "embed", em)

    def switch_and_onnx():
        # model switching: fine-tune -> ONNX -> embed must retire the stale fine-tuned + ONNX artifacts
        import kits.ml_adapters as ma
        ic.train(Namespace(arch="efficientnet_b0", **base))
        ic.export_onnx()
        v = ma.ONNXVisionAdapter(ic.ART / "model.onnx", ic.ART / "vision_metadata.json")
        o = v.predict_image_bytes(test_img.read_bytes())["probabilities"]["square"]
        t = ic.ImagePredictor().predict(Image.open(test_img))["probabilities"]["square"]
        assert abs(o - t) < 0.05, (o, t)
        ic.embed(Namespace(arch="efficientnet_b0", **base))
        assert not (ic.ART / "image_model.pt").exists() and not (ic.ART / "model.onnx").exists(), "stale artifacts left"
        assert ic.ImagePredictor().kind == "embed"
        return f"onnx~torch ({o:.3f} vs {t:.3f}); switch retired stale files"
    run("image", "efficientnet_b0", "ONNX parity + model switch", switch_and_onnx)


# =============================================================================== detection
def detection(tmp: Path):
    import object_detection as od
    from ultralytics import settings
    od.ART = tmp / "det_art"
    od.ART.mkdir(parents=True, exist_ok=True)
    old = settings["datasets_dir"]
    settings.update({"datasets_dir": str(tmp / "datasets")})  # sample datasets go to temp (restored below)
    _shapes(tmp / "cls_data", n=12, val=True)
    data_for = {"detect": "coco8.yaml", "segment": "coco8-seg.yaml", "pose": "coco8-pose.yaml",
                "classify": str(tmp / "cls_data")}
    try:
        for name, (_, _, task, _) in sorted(od.MODELS.items(), key=lambda kv: kv[1][1]):
            def fn(name=name, task=task):
                a = Namespace(data=data_for[task], model=name, epochs=1, imgsz=96 if task == "classify" else 320,
                              bs=8, patience=5, workers=2, time_budget_min=10)
                od.train(a)
                m = json.loads((od.ART / "detector_metrics.json").read_text())
                img = (tmp / "cls_data" / "val" / "square" / "0.png") if task == "classify" else None
                if img is None:  # a validation image from wherever ultralytics put the sample dataset
                    from ultralytics.data.utils import check_det_dataset
                    val = check_det_dataset(data_for[task])["val"]
                    val = val[0] if isinstance(val, list) else val
                    img = next(Path(val).rglob("*.jpg"))
                _, dets = od.Detector(conf=0.05).predict(str(img))
                return _fmt(m, ["mAP50", "mAP50_95", "mask_mAP50", "pose_mAP50", "top1_acc", "params_millions"]) + f", dets={len(dets)}"
            run("detection", name, task, fn)
        run("detection", "yolo11n", "export ONNX", lambda: str(od._load(str(od.ART / "detector.pt")).export(format="onnx", imgsz=320))
            if (od.ART / "detector.pt").exists() else (_ for _ in ()).throw(FileNotFoundError("no detector.pt")))
    finally:
        settings.update({"datasets_dir": old})


# =============================================================================== text
def text(tmp: Path, skip_big: bool):
    import text_classifier as tc
    from scripts.make_demo_data import _text
    tc.ART = tmp / "txt_art"
    tc.ART.mkdir(parents=True, exist_ok=True)
    df, _ = _text(400)
    csv = tmp / "text.csv"
    df.to_csv(csv, index=False)
    q = ["terrible broken refund late", "great love perfect recommend"]

    def ns(**k):
        return Namespace(csv=str(csv), text="review", label="sentiment", task="classification", **k)

    def check():
        r = tc.TextPredictor().predict(q)
        return [x["prediction"] for x in r]

    def tfidf():
        tc.tfidf(ns())
        return f"preds={check()}"
    run("text", "tfidf", "classification", tfidf)

    def tfidf_reg():
        tc.tfidf(Namespace(csv=str(csv), text="review", label="rating_count", task="regression"))
        return f"pred={tc.TextPredictor().predict(q)[0]['prediction']:.1f}"
    run("text", "tfidf", "regression", tfidf_reg)

    for enc in sorted(tc.ENCODERS, key=lambda k: tc.ENCODERS[k][1]):
        if skip_big and enc in BIG:
            continue

        def fn(enc=enc):
            tc.embed(ns(encoder=enc))
            m = json.loads((tc.ART / "text_metrics.json").read_text())
            return f"holdout_f1={m['holdout_f1_macro']:.3f} preds={check()}"
        run("text", enc, "embed", fn)

    for mdl in sorted(tc.TRANSFORMERS, key=lambda k: tc.TRANSFORMERS[k][1]):
        if skip_big and mdl in BIG:
            continue

        def fn(mdl=mdl):
            tc.finetune(ns(model=mdl, epochs=1, lr=5e-5, bs=8, grad_accum=1, max_len=64))
            m = json.loads((tc.ART / "text_metrics.json").read_text())
            return f"eval_f1={m.get('eval_f1_macro', float('nan')):.3f} params={m['params_millions']}M preds={check()}"
        run("text", mdl, "fine-tune", fn)

    def ft_reg():
        tc.finetune(Namespace(csv=str(csv), text="review", label="rating_count", task="regression", model="distilbert",
                              epochs=1, lr=5e-5, bs=8, grad_accum=1, max_len=64))
        p = tc.TextPredictor().predict(q)[0]["prediction"]
        assert 0 <= p <= 600, p
        return f"pred={p:.1f} (target range 0-500)"
    run("text", "distilbert", "fine-tune regression", ft_reg)

    def switch():
        tc.tfidf(ns())
        assert not (tc.ART / "text_finetuned").exists(), "stale fine-tuned model left"
        assert tc.TextPredictor().kind == "tfidf"
        return "fine-tune -> tfidf retired stale model"
    run("text", "tfidf", "model switch", switch)


# =============================================================================== audio
def audio(tmp: Path, skip_big: bool):
    import soundfile as sf
    import audio_classifier as ac
    ac.ART = tmp / "aud_art"
    ac.ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    d = tmp / "audio"
    for cls, f in (("low", 220), ("high", 880)):
        (d / cls).mkdir(parents=True, exist_ok=True)
        for i in range(16):
            t = np.arange(16000) / 16000
            y = 0.5 * np.sin(2 * np.pi * f * (1 + 0.05 * rng.normal()) * t) + 0.05 * rng.normal(size=t.size)
            sf.write(d / cls / f"{i}.wav", y.astype("float32"), 16000)

    def fn_feat():
        ac.features(Namespace(data=str(d), csv=None, audio_dir=None))
        return f"pred={ac.AudioPredictor().predict(str(d / 'high' / '0.wav'))['prediction']}"
    run("audio", "mfcc+stats", "features", fn_feat)
    for enc in ("whisper_tiny", "ast", "wav2vec2", "hubert"):
        if skip_big and enc in BIG:
            continue

        def fn(enc=enc):
            ac.embed(Namespace(data=str(d), csv=None, audio_dir=None, encoder=enc))
            m = json.loads((ac.ART / "audio_metrics.json").read_text())
            return f"holdout_f1={m['holdout_f1_macro']:.3f} pred={ac.AudioPredictor().predict(str(d / 'low' / '0.wav'))['prediction']}"
        run("audio", enc, "embed", fn)


# =============================================================================== new problem types
def multilabel(tmp: Path):
    import pandas as pd
    import multilabel as ml
    ml.ART = tmp / "ml_art"
    ml.ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    vocab = {"sports": ["match", "goal", "team", "score"], "politics": ["election", "vote", "minister", "policy"],
             "tech": ["software", "ai", "chip", "startup"], "health": ["doctor", "vaccine", "hospital", "diet"]}
    rows = []
    for i in range(600):
        tags = list(rng.choice(list(vocab), rng.integers(1, 3), replace=False))
        words = [w for t in tags for w in rng.choice(vocab[t], 3)] + list(rng.choice(["the", "a", "news", "today"], 4))
        rng.shuffle(words)
        rows.append({"id": i, "text": " ".join(words), "tags": "|".join(tags), "length": len(words)})
    df = pd.DataFrame(rows)
    csv = tmp / "ml.csv"
    df.to_csv(csv, index=False)
    base = dict(csv=str(csv), text="text", labels="tags", sep="|", label_cols=None, encoder="minilm", C=1.0)
    for model in ("tfidf", "embed"):
        def fn(model=model):
            ml.train(Namespace(model=model, **base))
            m = json.loads((ml.ART / "multilabel_metrics.json").read_text())
            p = ml.MultiLabelPredictor().predict(["goal team match vote election"])[0]["labels"]
            assert m["holdout"]["micro_f1"] > 0.8, m["holdout"]["micro_f1"]
            return f"micro_f1={m['holdout']['micro_f1']:.3f} pred={p}"
        run("multilabel", model, "train", fn)

    def ft():
        ml.finetune(Namespace(hf="distilbert", epochs=3, lr=5e-5, bs=16, max_len=64, time_budget_min=10, **base))
        m = json.loads((ml.ART / "multilabel_metrics.json").read_text())
        p = ml.MultiLabelPredictor().predict(["doctor vaccine software chip"])[0]["labels"]
        return f"micro_f1={m['holdout']['micro_f1']:.3f} pred={p}"
    run("multilabel", "distilbert", "fine-tune", ft)


def ner(tmp: Path):
    import ner as nr
    nr.ART = tmp / "ner_art"
    nr.ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    names, cities, orgs = ["Ali", "Sara", "Ahmed", "Fatima", "Bilal", "Ayesha"], ["Lahore", "Karachi", "Multan", "Quetta"], \
        ["COMSATS", "Google", "NADRA", "Engro"]
    lines = []
    for _ in range(500):
        n, c, o = rng.choice(names), rng.choice(cities), rng.choice(orgs)
        for tok, tag in ((n, "B-PER"), ("Khan", "I-PER"), ("works", "O"), ("at", "O"), (o, "B-ORG"), ("in", "O"),
                         (c, "B-LOC"), (".", "O")):
            lines.append(f"{tok} {tag}")
        lines.append("")
    (tmp / "ner.txt").write_text("\n".join(lines), encoding="utf-8")

    def fn():
        nr.train(Namespace(conll=str(tmp / "ner.txt"), jsonl=None, csv=None, model="distilbert_cased", epochs=3, lr=5e-5,
                           bs=16, max_len=64, time_budget_min=10))
        m = json.loads((nr.ART / "ner_metrics.json").read_text())
        ents = nr.NERPredictor().predict("Sara Khan works at Engro in Quetta.")
        assert m["holdout"]["entity_f1"] > 0.9, m["holdout"]
        return f"entity_f1={m['holdout']['entity_f1']:.3f} pred={[(e['entity'], e['text']) for e in ents]}"
    run("ner", "distilbert_cased", "fine-tune", fn)


def segmentation(tmp: Path):
    from PIL import Image, ImageDraw
    import segmentation as sg
    sg.ART = tmp / "seg_art"
    sg.ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for sub in ("images", "masks"):
        (tmp / "seg" / sub).mkdir(parents=True, exist_ok=True)
    for i in range(60):
        im = Image.fromarray((rng.random((128, 128, 3)) * 80 + 60).astype("uint8"))
        mk = Image.new("L", (128, 128), 0)
        for cls, shape in ((1, "ellipse"), (2, "rectangle")):
            x, y, s = (int(v) for v in rng.integers(5, 80, 3))
            s = max(20, s // 2)
            box = [x, y, x + s, y + s]
            getattr(ImageDraw.Draw(im), shape)(box, fill=(220, 40, 40) if cls == 1 else (40, 40, 220))
            getattr(ImageDraw.Draw(mk), shape)(box, fill=cls)
        im.save(tmp / "seg" / "images" / f"{i}.png")
        mk.save(tmp / "seg" / "masks" / f"{i}.png")

    def fn():
        sg.train(Namespace(data=str(tmp / "seg"), classes="background,circle,square", model="segformer_b0", size=128,
                           bs=8, lr=3e-4, epochs=15, patience=5, time_budget_min=5))
        m = json.loads((sg.ART / "seg_metrics.json").read_text())
        _, overlay, frac = sg.SegPredictor().predict(Image.open(tmp / "seg" / "images" / "0.png"))
        assert m["best_val"]["mIoU"] > 0.6, m["best_val"]
        return f"mIoU={m['best_val']['mIoU']:.3f} dice={m['best_val']['mDice']:.3f} frac={frac}"
    run("segmentation", "segformer_b0", "train", fn)


def forecasting(tmp: Path):
    import pandas as pd
    import forecasting as fc
    fc.ART = tmp / "fc_art"
    fc.ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for store in range(5):
        level = rng.uniform(50, 150)
        for t, d in enumerate(pd.date_range("2024-01-01", periods=300, freq="D")):
            y = level + 0.1 * t + 20 * (d.dayofweek >= 5) + 10 * np.sin(2 * np.pi * t / 30) + rng.normal(0, 4)
            rows.append({"date": d, "store": f"S{store}", "sales": y, "promo": int(rng.random() < 0.1)})
    pd.DataFrame(rows).to_csv(tmp / "sales.csv", index=False)

    def fn():
        fc.train(Namespace(csv=str(tmp / "sales.csv"), date="date", target="sales", id="store", exog=None, horizon=14,
                           folds=3, freq=None, season=None, loss="mae", time_budget_min=5))
        m = json.loads((fc.ART / "forecast_metrics.json").read_text())
        f = fc.ForecastPredictor().forecast()
        assert len(f) == 5 * 14 and f["forecast"].notna().all()
        b = m["backtest"]
        assert b["lightgbm"]["MAE"] < b["naive"]["MAE"], b
        return f"best={m['best']} MAE lgb={b['lightgbm']['MAE']:.2f} snaive={b['seasonal_naive']['MAE']:.2f} " \
               f"naive={b['naive']['MAE']:.2f} MASE={b[m['best']]['MASE']:.3f}"
    run("forecasting", "lightgbm+baselines", "backtest", fn)


def recommender(tmp: Path):
    import pandas as pd
    import recommender as rc
    rc.ART = tmp / "rec_art"
    rc.ART.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for u in range(400):  # 4 taste groups, each prefers its own 25 items
        g = u % 4
        for it in rng.choice(np.arange(g * 25, g * 25 + 25), 12, replace=False):
            rows.append({"user": u, "item": f"i{it}", "rating": int(rng.integers(3, 6)), "ts": int(rng.integers(0, 1000))})
        for it in rng.choice(100, 2, replace=False):
            rows.append({"user": u, "item": f"i{it}", "rating": int(rng.integers(1, 3)), "ts": int(rng.integers(0, 1000))})
    pd.DataFrame(rows).to_csv(tmp / "rec.csv", index=False)
    base = dict(csv=str(tmp / "rec.csv"), user="user", item="item", rating="rating", time="ts", k=10, knn_k=50,
                factors=16, time_budget_min=5)

    def rank():
        rc.train(Namespace(task="rank", **base))
        m = json.loads((rc.ART / "recommender_metrics.json").read_text())
        mm = m["metrics"]
        assert mm[m["best"]]["ndcg@10"] > mm["popularity"]["ndcg@10"], mm
        recs = [r["item"] for r in rc.Recommender().recommend(5, 5)]
        return f"best={m['best']} ndcg@10={mm[m['best']]['ndcg@10']:.3f} vs pop={mm['popularity']['ndcg@10']:.3f} recs={recs}"
    run("recommender", "popularity/item_knn/svd", "rank", rank)

    def rating():
        rc.train(Namespace(task="rating", **base))
        m = json.loads((rc.ART / "recommender_metrics.json").read_text())
        rc.Recommender().recommend(5, 5)
        return f"RMSE MF={m['rmse_mf']:.3f} vs bias baseline={m['rmse_baseline']:.3f}"
    run("recommender", "biased MF", "rating", rating)


def rag(tmp: Path):
    import pandas as pd
    import rag_qa as rq
    rq.ART = tmp / "rag_art"
    rq.ART.mkdir(parents=True, exist_ok=True)
    docs = tmp / "docs"
    docs.mkdir()
    facts = {"refund.txt": "Refund policy: customers can request a full refund within 30 days of purchase. "
                           "After 30 days only store credit is offered.",
             "shipping.md": "Shipping: orders inside Pakistan are delivered in 3 to 5 working days. "
                            "International shipping takes 10 to 14 days and costs 25 dollars.",
             "warranty.txt": "Warranty: all laptops include a 2 year warranty covering hardware faults but not water damage.",
             "support.txt": "Support hours are 9 am to 6 pm, Monday to Saturday. The helpline number is 0800-12345."}
    for n, t in facts.items():
        (docs / n).write_text((t + " ") * 3, encoding="utf-8")
    pd.DataFrame({"question": ["How long do I have to get a refund?", "How long does international shipping take?",
                               "How long is the laptop warranty?", "What is the helpline number?"],
                  "answer": ["30 days", "10 to 14 days", "2 year", "0800-12345"]}).to_csv(tmp / "qa.csv", index=False)

    def idx_eval():
        rq.build_index(Namespace(docs=str(docs), csv=None, text="text", encoder="bge_small", chunk_words=60, overlap=10))
        rq.evaluate(Namespace(qa=str(tmp / "qa.csv"), q_col="question", a_col="answer", k=3, qa_model="distilbert_squad",
                              llm="qwen_0.5b"))
        m = json.loads((rq.ART / "rag_metrics.json").read_text())
        assert m["retrieval_hit@3"] >= 0.75, m
        return f"hit@3={m['retrieval_hit@3']:.2f} EM={m['exact_match']:.2f} F1={m['token_f1']:.2f}"
    run("rag", "bge_small + distilbert_squad", "index+extractive eval", idx_eval)

    def gen():
        r = rq.RAG("distilbert_squad", "qwen_0.5b")
        out = r.generate("What does the warranty not cover?")
        s = r.summarize(" ".join(facts.values()), words=40)
        return f"answer={out['answer'][:90]!r} | summary={s[:70]!r}"
    run("rag", "qwen_0.5b", "generate+summarize", gen)


def unsupervised(tmp: Path):
    import pandas as pd
    from sklearn.datasets import make_blobs
    import unsupervised as us
    us.ART = tmp / "uns_art"
    us.ART.mkdir(parents=True, exist_ok=True)
    X, _ = make_blobs(1500, 5, centers=4, random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["segment"] = np.random.default_rng(0).choice(["a", "b", "c"], len(df))
    df["id"] = range(len(df))
    rng = np.random.default_rng(1)
    out = rng.choice(len(df), 30, replace=False)
    df.loc[out, "f0"] += rng.choice([-1, 1], 30) * rng.uniform(15, 25, 30)
    df["is_fraud"] = 0
    df.loc[out, "is_fraud"] = 1
    df.to_csv(tmp / "uns.csv", index=False)
    base = dict(csv=str(tmp / "uns.csv"), drop=["id", "is_fraud"], label=None, k=None, max_k=8, contamination=0.02)
    for method in ("kmeans", "hdbscan"):
        def fn(method=method):
            us.cluster(Namespace(**{**base, "method": method}))
            m = json.loads((us.ART / "unsupervised_metrics.json").read_text())
            a_ = us.UnsupervisedPredictor().assign(pd.read_csv(tmp / "uns.csv").drop(columns=["id", "is_fraud"]).head(5))
            if method == "kmeans":
                assert m["k"] == 4, m["k"]
            return f"k={m['k']} silhouette={m['silhouette']:.3f} noise={m['noise_points']} assigned={a_['cluster'].tolist()}"
        run("unsupervised", method, "cluster", fn)

    def anom():
        us.anomaly(Namespace(**{**base, "drop": ["id"], "label": "is_fraud", "method": "kmeans"}))
        m = json.loads((us.ART / "unsupervised_metrics.json").read_text())
        best = m["eval_with_labels"][m["method"]]
        assert best["roc_auc"] > 0.9, best
        return f"best={m['method']} ROC-AUC={best['roc_auc']:.3f} PR-AUC={best['pr_auc']:.3f} flagged={m['n_flagged']}"
    run("unsupervised", "isoforest/lof/robust_z", "anomaly", anom)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["tabular", "detection", "image", "text", "audio", *NEW_FAMILIES])
    ap.add_argument("--out", default=None, help="results file stem (default reports/model_matrix)")
    ap.add_argument("--skip-big", action="store_true")
    ap.add_argument("--append", action="store_true", help="keep earlier results; re-runs replace same family rows")
    a = ap.parse_args()
    if a.out:
        OUT_JSON, OUT_MD = Path(a.out).with_suffix(".json"), Path(a.out).with_suffix(".md")
    if a.append and OUT_JSON.exists():
        RESULTS.extend(r for r in json.loads(OUT_JSON.read_text(encoding="utf-8")) if r["family"] not in a.only)
    tmp = Path(tempfile.mkdtemp(prefix="model_matrix_"))
    print(f"working dir: {tmp}")
    t0 = time.time()
    try:
        for fam in a.only:
            if fam == "tabular":
                tabular(tmp)
            elif fam == "image":
                image(tmp, a.skip_big)
            elif fam == "detection":
                detection(tmp)
            elif fam == "text":
                text(tmp, a.skip_big)
            elif fam == "audio":
                audio(tmp, a.skip_big)
            elif fam in NEW_FAMILIES:
                globals()[fam](tmp)
    finally:
        save()
        shutil.rmtree(tmp, ignore_errors=True)
        ok = sum(r["status"] == "PASS" for r in RESULTS)
        print(f"\nDONE {ok}/{len(RESULTS)} passed in {(time.time() - t0) / 60:.1f} min -> {OUT_MD}")
