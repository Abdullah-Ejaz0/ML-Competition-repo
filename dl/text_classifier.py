"""Text classification / regression: TF-IDF -> sentence embeddings -> fine-tuned transformers.

Pick by time budget (all auto-use the GPU when present). Regression targets work with --task regression.

  tfidf     word(1-2)+char(2-5) TF-IDF -> LogisticRegression / Ridge, C/alpha tuned by 5-fold CV.
            Seconds. The baseline every NLP model must beat.
              python dl/text_classifier.py tfidf --csv data/train.csv --text review --label sentiment
  embed     Frozen sentence-transformer embeddings -> LogisticRegression / Ridge (CV-tuned). Minutes.
              python dl/text_classifier.py embed --csv ... --encoder e5_small      (multilingual incl. Urdu)
  finetune  Fine-tune a transformer end-to-end (best accuracy). GPU recommended.
              python dl/text_classifier.py finetune --csv ... --model deberta_v3_small --epochs 3
  predict   python dl/text_classifier.py predict --query "the delivery was late"
  list      python dl/text_classifier.py list

Aliases below, or pass any Hugging Face model id.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, classification_report, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)

ENCODERS = {  # sentence-transformers (embed mode)
    "minilm":     ("sentence-transformers/all-MiniLM-L6-v2", 22, "English, fastest"),
    "mpnet":      ("sentence-transformers/all-mpnet-base-v2", 110, "English, strongest classic ST"),
    "bge_small":  ("BAAI/bge-small-en-v1.5", 33, "English, top small retrieval/classification encoder"),
    "e5_small":   ("intfloat/multilingual-e5-small", 118, "100 languages incl. Urdu / Roman Urdu"),
    "e5_base":    ("intfloat/multilingual-e5-base", 278, "multilingual, stronger"),
    "labse":      ("sentence-transformers/LaBSE", 471, "multilingual sentence similarity"),
}
TRANSFORMERS = {  # Hugging Face (finetune mode)
    "distilbert":       ("distilbert-base-uncased", 66, "fast English baseline transformer"),
    "bert_base":        ("bert-base-uncased", 110, "classic"),
    "roberta_base":     ("roberta-base", 125, "robust English, social-media text"),
    "deberta_v3_small": ("microsoft/deberta-v3-small", 141, "best accuracy/size for English (Kaggle favourite)"),
    "deberta_v3_base":  ("microsoft/deberta-v3-base", 184, "top English encoder; GPU"),
    "modernbert_base":  ("answerdotai/ModernBERT-base", 149, "2024 encoder, long context (8k)"),
    "xlm_roberta_base": ("xlm-roberta-base", 278, "multilingual incl. Urdu"),
    "mdeberta_v3_base": ("microsoft/mdeberta-v3-base", 278, "multilingual DeBERTa"),
}


def _retire(*names):
    import shutil
    for n in names:
        p = ART / n
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()


def _id(alias, table):
    return table[alias][0] if alias in table else alias


def load(a):
    df = pd.read_csv(a.csv).dropna(subset=[a.text, a.label])
    X = df[a.text].astype(str).tolist()
    y = df[a.label].to_numpy(dtype=float) if a.task == "regression" else df[a.label].astype(str).to_numpy(dtype=object)
    return X, y


def _split(X, y, task):
    strat = y if task == "classification" else None
    return train_test_split(X, y, test_size=0.2, stratify=strat, random_state=42)


def _fit_head(Etr, ytr, task):
    if task == "classification":
        gs = GridSearchCV(LogisticRegression(max_iter=5000, class_weight="balanced"), {"C": np.logspace(-2, 2, 9)},
                          scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=4)  # >4 workers each load torch -> RAM/pagefile blowup
    else:
        gs = GridSearchCV(Ridge(), {"alpha": np.logspace(-3, 3, 13)}, scoring="neg_root_mean_squared_error",
                          cv=KFold(5, shuffle=True, random_state=42), n_jobs=4)
    return gs.fit(Etr, ytr)


def _report(gs, Ete, yte, task, extra):
    p = gs.predict(Ete)
    if task == "classification":
        m = {"cv_f1_macro": gs.best_score_, "holdout_f1_macro": f1_score(yte, p, average="macro"),
             "holdout_acc": accuracy_score(yte, p), "report": classification_report(yte, p, output_dict=True, zero_division=0)}
    else:
        m = {"cv_rmse": -gs.best_score_, "holdout_rmse": mean_squared_error(yte, p) ** 0.5, "holdout_r2": r2_score(yte, p)}
    m = {**extra, "best_params": gs.best_params_, **m}
    json.dump(m, open(ART / "text_metrics.json", "w"), indent=2, default=str)
    print({k: v for k, v in m.items() if k != "report"})
    return m


def tfidf(a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, make_pipeline
    X, y = load(a)
    Xtr, Xte, ytr, yte = _split(X, y, a.task)
    vec = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)),
                        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=200000,
                                              sublinear_tf=True))])
    Etr, Ete = vec.fit_transform(Xtr), None
    gs = _fit_head(Etr, ytr, a.task)
    Ete = vec.transform(Xte)
    _report(gs, Ete, yte, a.task, {"method": "tfidf", "task": a.task})
    head = type(gs.best_estimator_)(**gs.best_estimator_.get_params())
    joblib.dump({"kind": "tfidf", "task": a.task, "pipe": make_pipeline(vec, head).fit(X, y)}, ART / "text_model.joblib")
    _retire("text_finetuned")


def embed(a):
    from sentence_transformers import SentenceTransformer
    X, y = load(a)
    name = _id(a.encoder, ENCODERS)
    enc = SentenceTransformer(name)
    prefix = "query: " if "e5" in name else ""  # E5 models expect a prefix
    E = enc.encode([prefix + t for t in X], batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    Etr, Ete, ytr, yte = _split(E, y, a.task)
    gs = _fit_head(Etr, ytr, a.task)
    _report(gs, Ete, yte, a.task, {"method": "embed", "encoder": name, "task": a.task})
    head = type(gs.best_estimator_)(**gs.best_estimator_.get_params()).fit(E, y)
    joblib.dump({"kind": "embed", "task": a.task, "encoder": name, "prefix": prefix, "clf": head}, ART / "text_model.joblib")
    _retire("text_finetuned")


def finetune(a):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)
    X, y = load(a)
    name = _id(a.model, TRANSFORMERS)
    reg = a.task == "regression"
    scale = None
    if reg:  # standardise the target so the regression head trains well; inverted at prediction time
        scale = {"mean": float(np.mean(y)), "std": float(np.std(y) or 1.0)}
        yi, classes = ((y - scale["mean"]) / scale["std"]).astype(np.float32), None
        kw = {"num_labels": 1, "problem_type": "regression"}
    else:
        classes = sorted(set(y))
        idx = {c: i for i, c in enumerate(classes)}
        yi = np.array([idx[v] for v in y])
        kw = {"num_labels": len(classes), "id2label": dict(enumerate(classes)), "label2id": idx}
    Xtr, Xte, ytr, yte = train_test_split(X, yi, test_size=0.2, stratify=None if reg else yi, random_state=42)
    tok = AutoTokenizer.from_pretrained(name)

    def ds(x, yy):
        return Dataset.from_dict({"text": x, "label": yy}).map(
            lambda b: tok(b["text"], truncation=True, max_length=a.max_len), batched=True)
    # fp32 master weights (some checkpoints, e.g. DeBERTa-v3, are stored in fp16 and break mixed precision)
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32, **kw)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    def metrics(ev):
        if reg:
            p = ev.predictions.reshape(-1) * scale["std"] + scale["mean"]
            t = ev.label_ids.reshape(-1) * scale["std"] + scale["mean"]
            return {"rmse": float(mean_squared_error(t, p) ** 0.5), "r2": float(r2_score(t, p))}
        p = ev.predictions.argmax(-1)
        return {"f1_macro": f1_score(ev.label_ids, p, average="macro"), "accuracy": accuracy_score(ev.label_ids, p)}

    best = "rmse" if reg else "f1_macro"
    args = TrainingArguments(output_dir=str(ART / "hf_runs"), num_train_epochs=a.epochs, learning_rate=a.lr,
                             per_device_train_batch_size=a.bs, per_device_eval_batch_size=64, weight_decay=0.01,
                             warmup_ratio=0.1, lr_scheduler_type="cosine", eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model=best, greater_is_better=not reg,
                             save_total_limit=1, bf16=bf16, fp16=torch.cuda.is_available() and not bf16, report_to=[], seed=42,
                             gradient_accumulation_steps=a.grad_accum)
    from transformers import TrainerCallback
    budget = getattr(a, "time_budget_min", None)
    deadline = time.time() + budget * 60 if budget else None

    class TimeBudget(TrainerCallback):
        """Stop when the budget is hit; evaluate + save once more so the best model is kept."""
        stopped = False

        def on_step_end(self, args_, state, control, **kw):
            if deadline and time.time() > deadline and not TimeBudget.stopped:
                print(f"TIME BUDGET: stopping at step {state.global_step} ({budget} min budget)")
                TimeBudget.stopped = True
                control.should_training_stop = True
                control.should_evaluate = True
                control.should_save = True
            return control

    tr = Trainer(model=model, args=args, train_dataset=ds(Xtr, ytr), eval_dataset=ds(Xte, yte),
                 data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                 callbacks=[EarlyStoppingCallback(early_stopping_patience=2), TimeBudget()])
    tr.train()
    res = tr.evaluate()
    out = ART / "text_finetuned"
    tr.save_model(out)
    tok.save_pretrained(out)
    if scale:
        json.dump(scale, open(out / "target_scaling.json", "w"))
    n = sum(p.numel() for p in model.parameters()) / 1e6
    _retire("text_model.joblib", "hf_runs")
    json.dump({"method": "finetune", "model": name, "task": a.task, "params_millions": round(n, 1),
               "time_budget_min": budget, "stopped_for_time": TimeBudget.stopped, **res},
              open(ART / "text_metrics.json", "w"), indent=2)
    print(res)


class TextPredictor:
    """Loads the fine-tuned transformer if present, else the tfidf/embed model."""

    def __init__(self):
        hf, jb = ART / "text_finetuned", ART / "text_model.joblib"
        if not hf.exists() and not jb.exists():
            raise FileNotFoundError("No text model in artifacts/. Run: python dl/text_classifier.py tfidf|embed|finetune ...")
        if hf.exists() and (not jb.exists() or hf.stat().st_mtime >= jb.stat().st_mtime):  # newest wins
            from transformers import pipeline
            self.kind = "hf"
            self.pipe = pipeline("text-classification", model=str(ART / "text_finetuned"), top_k=None,
                                 function_to_apply="none" if self._is_reg() else "softmax")
        else:
            b = joblib.load(ART / "text_model.joblib")
            self.kind, self.task, self.b = b["kind"], b["task"], b
            if b["kind"] == "embed":
                from sentence_transformers import SentenceTransformer
                self.enc = SentenceTransformer(b["encoder"])

    @staticmethod
    def _scale():
        p = ART / "text_finetuned" / "target_scaling.json"
        return json.loads(p.read_text()) if p.exists() else {"mean": 0.0, "std": 1.0}

    @staticmethod
    def _is_reg():
        cfg = json.loads((ART / "text_finetuned" / "config.json").read_text())
        return cfg.get("problem_type") == "regression"

    def predict(self, texts: list[str]) -> list[dict]:
        if self.kind == "hf":
            out = []
            for r in self.pipe(texts):
                probs = {d["label"]: float(d["score"]) for d in r}
                if self._is_reg():
                    sc = self._scale()
                    out.append({"prediction": float(r[0]["score"]) * sc["std"] + sc["mean"], "probabilities": {}})
                else:
                    out.append({"prediction": max(probs, key=probs.get), "probabilities": probs})
            return out
        if self.kind == "tfidf":
            pipe = self.b["pipe"]
            if self.task == "regression":
                return [{"prediction": float(v), "probabilities": {}} for v in pipe.predict(texts)]
            P = pipe.predict_proba(texts)
            classes = pipe.classes_
        else:
            E = self.enc.encode([self.b["prefix"] + t for t in texts], normalize_embeddings=True)
            if self.task == "regression":
                return [{"prediction": float(v), "probabilities": {}} for v in self.b["clf"].predict(E)]
            P, classes = self.b["clf"].predict_proba(E), self.b["clf"].classes_
        return [{"prediction": str(classes[p.argmax()]), "probabilities": dict(zip(map(str, classes), p.round(4).tolist()))}
                for p in P]


def list_models():
    for title, t in (("embed --encoder", ENCODERS), ("finetune --model", TRANSFORMERS)):
        print(f"\n{title}:")
        for k, (n, p, note) in t.items():
            print(f"  {k:<18}{p:>5}M  {note}   [{n}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tfidf", "embed", "finetune", "predict", "list"])
    ap.add_argument("--csv")
    ap.add_argument("--text")
    ap.add_argument("--label")
    ap.add_argument("--task", default="classification", choices=["classification", "regression"])
    ap.add_argument("--encoder", default="minilm")
    ap.add_argument("--model", default="deberta_v3_small")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--time_budget_min", type=float, default=30, help="hard cap; best checkpoint is kept")
    ap.add_argument("--query", default=None)
    a = ap.parse_args()
    if a.cmd == "list":
        list_models()
    elif a.cmd == "predict":
        print(TextPredictor().predict([a.query]))
    else:
        {"tfidf": tfidf, "embed": embed, "finetune": finetune}[a.cmd](a)
