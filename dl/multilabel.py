"""Multi-label classification (each row can have SEVERAL labels): tags, genres, symptoms, topics, defects...

Label formats (either):
  * one column with delimited labels:   --labels genres --sep "|"     e.g. "action|comedy"
  * several 0/1 columns:                --label_cols toxic obscene insult
Features: a text column (--text review) and/or tabular columns (everything else, auto-typed).

  python dl/multilabel.py train --csv data/train.csv --text review --labels tags --model tfidf      # seconds
  python dl/multilabel.py train --csv data/train.csv --text review --labels tags --model embed --encoder minilm
  python dl/multilabel.py train --csv data/train.csv --labels tags --model lightgbm                  # tabular
  python dl/multilabel.py finetune --csv data/train.csv --text review --labels tags --hf deberta_v3_small  # GPU
  python dl/multilabel.py predict --query "some text"

Models: one-vs-rest LogisticRegression (C tuned by CV) on TF-IDF / sentence embeddings / tabular features, or
LightGBM one-vs-rest, or a fine-tuned transformer (BCE loss). Per-label thresholds are tuned on OUT-OF-FOLD
predictions (never on the holdout). Metrics: micro/macro/samples F1, Hamming loss, subset accuracy, per-label F1.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
ENCODERS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge_small": "BAAI/bge-small-en-v1.5",
            "e5_small": "intfloat/multilingual-e5-small", "mpnet": "sentence-transformers/all-mpnet-base-v2"}
HF = {"distilbert": "distilbert-base-uncased", "deberta_v3_small": "microsoft/deberta-v3-small",
      "roberta_base": "roberta-base", "xlm_roberta_base": "xlm-roberta-base"}


# ------------------------------------------------------------------ data
def load(a):
    df = pd.read_csv(a.csv)
    if a.label_cols:
        Y = df[a.label_cols].fillna(0).astype(int).to_numpy()
        classes = list(a.label_cols)
        df = df.drop(columns=a.label_cols)
    else:
        lists = df[a.labels].fillna("").astype(str).map(lambda s: [t.strip() for t in s.split(a.sep) if t.strip()])
        mlb = MultiLabelBinarizer()
        Y = mlb.fit_transform(lists)
        classes = [str(c) for c in mlb.classes_]
        df = df.drop(columns=[a.labels])
    keep = Y.sum(0) >= 2  # labels seen <2 times can't be validated
    if (~keep).any():
        print(f"dropping {int((~keep).sum())} labels with <2 examples: {[c for c, k in zip(classes, keep) if not k][:10]}")
    Y, classes = Y[:, keep], [c for c, k in zip(classes, keep) if k]
    print(f"{len(df)} rows | {len(classes)} labels | avg {Y.sum(1).mean():.2f} labels/row")
    return df, Y, classes


def tabular_pre(df: pd.DataFrame, text: str | None):
    cols = [c for c in df.columns if c != text and c.lower() not in ("id",)]
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num and df[c].nunique() <= 50]
    return ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                              ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                    OneHotEncoder(handle_unknown="ignore")), cat)]), num + cat


def featurizer(a, df):
    """-> (fit_transform-able object or None, X input). For 'embed' the embeddings are precomputed."""
    if a.model == "embed":
        from sentence_transformers import SentenceTransformer
        name = ENCODERS.get(a.encoder, a.encoder)
        pre = "query: " if "e5" in name else ""
        E = SentenceTransformer(name).encode([pre + t for t in df[a.text].astype(str)], batch_size=64,
                                             normalize_embeddings=True, show_progress_bar=True)
        return None, E, {"encoder": name, "prefix": pre}
    parts = []
    if a.text:
        from sklearn.feature_extraction.text import TfidfVectorizer
        parts.append(("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True), a.text))
    if a.model == "lightgbm" or not a.text:
        pre, cols = tabular_pre(df, a.text)
        if cols:
            parts += [(n, t, c) for n, t, c in pre.transformers]
    return ColumnTransformer(parts), df, {}


def base_estimator(a):
    if a.model == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=42)
    return LogisticRegression(max_iter=3000, C=a.C, class_weight="balanced")


def tune_thresholds(Y, P) -> np.ndarray:
    """Per-label threshold maximising F1 on OUT-OF-FOLD probabilities."""
    grid = np.linspace(0.05, 0.9, 35)
    th = []
    for j in range(Y.shape[1]):
        f = [f1_score(Y[:, j], (P[:, j] >= t).astype(int), zero_division=0) for t in grid]
        th.append(float(grid[int(np.argmax(f))]))
    return np.array(th)


def report(Y, Yp, classes) -> dict:
    return {"micro_f1": f1_score(Y, Yp, average="micro", zero_division=0),
            "macro_f1": f1_score(Y, Yp, average="macro", zero_division=0),
            "samples_f1": f1_score(Y, Yp, average="samples", zero_division=0),
            "hamming_loss": hamming_loss(Y, Yp), "subset_accuracy": accuracy_score(Y, Yp),
            "per_label_f1": dict(zip(classes, f1_score(Y, Yp, average=None, zero_division=0).round(4).tolist()))}


def train(a):
    t0 = time.time()
    df, Y, classes = load(a)
    feat, X, extra = featurizer(a, df)
    idx = np.arange(len(Y))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42)
    Xtr = X[tr] if isinstance(X, np.ndarray) else X.iloc[tr]
    Xte = X[te] if isinstance(X, np.ndarray) else X.iloc[te]
    best = None
    Cs = [a.C] if a.model == "lightgbm" else [0.3, 1.0, 3.0, 10.0]
    for C in Cs:  # small, principled grid on the OOF micro-F1
        a.C = C
        clf = OneVsRestClassifier(base_estimator(a), n_jobs=1 if a.model == "lightgbm" else 4)
        pipe = clf if feat is None else Pipeline([("feat", feat), ("clf", clf)])
        P = cross_val_predict(pipe, Xtr, Y[tr], cv=KFold(4, shuffle=True, random_state=42), method="predict_proba")
        th = tune_thresholds(Y[tr], P)
        f = f1_score(Y[tr], (P >= th).astype(int), average="micro", zero_division=0)
        print(f"  C={C:<5} OOF micro-F1={f:.4f}")
        if best is None or f > best[0]:
            best = (f, C, th, pipe)
    f_oof, C, th, pipe = best
    pipe.fit(Xtr, Y[tr])
    Pte = pipe.predict_proba(Xte)
    m = {"method": a.model, "C": C, "oof_micro_f1": f_oof, "train_minutes": round((time.time() - t0) / 60, 2),
         "classes": classes, "thresholds": th.round(3).tolist(), **extra,
         "holdout": report(Y[te], (Pte >= th).astype(int), classes),
         "holdout_default_0.5": report(Y[te], (Pte >= 0.5).astype(int), classes)["micro_f1"]}
    pipe.fit(X, Y)  # refit on all rows for deployment (thresholds stay the OOF ones)
    joblib.dump({"kind": "sklearn", "pipe": pipe, "classes": classes, "thresholds": th, "text": a.text, **extra},
                ART / "multilabel_model.joblib")
    _save(m)


def finetune(a):
    """Transformer with BCE loss (problem_type=multi_label_classification), early stopping + time budget."""
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments)
    t0 = time.time()
    df, Y, classes = load(a)
    name = HF.get(a.hf, a.hf)
    X = df[a.text].astype(str).tolist()
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y.astype(np.float32), test_size=0.2, random_state=42)
    tok = AutoTokenizer.from_pretrained(name)
    ds = lambda x, y: Dataset.from_dict({"text": x, "labels": [list(r) for r in y]}).map(  # noqa: E731
        lambda b: tok(b["text"], truncation=True, max_length=a.max_len), batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, dtype=torch.float32, num_labels=len(classes), problem_type="multi_label_classification",
        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)})
    deadline = time.time() + a.time_budget_min * 60

    class Budget(TrainerCallback):
        def on_step_end(self, args_, state, control, **kw):
            if time.time() > deadline:
                control.should_training_stop = control.should_evaluate = control.should_save = True
            return control

    def metrics(ev):
        p = 1 / (1 + np.exp(-ev.predictions))
        return {"micro_f1": f1_score(ev.label_ids, (p >= 0.5).astype(int), average="micro", zero_division=0)}

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(output_dir=str(ART / "hf_runs_ml"), num_train_epochs=a.epochs, learning_rate=a.lr,
                             per_device_train_batch_size=a.bs, per_device_eval_batch_size=64, weight_decay=0.01,
                             warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                             metric_for_best_model="micro_f1", save_total_limit=1, bf16=bf16,
                             fp16=torch.cuda.is_available() and not bf16, report_to=[], seed=42)
    trn = Trainer(model=model, args=args, train_dataset=ds(Xtr, Ytr), eval_dataset=ds(Xte, Yte),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2), Budget()])
    trn.train()
    P = 1 / (1 + np.exp(-trn.predict(ds(Xte, Yte)).predictions))
    out = ART / "multilabel_hf"
    trn.save_model(out)
    tok.save_pretrained(out)
    th = np.full(len(classes), 0.5)
    m = {"method": "finetune", "model": name, "classes": classes, "train_minutes": round((time.time() - t0) / 60, 2),
         "holdout": report(Yte.astype(int), (P >= th).astype(int), classes)}
    json.dump({"thresholds": th.tolist()}, open(out / "thresholds.json", "w"))
    _save(m)


def _save(m):
    json.dump(m, open(ART / "multilabel_metrics.json", "w"), indent=2, default=float)
    h = m["holdout"]
    print(f"HOLDOUT micro-F1={h['micro_f1']:.4f} macro-F1={h['macro_f1']:.4f} hamming={h['hamming_loss']:.4f} "
          f"subset-acc={h['subset_accuracy']:.4f}")


class MultiLabelPredictor:
    def __init__(self):
        hf, jb = ART / "multilabel_hf", ART / "multilabel_model.joblib"
        if not hf.exists() and not jb.exists():
            raise FileNotFoundError("No multi-label model. Run: python dl/multilabel.py train ...")
        if hf.exists() and (not jb.exists() or hf.stat().st_mtime >= jb.stat().st_mtime):
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.kind, self.tok = "hf", AutoTokenizer.from_pretrained(hf)
            self.model = AutoModelForSequenceClassification.from_pretrained(hf).eval()
            self.classes = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
            self.th = np.array(json.load(open(hf / "thresholds.json"))["thresholds"])
        else:
            self.b = joblib.load(jb)
            self.kind, self.classes, self.th = "sk", self.b["classes"], np.asarray(self.b["thresholds"])
            if self.b.get("encoder"):
                from sentence_transformers import SentenceTransformer
                self.enc = SentenceTransformer(self.b["encoder"])

    def predict(self, rows: pd.DataFrame | list[str]) -> list[dict]:
        if self.kind == "hf":
            import torch
            texts = rows if isinstance(rows, list) else rows[rows.columns[0]].astype(str).tolist()
            with torch.no_grad():
                P = torch.sigmoid(self.model(**self.tok(texts, truncation=True, padding=True, return_tensors="pt")).logits).numpy()
        else:
            if isinstance(rows, list):
                rows = pd.DataFrame({self.b["text"]: rows})
            if self.b.get("encoder"):
                X = self.enc.encode([self.b["prefix"] + t for t in rows[self.b["text"]].astype(str)], normalize_embeddings=True)
            else:
                X = rows
            P = self.b["pipe"].predict_proba(X)
        return [{"labels": [c for c, p, t in zip(self.classes, r, self.th) if p >= t],
                 "probabilities": dict(zip(self.classes, np.round(r, 4).tolist()))} for r in P]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "finetune", "predict"])
    ap.add_argument("--csv")
    ap.add_argument("--text", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--sep", default="|")
    ap.add_argument("--label_cols", nargs="*", default=None)
    ap.add_argument("--model", default="tfidf", choices=["tfidf", "embed", "lightgbm", "logreg"])
    ap.add_argument("--encoder", default="minilm")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--hf", default="distilbert")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--time_budget_min", type=float, default=30)
    ap.add_argument("--query", default=None)
    a = ap.parse_args()
    if a.cmd == "predict":
        print(MultiLabelPredictor().predict([a.query]))
    else:
        {"train": train, "finetune": finetune}[a.cmd](a)
