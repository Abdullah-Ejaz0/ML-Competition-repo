"""Named-entity recognition / token classification (names, places, drugs, skills, PII, ...).

Data (either):
  * CoNLL text:  one "token TAG" per line (last column = tag), blank line between sentences  (--conll data/train.txt)
  * JSON lines:  {"tokens": [...], "tags": [...]} per line                                    (--jsonl data/train.jsonl)
  * CSV:         sentence_id, token, tag columns                                              (--csv data/ner.csv)
Tags in BIO / IOB2 format (B-PER, I-PER, O ...). Plain tags (PER, O) are converted to BIO automatically.

  python dl/ner.py train --conll data/train.txt --model distilbert_cased --epochs 5
  python dl/ner.py predict --query "Ali Khan works at COMSATS in Lahore"
  python dl/ner.py list

Fine-tunes a transformer token classifier (first-subword labelling), early stopping + time budget.
Metrics: ENTITY-level precision / recall / F1 (exact span + type, seqeval-style), per-type F1, token accuracy.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
MODELS = {
    "distilbert_cased": ("distilbert-base-cased", 65, "fast English NER baseline"),
    "bert_base_cased": ("bert-base-cased", 108, "classic NER model"),
    "deberta_v3_small": ("microsoft/deberta-v3-small", 141, "strong English, small"),
    "roberta_base": ("roberta-base", 125, "robust English"),
    "xlm_roberta_base": ("xlm-roberta-base", 278, "multilingual incl. Urdu"),
}


# ------------------------------------------------------------------ data
def read_data(a) -> list[tuple[list[str], list[str]]]:
    sents = []
    if a.conll:
        toks, tags = [], []
        for line in open(a.conll, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("-DOCSTART-"):
                if toks:
                    sents.append((toks, tags))
                toks, tags = [], []
                continue
            parts = line.split()
            toks.append(parts[0])
            tags.append(parts[-1])
        if toks:
            sents.append((toks, tags))
    elif a.jsonl:
        for line in open(a.jsonl, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                sents.append((d["tokens"], d.get("tags") or d.get("ner_tags") or d["labels"]))
    else:
        import pandas as pd
        df = pd.read_csv(a.csv)
        sid, tc, gc = a.sent_col, a.token_col, a.tag_col
        df[sid] = df[sid].ffill()
        for _, g in df.groupby(sid, sort=False):
            sents.append((g[tc].astype(str).tolist(), g[gc].astype(str).tolist()))
    return [(t, to_bio(g)) for t, g in sents]


def to_bio(tags: list[str]) -> list[str]:
    if any(t[:2] in ("B-", "I-") for t in tags):
        return tags
    out, prev = [], "O"
    for t in tags:
        out.append("O" if t == "O" else (f"I-{t}" if prev == t else f"B-{t}"))
        prev = t
    return out


def spans(tags: list[str]) -> set:
    """BIO tags -> set of (start, end, type) entity spans (seqeval-style, I- without B- starts a span)."""
    out, start, typ = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                out.add((start, i, typ))
            start, typ = (i, t[2:]) if t != "O" else (None, None)
    return out


def entity_report(gold: list[list[str]], pred: list[list[str]]) -> dict:
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred):
        G, P = spans(g), spans(p)
        for s in P & G:
            tp[s[2]] += 1
        for s in P - G:
            fp[s[2]] += 1
        for s in G - P:
            fn[s[2]] += 1

    def prf(t, f_p, f_n):
        pr = t / (t + f_p) if t + f_p else 0.0
        rc = t / (t + f_n) if t + f_n else 0.0
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    P_, R_, F_ = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    types = sorted(set(tp) | set(fp) | set(fn))
    tok_acc = np.mean([a == b for g, p in zip(gold, pred) for a, b in zip(g, p)])
    return {"entity_precision": P_, "entity_recall": R_, "entity_f1": F_, "token_accuracy": float(tok_acc),
            "per_type_f1": {t: round(prf(tp[t], fp[t], fn[t])[2], 4) for t in types}}


# ------------------------------------------------------------------ train
def train(a):
    import torch
    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                              EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments)
    t0 = time.time()
    sents = read_data(a)
    labels = sorted({t for _, tags in sents for t in tags}, key=lambda x: (x != "O", x[2:], x))
    l2i = {l: i for i, l in enumerate(labels)}
    print(f"{len(sents)} sentences | labels: {labels}")
    tr, te = train_test_split(sents, test_size=0.2, random_state=42)
    name = MODELS[a.model][0] if a.model in MODELS else a.model
    tok = AutoTokenizer.from_pretrained(name, add_prefix_space=True) if "roberta" in name else AutoTokenizer.from_pretrained(name)

    def encode(batch):
        enc = tok(batch["tokens"], is_split_into_words=True, truncation=True, max_length=a.max_len)
        all_labels = []
        for i, tags in enumerate(batch["tags"]):
            prev, lab = None, []
            for w in enc.word_ids(batch_index=i):
                lab.append(-100 if w is None or w == prev else l2i[tags[w]])  # label first sub-token only
                prev = w
            all_labels.append(lab)
        enc["labels"] = all_labels
        return enc

    ds = lambda s: Dataset.from_dict({"tokens": [x for x, _ in s], "tags": [y for _, y in s]}).map(  # noqa: E731
        encode, batched=True, remove_columns=["tokens", "tags"])
    dtr, dte = ds(tr), ds(te)
    model = AutoModelForTokenClassification.from_pretrained(name, dtype=torch.float32, num_labels=len(labels),
                                                            id2label=dict(enumerate(labels)), label2id=l2i)

    def to_tags(pred_ids, label_ids):
        g, p = [], []
        for pi, li in zip(pred_ids, label_ids):
            keep = li != -100
            g.append([labels[x] for x in li[keep]])
            p.append([labels[x] for x in pi[keep]])
        return g, p

    def metrics(ev):
        g, p = to_tags(ev.predictions.argmax(-1), ev.label_ids)
        r = entity_report(g, p)
        return {"entity_f1": r["entity_f1"], "token_accuracy": r["token_accuracy"]}

    deadline = time.time() + a.time_budget_min * 60

    class Budget(TrainerCallback):
        def on_step_end(self, args_, state, control, **kw):
            if time.time() > deadline:
                print(f"TIME BUDGET: stopping at step {state.global_step}")
                control.should_training_stop = control.should_evaluate = control.should_save = True
            return control

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(output_dir=str(ART / "hf_runs_ner"), num_train_epochs=a.epochs, learning_rate=a.lr,
                             per_device_train_batch_size=a.bs, per_device_eval_batch_size=64, weight_decay=0.01,
                             warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                             metric_for_best_model="entity_f1", save_total_limit=1, bf16=bf16,
                             fp16=torch.cuda.is_available() and not bf16, report_to=[], seed=42)
    trn = Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dte, compute_metrics=metrics,
                  data_collator=DataCollatorForTokenClassification(tok), callbacks=[EarlyStoppingCallback(2), Budget()])
    trn.train()
    out = trn.predict(dte)
    g, p = to_tags(out.predictions.argmax(-1), out.label_ids)
    rep = entity_report(g, p)
    trn.save_model(ART / "ner_model")
    tok.save_pretrained(ART / "ner_model")
    m = {"model": name, "labels": labels, "n_train": len(tr), "n_holdout": len(te),
         "params_millions": round(sum(x.numel() for x in model.parameters()) / 1e6, 1),
         "train_minutes": round((time.time() - t0) / 60, 2), "holdout": rep}
    json.dump(m, open(ART / "ner_metrics.json", "w"), indent=2, default=float)
    print(f"HOLDOUT entity P={rep['entity_precision']:.4f} R={rep['entity_recall']:.4f} F1={rep['entity_f1']:.4f} "
          f"| per type {rep['per_type_f1']}")


class NERPredictor:
    def __init__(self):
        from transformers import pipeline
        if not (ART / "ner_model").exists():
            raise FileNotFoundError("No NER model. Run: python dl/ner.py train ...")
        self.pipe = pipeline("token-classification", model=str(ART / "ner_model"), aggregation_strategy="first")  # word-level, matches first-subword training

    def predict(self, text: str) -> list[dict]:
        return [{"entity": e["entity_group"], "text": e["word"], "score": round(float(e["score"]), 4),
                 "start": int(e["start"]), "end": int(e["end"])} for e in self.pipe(text)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict", "list"])
    ap.add_argument("--conll")
    ap.add_argument("--jsonl")
    ap.add_argument("--csv")
    ap.add_argument("--sent_col", default="sentence_id")
    ap.add_argument("--token_col", default="token")
    ap.add_argument("--tag_col", default="tag")
    ap.add_argument("--model", default="distilbert_cased")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--time_budget_min", type=float, default=30)
    ap.add_argument("--query")
    a = ap.parse_args()
    if a.cmd == "list":
        for k, (n, p, note) in MODELS.items():
            print(f"{k:<18}{p:>5}M  {note}   [{n}]")
    elif a.cmd == "train":
        train(a)
    else:
        print(json.dumps(NERPredictor().predict(a.query), indent=2))
