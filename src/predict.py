"""Audited batch prediction / submission file.

python run.py predict [--input data/test.csv] [--output submission.csv] [--proba]

Sanity gates before writing (tiebreaker = fewer submissions, so never submit a broken file):
  1. row count == test rows            4. ID column present and in the same order as the test/sample file
  2. no NaN / inf predictions          5. columns + order match sample_submission (if provided)
  3. prediction distribution vs. training target (flags big shifts)
Every submission is versioned in submissions/ (with model + CV score in the name) and logged in
artifacts/submissions_log.csv, with a warning if CV did not improve over the previous submission.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, Cfg, load_json, log, resolve
from .data import read_any
from .inference import Predictor
from .metrics import LOWER_IS_BETTER


def _audit(sub: pd.DataFrame, test: pd.DataFrame, pred: Predictor, target: str, idc, sample, cfg) -> list[str]:
    issues, notes = [], []
    if len(sub) != len(test):
        issues.append(f"row count {len(sub)} != test rows {len(test)}")
    vals = sub[target]
    if pd.api.types.is_numeric_dtype(vals):
        if vals.isna().any() or np.isinf(vals.astype(float)).any():
            issues.append("NaN/inf predictions")
    elif vals.isna().any():
        issues.append("missing predictions")
    if sample is not None:
        if list(sub.columns) != list(sample.columns):
            issues.append(f"columns {list(sub.columns)} != sample_submission {list(sample.columns)}")
        if len(sample) != len(sub):
            issues.append(f"rows {len(sub)} != sample_submission rows {len(sample)}")
        elif idc and idc in sample and not (sample[idc].astype(str).values == sub[idc].astype(str).values).all():
            issues.append("ID order differs from sample_submission")
    # distribution vs training target
    try:
        from .data import load_train
        ytr = load_train(cfg)[target]
        if pred.task == "classification":
            a = ytr.astype(str).value_counts(normalize=True)
            b = vals.astype(str).value_counts(normalize=True)
            diff = (a - b.reindex(a.index).fillna(0)).abs().max()
            notes.append(f"class share train={a.round(3).to_dict()} | pred={b.round(3).to_dict()}")
            if diff > 0.2:
                notes.append(f"WARNING: predicted class mix differs from train by up to {diff:.0%}")
        else:
            notes.append(f"target train mean={ytr.mean():.4g} std={ytr.std():.4g} | pred mean={vals.mean():.4g} std={vals.std():.4g}")
            if abs(vals.mean() - ytr.mean()) > ytr.std():
                notes.append("WARNING: prediction mean is > 1 std away from the training target mean")
    except Exception:
        pass
    for n in notes:
        log.info("  audit: " + n)
    return issues


def make_submission(cfg: Cfg, test: pd.DataFrame | None = None, input_path=None, output_path=None,
                    with_proba: bool = False, version: bool = True) -> Path:
    if test is None:
        test = read_any(input_path or cfg.data.test_path, cfg.data.get("sep", ","))
    art = Path(cfg.paths.artifacts)
    pred = Predictor(art / "model.joblib")
    out = pred.predict(test)
    target = cfg.data.target
    idc = cfg.data.get("id_column")
    sample = None
    if cfg.data.get("sample_submission_path") and resolve(cfg.data.sample_submission_path).exists():
        sample = read_any(cfg.data.sample_submission_path)

    sub = pd.DataFrame()
    if idc and idc in test.columns:
        sub[idc] = test[idc].values
    sub[target] = out["prediction"].values
    if with_proba:
        for c in out.columns:
            if c.startswith("proba_"):
                sub[c] = out[c].values
    if sample is not None:  # match sample_submission column names / order
        if idc and idc in sample.columns and idc in sub.columns:
            sub = sample[[idc]].merge(sub, on=idc, how="left") if set(sample[idc]) == set(sub[idc]) else sub
        tcols = [c for c in sample.columns if c != idc]
        if len(tcols) == 1 and tcols[0] != target:
            sub = sub.rename(columns={target: tcols[0]})
            target = tcols[0]
        keep = [c for c in sample.columns if c in sub.columns]
        if keep:
            sub = sub[keep + [c for c in sub.columns if c not in keep and with_proba]]

    issues = _audit(sub, test, pred, target, idc, sample if not with_proba else None, cfg)
    if issues:
        log.error("SUBMISSION AUDIT FAILED: " + "; ".join(issues))
    else:
        log.info("SUBMISSION AUDIT PASSED")

    path = Path(output_path) if output_path else ROOT / "submission.csv"
    sub.to_csv(path, index=False)
    if version:  # training writes submission.csv as a preview; only explicit `run.py predict` is logged
        _version(sub, cfg, art, issues)
    log.info(f"Wrote {len(sub)} predictions -> {path}")
    return path


def _version(sub: pd.DataFrame, cfg: Cfg, art: Path, issues: list):
    m = load_json(art / "metrics.json") if (art / "metrics.json").exists() else {}
    sdir = ROOT / "submissions"
    sdir.mkdir(exist_ok=True)
    log_p = art / "submissions_log.csv"
    hist = pd.read_csv(log_p) if log_p.exists() else pd.DataFrame()
    n = len(hist) + 1
    cv = m.get("cv_mean", float("nan"))
    name = f"sub_{n:02d}_{m.get('selected_model', 'model')}_cv{cv:.4f}.csv"
    sub.to_csv(sdir / name, index=False)
    if len(hist):
        prev = hist.iloc[-1]["cv_mean"]
        lower = m.get("metric") in LOWER_IS_BETTER
        better = (cv < prev) if lower else (cv > prev)
        if not better:
            log.warning(f"CV {cv:.4f} does not beat previous submission ({prev:.4f}). "
                        "Ties favour FEWER submissions: think twice before uploading this one.")
    row = {"n": n, "time": time.strftime("%H:%M:%S"), "file": name, "model": m.get("selected_model"),
           "metric": m.get("metric"), "cv_mean": cv, "holdout": m.get("holdout_score"), "audit_issues": "; ".join(issues)}
    pd.concat([hist, pd.DataFrame([row])], ignore_index=True).to_csv(log_p, index=False)
