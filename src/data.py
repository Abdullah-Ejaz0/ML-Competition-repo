"""Data loading, task detection, schema extraction, splitting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, train_test_split)

from .config import Cfg, log, resolve

CAT_DTYPES = ["object", "string", "category", "bool"]


# ----------------------------------------------------------------- loading
def read_any(path, sep=",") -> pd.DataFrame:
    path = resolve(path)
    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    suf = Path(path).suffix.lower()
    if suf in (".csv", ".txt"):
        return pd.read_csv(path, sep=sep)
    if suf == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    if suf == ".feather":
        return pd.read_feather(path)
    raise ValueError(f"Unsupported file type: {suf}")


def reduce_mem_usage(df: pd.DataFrame, setting="auto") -> pd.DataFrame:
    """Downcast numeric dtypes (8GB-RAM laptop). 'auto' only kicks in above 300MB."""
    mb = df.memory_usage(deep=True).sum() / 1e6
    if setting is False or (setting == "auto" and mb < 300):
        return df
    for c in df.columns:
        k = df[c].dtype.kind
        if k == "i":
            df[c] = pd.to_numeric(df[c], downcast="integer")
        elif k == "f":
            df[c] = pd.to_numeric(df[c], downcast="float")
    log.info(f"Memory {mb:.0f}MB -> {df.memory_usage(deep=True).sum() / 1e6:.0f}MB")
    return df


def load_train(cfg: Cfg) -> pd.DataFrame:
    df = read_any(cfg.data.train_path, cfg.data.get("sep", ","))
    df.columns = [str(c).strip() for c in df.columns]
    df = reduce_mem_usage(df, cfg.data.get("reduce_memory", "auto"))
    n0 = len(df)
    df = df.drop_duplicates()
    if len(df) < n0:
        log.info(f"Dropped {n0 - len(df)} exact duplicate rows")
    tgt = cfg.data.target
    if tgt not in df.columns:
        raise KeyError(f"Target '{tgt}' not in columns: {list(df.columns)}")
    n_missing_y = df[tgt].isna().sum()
    if n_missing_y:
        log.warning(f"Dropping {n_missing_y} rows with missing target")
        df = df[df[tgt].notna()].reset_index(drop=True)
    return df.reset_index(drop=True)


def load_test(cfg: Cfg) -> pd.DataFrame | None:
    if not cfg.data.get("test_path"):
        return None
    df = read_any(cfg.data.test_path, cfg.data.get("sep", ","))
    df.columns = [str(c).strip() for c in df.columns]
    return df


# ----------------------------------------------------------------- task
def detect_task(y: pd.Series, declared: str = "auto") -> str:
    if declared in ("classification", "regression"):
        return declared
    if y.dtype.kind in "OSUb" or str(y.dtype) in ("category", "string", "str"):
        return "classification"
    nunique = y.nunique()
    if y.dtype.kind in "iu" and nunique <= max(20, int(0.01 * len(y))):
        return "classification"
    if y.dtype.kind == "f" and nunique <= 20 and np.allclose(y.dropna() % 1, 0):
        return "classification"
    return "regression"


def default_metric(task: str, y: pd.Series | None = None) -> str:
    if task == "classification":
        return "f1_macro"
    return "rmse"


# ----------------------------------------------------------------- columns
def split_columns(df: pd.DataFrame, cfg: Cfg) -> dict:
    """Return dict of numeric / categorical / text / date / dropped feature column lists."""
    d = cfg.data
    excluded = {d.target, *(d.get("drop_columns") or [])}
    if d.get("id_column"):
        excluded.add(d.id_column)
    for k in ("group_column", "time_column"):
        if cfg.split.get(k):
            excluded.add(cfg.split[k])
    date_cols = [c for c in (d.get("date_columns") or []) if c in df.columns]
    text_cols = [c for c in (d.get("text_columns") or []) if c in df.columns]
    feats = [c for c in df.columns if c not in excluded and c not in date_cols and c not in text_cols]

    numeric, categorical, dropped = [], [], []
    for c in feats:
        s = df[c]
        if s.isna().mean() > 0.95:
            dropped.append((c, ">95% missing"))
            continue
        if s.nunique(dropna=True) <= 1:
            dropped.append((c, "constant"))
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            numeric.append(c)
        else:
            # high-cardinality ID-like strings (every value unique) are useless
            if s.nunique() > 0.9 * len(s) and len(s) > 100:
                dropped.append((c, "id-like (unique per row)"))
                continue
            categorical.append(c)
    for c, why in dropped:
        log.info(f"Auto-dropping column '{c}': {why}")
    return {"numeric": numeric, "categorical": categorical, "text": text_cols, "date": date_cols,
            "dropped": [c for c, _ in dropped]}


def build_schema(df: pd.DataFrame, cols: dict) -> dict:
    """Per-feature info used by the app to auto-generate input widgets."""
    schema = {}
    for c in cols["numeric"]:
        s = df[c].dropna()
        is_int = pd.api.types.is_integer_dtype(df[c]) or (len(s) and np.allclose(s % 1, 0))
        schema[c] = {"kind": "numeric", "min": float(s.min()), "max": float(s.max()),
                     "median": float(s.median()), "is_int": bool(is_int)}
    for c in cols["categorical"]:
        vc = df[c].astype(str).value_counts()
        schema[c] = {"kind": "categorical", "options": vc.index[:200].tolist(), "mode": vc.index[0]}
    for c in cols["text"]:
        schema[c] = {"kind": "text", "example": str(df[c].dropna().iloc[0]) if df[c].notna().any() else ""}
    for c in cols["date"]:
        s = pd.to_datetime(df[c], errors="coerce").dropna()
        schema[c] = {"kind": "date", "min": str(s.min().date()) if len(s) else None,
                     "max": str(s.max().date()) if len(s) else None}
    return schema


# ----------------------------------------------------------------- splitting
def holdout_split(X, y, cfg: Cfg, task: str):
    s = cfg.split
    if s.get("time_column"):
        n = int(len(X) * (1 - s.holdout_size))
        log.info("Temporal holdout: last %.0f%% of rows" % (s.holdout_size * 100))
        return X.iloc[:n], X.iloc[n:], y.iloc[:n], y.iloc[n:]
    if s.get("group_column"):
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=1, test_size=s.holdout_size, random_state=s.random_state)
        groups = X[s.group_column] if s.group_column in X else None
        tr, te = next(gss.split(X, y, groups))
        return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    strat = y if (task == "classification" and s.get("stratify", True) and y.value_counts().min() >= 2) else None
    return train_test_split(X, y, test_size=s.holdout_size, random_state=s.random_state, stratify=strat)


def get_cv(cfg: Cfg, task: str):
    s = cfg.split
    if s.get("time_column"):
        return TimeSeriesSplit(n_splits=s.cv_folds)
    if s.get("group_column"):
        return GroupKFold(n_splits=s.cv_folds)
    if task == "classification" and s.get("stratify", True):
        return StratifiedKFold(n_splits=s.cv_folds, shuffle=True, random_state=s.random_state)
    return KFold(n_splits=s.cv_folds, shuffle=True, random_state=s.random_state)
