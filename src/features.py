"""Preprocessing + feature engineering.

EDIT `custom_features` on competition day for domain features. It runs inside the saved
pipeline, so the app / API / batch prediction get the same features automatically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler,
                                   TargetEncoder)

from .config import Cfg


# ===================================================================== EDIT ME
def custom_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain feature engineering. Must work on a single row AND on a full dataframe,
    and must NOT use the target column. Examples (uncomment / adapt):

        df["bmi"] = df["weight"] / (df["height"] / 100) ** 2
        df["income_per_member"] = df["income"] / df["family_size"].clip(lower=1)
        df["is_weekend"] = pd.to_datetime(df["date"]).dt.dayofweek >= 5
        df["text_len"] = df["review"].astype(str).str.len()
        df["log_amount"] = np.log1p(df["amount"].clip(lower=0))
    """
    df = df.copy()
    # ---- add features below ----

    return df
# =============================================================================


def to_str(X):
    """Cast categoricals to str so mixed types / NaN behave consistently (picklable)."""
    X = pd.DataFrame(X).copy()
    for c in X.columns:
        X[c] = X[c].astype(object).where(X[c].notna(), "__missing__").astype(str)
    return X


class DateExpander(BaseEstimator, TransformerMixin):
    """datetime column -> year, month, day, dayofweek, dayofyear, hour, is_weekend, days_since_min."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = list(X.columns)
        self.min_ = {c: pd.to_datetime(X[c], errors="coerce").min() for c in self.cols_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {}
        for c in self.cols_:
            d = pd.to_datetime(X[c], errors="coerce")
            out[f"{c}_year"] = d.dt.year
            out[f"{c}_month"] = d.dt.month
            out[f"{c}_day"] = d.dt.day
            out[f"{c}_dow"] = d.dt.dayofweek
            out[f"{c}_doy"] = d.dt.dayofyear
            out[f"{c}_hour"] = d.dt.hour
            out[f"{c}_is_weekend"] = (d.dt.dayofweek >= 5).astype(float)
            out[f"{c}_days"] = (d - self.min_[c]).dt.days
            # cyclical encodings so Dec~Jan and Sun~Mon are close
            out[f"{c}_month_sin"] = np.sin(2 * np.pi * d.dt.month / 12)
            out[f"{c}_month_cos"] = np.cos(2 * np.pi * d.dt.month / 12)
            out[f"{c}_dow_sin"] = np.sin(2 * np.pi * d.dt.dayofweek / 7)
            out[f"{c}_dow_cos"] = np.cos(2 * np.pi * d.dt.dayofweek / 7)
        return pd.DataFrame(out, index=X.index).astype(float)

    def get_feature_names_out(self, input_features=None):
        sfx = ["year", "month", "day", "dow", "doy", "hour", "is_weekend", "days",
               "month_sin", "month_cos", "dow_sin", "dow_cos"]
        return np.array([f"{c}_{s}" for c in self.cols_ for s in sfx])


class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


def build_preprocessor(cols: dict, cfg: Cfg, task: str, df: pd.DataFrame) -> ColumnTransformer:
    p = cfg.preprocessing
    transformers = []

    if cols["numeric"]:
        steps = [("impute", SimpleImputer(strategy=p.get("numeric_imputer", "median"), add_indicator=True))]
        if p.get("clip_outliers"):
            steps.append(("clip", Winsorizer()))
        if p.get("scale_numeric", True):
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), cols["numeric"]))

    max_card = p.get("max_onehot_cardinality", 20)
    low = [c for c in cols["categorical"] if df[c].nunique() <= max_card]
    high = [c for c in cols["categorical"] if df[c].nunique() > max_card]
    if low:
        transformers.append(("cat", Pipeline([
            ("str", FunctionTransformer(to_str, feature_names_out="one-to-one")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False)),
        ]), low))
    if high:
        target_type = "continuous" if task == "regression" else "auto"
        transformers.append(("cat_high", Pipeline([
            ("str", FunctionTransformer(to_str, feature_names_out="one-to-one")),
            ("te", TargetEncoder(target_type=target_type, random_state=cfg.split.random_state)),
        ]), high))
    for c in cols["text"]:
        transformers.append((f"txt_{c}", Pipeline([
            ("fill", FunctionTransformer(_fill_text)),
            ("tfidf", TfidfVectorizer(max_features=p.get("tfidf_max_features", 5000), ngram_range=(1, 2),
                                      sublinear_tf=True, min_df=2)),
        ]), c))  # NOTE: single column name (not list) -> 1D input for the vectorizer
    if p.get("add_missing_count", True) and (cols["numeric"] or cols["categorical"]):
        transformers.append(("n_missing", FunctionTransformer(_n_missing, feature_names_out=_n_missing_name),
                             cols["numeric"] + cols["categorical"]))
    if cols["date"]:
        transformers.append(("date", Pipeline([
            ("expand", DateExpander()),
            ("impute", SimpleImputer(strategy="median")),
        ]), cols["date"]))

    sparse = 0.3 if cols["text"] else 0.0
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=sparse, verbose_feature_names_out=True)


def _n_missing(X):
    return pd.DataFrame(X).isna().sum(axis=1).to_numpy(dtype=float).reshape(-1, 1)


def _n_missing_name(transformer, input_features):
    return np.array(["n_missing"])


def _fill_text(x):
    return pd.Series(np.asarray(x).ravel()).fillna("").astype(str).values


def feature_names(pre: ColumnTransformer) -> list[str]:
    try:
        return [str(n) for n in pre.get_feature_names_out()]
    except Exception:
        return []
