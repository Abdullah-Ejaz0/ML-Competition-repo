"""Generate demo datasets + configs to rehearse the full pipeline before the competition.

python run.py demo clf   -> data/demo_clf_train.csv, data/demo_clf_test.csv, configs/demo_clf.yaml
python run.py demo reg   -> regression (house-price style)
python run.py demo text  -> text classification (sentiment style)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _clf(n=3000, rs=0):
    r = np.random.default_rng(rs)
    df = pd.DataFrame({
        "customer_id": np.arange(n),
        "age": r.integers(18, 80, n),
        "income": r.lognormal(10.5, 0.5, n).round(0),
        "tenure_months": r.integers(0, 120, n),
        "num_products": r.integers(1, 5, n),
        "city": r.choice(["Lahore", "Karachi", "Islamabad", "Multan", "Peshawar"], n),
        "plan": r.choice(["basic", "standard", "premium"], n, p=[0.5, 0.3, 0.2]),
        "signup_date": pd.to_datetime("2022-01-01") + pd.to_timedelta(r.integers(0, 1000, n), unit="D"),
        "support_calls": r.poisson(1.5, n),
    })
    df.loc[r.random(n) < 0.08, "income"] = np.nan
    df.loc[r.random(n) < 0.05, "city"] = np.nan
    logit = (-1.2 + 0.6 * df.support_calls - 0.02 * df.tenure_months + 0.8 * (df.plan == "basic")
             - 0.3 * df.num_products + 0.01 * (df.age - 40) + r.normal(0, 0.7, n))
    df["churn"] = np.where(1 / (1 + np.exp(-logit)) > 0.5, "yes", "no")
    return df, {"target": "churn", "id_column": "customer_id", "date_columns": ["signup_date"]}


def _reg(n=3000, rs=0):
    r = np.random.default_rng(rs)
    df = pd.DataFrame({
        "id": np.arange(n),
        "area_sqft": r.normal(1800, 600, n).clip(400),
        "bedrooms": r.integers(1, 7, n),
        "bathrooms": r.integers(1, 5, n),
        "age_years": r.integers(0, 60, n),
        "location": r.choice(["DHA", "Gulberg", "Johar Town", "Model Town", "Bahria"], n),
        "has_garage": r.choice([True, False], n),
    })
    loc = df.location.map({"DHA": 1.6, "Gulberg": 1.4, "Johar Town": 1.0, "Model Town": 1.2, "Bahria": 1.1})
    df["price"] = (50 * df.area_sqft * loc + 8000 * df.bedrooms - 900 * df.age_years
                   + 15000 * df.has_garage + r.normal(0, 15000, n)).clip(10000).round(0)
    df.loc[r.random(n) < 0.05, "age_years"] = np.nan
    return df, {"target": "price", "id_column": "id"}


def _text(n=2000, rs=0):
    r = np.random.default_rng(rs)
    pos = ["great", "excellent", "love", "amazing", "fast delivery", "recommend", "perfect", "happy"]
    neg = ["terrible", "broken", "hate", "slow", "refund", "worst", "disappointed", "late"]
    neu = ["product", "order", "item", "the", "was", "package", "seller", "it"]
    rows = []
    for i in range(n):
        y = r.choice(["positive", "negative"])
        words = list(r.choice(neu, 6)) + list(r.choice(pos if y == "positive" else neg, 2)) + \
            list(r.choice(neg if y == "positive" else pos, int(r.random() < 0.2)))
        r.shuffle(words)
        rows.append({"id": i, "review": " ".join(words), "rating_count": int(r.integers(0, 500)), "sentiment": y})
    return pd.DataFrame(rows), {"target": "sentiment", "id_column": "id", "text_columns": ["review"]}


def make(kind="clf"):
    df, d = {"clf": _clf, "reg": _reg, "text": _text}[kind]()
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    test = df.sample(frac=0.15, random_state=1)
    train = df.drop(test.index)
    tr_p, te_p = data_dir / f"demo_{kind}_train.csv", data_dir / f"demo_{kind}_test.csv"
    train.to_csv(tr_p, index=False)
    test.drop(columns=[d["target"]]).to_csv(te_p, index=False)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["project"]["name"] = f"Demo ({kind})"
    cfg["project"]["problem_statement"] = {"clf": "Predict whether a telecom customer will churn.",
                                           "reg": "Predict house prices in Lahore.",
                                           "text": "Classify product review sentiment."}[kind]
    cfg["data"].update({"train_path": f"data/demo_{kind}_train.csv", "test_path": f"data/demo_{kind}_test.csv",
                        "date_columns": [], "text_columns": []})
    cfg["data"].update(d)
    cfg["models"]["n_trials"] = 15
    cfg["models"]["tuning_timeout_sec"] = 120
    (ROOT / "configs").mkdir(exist_ok=True)
    out = ROOT / "configs" / f"demo_{kind}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Created {tr_p.name}, {te_p.name} and {out.relative_to(ROOT)}\n"
          f"Next:  python run.py all --config {out.relative_to(ROOT)}")


if __name__ == "__main__":
    import sys
    make(sys.argv[1] if len(sys.argv) > 1 else "clf")
