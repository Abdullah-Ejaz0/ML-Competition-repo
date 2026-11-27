"""Tiny SQLite prediction log -> 'History' tab in the app (shows the model inside a real workflow)."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

from .config import ROOT

DB = ROOT / "artifacts" / "predictions.db"


def _conn(db: Path = DB):
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db)
    c.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, source TEXT, inputs TEXT,
        prediction TEXT, confidence REAL, risk TEXT, status TEXT DEFAULT 'new', note TEXT DEFAULT '')""")
    return c


def log_prediction(inputs: dict, prediction, confidence=None, risk=None, source="form"):
    with _conn() as c:
        c.execute("INSERT INTO predictions (ts, source, inputs, prediction, confidence, risk) VALUES (?,?,?,?,?,?)",
                  (time.strftime("%Y-%m-%d %H:%M:%S"), source, json.dumps(inputs, default=str), str(prediction),
                   None if confidence is None else float(confidence), risk))


def load_history(limit=1000) -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql_query(f"SELECT * FROM predictions ORDER BY id DESC LIMIT {int(limit)}", c)


def update_status(row_id: int, status: str, note: str = ""):
    with _conn() as c:
        c.execute("UPDATE predictions SET status=?, note=? WHERE id=?", (status, note, int(row_id)))


def clear_history():
    with _conn() as c:
        c.execute("DELETE FROM predictions")
