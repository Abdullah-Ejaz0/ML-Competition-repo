"""Lightweight SQLite persistence for predictions, alerts, workflow actions, and analytics.

Zero external DB server required — works 100% locally & offline during live judge demos.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import ROOT as ROOT_DIR

DB_PATH = ROOT_DIR / "artifacts" / "app_state.db"


class AppDatabase:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    prediction_label TEXT NOT NULL,
                    score REAL,
                    risk_tier TEXT NOT NULL,
                    top_drivers_json TEXT,
                    recommended_action TEXT,
                    workflow_status TEXT DEFAULT 'Pending Review',
                    operator_note TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prediction_id INTEGER,
                    channel TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    message TEXT NOT NULL,
                    delivery_status TEXT NOT NULL,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                );
                """
            )

    def save_prediction(
        self,
        modality: str,
        model_name: str,
        input_payload: Dict[str, Any],
        prediction_label: str,
        score: Optional[float],
        risk_tier: str,
        top_drivers: Optional[List[Dict[str, Any]]] = None,
        recommended_action: str = "",
    ) -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, modality, model_name, input_json, prediction_label,
                    score, risk_tier, top_drivers_json, recommended_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    modality,
                    model_name,
                    json.dumps(input_payload, default=str),
                    str(prediction_label),
                    float(score) if score is not None else None,
                    risk_tier,
                    json.dumps(top_drivers or [], default=str),
                    recommended_action,
                ),
            )
            return int(cur.lastrowid)

    def list_predictions(self, limit: int = 50, risk_tier: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if risk_tier and risk_tier != "ALL":
                rows = conn.execute(
                    "SELECT * FROM predictions WHERE risk_tier = ? ORDER BY id DESC LIMIT ?",
                    (risk_tier, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["inputs"] = json.loads(d.pop("input_json") or "{}")
            d["top_drivers"] = json.loads(d.pop("top_drivers_json") or "[]")
            out.append(d)
        return out

    def get_prediction(self, pred_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["inputs"] = json.loads(d.pop("input_json") or "{}")
        d["top_drivers"] = json.loads(d.pop("top_drivers_json") or "[]")
        return d

    def update_workflow_status(self, pred_id: int, status: str, note: str = "") -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE predictions SET workflow_status = ?, operator_note = ? WHERE id = ?",
                (status, note, pred_id),
            )
            return cur.rowcount > 0

    def log_notification(
        self,
        prediction_id: Optional[int],
        channel: str,
        recipient: str,
        subject: str,
        message: str,
        delivery_status: str,
    ) -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO notifications (
                    created_at, prediction_id, channel, recipient, subject, message, delivery_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now, prediction_id, channel, recipient, subject, message, delivery_status),
            )
            return int(cur.lastrowid)

    def list_notifications(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notifications ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            high = conn.execute("SELECT COUNT(*) FROM predictions WHERE risk_tier = 'HIGH'").fetchone()[0]
            medium = conn.execute("SELECT COUNT(*) FROM predictions WHERE risk_tier = 'MEDIUM'").fetchone()[0]
            low = conn.execute("SELECT COUNT(*) FROM predictions WHERE risk_tier = 'LOW'").fetchone()[0]
            resolved = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE workflow_status = 'Action Taken'"
            ).fetchone()[0]
            alerts = conn.execute("SELECT COUNT(*) FROM notifications").fetchone()[0]
        return {
            "total_predictions": int(total),
            "high_risk": int(high),
            "medium_risk": int(medium),
            "low_risk": int(low),
            "resolved_cases": int(resolved),
            "alerts_sent": int(alerts),
        }
