"""Wipe generated artifacts before the real competition run:  python run.py reset

Deletes: artifacts/ (models, metrics, logs, prediction DBs), reports/, submissions/, submission.csv, REPORT.md,
catboost_info/. Keeps: data/, configs/, all code.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def reset():
    removed = []
    for d in ("artifacts", "reports", "submissions", "catboost_info"):
        p = ROOT / d
        if p.exists():
            shutil.rmtree(p)
            removed.append(d + "/")
    for f in ("submission.csv", "REPORT.md"):
        p = ROOT / f
        if p.exists():
            p.unlink()
            removed.append(f)
    print(f"[reset] removed: {', '.join(removed) or 'nothing'}")


if __name__ == "__main__":
    reset()
