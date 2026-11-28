"""FEEDER-24 command line.

  python run.py train                                   # train all models (about 9 min) -> artifacts/feeder24/
  python run.py train --fast                            # quick smoke-test training (about 1.5 min)
  python run.py predict [--test_dir data/test] [--output outputs]   # writes submission_a/b/c.csv
  python run.py web [--port 8080]                       # control-room website (runs automatically on new data)
  python run.py app [--port 8503]                       # Streamlit control-room app
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIASES = {"feeder-train": "train", "feeder-predict": "predict", "feeder-app": "app"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "predict", "app", "web", *ALIASES])
    ap.add_argument("--test_dir", default="data/test")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--port", default=None)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    cmd = ALIASES.get(a.cmd, a.cmd)

    if cmd == "train":
        from feeder24.pipeline import train
        train("data", fast=a.fast)
    elif cmd == "predict":
        from feeder24.pipeline import predict
        r = predict(a.test_dir, a.output, "data")
        print(f"wrote {a.output}/submission_a.csv, submission_b.csv, submission_c.csv in {r['runtime_sec']:.1f}s")
    elif cmd == "web":
        subprocess.run([sys.executable, "-m", "uvicorn", "feeder24.web.server:app", "--host", "0.0.0.0",
                        "--port", a.port or "8080"], cwd=ROOT, check=False)
    else:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "feeder_app.py"),
                        "--server.port", a.port or "8503"], check=False)


if __name__ == "__main__":
    main()
