"""One CLI for everything.

  python run.py eda                       # automatic EDA -> reports/eda_summary.md
  python run.py train                     # compare, tune, evaluate, save model + model card
  python run.py all                       # eda + train
  python run.py predict --input data/test.csv [--output submission.csv] [--proba]
  python run.py app                       # Streamlit MVP (http://localhost:8501)
  python run.py api                       # FastAPI (http://localhost:8000/docs)
  python run.py web                       # full-stack web MVP (http://localhost:8080, API docs at /docs)
  python run.py dlapp                     # Streamlit UI for image / detection / text / audio models
  python run.py doctor                    # hardware + library check with model-size recommendations
  python run.py demo [clf|reg|text]       # create a demo dataset + config to dry-run the whole thing
  python run.py fast                      # quick train (fewer models/trials) for a first working MVP
  python run.py report                    # rebuild REPORT.md (EDA + model card + architecture)
  python run.py feeder-train | feeder-predict [--test_dir X --output Y] | feeder-app   # FEEDER-24
  python run.py reset                     # wipe artifacts/reports/submissions before the real run

  Use a different config:  python run.py train --config configs/other.yaml
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eda", "train", "all", "predict", "app", "api", "web", "demo", "fast", "report", "reset", "dlapp", "doctor",
                                        "feeder-train", "feeder-predict", "feeder-app"])
    ap.add_argument("arg", nargs="?", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--proba", action="store_true")
    ap.add_argument("--port", default=None)
    ap.add_argument("--test_dir", default="data/test")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if a.config:
        os.environ["MVP_CONFIG"] = str(Path(a.config).resolve())

    if a.cmd == "feeder-train":
        from feeder24.pipeline import train
        train("data", fast=a.fast)
        return
    if a.cmd == "feeder-predict":
        from feeder24.pipeline import predict
        r = predict(a.test_dir, a.output or "outputs", "data")
        print(f"wrote {a.output or 'outputs'}/submission_[abc].csv in {r['runtime_sec']:.1f}s")
        return
    if a.cmd == "feeder-app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "feeder_app.py"),
                        "--server.port", a.port or "8503"], check=False)
        return
    if a.cmd == "demo":
        from scripts.make_demo_data import make
        make(a.arg or "clf")
        return
    if a.cmd == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
                        "--server.port", a.port or "8501"], check=False)
        return
    if a.cmd == "doctor":
        doctor()
        return
    if a.cmd == "dlapp":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dl_app.py"),
                        "--server.port", a.port or "8502"], check=False)
        return
    if a.cmd == "web":
        subprocess.run([sys.executable, "-m", "uvicorn", "mvp_web.server:app", "--host", "0.0.0.0",
                        "--port", a.port or "8080"], cwd=ROOT, check=False)
        return
    if a.cmd == "api":
        subprocess.run([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0",
                        "--port", a.port or "8000"], cwd=ROOT, check=False)
        return

    if a.cmd == "reset":
        from scripts.reset_workspace import reset
        reset()
        return
    from src.config import load_config
    cfg = load_config()
    if a.cmd == "report":
        from src.report import write_full_report
        print(f"Wrote {write_full_report(cfg)}")
        return
    if a.cmd in ("eda", "all"):
        from src.eda import run_eda
        run_eda(cfg)
    if a.cmd == "fast":
        cfg["models"]["candidates"] = ["dummy", "linear", "random_forest", "lightgbm"]
        cfg["models"]["tune_top_k"] = 1
        cfg["models"]["n_trials"] = 10
        cfg["models"]["ensemble"] = False
        cfg["split"]["cv_folds"] = 3
        cfg["models"]["time_budget_min"] = min(10, cfg["models"].get("time_budget_min") or 10)
    if a.cmd in ("train", "all", "fast"):
        from src.train import train
        train(cfg)
    if a.cmd == "predict":
        from src.predict import make_submission
        make_submission(cfg, input_path=a.input, output_path=a.output, with_proba=a.proba)


def doctor():
    import importlib.util
    import platform
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}")
    try:
        import psutil
        print(f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB, CPU cores: {psutil.cpu_count()}")
    except ImportError:
        pass
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            print(f"GPU: {gpu.name} ({gpu.total_memory / 1e9:.1f} GB VRAM), torch {torch.__version__}")
        else:
            print(f"GPU: none (torch {torch.__version__}, CPU only)")
    except ImportError:
        print("torch not installed")
    libs = ["sklearn", "lightgbm", "xgboost", "catboost", "optuna", "shap", "streamlit", "fastapi", "timm", "transformers",
            "sentence_transformers", "datasets", "ultralytics", "librosa", "onnxruntime", "fpdf"]
    missing = [l for l in libs if importlib.util.find_spec(l) is None]
    print("Libraries:", "all present" if not missing else f"MISSING {missing} -> pip install -r requirements.txt")
    vram = gpu.total_memory / 1e9 if gpu else 0
    print()
    print("Recommendations:")
    if vram >= 6:
        print("  vision : fine-tune convnext_tiny / vit_small / swin_tiny (bs 32), or embed with dinov2_base")
        print("  text   : fine-tune deberta_v3_small/base (bs 16, max_len 256); xlm_roberta_base for Urdu")
        print("  detect : yolo11s (or yolo11m / rtdetr_l if time allows)")
    elif vram > 0:
        print("  vision : efficientnet_b0 / convnext_nano fine-tune (bs 16), or embed with dinov2_small")
        print("  text   : distilbert / deberta_v3_small with --bs 8 --grad_accum 2")
        print("  detect : yolo11n / yolo11s")
    else:
        print("  vision : embed mode with dinov2_small (minutes on CPU); fine-tune only mobilenetv3 / efficientnet_b0")
        print("  text   : tfidf, then embed with minilm / e5_small; fine-tune transformers on Colab (notebooks/)")
        print("  detect : yolo11n with small imgsz (416) or train on Colab")
    print("  tabular: python run.py fast, then train (tuning_timeout_sec 300 on CPU, 600 with a fast CPU)")


if __name__ == "__main__":
    main()
