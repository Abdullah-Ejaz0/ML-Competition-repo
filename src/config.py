"""Config loading + small shared helpers."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("mvp")


class Cfg(dict):
    """dict with attribute access (cfg.data.target)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v

    def __setattr__(self, k, v):
        self[k] = v


DEFAULTS = ROOT / "configs" / "defaults.yaml"


def _merge(base: dict, over: dict) -> dict:
    """Deep-merge `over` onto `base`. A key deleted (or left empty) in config.yaml keeps its default."""
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            out[k] = _merge(base[k], v)
        elif v is None and isinstance(base.get(k), dict):
            continue  # e.g. "app:" left empty -> keep default section
        else:
            out[k] = v
    return out


def load_config(path: str | Path = None) -> Cfg:
    path = Path(path or os.environ.get("MVP_CONFIG", ROOT / "config.yaml"))
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    base = {}
    if DEFAULTS.exists():
        with open(DEFAULTS, "r", encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}
    cfg = Cfg(_merge(base, user))
    for key in ("artifacts", "reports"):
        p = ROOT / cfg["paths"][key]
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(p)
    return cfg


def resolve(p: str | Path | None) -> Path | None:
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


@contextmanager
def timer(name: str):
    t0 = time.time()
    log.info(f">> {name} ...")
    yield
    log.info(f"OK {name} done in {time.time() - t0:.1f}s")
