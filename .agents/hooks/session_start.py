"""Claude Code SessionStart hook: injects live competition status into the session context."""
import json
import sys
from pathlib import Path


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {}
    root = Path(payload.get("cwd") or Path(__file__).resolve().parents[2])
    art = root / "artifacts"

    data_dir = root / "data"
    data_files = [f.name for f in data_dir.iterdir() if f.is_file() and not f.name.startswith((".", "demo_"))] \
        if data_dir.exists() else []

    target = "?"
    try:
        import yaml
        cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        target = f"{cfg['data'].get('target')} | metric={cfg['task'].get('metric')} | train={cfg['data'].get('train_path')}"
    except Exception:
        pass

    model = "NONE"
    m = art / "metrics.json"
    if m.exists():
        try:
            d = json.loads(m.read_text(encoding="utf-8"))
            model = (f"{d.get('selected_model')} {d.get('metric')} CV={d.get('cv_mean', 0):.4f} "
                     f"holdout={d.get('holdout_score', 0):.4f} ({d.get('fit_diagnosis', '')})")
        except Exception:
            model = "READY"

    runs = 0
    if (art / "runs_log.json").exists():
        try:
            runs = len(json.loads((art / "runs_log.json").read_text(encoding="utf-8")))
        except Exception:
            pass
    subs = 0
    if (art / "submissions_log.csv").exists():
        subs = max(0, len([ln for ln in (art / "submissions_log.csv").read_text(encoding="utf-8").splitlines() if ln.strip()]) - 1)

    context = "\n".join([
        "[Technoverse 5.0 ML competition repo]",
        f"- Data files: {', '.join(data_files[:8]) or 'none yet (put the dataset in data/)'}",
        f"- Config: target={target}",
        f"- Model: {model} | training runs: {runs} | submissions: {subs} (ties favour fewer)",
        "- Commands: /eda /train /tune /mvp /audit-sub /pitch | CLI: python run.py eda|fast|train|predict|app|web|api|report",
        "- Rules: working end-to-end MVP required; no test leakage; OOF-only thresholds; report train vs CV vs holdout.",
    ])
    sys.stdout.write(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": context}}))


if __name__ == "__main__":
    main()
