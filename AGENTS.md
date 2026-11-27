# AGENTS.md

Any coding agent working in this repo: read [CLAUDE.md](./CLAUDE.md) (or [GEMINI.md](./GEMINI.md)) first.
It holds the competition rules, the hardware limits, the repo layout and the step-by-step workflow.

Quick commands:

```powershell
python run.py eda          # EDA + leakage + drift
python run.py fast         # quick model (first MVP within the hour)
python run.py train        # full ladder + Optuna + OOF-weighted ensemble + reports
python run.py predict      # audited, versioned submission
python run.py app          # Streamlit MVP  :8501
python run.py web          # SaaS web MVP   :8080 (/docs)
python run.py api          # REST API       :8000 (/docs)
python run.py report       # REPORT.md
python -m pytest tests -q  # verify everything
```
