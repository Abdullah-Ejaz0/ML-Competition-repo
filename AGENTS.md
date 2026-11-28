# AGENTS.md

Any coding agent working in this repo: read [CLAUDE.md](./CLAUDE.md) first. It describes the FEEDER-24 layout, the rules and what not to change.

```powershell
python run.py train        # train all models -> artifacts/feeder24/
python run.py predict      # submission_a/b/c.csv from data/test
python run.py app          # Streamlit control room :8503
python -m pytest tests -q  # verify
```
