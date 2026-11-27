---
description: Tailor the Streamlit MVP to the problem statement and verify it runs.
---
Problem / domain: $ARGUMENTS

1. In `app/streamlit_app.py` set `FIELD_LABELS` (friendly names), `CLASS_MESSAGES`, and write a domain-specific `recommend_action()`.
2. Set `app.positive_class` and the risk thresholds in `config.yaml` (display only; they never change the model).
3. Run `python -m pytest tests/test_app.py -q` (headless app check). Tell the user to launch with `python run.py app`.
