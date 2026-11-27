"""Real-browser click-through of both MVPs (uses the installed Microsoft Edge via Playwright; no browser download).

Start the servers first (python run.py web / python run.py app), then:
    python scripts/browser_check.py [--web http://localhost:8080] [--app http://localhost:8501]
Clicks a preset, predicts, checks the result renders, uploads a batch CSV, opens the cases view, and saves screenshots
to reports/screenshots/. Any JavaScript console error or failed request fails the check.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "reports" / "screenshots"


def check_web(page, url, csv):
    errors = []
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("response", lambda r: errors.append(f"HTTP {r.status} {r.url}") if r.status >= 400 else None)
    page.goto(url)
    page.wait_for_load_state("networkidle")
    assert page.locator("#model-status-pill").inner_text().strip() == "LIVE", "model not live in web UI"
    n_fields = page.locator("#dynamic-fields .field").count()
    presets = page.locator("#preset-row button")
    assert n_fields > 0 and presets.count() > 0, f"form not rendered (fields={n_fields}, presets={presets.count()})"
    presets.nth(presets.count() - 1).click()
    t0 = time.time()
    page.locator("#predict-form button[type=submit]").click()
    page.wait_for_selector("#result-panel >> text=Recommended Action", timeout=60000)  # the real result card
    first_ms = (time.time() - t0) * 1000
    page.locator("#predict-form button[type=submit]").click()
    t1 = time.time()
    page.wait_for_function("document.querySelector('#result-panel').innerText.includes('Case #')", timeout=60000)
    errors.append(f"INFO first prediction {first_ms:.0f} ms (incl. SHAP warm-up)") if first_ms > 5000 else None
    page.screenshot(path=str(SHOTS / "web_predict.png"), full_page=True)
    # batch upload
    page.locator(".nav-btn[data-view=batch]").click()
    page.set_input_files("input[type=file]#batch-file" if page.locator("#batch-file").count() else "input[type=file]", str(csv))
    btn = page.locator("#view-batch button")
    if btn.count():
        btn.first.click()
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(800)
    page.screenshot(path=str(SHOTS / "web_batch.png"), full_page=True)
    # cases + audit views
    for view in ("cases", "audit"):
        loc = page.locator(f".nav-btn[data-view={view}]")
        if loc.count():
            loc.click()
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(500)
            page.screenshot(path=str(SHOTS / f"web_{view}.png"), full_page=True)
    return n_fields, errors


def check_streamlit(page, url):
    errors = []
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.goto(url)
    page.wait_for_selector("text=Single prediction", timeout=60000)
    nums = page.locator("input[type=number]")
    shown = [nums.nth(i).input_value() for i in range(min(nums.count(), 5))]
    if shown and all(v in ("0", "0.00", "") for v in shown):
        errors.append(f"number inputs show zeros in the browser: {shown}")
    page.get_by_role("button", name=page.locator("button").filter(has_text="case").first.inner_text()).click()         if page.locator("button").filter(has_text="case").count() else None
    page.wait_for_timeout(1500)
    after = [nums.nth(i).input_value() for i in range(min(nums.count(), 5))]
    print(f"  streamlit number inputs: default={shown} after preset={after}")
    page.get_by_role("button", name="Predict", exact=True).click()
    page.wait_for_selector("text=Prediction:", timeout=60000)
    page.wait_for_timeout(1500)
    exc = page.locator("[data-testid=stException]").count()
    if exc:
        errors.append(f"{exc} Streamlit exception box(es) on the page")
    page.screenshot(path=str(SHOTS / "streamlit_predict.png"), full_page=True)
    return errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", default="http://localhost:8080")
    ap.add_argument("--app", default="http://localhost:8501")
    ap.add_argument("--csv", default=str(ROOT / "data" / "demo_clf_test.csv"))
    a = ap.parse_args()
    SHOTS.mkdir(parents=True, exist_ok=True)
    failed = False
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        for name, fn in (("WEB", lambda pg: check_web(pg, a.web, a.csv)), ("STREAMLIT", lambda pg: check_streamlit(pg, a.app))):
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            try:
                res = fn(page)
                errs = res[1] if isinstance(res, tuple) else res
                errs = [e for e in errs if "favicon" not in e]
                print(f"{name}: {'OK' if not errs else 'ERRORS'} {res[0] if isinstance(res, tuple) else ''} "
                      f"{errs[:5] if errs else ''}")
                failed |= bool(errs)
            except Exception as e:
                failed = True
                page.screenshot(path=str(SHOTS / f"{name.lower()}_FAILED.png"), full_page=True)
                print(f"{name}: FAILED {type(e).__name__}: {e}")
        browser.close()
    print(f"screenshots -> {SHOTS}")
    sys.exit(1 if failed else 0)
