"""Record the MLflow traces view (second clip of the demo). Run after record_demo.py."""
import shutil, time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "demo"
with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(OUT / "tmp2"),
                        record_video_size={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.goto("http://localhost:5001/#/experiments/1/traces")
    page.wait_for_selector("text=machine learning", timeout=60_000)
    time.sleep(6)
    for sel in ("button:has-text('Got it')", "[aria-label='Close'], button:near(:text('MLflow Assistant')):has(svg) >> nth=-1"):
        try:
            page.locator(sel).first.click(timeout=3000)
        except Exception:
            pass
    time.sleep(2)
    try:
        page.locator("text=study plan").first.click(timeout=8000)
        time.sleep(8)
    except Exception as e:
        print("row click skipped:", str(e)[:80])
    time.sleep(3)
    page.screenshot(path=str(OUT / "mlflow_traces.png"))
    v = page.video
    ctx.close(); b.close()
    shutil.move(v.path(), OUT / "mlflow_clip.webm")
    shutil.rmtree(OUT / "tmp2", ignore_errors=True)
