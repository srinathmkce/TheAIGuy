"""Record a demo video of the running app (needs MLflow :5001 and the API :8010 up).

    uv run python scripts/record_demo.py [handle]

Writes docs/demo/career_pilot_demo.webm. Each chat turn makes real LLM calls (a few cents).
"""
import shutil
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

APP, MLFLOW = "http://localhost:8010", "http://localhost:5001"
OUT = Path(__file__).resolve().parents[1] / "docs" / "demo"
HANDLE = sys.argv[1] if len(sys.argv) > 1 else f"demo-{int(time.time()) % 10000}"
TURNS = [
    "I know python, pandas and SQL. I want to become a machine learning engineer.",
    "What does an ML engineer do, and what do they earn according to the survey?",
    "How many survey respondents use Python?",
    "Build me a 6 week study plan and save it to my tracker.",
]


def wait_done(page, timeout=180_000):
    page.wait_for_selector("form button:has-text('…')", timeout=15_000)
    page.wait_for_selector("form button:has-text('Send')", timeout=timeout)
    time.sleep(2.5)


with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(OUT / "tmp"),
                        record_video_size={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.goto(APP)
    time.sleep(2)
    page.fill("input[placeholder='e.g. maya-dev']", HANDLE)
    time.sleep(1)
    page.click("button:has-text('Start')")
    time.sleep(2)
    for q in TURNS:
        page.click("textarea[placeholder^='Ask a question']")
        page.type("textarea[placeholder^='Ask a question']", q, delay=35)
        time.sleep(0.8)
        page.keyboard.press("Enter")
        wait_done(page)
        page.mouse.wheel(0, 2000)
        time.sleep(2)
    cite = page.locator("button.cite").first
    if cite.count():
        cite.click()
        time.sleep(3)
    for tab in ("🎯", "🗂"):
        pill = page.locator(f"button.pill:has-text('{tab}')")
        if pill.count():
            pill.click()
            time.sleep(4)
    page.goto(f"{MLFLOW}/#/experiments")
    time.sleep(4)
    page.screenshot(path=str(OUT / "mlflow_experiments.png"))
    links = page.locator("a[href*='experiments/']")
    if links.count():
        links.first.click()
        time.sleep(5)
    time.sleep(3)
    video = page.video
    ctx.close()
    b.close()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.move(video.path(), OUT / "career_pilot_demo.webm")
    shutil.rmtree(OUT / "tmp", ignore_errors=True)
    print("saved", OUT / "career_pilot_demo.webm", "handle", HANDLE)
