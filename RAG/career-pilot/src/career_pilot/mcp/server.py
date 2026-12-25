"""career-tracker MCP server (FastMCP): a student's saved roadmaps, job applications and mock interviews.

streamable HTTP: python -m career_pilot.mcp.server --http 8766
Every tool takes `user_id` and only ever touches that user's rows (the app injects it server-side, the model cannot choose it).
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from ..config import get_settings

mcp = FastMCP("career-tracker", host="127.0.0.1", port=8766)
STATUSES = {"wishlist", "applied", "interview", "offer", "rejected"}


def _db() -> sqlite3.Connection:
    p: Path = get_settings().storage_dir / "tracker.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS roadmaps (id INTEGER PRIMARY KEY, user_id TEXT, role TEXT, summary TEXT, plan_json TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS applications (id INTEGER PRIMARY KEY, user_id TEXT, company TEXT, job_title TEXT, status TEXT, notes TEXT, updated REAL);
        CREATE TABLE IF NOT EXISTS mock_interviews (id INTEGER PRIMARY KEY, user_id TEXT, topic TEXT, when_text TEXT, created REAL);
    """)
    return con


@mcp.tool()
def save_roadmap(user_id: str, role: str, summary: str, plan_json: str) -> dict:
    """Save a study roadmap for the user. plan_json is the roadmap as JSON text."""
    try:
        json.loads(plan_json)
    except ValueError:
        return {"error": "plan_json must be valid JSON"}
    con = _db()
    cur = con.execute("INSERT INTO roadmaps (user_id, role, summary, plan_json, created) VALUES (?,?,?,?,?)",
                      (user_id, role[:80], summary[:500], plan_json[:20000], time.time()))
    con.commit()
    return {"roadmap_id": cur.lastrowid, "role": role, "saved": True}


@mcp.tool()
def log_application(user_id: str, company: str, job_title: str, status: str = "applied", notes: str = "") -> dict:
    """Record or update a job application. status: wishlist | applied | interview | offer | rejected."""
    status = status.lower()
    if status not in STATUSES:
        return {"error": f"status must be one of {sorted(STATUSES)}"}
    con = _db()
    row = con.execute("SELECT id FROM applications WHERE user_id=? AND lower(company)=lower(?) AND lower(job_title)=lower(?)",
                      (user_id, company, job_title)).fetchone()
    if row:
        con.execute("UPDATE applications SET status=?, notes=?, updated=? WHERE id=?", (status, notes[:300], time.time(), row[0]))
        aid = row[0]
    else:
        aid = con.execute("INSERT INTO applications (user_id, company, job_title, status, notes, updated) VALUES (?,?,?,?,?,?)",
                          (user_id, company[:80], job_title[:80], status, notes[:300], time.time())).lastrowid
    con.commit()
    return {"application_id": aid, "company": company, "job_title": job_title, "status": status}


@mcp.tool()
def schedule_mock_interview(user_id: str, topic: str, when: str) -> dict:
    """Book a mock interview slot (free-text date/time, e.g. '2026-01-12 18:00')."""
    con = _db()
    cur = con.execute("INSERT INTO mock_interviews (user_id, topic, when_text, created) VALUES (?,?,?,?)",
                      (user_id, topic[:120], when[:60], time.time()))
    con.commit()
    return {"booking_id": cur.lastrowid, "topic": topic, "when": when}


@mcp.tool()
def list_progress(user_id: str) -> dict:
    """The user's saved roadmaps, applications and booked mock interviews (latest first)."""
    con = _db()
    q = lambda sql: [dict(zip([d[0] for d in c.description], r)) for c in [con.execute(sql, (user_id,))] for r in c.fetchall()]
    return {"roadmaps": q("SELECT id, role, summary FROM roadmaps WHERE user_id=? ORDER BY created DESC LIMIT 10"),
            "applications": q("SELECT id, company, job_title, status, notes FROM applications WHERE user_id=? ORDER BY updated DESC LIMIT 30"),
            "mock_interviews": q("SELECT id, topic, when_text AS \"when\" FROM mock_interviews WHERE user_id=? ORDER BY created DESC LIMIT 10")}


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.settings.port = int(sys.argv[sys.argv.index("--http") + 1])
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
