"""Acme HR/IT ticketing MCP server (FastMCP).

stdio (default, used by the app):   python -m agentic_rag.mcp.server
streamable HTTP (for the registry): python -m agentic_rag.mcp.server --http 8765
"""
from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from ..config import get_settings

mcp = FastMCP("acme-hr-tickets", host="127.0.0.1", port=8765)


def _db() -> sqlite3.Connection:
    p: Path = get_settings().storage_dir / "tickets.db"
    con = sqlite3.connect(p)
    con.execute("""CREATE TABLE IF NOT EXISTS tickets (id TEXT PRIMARY KEY, user_id TEXT, category TEXT,
        priority TEXT, summary TEXT, description TEXT, status TEXT, created REAL)""")
    return con


@mcp.tool()
def create_ticket(user_id: str, category: str, summary: str, description: str, priority: str = "P3") -> dict:
    """Create a helpdesk ticket. category: IT | HR | FINANCE. priority: P1 (critical) .. P4 (low)."""
    category, priority = category.upper(), priority.upper()
    if category not in {"IT", "HR", "FINANCE"} or priority not in {"P1", "P2", "P3", "P4"}:
        return {"error": "category must be IT|HR|FINANCE and priority P1..P4"}
    con = _db()
    n = con.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1001
    tid = f"{category}-{n}"
    con.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?)",
                (tid, user_id, category, priority, summary, description, "open", time.time()))
    con.commit()
    return {"ticket_id": tid, "status": "open", "priority": priority}


@mcp.tool()
def get_ticket_status(user_id: str, ticket_id: str) -> dict:
    """Return the status of one of the user's own tickets."""
    row = _db().execute("SELECT id, category, priority, summary, status FROM tickets WHERE id=? AND user_id=?",
                        (ticket_id, user_id)).fetchone()
    if not row:
        return {"error": "ticket not found for this user"}
    return dict(zip(["ticket_id", "category", "priority", "summary", "status"], row))


@mcp.tool()
def list_my_tickets(user_id: str) -> list[dict]:
    """List the user's open and closed tickets (most recent first)."""
    rows = _db().execute("SELECT id, category, priority, summary, status FROM tickets WHERE user_id=? "
                         "ORDER BY created DESC LIMIT 20", (user_id,)).fetchall()
    return [dict(zip(["ticket_id", "category", "priority", "summary", "status"], r)) for r in rows]


if __name__ == "__main__":
    if "--http" in sys.argv:
        mcp.settings.port = int(sys.argv[sys.argv.index("--http") + 1])
        mcp.run(transport="streamable-http")
    else:
        mcp.run()
