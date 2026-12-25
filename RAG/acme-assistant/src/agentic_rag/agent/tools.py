"""Agent tools. Built per request (closure over a RequestContext) so user scoping cannot be bypassed by the LLM."""
from __future__ import annotations

import datetime as dt
import sqlite3
import threading
from dataclasses import dataclass, field

import mlflow
from langchain_core.tools import tool
from mlflow.entities import SpanType

from ..config import get_settings
from ..rag import Citation, RagConfig, retrieve_docs, to_citation
from .skills import Skill


@dataclass
class RequestContext:
    user_id: str
    sources: list[Citation] = field(default_factory=list)   # numbered across all search calls of this turn
    mcp: dict = field(default_factory=dict)
    skills: dict[str, Skill] = field(default_factory=dict)
    rag_cfg: RagConfig = field(default_factory=lambda: RagConfig(hybrid=True, rerank=True, k=4, min_score=-5.0))
    skills_used: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)  # tools may run in parallel threads


def employee_query(user_id: str, sql: str, limit: int = 20) -> list[dict]:
    """Run a read-only SELECT against a view that only exposes the calling user's own row (row-level security)."""
    s = sql.strip().rstrip(";")
    if not s.lower().startswith("select") or ";" in s:
        raise ValueError("Only a single SELECT statement is allowed")
    con = sqlite3.connect(f"file:{get_settings().employee_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("CREATE TEMP VIEW my_employee AS SELECT e.*, m.name AS manager_name FROM employees e "
                "LEFT JOIN employees m ON m.employee_id = e.manager_id WHERE e.employee_id = ?".replace("?", repr(user_id)))
    allowed = {"my_employee"}

    def auth(action, a1, a2, db, src):
        if action == sqlite3.SQLITE_SELECT or action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and a1 in allowed | {"employees"}:
            return sqlite3.SQLITE_OK if (a1 in allowed or db == "temp" or src == "my_employee") else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    con.set_authorizer(auth)
    rows = con.execute(s).fetchmany(limit)
    return [dict(r) for r in rows]


def calculate_entitlement(hire_date: str, as_of: str | None = None) -> dict:
    hd = dt.date.fromisoformat(hire_date)
    today = dt.date.fromisoformat(as_of) if as_of else dt.date.today()
    years = (today - hd).days / 365.25
    return {"years_of_service": round(years, 1), "annual_entitlement_days": 27 if years >= 5 else 24,
            "rule": "HR-001: 24 days; 27 days with 5+ years of service"}


def build_tools(ctx: RequestContext) -> list:
    @tool
    def search_policies(query: str, department: str | None = None) -> str:
        """Search the Acme policy knowledge base (HR, IT, Finance, General). Returns numbered passages with source ids.
        Call several times with different queries for multi-part questions. department: HR | IT | Finance | General."""
        cfg = RagConfig(**{**ctx.rag_cfg.__dict__})
        docs = retrieve_docs(query, cfg)
        lines = []
        if department:  # soft hint: only narrow when it still leaves results
            narrowed = [d for d in docs if d.metadata.get("department", "").lower() == department.lower()]
            docs = narrowed or docs
        for d in docs:
            with ctx.lock:
                c = next((c for c in ctx.sources if c.chunk_id == d.metadata["chunk_id"]), None)
                if c is None:
                    c = to_citation(len(ctx.sources) + 1, d, d.metadata.get("score", 0.0))
                    ctx.sources.append(c)
            lines.append(f"[{c.n}] ({c.doc_id} – {c.title} › {c.section}; status={d.metadata.get('status')})\n{c.snippet}")
        return "\n\n".join(lines) or "No relevant policy passages found."

    @tool
    def query_employee_db(sql: str) -> str:
        """Query the current user's own HR record with a read-only SQL SELECT on the view my_employee
        (columns: employee_id, name, department, location, hire_date, level, manager_id, manager_name,
        leave_balance_days, sick_days_used). Only the user's own row is visible."""
        try:
            return str(employee_query(ctx.user_id, sql))
        except Exception as e:  # return errors to the LLM so it can fix the query
            return f"Error: {e}"

    @tool
    def calculate_leave_entitlement(hire_date: str) -> dict:
        """Compute annual vacation entitlement from a hire date (YYYY-MM-DD) using policy HR-001."""
        return calculate_entitlement(hire_date)

    @tool
    def load_skill(name: str) -> str:
        """Load the full instructions of a skill by name (see the skills list in the system prompt)."""
        sk = ctx.skills.get(name)
        if not sk:
            return f"Unknown skill. Available: {list(ctx.skills)}"
        ctx.skills_used.append(name)
        mlflow.update_current_trace(tags={"skills_used": ",".join(dict.fromkeys(ctx.skills_used))})
        return sk.body

    tools = [search_policies, query_employee_db, calculate_leave_entitlement, load_skill]

    if ctx.mcp:
        @tool
        async def create_ticket(category: str, summary: str, description: str, priority: str = "P3") -> str:
            """File a helpdesk ticket. category: IT | HR | FINANCE; priority: P1..P4."""
            return str(await ctx.mcp["create_ticket"].ainvoke({"user_id": ctx.user_id, "category": category,
                      "summary": summary, "description": description, "priority": priority}))

        @tool
        async def get_ticket_status(ticket_id: str) -> str:
            """Get the status of one of the user's own tickets."""
            return str(await ctx.mcp["get_ticket_status"].ainvoke({"user_id": ctx.user_id, "ticket_id": ticket_id}))

        @tool
        async def list_my_tickets() -> str:
            """List the user's own recent helpdesk tickets with their status."""
            return str(await ctx.mcp["list_my_tickets"].ainvoke({"user_id": ctx.user_id}))

        tools += [create_ticket, get_ticket_status, list_my_tickets]
    return tools
