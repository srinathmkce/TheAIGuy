"""Agent tools. Built per request (closure over a RequestContext) so user scoping cannot be bypassed by the LLM."""
from __future__ import annotations

import json
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field

import mlflow
from langchain_core.tools import tool

from ..config import get_settings
from ..rag import Citation, RagConfig, retrieve_docs, to_citation
from .skills import Skill

DOC_TYPES = ("role", "market", "lesson", "interview")
ALLOWED_TABLES = {"survey_response", "survey_tool", "onet_occupation", "onet_skill", "onet_knowledge", "onet_task",
                  "onet_software", "onet_related", "roles", "competency", "role_competency", "lesson", "interview_qa"}
MAX_ROWS = 30

# what a student might type -> role_id
ROLE_WORDS = {
    "ml-engineer": ["ml engineer", "machine learning engineer", "ai engineer", "ai/ml", "machine learning"],
    "ai-app-developer": ["llm", "ai app", "ai application", "genai", "generative ai", "agent developer", "ai developer", "agentic"],
    "data-scientist": ["data scientist", "data science"],
    "data-analyst": ["data analyst", "business analyst", "analytics", "bi analyst"],
    "data-engineer": ["data engineer"],
    "applied-scientist": ["research scientist", "applied scientist", "researcher", "research"],
    "mlops-engineer": ["mlops", "devops", "platform engineer", "ml platform"],
    "ai-product-manager": ["product manager", "ai pm"],
}
# foundations first, advanced later (sequences a roadmap)
FOUNDATION_ORDER = ["python", "sql", "statistics", "math", "data-analysis-viz", "ml-fundamentals", "deep-learning", "nlp", "time-series",
                    "computer-vision", "transformers-llms", "prompt-engineering", "rag-search", "agents-tools", "fine-tuning", "evaluation",
                    "software-engineering", "data-engineering", "cloud", "mlops", "system-design", "responsible-ai"]
# competency -> (survey category, tool) used to attach real adoption numbers for the target role
EVIDENCE = {"python": ("language", "Python"), "sql": ("language", "SQL"), "mlops": ("cloud_or_devtool", "Docker"),
            "cloud": ("cloud_or_devtool", "Amazon Web Services (AWS)"), "agents-tools": ("ai_orchestration", "LangChain")}


@dataclass
class RequestContext:
    user_id: str
    sources: list[Citation] = field(default_factory=list)   # numbered across all search calls of this turn
    mcp: dict = field(default_factory=dict)
    skills: dict[str, Skill] = field(default_factory=dict)
    rag_cfg: RagConfig = field(default_factory=lambda: RagConfig(hybrid=True, rerank=True, k=5, min_score=-6.0))
    skills_used: list[str] = field(default_factory=list)
    asked: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)  # tools may run in parallel threads


# ----------------------------------------------------------------------------- guarded SQL
def _career_con() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{get_settings().career_db.resolve().as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def market_query(sql: str, limit: int = MAX_ROWS, timeout_s: float = 8.0) -> list[dict]:
    """Run ONE read-only SELECT against the career database.

    Guards: single statement, SELECT/WITH only, table allow-list through the SQLite authorizer (no sqlite_master,
    PRAGMA or ATTACH), read-only connection, row limit and a wall-clock limit.
    """
    s = sql.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", s, re.I) or ";" in s:
        raise ValueError("Only a single SELECT statement is allowed")
    con = _career_con()

    def auth(action, a1, a2, db, src):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and a1 in ALLOWED_TABLES:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    con.set_authorizer(auth)
    deadline = time.time() + timeout_s
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
    try:
        return [dict(r) for r in con.execute(s).fetchmany(limit)]
    finally:
        con.close()


def describe_tables(table: str | None = None) -> str:
    con = _career_con()
    try:
        if not table:
            rows = con.execute("SELECT table_name, description FROM table_notes").fetchall()
            return "\n".join(f"- {r[0]}: {r[1]}" for r in rows if r[0] in ALLOWED_TABLES)
        if table not in ALLOWED_TABLES:
            return f"Unknown table. Available: {sorted(ALLOWED_TABLES)}"
        rows = con.execute("SELECT column_name, description FROM schema_notes WHERE table_name=?", (table,)).fetchall()
        return f"{table}:\n" + "\n".join(f"- {r[0]}: {r[1]}" for r in rows)
    finally:
        con.close()


# ----------------------------------------------------------------------------- roles, gap, roadmap
def resolve_role(text: str) -> str | None:
    t = text.strip().lower()
    con = _career_con()
    try:
        ids = {r[0]: r[1] for r in con.execute("SELECT role_id, name FROM roles")}
    finally:
        con.close()
    if t in ids:
        return t
    for rid, name in ids.items():
        if t == name.lower():
            return rid
    best, best_len = None, 0
    for rid, words in ROLE_WORDS.items():
        for w in words:
            if w in t and len(w) > best_len:
                best, best_len = rid, len(w)
    return best


def match_competencies(known_skills: list[str]) -> dict[str, list[str]]:
    """Map free-text skills the user stated to competency ids -> the skills that matched."""
    con = _career_con()
    try:
        comps = {r[0]: ([a for a in r[2].split(";") if a], r[1].lower()) for r in con.execute("SELECT competency_id, name, aliases FROM competency")}
    finally:
        con.close()
    out: dict[str, list[str]] = {}
    for sk in known_skills:
        s = sk.strip().lower()
        if not s:
            continue
        for cid, (aliases, name) in comps.items():
            if s == cid or s == name or any(s == a or re.search(rf"\b{re.escape(a)}\b", s) for a in aliases):
                out.setdefault(cid, []).append(sk)
    return out


def role_adoption(role_id: str, competency_id: str) -> dict | None:
    ev = EVIDENCE.get(competency_id)
    if not ev:
        return None
    cat, tool_name = ev
    con = _career_con()
    try:
        so = con.execute("SELECT so_roles FROM roles WHERE role_id=?", (role_id,)).fetchone()[0].split(";")
        ph = ",".join("?" * len(so))
        base = f"FROM survey_response r JOIN survey_tool t ON t.response_id=r.response_id WHERE r.role IN ({ph}) AND t.category=?"
        n = con.execute(f"SELECT COUNT(DISTINCT r.response_id) {base}", [*so, cat]).fetchone()[0]
        k = con.execute(f"SELECT COUNT(DISTINCT r.response_id) {base} AND t.tool LIKE ?", [*so, cat, f"{tool_name}%"]).fetchone()[0]
    except sqlite3.Error:
        return None
    finally:
        con.close()
    if n < 15:
        return None
    return {"tool": tool_name, "share_percent": round(100 * k / n), "respondents_n": n,
            "source": "Stack Overflow Developer Survey 2026 (self-selected respondents)"}


def skill_gap_analysis(known_skills: list[str], role: str) -> dict:
    rid = resolve_role(role)
    if not rid:
        return {"error": f"Unknown role '{role}'. Roles: ml-engineer, ai-app-developer, data-scientist, data-analyst, data-engineer, "
                         "applied-scientist, mlops-engineer, ai-product-manager"}
    con = _career_con()
    try:
        name = con.execute("SELECT name FROM roles WHERE role_id=?", (rid,)).fetchone()[0]
        req = con.execute("SELECT rc.competency_id, c.name, rc.priority FROM role_competency rc JOIN competency c USING(competency_id) "
                          "WHERE rc.role_id=? ORDER BY rc.priority DESC", (rid,)).fetchall()
        lessons = [dict(r) for r in con.execute("SELECT competencies FROM lesson")]
    finally:
        con.close()
    have = match_competencies(known_skills)
    label = {3: "core", 2: "important", 1: "nice to have"}
    covered, missing = [], []
    for cid, cname, prio in req:
        item = {"competency": cid, "name": cname, "priority": label[prio]}
        if cid in have:
            covered.append({**item, "matched_from": have[cid]})
        else:
            n_less = sum(1 for l in lessons if cid in l["competencies"].split(","))
            ev = role_adoption(rid, cid)
            missing.append({**item, "open_lessons_available": n_less, **({"survey_evidence": ev} if ev else {})})
    matched = {s for v in have.values() for s in v}
    total = sum(p for *_, p in req)
    got = sum(p for cid, _, p in req if cid in have)
    return {"role_id": rid, "role": name, "match_percent": round(100 * got / total) if total else 0,
            "covered": covered, "missing": missing, "unrecognised_skills": [s for s in known_skills if s not in matched],
            "note": "Which competencies a role needs is an editorial map by this project (O*NET + survey signals), not an official standard."}


def _natural(doc_id: str) -> list:
    """'ML4B-2-regression-10' sorts after '...-2-...': keeps a course's own lesson order (intro lessons first)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", doc_id)]


def build_roadmap_plan(known_skills: list[str], role: str, weeks: int, hours_per_week: float) -> dict:
    gap = skill_gap_analysis(known_skills, role)
    if "error" in gap:
        return gap
    con = _career_con()
    try:
        lessons = [dict(r) for r in con.execute("SELECT doc_id, title, source, level, topic, est_hours, competencies, url FROM lesson")]
    finally:
        con.close()
    budget = weeks * hours_per_week
    chosen, no_lessons, used = [], [], 0.0
    prio_rank = {"core": 0, "important": 1, "nice to have": 2}
    for m in sorted(gap["missing"], key=lambda x: prio_rank[x["priority"]]):
        cands = [l for l in lessons if m["competency"] in l["competencies"].split(",")]
        if not cands:
            no_lessons.append({"competency": m["competency"], "name": m["name"], "priority": m["priority"]})
            continue
        # strongest topical match first (position in the lesson's tag list), beginner before intermediate, then shorter
        cands.sort(key=lambda l: (l["competencies"].split(",").index(m["competency"]) > 1, l["level"] != "beginner", _natural(l["doc_id"])))
        for l in cands[: 2 if m["priority"] == "core" else 1]:
            if used + l["est_hours"] > budget or any(c["doc_id"] == l["doc_id"] for c in chosen):
                continue
            chosen.append({**l, "competency": m["competency"], "competency_name": m["name"], "priority": m["priority"]})
            used += l["est_hours"]
    order = {c: i for i, c in enumerate(FOUNDATION_ORDER)}
    chosen.sort(key=lambda l: (order.get(l["competency"], 99), l["level"] != "beginner"))
    plan, cum = [], 0.0   # a lesson longer than one week simply spans weeks; it starts in the week where the previous one ended
    for l in chosen:
        plan.append({**l, "week": int(cum // hours_per_week) + 1})
        cum += l["est_hours"]
    week = int((cum - 1e-9) // hours_per_week) + 1
    return {"role": gap["role"], "weeks_requested": weeks, "hours_per_week": hours_per_week, "weeks_used": week if plan else 0,
            "hours_planned": round(used, 1), "hours_budget": budget, "match_percent_before": gap["match_percent"],
            "lessons": plan, "gaps_without_open_lessons": no_lessons,
            "assumptions": "Study hours are an editorial estimate (about 1 hour per 600 words, 1 to 6 hours). Lessons come only from the open courses in this knowledge base."}


# ----------------------------------------------------------------------------- the tool set
def build_tools(ctx: RequestContext) -> list:
    def _cite(d) -> Citation:
        with ctx.lock:
            c = next((c for c in ctx.sources if c.chunk_id == d.metadata["chunk_id"]), None)
            if c is None:
                c = to_citation(len(ctx.sources) + 1, d, d.metadata.get("score", 0.0))
                ctx.sources.append(c)
        return c

    def _cite_item(doc_id: str, title: str, section: str, snippet: str, doc_type: str, url: str) -> Citation:
        with ctx.lock:
            c = next((c for c in ctx.sources if c.chunk_id == doc_id), None)
            if c is None:
                c = Citation(len(ctx.sources) + 1, doc_id, title, section, snippet, 1.0, doc_id, doc_type, url)
                ctx.sources.append(c)
        return c

    @tool
    def search_knowledge(query: str, doc_type: str | None = None) -> str:
        """Search the Career Pilot knowledge base and return numbered passages with their source.
        doc_type narrows the search: role (O*NET occupation profiles: tasks, skills, tools), market (survey snapshots per role:
        salaries, languages, AI tools), lesson (open AI/ML course material), interview (interview guides and Q&A).
        Omit doc_type to search everything. Call it several times with different queries for multi-part questions."""
        cfg = RagConfig(**ctx.rag_cfg.__dict__)
        if doc_type:
            if doc_type not in DOC_TYPES:
                return f"Unknown doc_type '{doc_type}'. Use one of {DOC_TYPES} or omit it."
            cfg.doc_types = (doc_type,)
        lines = []
        for d in retrieve_docs(query, cfg):
            c = _cite(d)
            lines.append(f"[{c.n}] ({c.doc_type}: {c.doc_id} - {c.title} > {c.section}; {d.metadata.get('source', '')}, "
                         f"{d.metadata.get('license', '')})\n{c.snippet}")
        return "\n\n".join(lines) or "No relevant passages found."

    @tool
    def describe_data(table: str | None = None) -> str:
        """List the tables of the career database, or describe the columns of one table. Call this before writing SQL."""
        return describe_tables(table)

    @tool
    def query_market_data(sql: str) -> str:
        """Run ONE read-only SQL SELECT on the career database (SQLite) and return up to 30 rows. Tables: survey_response
        (Stack Overflow Developer Survey 2026, one row per respondent: role, country, comp_usd_clean, work_exp_years, ...),
        survey_tool (respondent x tool: language, llm_provider, ai_orchestration, ...), onet_* (US O*NET occupation data),
        roles, competency, role_competency, lesson, interview_qa. Use comp_usd_clean for salary statistics, always report
        the number of respondents (n) and the year (2026), and treat groups under 15 respondents as unreliable.
        Call describe_data first if unsure about columns."""
        try:
            rows = market_query(sql)
            return json.dumps(rows, default=str) if rows else "Query returned no rows."
        except Exception as e:  # returned to the LLM so it can repair the query
            return f"Error: {e}"

    @tool
    def skill_gap(known_skills: list[str], role: str) -> str:
        """Compare the skills the user has stated against what a target role needs. known_skills: skills or tools the user said
        they know (e.g. ["python", "pandas", "sql"]). role: target role such as "ML engineer", "data scientist", "AI app developer".
        Returns covered and missing competencies with priority (core / important / nice to have), the share of the survey's
        role respondents using related tools, and the number of open lessons available."""
        return json.dumps(skill_gap_analysis(known_skills, role))

    @tool
    def build_roadmap(known_skills: list[str], role: str, weeks: int = 12, hours_per_week: float = 6) -> str:
        """Build a week-by-week study plan from the open lessons in the knowledge base that close the user's skill gaps for a role.
        Cite each lesson with the [n] number returned in 'cite'."""
        plan = build_roadmap_plan(known_skills, role, max(1, min(weeks, 52)), max(1.0, min(hours_per_week, 40.0)))
        if "error" in plan:
            return json.dumps(plan)
        for l in plan["lessons"]:
            c = _cite_item(l["doc_id"], l["title"], "Lesson", f"{l['source']} | {l['level']} | about {l['est_hours']}h | topic: {l['topic']}", "lesson", l["url"])
            l["cite"] = f"[{c.n}]"
            for k in ("competencies", "source", "topic"):
                l.pop(k, None)
        return json.dumps(plan)

    @tool
    def get_interview_question(category: str | None = None, difficulty: str | None = None) -> str:
        """Pick a data science / ML interview question the user has not been asked yet in this chat. category is a topic keyword
        (e.g. 'regression', 'neural', 'classification'); difficulty: easy | medium | expert. Returns the question and its id only."""
        q, args = "SELECT qa_id, category, difficulty, question FROM interview_qa WHERE 1=1", []
        if category:
            q += " AND lower(category) LIKE ?"
            args.append(f"%{category.lower()}%")
        if difficulty:
            q += " AND difficulty=?"
            args.append(difficulty.lower())
        con = _career_con()
        try:
            rows = [dict(r) for r in con.execute(q, args)]
        finally:
            con.close()
        rows = [r for r in rows if r["qa_id"] not in ctx.asked] or rows
        if not rows:
            return "No question found for that filter."
        r = random.choice(rows)
        ctx.asked.add(r["qa_id"])
        return json.dumps(r)

    @tool
    def get_reference_answer(qa_id: str) -> str:
        """Get the community reference answer for an interview question id, to grade the user's answer. Do not show it before the user
        answers. The answer is community written and can be imperfect."""
        con = _career_con()
        try:
            r = con.execute("SELECT qa_id, category, question, answer FROM interview_qa WHERE qa_id=?", (qa_id,)).fetchone()
        finally:
            con.close()
        if not r:
            return "Unknown qa_id."
        c = _cite_item(r["qa_id"], f"Interview Q&A: {r['category']}", "Reference answer", r["answer"][:500], "interview",
                       "https://github.com/alexeygrigorev/data-science-interviews")
        return f"[{c.n}] Question: {r['question']}\nReference answer: {r['answer'][:1800]}"

    @tool
    def load_skill(name: str) -> str:
        """Load the full instructions of a skill by name (see the skills list in the system prompt)."""
        sk = ctx.skills.get(name)
        if not sk:
            return f"Unknown skill. Available: {list(ctx.skills)}"
        ctx.skills_used.append(name)
        mlflow.update_current_trace(tags={"skills_used": ",".join(dict.fromkeys(ctx.skills_used))})
        return sk.body

    tools = [search_knowledge, describe_data, query_market_data, skill_gap, build_roadmap, get_interview_question, get_reference_answer, load_skill]

    if ctx.mcp:  # the user_id is injected here, never chosen by the model
        @tool
        async def save_roadmap(role: str, summary: str, plan_json: str) -> str:
            """Save the user's study roadmap in the career tracker. plan_json: the roadmap JSON as text."""
            return str(await ctx.mcp["save_roadmap"].ainvoke({"user_id": ctx.user_id, "role": role, "summary": summary, "plan_json": plan_json}))

        @tool
        async def log_application(company: str, job_title: str, status: str = "applied", notes: str = "") -> str:
            """Record a job application. status: wishlist | applied | interview | offer | rejected."""
            return str(await ctx.mcp["log_application"].ainvoke({"user_id": ctx.user_id, "company": company, "job_title": job_title,
                                                                  "status": status, "notes": notes}))

        @tool
        async def schedule_mock_interview(topic: str, when: str) -> str:
            """Book a mock interview slot. topic: free text; when: date and time text such as '2026-01-12 18:00'."""
            return str(await ctx.mcp["schedule_mock_interview"].ainvoke({"user_id": ctx.user_id, "topic": topic, "when": when}))

        @tool
        async def list_progress() -> str:
            """List the user's saved roadmaps, applications and booked mock interviews."""
            return str(await ctx.mcp["list_progress"].ainvoke({"user_id": ctx.user_id}))

        tools += [save_roadmap, log_application, schedule_mock_interview, list_progress]
    return tools
