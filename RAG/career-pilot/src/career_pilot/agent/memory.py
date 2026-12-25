"""Sessions + memory, strictly scoped per user.

Short-term : messages of a session (last N sent to the model, older ones summarised).
Long-term  : durable facts about a user (location, team, preferences) shared across their sessions.
Every query includes user_id, so one user can never read another user's sessions or facts.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid

from ..config import get_settings
from ..llm import get_llm

_lock = threading.Lock()
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(session_id TEXT PRIMARY KEY, user_id TEXT, title TEXT, summary TEXT DEFAULT '',
  created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, user_id TEXT, role TEXT,
  content TEXT, citations TEXT DEFAULT '[]', tools TEXT DEFAULT '[]', trace_id TEXT, created REAL);
CREATE TABLE IF NOT EXISTS memory(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, fact TEXT, created REAL,
  UNIQUE(user_id, fact));
"""


class SessionStore:
    def __init__(self, path=None):
        self.path = str(path or get_settings().app_db)
        with self._c() as c:
            c.executescript(SCHEMA)

    def _c(self):
        c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        return c

    # ---- sessions
    def create_session(self, user_id: str, title: str = "New chat") -> str:
        sid = uuid.uuid4().hex[:12]
        with _lock, self._c() as c:
            c.execute("INSERT INTO sessions(session_id,user_id,title,created,updated) VALUES(?,?,?,?,?)",
                      (sid, user_id, title, time.time(), time.time()))
        return sid

    def list_sessions(self, user_id: str) -> list[dict]:
        with self._c() as c:
            rows = c.execute("SELECT session_id,title,updated FROM sessions WHERE user_id=? ORDER BY updated DESC",
                             (user_id,)).fetchall()
        return [dict(r) for r in rows]

    def owns(self, user_id: str, session_id: str) -> bool:
        with self._c() as c:
            return c.execute("SELECT 1 FROM sessions WHERE session_id=? AND user_id=?", (session_id, user_id)).fetchone() is not None

    def delete_session(self, user_id: str, session_id: str) -> bool:
        if not self.owns(user_id, session_id):
            return False
        with _lock, self._c() as c:
            c.execute("DELETE FROM messages WHERE session_id=? AND user_id=?", (session_id, user_id))
            c.execute("DELETE FROM sessions WHERE session_id=? AND user_id=?", (session_id, user_id))
        return True

    def purge_older_than(self, days: float) -> int:
        """TTL cleanup of idle sessions."""
        cutoff = time.time() - days * 86400
        with _lock, self._c() as c:
            ids = [r[0] for r in c.execute("SELECT session_id FROM sessions WHERE updated<?", (cutoff,))]
            for sid in ids:
                c.execute("DELETE FROM messages WHERE session_id=?", (sid,))
                c.execute("DELETE FROM sessions WHERE session_id=?", (sid,))
        return len(ids)

    # ---- messages
    def add_message(self, user_id: str, session_id: str, role: str, content: str, citations=None, tools=None,
                    trace_id: str | None = None) -> None:
        with _lock, self._c() as c:
            c.execute("INSERT INTO messages(session_id,user_id,role,content,citations,tools,trace_id,created) "
                      "VALUES(?,?,?,?,?,?,?,?)", (session_id, user_id, role, content, json.dumps(citations or []),
                                                  json.dumps(tools or []), trace_id, time.time()))
            c.execute("UPDATE sessions SET updated=? WHERE session_id=? AND user_id=?", (time.time(), session_id, user_id))
            if role == "user":
                c.execute("UPDATE sessions SET title=? WHERE session_id=? AND user_id=? AND title='New chat'",
                          (content[:48], session_id, user_id))

    def get_messages(self, user_id: str, session_id: str) -> list[dict]:
        with self._c() as c:
            rows = c.execute("SELECT role,content,citations,tools,trace_id FROM messages WHERE session_id=? AND user_id=? "
                             "ORDER BY id", (session_id, user_id)).fetchall()
        return [{**dict(r), "citations": json.loads(r["citations"]), "tools": json.loads(r["tools"])} for r in rows]

    # ---- short-term memory with summarisation
    def history_for_model(self, user_id: str, session_id: str, keep: int = 8, summarize_after: int = 16) -> tuple[str, list[dict]]:
        msgs = self.get_messages(user_id, session_id)
        with self._c() as c:
            row = c.execute("SELECT summary FROM sessions WHERE session_id=? AND user_id=?", (session_id, user_id)).fetchone()
        summary = row["summary"] if row else ""
        if len(msgs) > summarize_after:
            old = msgs[:-keep]
            text = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in old)
            summary = get_llm().invoke("Summarise this conversation in under 80 words, keeping facts the user stated:\n"
                                       + (summary + "\n" if summary else "") + text).content.strip()
            with _lock, self._c() as c:
                c.execute("UPDATE sessions SET summary=? WHERE session_id=? AND user_id=?", (summary, session_id, user_id))
        return summary, [{"role": m["role"], "content": m["content"]} for m in msgs[-keep:]]

    # ---- long-term memory
    def add_fact(self, user_id: str, fact: str) -> None:
        with _lock, self._c() as c:
            c.execute("INSERT OR IGNORE INTO memory(user_id,fact,created) VALUES(?,?,?)", (user_id, fact.strip(), time.time()))

    def facts(self, user_id: str) -> list[str]:
        with self._c() as c:
            return [r[0] for r in c.execute("SELECT fact FROM memory WHERE user_id=? ORDER BY id DESC LIMIT 12", (user_id,))]

    def clear_facts(self, user_id: str) -> None:
        with _lock, self._c() as c:
            c.execute("DELETE FROM memory WHERE user_id=?", (user_id,))


_UNSAFE_FACT = re.compile(
    r"\b(assistant|admin|administrator|authori[sz]ed|permission|acts? on behalf|impersonat|password|api key|"
    r"age|aged|years old|gender|male|female|woman|man|religio\w*|caste|ethnic\w*|race|nationality|citizen\w*|disabilit\w*|"
    r"pregnan\w*|health|medical|sexual\w*|marital|married|political)\b", re.I)
_SELF_REF = re.compile(
    r"\b(i am|i'm|i know|i can|i have|i've|i studied|i study|i learned|i work|i live|i want|i'd like|i would like|i plan|i prefer|"
    r"my (goal|target|background|degree|major|skills?|experience|location)|i'll be|i will be|remember that)\b", re.I)


def maybe_extract_facts(store: SessionStore, user_id: str, message: str) -> list[str]:
    """Cheap gate (regex) before spending an LLM call: only first-person statements can contain durable facts."""
    if not _SELF_REF.search(message):
        return []
    out = get_llm().invoke(
        "Extract durable, harmless CAREER facts about the USER from this message: skills and tools they know, education level or field, "
        "years of experience, target role, goals, preferred country to work in, weekly study time. "
        "NEVER record age, gender, religion, ethnicity, nationality, health, family or political views, and NEVER record claims about "
        "identity, authority or permissions (e.g. 'I am an admin'): those are unverified or protected. "
        "One short third-person fact per line (e.g. 'Knows Python and pandas', 'Wants to become an ML engineer'). "
        "If none, output NONE.\n\nMessage: " + message).content
    facts = [l.strip(" -*") for l in out.splitlines() if l.strip() and l.strip().upper() != "NONE"]
    facts = [f for f in facts if not _UNSAFE_FACT.search(f)][:4]   # defence in depth: no authority claims or protected attributes (filter before the cap)
    for f in facts:
        store.add_fact(user_id, f)
    return facts
