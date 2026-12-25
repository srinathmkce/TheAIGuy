"""ChatService: the production entry point (used by the FastAPI app and the evaluation notebooks).

One user turn = one MLflow trace (`chat_turn`) tagged with user + session, containing rewrite/retrieval/tool/LLM spans.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
from dataclasses import asdict
from typing import AsyncIterator

import mlflow
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from mlflow.entities import SpanType
from mlflow.tracing.constant import TraceMetadataKey

from ..config import get_settings
from ..llm import get_llm
from ..mcp.client import load_mcp_tools
from ..prompts.registry import get_prompt, prompt_ref
from ..rag import NOT_FOUND, cited_numbers
from .memory import SessionStore, maybe_extract_facts
from .skills import load_skills, skills_prompt
from .tools import RequestContext, build_tools, employee_query


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content or [])


class ChatService:
    def __init__(self, store: SessionStore | None = None, use_mcp: bool = True):
        self.store = store or SessionStore()
        self.skills = load_skills()
        self.use_mcp = use_mcp
        self.mcp: dict = {}
        self._ready = False

    async def start(self) -> None:
        if self.use_mcp and not self._ready:
            try:
                self.mcp = await load_mcp_tools()
            except Exception as e:  # app still works without ticketing
                print("MCP unavailable:", e)
        self._ready = True

    def user_name(self, user_id: str) -> str:
        try:
            r = employee_query(user_id, "SELECT name FROM my_employee")
            return r[0]["name"] if r else user_id
        except Exception:
            return user_id

    # ------------------------------------------------------------------ one turn
    async def stream(self, user_id: str, session_id: str | None, message: str,
                     provider: str | None = None) -> AsyncIterator[dict]:
        await self.start()
        if not session_id or not self.store.owns(user_id, session_id):
            session_id = self.store.create_session(user_id)
        q: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(self._turn(user_id, session_id, message, provider, q))
        yield {"type": "session", "session_id": session_id}
        while True:
            ev = await q.get()
            if ev is None:
                break
            yield ev
        await task

    async def ask(self, user_id: str, message: str, session_id: str | None = None, provider: str | None = None) -> dict:
        """Non-streaming helper (evaluation, tests): returns the final event."""
        final = {}
        async for ev in self.stream(user_id, session_id, message, provider):
            if ev["type"] in ("final", "error"):
                final = ev
        return final

    @mlflow.trace(name="chat_turn", span_type=SpanType.AGENT)
    async def _turn(self, user_id, session_id, message, provider, q: asyncio.Queue) -> None:
        span = mlflow.get_current_active_span()
        trace_id = span.trace_id if span else None
        try:
            summary, history = self.store.history_for_model(user_id, session_id)
            facts = self.store.facts(user_id)
            ctx = RequestContext(user_id=user_id, mcp=self.mcp, skills=self.skills)
            sys_prompt = get_prompt("acme-agent-system", user_name=self.user_name(user_id), user_id=user_id,
                                    today=dt.date.today().isoformat(),
                                    memory="\n".join(f"- {f}" for f in facts) or "(none)",
                                    skills=skills_prompt(self.skills))
            if summary:
                sys_prompt += f"\n\nConversation summary so far: {summary}"
            agent = create_agent(get_llm(provider), build_tools(ctx), system_prompt=sys_prompt)
            msgs = [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]) for m in history]
            msgs.append(HumanMessage(message))
            self.store.add_message(user_id, session_id, "user", message)
            await q.put({"type": "trace", "trace_id": trace_id})

            tools_log: list[dict] = []
            answer = ""
            async for ev in agent.astream_events({"messages": msgs}, version="v2",
                                                 config={"recursion_limit": 14}):
                kind = ev["event"]
                if kind in ("on_tool_start", "on_tool_end") and ev["name"].startswith("acme-hr-tickets_"):
                    continue
                if kind == "on_tool_start":
                    args = ev["data"].get("input", {})
                    tools_log.append({"name": ev["name"], "args": args})
                    await q.put({"type": "tool_start", "name": ev["name"], "args": args})
                elif kind == "on_tool_end":
                    out = ev["data"].get("output")
                    out = getattr(out, "content", out)
                    tools_log[-1]["output"] = str(out)[:400]
                    await q.put({"type": "tool_end", "name": ev["name"], "preview": str(out)[:200],
                                 "sources": [asdict(c) for c in ctx.sources]})
                elif kind == "on_chat_model_stream":
                    chunk = ev["data"]["chunk"]
                    txt = _text(chunk.content)
                    if txt:
                        await q.put({"type": "token", "text": txt})
                elif kind == "on_chain_end" and ev["name"] == "LangGraph":
                    final_msgs = ev["data"]["output"].get("messages", [])
                    if final_msgs:
                        answer = _text(final_msgs[-1].content)

            answer = answer.strip() or NOT_FOUND
            used = cited_numbers(answer)
            valid = {c.n: c for c in ctx.sources}
            invalid = [n for n in used if n not in valid]
            citations = [asdict(valid[n]) for n in used if n in valid]
            new_facts = maybe_extract_facts(self.store, user_id, message)
            self.store.add_message(user_id, session_id, "assistant", answer, citations, tools_log, trace_id)

            mlflow.update_current_trace(
                metadata={TraceMetadataKey.TRACE_USER: user_id, TraceMetadataKey.TRACE_SESSION: session_id},
                tags={"app": "acme-assistant", "provider": provider or get_settings().llm_provider,
                      "prompt": prompt_ref("acme-agent-system"), "n_tool_calls": str(len(tools_log)),
                      "n_citations": str(len(citations)), "invalid_citations": str(len(invalid)),
                      "skills_used": ",".join(dict.fromkeys(ctx.skills_used))},
                request_preview=message[:200], response_preview=answer[:300])
            if span:
                span.set_outputs({"answer": answer, "citations": [c["doc_id"] for c in citations], "tools": [t["name"] for t in tools_log]})
            await q.put({"type": "final", "answer": answer, "citations": citations, "sources": [asdict(c) for c in ctx.sources],
                         "tools": tools_log, "trace_id": trace_id, "session_id": session_id,
                         "invalid_citations": invalid, "new_facts": new_facts})
        except Exception as e:  # surface errors to the UI, keep the trace
            await q.put({"type": "error", "message": f"{type(e).__name__}: {e}", "trace_id": trace_id})
        finally:
            await q.put(None)
