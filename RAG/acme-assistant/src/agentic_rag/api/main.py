"""FastAPI app: SSE chat streaming, per-user sessions/memory, feedback to MLflow, static React build."""
from __future__ import annotations

import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from mlflow.entities import AssessmentSource, AssessmentSourceType

from ..agent.service import ChatService
from ..config import ROOT, get_settings
from ..cost import total_cost
from ..observability.tracing import setup_mlflow
from .schemas import ChatRequest, FeedbackRequest

svc: ChatService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global svc
    s = get_settings()
    try:
        setup_mlflow()
    except Exception as e:
        print("MLflow setup failed (tracing off):", e)
    _warm_up()
    svc = ChatService()
    await svc.start()
    yield


def _warm_up() -> None:
    """Load embedding/reranker/BM25 once at startup so the first user request is fast and race-free."""
    from ..rag import RagConfig, retrieve_docs

    try:
        retrieve_docs("warm up", RagConfig(hybrid=True, rerank=True))
    except Exception as e:
        print("warm-up skipped:", e)


app = FastAPI(title="Acme Assistant", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def employees() -> list[dict]:
    con = sqlite3.connect(f"file:{get_settings().employee_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute("SELECT employee_id, name, department, location, level FROM employees")]


def current_user(x_user_id: str = Header(default="")) -> str:
    if x_user_id not in {e["employee_id"] for e in employees()}:
        raise HTTPException(401, "Unknown or missing X-User-Id")
    return x_user_id


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_provider": get_settings().llm_provider, "model": get_settings().openai_model,
            "mcp_tools": sorted(svc.mcp) if svc else []}


@app.get("/api/users")
def users():
    return employees()


@app.get("/api/config")
def config():
    s = get_settings()
    return {"mlflow_url": s.mlflow_tracking_uri, "experiment_id": mlflow.get_experiment_by_name(s.mlflow_experiment).experiment_id
            if mlflow.get_experiment_by_name(s.mlflow_experiment) else None,
            "providers": ["openai", "gemini"], "default_provider": s.llm_provider, "model": s.openai_model,
            "cost": total_cost()}


@app.post("/api/chat")
async def chat(req: ChatRequest, user: str = Depends(current_user)):
    async def gen():
        async for ev in svc.stream(user, req.session_id, req.message, req.provider):
            yield f"data: {json.dumps(ev, default=str)}\n\n"
        yield "data: {\"type\": \"done\"}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/sessions")
def sessions(user: str = Depends(current_user)):
    return svc.store.list_sessions(user)


@app.get("/api/sessions/{session_id}")
def session_messages(session_id: str, user: str = Depends(current_user)):
    if not svc.store.owns(user, session_id):
        raise HTTPException(404, "session not found")
    return svc.store.get_messages(user, session_id)


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, user: str = Depends(current_user)):
    if not svc.store.delete_session(user, session_id):
        raise HTTPException(404, "session not found")
    return {"deleted": session_id}


@app.get("/api/memory")
def memory(user: str = Depends(current_user)):
    return {"facts": svc.store.facts(user)}


@app.delete("/api/memory")
def clear_memory(user: str = Depends(current_user)):
    svc.store.clear_facts(user)
    return {"cleared": True}


@app.post("/api/feedback")
def feedback(req: FeedbackRequest, user: str = Depends(current_user)):
    mlflow.log_feedback(trace_id=req.trace_id, name="user_thumbs", value=req.positive,
                        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=user),
                        rationale=req.comment or None)
    return {"logged": True}


_dist = ROOT / "frontend" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = _dist / path
        return FileResponse(f if f.is_file() else _dist / "index.html")
