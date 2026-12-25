"""Eval set loading, predict functions and custom MLflow scorers (citations, retrieval, refusal, tools)."""
from __future__ import annotations

import asyncio
import contextvars
import json
import re
import threading
from pathlib import Path

import mlflow
from mlflow.entities import Feedback, SpanType
from mlflow.genai.scorers import scorer

from ..config import get_settings
from ..cost import record
from ..rag import NOT_FOUND, RagConfig, cited_numbers, rag_answer

JUDGE_MODEL = "openai:/gpt-6-luna"


def load_eval_rows(kinds: list[str] | None = None, limit: int | None = None) -> list[dict]:
    p = get_settings().data_dir / "eval" / "qa.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if kinds:
        rows = [r for r in rows if r["kind"] in kinds]
    return rows[:limit] if limit else rows


def to_records(rows: list[dict]) -> list[dict]:
    """MLflow evaluation-dataset records: inputs (what the app receives) + expectations (ground truth)."""
    return [{"inputs": {"question": r["question"], **({"user_id": r["user_id"]} if r.get("user_id") else {})},
             "expectations": {"expected_response": r["expected_answer"], "gold_docs": r.get("gold_docs", []), "kind": r["kind"],
                              **{k: r[k] for k in ("gold_sql", "gold_values", "expected_tools") if r.get(k)}},
             "tags": {"id": r["id"], "kind": r["kind"]}} for r in rows]


def run_sync(coro):
    """Run a coroutine from sync code, also inside Jupyter's running event loop."""
    out: dict = {}
    ctx = contextvars.copy_context()  # keep the active MLflow eval/trace context inside the worker thread

    def target():
        out["v"] = ctx.run(asyncio.run, coro)

    t = threading.Thread(target=target)
    t.start(); t.join()
    return out["v"]


def rag_predict_fn(cfg: RagConfig, multihop: str | None = None):
    """predict_fn for mlflow.genai.evaluate using the plain RAG pipeline. Returns a dict (answer + citations)."""
    from ..retrieval.multihop import decompose_answer, iterative_answer

    def predict(question: str, user_id: str | None = None) -> dict:
        if multihop == "decompose":
            r = decompose_answer(question, cfg)
        elif multihop == "iterative":
            r = iterative_answer(question, cfg)
        else:
            r = rag_answer(question, cfg=cfg)
        return {"answer": r.answer, "citations": [c.doc_id for c in r.citations], "n_cited": len(r.citations)}

    return predict


def app_predict_fn(service, provider: str | None = None):
    """predict_fn that calls the real ChatService (agent + tools + memory), one fresh session per question."""

    def predict(question: str, user_id: str | None = None) -> dict:
        r = run_sync(service.ask(user_id or "eval-student", question, provider=provider))
        return {"answer": r.get("answer", r.get("message", "")), "citations": [c["doc_id"] for c in r.get("citations", [])],
                "tools": [t["name"] for t in r.get("tools", [])], "invalid_citations": r.get("invalid_citations", [])}

    return predict


# ------------------------------------------------------------------ helpers
def _answer(outputs) -> str:
    return outputs.get("answer", "") if isinstance(outputs, dict) else str(outputs)


def retrieved_doc_ids(trace) -> list[str]:
    ids: list[str] = []
    for sp in trace.search_spans(span_type=SpanType.RETRIEVER):
        out = sp.outputs
        if isinstance(out, list):
            for d in out:
                md = d.get("metadata", {}) if isinstance(d, dict) else {}
                if md.get("doc_id"):
                    ids.append(md["doc_id"])
    return list(dict.fromkeys(ids))


# ------------------------------------------------------------------ code-based scorers
@scorer
def gold_doc_recall(trace, expectations) -> Feedback | None:
    """Fraction of gold documents that retrieval surfaced (retrieval quality, no LLM)."""
    gold = expectations.get("gold_docs") or []
    if not gold:
        return None
    got = set(retrieved_doc_ids(trace))
    return Feedback(value=round(len([g for g in gold if g in got]) / len(gold), 3),
                    rationale=f"gold={gold} retrieved={sorted(got)}")


@scorer
def all_gold_docs_retrieved(trace, expectations) -> Feedback | None:
    gold = expectations.get("gold_docs") or []
    if not gold:
        return None
    return Feedback(value=set(gold) <= set(retrieved_doc_ids(trace)))


@scorer
def has_citation(outputs, expectations) -> Feedback | None:
    if expectations.get("kind") == "unanswerable" or not expectations.get("gold_docs"):
        return None
    return Feedback(value=bool(cited_numbers(_answer(outputs))))


@scorer
def cited_gold_doc(outputs, expectations) -> Feedback | None:
    """Citation precision-ish: at least one cited document is a gold document."""
    gold = set(expectations.get("gold_docs") or [])
    if not gold or not isinstance(outputs, dict):
        return None
    return Feedback(value=bool(gold & set(outputs.get("citations", []))), rationale=f"cited={outputs.get('citations')}")


@scorer
def valid_citations(outputs) -> Feedback:
    """No hallucinated citation markers (every [n] must map to a retrieved source)."""
    bad = outputs.get("invalid_citations", []) if isinstance(outputs, dict) else []
    return Feedback(value=not bad, rationale=f"invalid markers: {bad}")


@scorer
def refusal_correct(outputs, expectations) -> Feedback:
    """Unanswerable questions must be refused; answerable ones must not be."""
    txt = _answer(outputs).lower().replace("\u2019", "'")  # curly apostrophes
    refused = any(p in txt for p in ("couldn't find", "could not find", "can't find", "not covered", "no open lesson", "not in the knowledge base", "don't have data", "no data"))
    want = expectations.get("kind") == "unanswerable"
    return Feedback(value=refused == want, rationale=f"refused={refused}, expected_refusal={want}")


@scorer
def used_expected_tool(outputs, expectations) -> Feedback | None:
    """For tool questions: at least one of the expected tools must have been called (e.g. skill_gap, build_roadmap)."""
    want = expectations.get("expected_tools")
    if not want or not isinstance(outputs, dict):
        return None
    got = outputs.get("tools", [])
    return Feedback(value=any(w in got for w in want), rationale=f"tools={got} want_any_of={want}")


def _numbers(text: str) -> list[float]:
    out = []
    for m in re.finditer(r"\d[\d,]*\.?\d*\s*[kK]?", text):
        raw = m.group().strip().replace(",", "")
        mult = 1000 if raw[-1:] in "kK" else 1
        try:
            out.append(float(raw.rstrip("kK").rstrip(".")) * mult)
        except ValueError:
            pass
    return out


@scorer
def gold_values_in_answer(outputs, expectations) -> Feedback | None:
    """Text-to-SQL execution accuracy: every gold number (computed by running the gold SQL) must appear in the answer (1% tolerance)."""
    gold = expectations.get("gold_values")
    if not gold:
        return None
    nums = _numbers(_answer(outputs))
    missing = [g for g in gold if not any(abs(n - g) <= max(0.01 * abs(g), 0.51) for n in nums)]
    return Feedback(value=not missing, rationale=f"gold={gold} missing={missing}")


@scorer
def hop_count(trace) -> Feedback:
    """How many retrieval hops (RETRIEVER spans) the run used: cost/latency proxy for multi-hop strategies."""
    return Feedback(value=len(trace.search_spans(span_type=SpanType.RETRIEVER)))


CODE_SCORERS = [gold_doc_recall, all_gold_docs_retrieved, has_citation, cited_gold_doc, valid_citations, refusal_correct,
                used_expected_tool, gold_values_in_answer]


def judge_scorers():
    from mlflow.genai.scorers import Correctness, RetrievalGroundedness

    return [Correctness(model=JUDGE_MODEL), RetrievalGroundedness(model=JUDGE_MODEL)]


def log_judge_cost(n_judge_calls: int, avg_in: int = 1500, avg_out: int = 150, tag: str = "judge") -> None:
    """LLM-judge calls go through MLflow's own client, so we add an estimate to the budget ledger."""
    record(n_judge_calls * avg_in, n_judge_calls * avg_out, "gpt-6-luna", tag)
