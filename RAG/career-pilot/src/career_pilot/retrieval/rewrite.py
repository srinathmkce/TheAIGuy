"""Query transformations: standalone rewrite, multi-query, HyDE, decomposition."""
from __future__ import annotations

import mlflow

from ..llm import get_llm
from ..prompts.registry import get_prompt


def _lines(text: str) -> list[str]:
    return [l.strip(" -*\t0123456789.") for l in text.splitlines() if l.strip()]


@mlflow.trace(span_type="CHAIN", name="rewrite_standalone")
def rewrite_standalone(question: str, history: list[dict] | None = None) -> str:
    if not history:
        return question
    hist = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    return get_llm().invoke(get_prompt("career-query-rewrite", history=hist, question=question)).content.strip()


@mlflow.trace(span_type="CHAIN", name="multi_query")
def multi_query(question: str, n: int = 3) -> list[str]:
    qs = _lines(get_llm().invoke(get_prompt("career-multi-query", n=n, question=question)).content)[:n]
    return [question] + qs


@mlflow.trace(span_type="CHAIN", name="hyde")
def hyde(question: str) -> str:
    return get_llm().invoke(get_prompt("career-hyde", question=question)).content.strip()


@mlflow.trace(span_type="CHAIN", name="decompose")
def decompose(question: str) -> list[str]:
    return _lines(get_llm().invoke(get_prompt("career-decompose", question=question)).content) or [question]
