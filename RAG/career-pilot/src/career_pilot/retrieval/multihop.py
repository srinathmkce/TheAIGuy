"""Multi-hop retrieval strategies: decomposition and iterative (follow-the-reference) retrieval."""
from __future__ import annotations

import mlflow
from mlflow.entities import SpanType

from ..llm import get_llm
from ..prompts.registry import get_prompt
from ..rag import Citation, RagConfig, RagResult, cited_numbers, generate_answer, retrieve_docs, to_citation
from . import rewrite as rw


def _merge(sources: list[Citation], docs, start: int | None = None) -> list[Citation]:
    have = {c.chunk_id for c in sources}
    for d in docs:
        if d.metadata["chunk_id"] not in have:
            sources.append(to_citation(len(sources) + 1, d, d.metadata.get("score", 0.0)))
            have.add(d.metadata["chunk_id"])
    return sources


@mlflow.trace(span_type=SpanType.CHAIN, name="multihop_decompose")
def decompose_answer(question: str, cfg: RagConfig | None = None, per_hop: int = 3) -> RagResult:
    """Plan first: split into sub-questions, retrieve for each independently, answer once over merged evidence."""
    cfg = cfg or RagConfig(hybrid=True, rerank=True)
    subs = rw.decompose(question)
    sources: list[Citation] = []
    for sq in subs:
        with mlflow.start_span(name=f"hop: {sq[:50]}", span_type=SpanType.RETRIEVER) as sp:
            sp.set_inputs({"sub_question": sq})
            docs = retrieve_docs(sq, RagConfig(**{**cfg.__dict__, "k": per_hop}))
            _merge(sources, docs)
            sp.set_outputs({"docs": [d.metadata["doc_id"] for d in docs]})
    answer = generate_answer(question, sources)
    used = set(cited_numbers(answer))
    return RagResult(question, answer, [c for c in sources if c.n in used], sources, subs)


@mlflow.trace(span_type=SpanType.CHAIN, name="multihop_iterative")
def iterative_answer(question: str, cfg: RagConfig | None = None, max_hops: int = 3, per_hop: int = 3) -> RagResult:
    """Retrieve, look at the evidence, ask what is missing, retrieve again (stops on DONE or hop limit)."""
    cfg = cfg or RagConfig(hybrid=True, rerank=True)
    sources: list[Citation] = []
    queries = [question]
    query = question
    for hop in range(max_hops):
        with mlflow.start_span(name=f"hop {hop + 1}", span_type=SpanType.RETRIEVER) as sp:
            sp.set_inputs({"query": query})
            docs = retrieve_docs(query, RagConfig(**{**cfg.__dict__, "k": per_hop}))
            _merge(sources, docs)
            sp.set_outputs({"docs": [d.metadata["doc_id"] for d in docs]})
        if hop == max_hops - 1:
            break
        evidence = "\n".join(f"- {c.doc_id} {c.section}: {c.snippet[:260]}" for c in sources)
        nxt = get_llm().invoke(get_prompt("career-hop-next", question=question, evidence=evidence)).content.strip()
        if nxt.upper().startswith("DONE"):
            break
        query = nxt
        queries.append(query)
    answer = generate_answer(question, sources)
    used = set(cited_numbers(answer))
    return RagResult(question, answer, [c for c in sources if c.n in used], sources, queries)
