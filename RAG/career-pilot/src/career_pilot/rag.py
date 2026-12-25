"""The RAG pipeline used by notebooks and the app: configurable retrieval + cited generation."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import mlflow
from langchain_core.documents import Document
from mlflow.entities import SpanType

from .llm import get_llm
from .prompts.registry import get_prompt
from .retrieval import rewrite as rw
from .retrieval.hybrid import hybrid_search
from .retrieval.rerank import rerank
from .retrieval.retriever import vector_search

NOT_FOUND = "I couldn't find this in the Career Pilot knowledge base."


@dataclass
class RagConfig:
    rewrite: bool = False      # standalone rewrite using chat history
    multi_query: bool = False  # LLM query expansion
    hyde: bool = False         # hypothetical document embeddings
    hybrid: bool = False       # BM25 + dense with RRF
    rerank: bool = False       # cross-encoder reranking
    k: int = 5
    pool: int = 15             # candidates fetched before reranking
    doc_types: tuple[str, ...] | None = None  # restrict to role / market / lesson / interview documents
    min_score: float | None = None  # drop weak hits (reranker or dense score)


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    section: str
    snippet: str
    score: float
    chunk_id: str
    doc_type: str = ""
    url: str = ""


@dataclass
class RagResult:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)   # only those cited in the answer
    sources: list[Citation] = field(default_factory=list)     # everything retrieved
    queries: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _body(d: Document) -> str:
    return d.page_content.split("\n", 1)[-1]


def to_citation(n: int, d: Document, score: float) -> Citation:
    return Citation(n, d.metadata["doc_id"], d.metadata["title"], d.metadata.get("section", ""),
                    _body(d)[:500], round(score, 4), d.metadata["chunk_id"], d.metadata.get("doc_type", ""), d.metadata.get("url", ""))


@mlflow.trace(span_type=SpanType.RETRIEVER, name="retrieve")
def retrieve_docs(query: str, cfg: RagConfig) -> list[Document]:
    """Returns Documents (MLflow renders RETRIEVER spans and retrieval scorers read them)."""
    scored = _retrieve_scored(query, cfg)
    for d, s in scored:
        d.metadata["score"] = s
        d.metadata["doc_uri"] = d.metadata["doc_id"]
    return [d for d, _ in scored]


def _retrieve_scored(query: str, cfg: RagConfig) -> list[tuple[Document, float]]:
    queries = [query]
    if cfg.multi_query:
        queries = rw.multi_query(query)
    if cfg.hyde:
        queries = queries + [rw.hyde(query)]
    pool = cfg.pool if cfg.rerank else cfg.k
    seen: dict[str, tuple[Document, float]] = {}
    for q in queries:
        hits = hybrid_search(q, pool, cfg.doc_types) if cfg.hybrid else vector_search(q, pool, cfg.doc_types)
        for d, s in hits:
            cid = d.metadata["chunk_id"]
            if cid not in seen or s > seen[cid][1]:
                seen[cid] = (d, s)
    cands = sorted(seen.values(), key=lambda x: -x[1])
    if cfg.rerank:
        cands = rerank(query, [d for d, _ in cands], cfg.k * 2)
    out = cands[: cfg.k]
    if cfg.min_score is not None:
        out = [(d, s) for d, s in out if s >= cfg.min_score]
    return out


def build_context(sources: list[Citation]) -> str:
    return "\n\n".join(f"[{c.n}] ({c.doc_id} – {c.title} › {c.section})\n{c.snippet}" for c in sources)


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer) for n in re.split(r"\s*,\s*", grp)})


@mlflow.trace(span_type=SpanType.CHAIN, name="generate_answer")
def generate_answer(question: str, sources: list[Citation]) -> str:
    if not sources:
        return NOT_FOUND
    prompt = get_prompt("career-rag-answer", context=build_context(sources), question=question)
    return get_llm().invoke(prompt).content.strip()


@mlflow.trace(span_type=SpanType.CHAIN, name="rag_answer")
def rag_answer(question: str, history: list[dict] | None = None, cfg: RagConfig | None = None) -> RagResult:
    cfg = cfg or RagConfig()
    query = rw.rewrite_standalone(question, history) if cfg.rewrite and history else question
    docs = retrieve_docs(query, cfg)
    sources = [to_citation(i + 1, d, d.metadata.get("score", 0.0)) for i, d in enumerate(docs)]
    answer = generate_answer(question, sources)
    used = set(cited_numbers(answer))
    return RagResult(question, answer, [c for c in sources if c.n in used], sources, [query])
