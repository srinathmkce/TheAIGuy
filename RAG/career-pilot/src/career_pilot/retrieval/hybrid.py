"""BM25 + dense retrieval fused with Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import re
import threading
from functools import lru_cache

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from ..vectorstore import all_chunks
from .retriever import vector_search


def _tok(t: str) -> list[str]:
    return re.findall(r"[a-z0-9$%\-\.]+", t.lower())


_bm_lock = threading.Lock()


@lru_cache(maxsize=4)
def _build_bm25(collection: str):
    chunks = all_chunks(collection)
    return chunks, BM25Okapi([_tok(c.page_content) for c in chunks])


def _bm25(collection: str):
    with _bm_lock:  # build once even when tools run in parallel
        return _build_bm25(collection)


def bm25_search(query: str, k: int = 5, doc_types: tuple[str, ...] | None = None, collection: str = "career"):
    chunks, bm = _bm25(collection)
    scores = bm.get_scores(_tok(query))
    ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
    if doc_types:
        ranked = [r for r in ranked if r[0].metadata.get("doc_type") in doc_types]
    return [(d, float(s)) for d, s in ranked[:k]]


def rrf(rank_lists: list[list[Document]], k: int = 60) -> list[tuple[Document, float]]:
    fused: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for rl in rank_lists:
        for rank, d in enumerate(rl):
            cid = d.metadata["chunk_id"]
            docs[cid] = d
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(((docs[c], s) for c, s in fused.items()), key=lambda x: -x[1])


def hybrid_search(query: str, k: int = 5, doc_types: tuple[str, ...] | None = None, pool: int = 15, collection: str = "career"):
    v = [d for d, _ in vector_search(query, pool, doc_types, collection=collection)]
    b = [d for d, _ in bm25_search(query, pool, doc_types, collection)]
    return rrf([v, b])[:k]
