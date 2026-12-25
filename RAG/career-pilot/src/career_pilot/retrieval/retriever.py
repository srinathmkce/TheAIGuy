"""Dense retrieval on Chroma with an optional document-type filter. Returns (Document, score) pairs, score in [0,1]."""
from __future__ import annotations

from langchain_core.documents import Document

from ..vectorstore import get_vectorstore


def _flt(doc_types):
    if not doc_types:
        return None
    return {"doc_type": doc_types[0]} if len(doc_types) == 1 else {"doc_type": {"$in": list(doc_types)}}


def vector_search(query: str, k: int = 5, doc_types: tuple[str, ...] | None = None,
                  collection: str = "career") -> list[tuple[Document, float]]:
    res = get_vectorstore(collection).similarity_search_with_relevance_scores(query, k=k, filter=_flt(doc_types))
    return [(d, float(s)) for d, s in res]
