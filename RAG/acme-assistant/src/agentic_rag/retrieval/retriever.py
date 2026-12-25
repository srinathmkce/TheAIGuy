"""Dense retrieval on Chroma with optional metadata filters. Returns (Document, score) pairs, score in [0,1]."""
from __future__ import annotations

from langchain_core.documents import Document

from ..vectorstore import get_vectorstore


def vector_search(query: str, k: int = 5, only_active: bool = True, department: str | None = None,
                  collection: str = "policies") -> list[tuple[Document, float]]:
    conds = []
    if only_active:
        conds.append({"status": "active"})
    if department:
        conds.append({"department": department})
    flt = None if not conds else (conds[0] if len(conds) == 1 else {"$and": conds})
    res = get_vectorstore(collection).similarity_search_with_relevance_scores(query, k=k, filter=flt)
    return [(d, float(s)) for d, s in res]
