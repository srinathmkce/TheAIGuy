"""Local cross-encoder reranker (fastembed, ONNX)."""
from __future__ import annotations

import threading
from functools import lru_cache

from langchain_core.documents import Document

from ..config import get_settings


_lock = threading.Lock()
_cached = None


def _model():
    """Lazy, thread-safe singleton (parallel tool calls must not load the ONNX model twice)."""
    with _lock:
        return _model_nolock()



def _model_nolock():
    global _cached
    if _cached is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _cached = TextCrossEncoder(model_name=get_settings().rerank_model)
    return _cached


def rerank(query: str, docs: list[Document], top_n: int = 5) -> list[tuple[Document, float]]:
    if not docs:
        return []
    with _lock:  # ONNX session is not guaranteed thread-safe
        scores = list(_model_nolock().rerank(query, [d.page_content for d in docs]))
    return sorted(zip(docs, map(float, scores)), key=lambda x: -x[1])[:top_n]
