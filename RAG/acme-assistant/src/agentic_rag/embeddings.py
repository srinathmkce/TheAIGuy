"""Local ONNX embeddings (fastembed): free, so only the chat LLM costs money."""
from __future__ import annotations

import threading
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from .config import get_settings


_embed_lock = threading.Lock()


class FastEmbedEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with _embed_lock:
            return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        with _embed_lock:
            return next(iter(self.model.query_embed(text))).tolist()


_get_lock = threading.Lock()
_emb = None


def get_embeddings() -> FastEmbedEmbeddings:
    global _emb
    with _get_lock:
        if _emb is None:
            _emb = FastEmbedEmbeddings(get_settings().embed_model)
        return _emb
