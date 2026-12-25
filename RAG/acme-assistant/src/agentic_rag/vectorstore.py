from __future__ import annotations

import threading

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .chunking import chunk_documents, load_documents
from .config import get_settings
from .embeddings import get_embeddings


_lock = threading.Lock()
_stores: dict[str, Chroma] = {}


def get_vectorstore(collection: str = "policies") -> Chroma:
    """One cached Chroma handle per collection (thread-safe: the agent runs tools in parallel)."""
    with _lock:
        if collection not in _stores:
            _stores[collection] = _make(collection)
        return _stores[collection]


def _make(collection: str) -> Chroma:
    s = get_settings()
    return Chroma(collection_name=collection, embedding_function=get_embeddings(),
                  persist_directory=str(s.chroma_dir), collection_metadata={"hnsw:space": "cosine"})


def build_index(collection: str = "policies", chunk_size: int | None = None, chunk_overlap: int | None = None,
                reset: bool = True) -> tuple[Chroma, list[Document]]:
    chunks = chunk_documents(load_documents(), chunk_size, chunk_overlap)
    vs = get_vectorstore(collection)
    if reset:
        vs.reset_collection()
    vs.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return vs, chunks


def all_chunks(collection: str = "policies") -> list[Document]:
    vs = get_vectorstore(collection)
    got = vs.get(include=["documents", "metadatas"])
    return [Document(page_content=t, metadata=m) for t, m in zip(got["documents"], got["metadatas"])]
