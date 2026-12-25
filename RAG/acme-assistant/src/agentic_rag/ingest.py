"""CLI: python -m agentic_rag.ingest  -> (re)build the Chroma index from data/policies."""
from .vectorstore import build_index

if __name__ == "__main__":
    vs, chunks = build_index()
    print(f"Indexed {len(chunks)} chunks from {len({c.metadata['doc_id'] for c in chunks})} documents")
