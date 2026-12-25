"""CLI: python -m career_pilot.ingest  -> (re)build the Chroma index from data/docs (run scripts/build_data.py first)."""
from collections import Counter

from .vectorstore import build_index

if __name__ == "__main__":
    vs, chunks = build_index()
    by_type = Counter(c.metadata["doc_type"] for c in chunks)
    print(f"Indexed {len(chunks)} chunks from {len({c.metadata['doc_id'] for c in chunks})} documents: {dict(by_type)}")
