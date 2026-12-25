"""Load policy markdown files and split them into citation-ready chunks."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import get_settings


def parse_policy(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    return meta, m.group(2)


def load_documents(policies_dir: Path | None = None) -> list[Document]:
    d = policies_dir or get_settings().policies_dir
    docs = []
    for p in sorted(d.glob("*.md")):
        meta, body = parse_policy(p)
        docs.append(Document(page_content=body, metadata={**meta, "source": p.name}))
    return docs


def chunk_documents(docs: list[Document], chunk_size: int | None = None, chunk_overlap: int | None = None,
                    by_section: bool = True) -> list[Document]:
    s = get_settings()
    size, overlap = chunk_size or s.chunk_size, chunk_overlap if chunk_overlap is not None else s.chunk_overlap
    rec = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    md = MarkdownHeaderTextSplitter([("#", "title_h"), ("##", "section")], strip_headers=True)
    out: list[Document] = []
    for d in docs:
        pieces = md.split_text(d.page_content) if by_section else [Document(page_content=d.page_content)]
        n = 0
        for piece in pieces:
            section = piece.metadata.get("section", "Overview")
            for txt in rec.split_text(piece.page_content):
                # Prepend a header so the chunk stays self-describing for retrieval.
                content = f"[{d.metadata['doc_id']}] {d.metadata['title']} > {section}\n{txt}"
                out.append(Document(page_content=content, metadata={
                    **d.metadata, "section": section, "chunk_id": f"{d.metadata['doc_id']}#{n}"}))
                n += 1
    return out
