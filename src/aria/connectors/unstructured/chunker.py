"""Hierarchical parent-child chunking for structured context hydration."""

from __future__ import annotations

import uuid

from pydantic import BaseModel

from aria.connectors.unstructured.parsers import ParsedDocument


class ParentChunk(BaseModel):
    """Coarse parent section hydrated for LLM synthesis."""

    parent_id: str
    doc_id: str
    source_name: str
    doc_type: str
    fund_id: str | None = None
    ticker: str | None = None
    date: str | None = None
    title: str
    section_title: str
    page_number: int | None = None
    text: str


class ChildChunk(BaseModel):
    """Fine-grained child chunk indexed for dense and lexical retrieval."""

    chunk_id: str
    parent_id: str
    doc_id: str
    source_name: str
    doc_type: str
    fund_id: str | None = None
    ticker: str | None = None
    date: str | None = None
    title: str
    section_title: str
    page_number: int | None = None
    text: str


def _split_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into chunks with overlap.
    :param text: Text to split.
    :param max_chars: Maximum number of characters per chunk.
    :param overlap: Number of characters to overlap between chunks.
    :return: List of chunks."""
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    chunks: list[str] = []
    start = 0
    step_floor = max(1, max_chars // 3)
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        if end < len(clean):
            # Prefer splitting on sentence or word boundary
            boundary = max(
                clean.rfind(". ", start + step_floor, end),
                clean.rfind(" ", start + step_floor, end),
            )
            if boundary > start:
                end = boundary + 1
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def hierarchical_chunk_document(
    doc: ParsedDocument,
    *,
    parent_max_chars: int = 1600,
    child_max_chars: int = 420,
    child_overlap: int = 60,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Split a ParsedDocument into linked parent sections and precision child chunks. 
    :param doc: Parsed document.
    :param parent_max_chars: Maximum number of characters per parent chunk.
    :param child_max_chars: Maximum number of characters per child chunk.
    :param child_overlap: Number of characters to overlap between child chunks.
    :return: Tuple of parent and child chunks."""
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    parent_idx = 0
    child_idx = 0
    label = doc.ticker or doc.fund_id or doc.doc_type

    for section in doc.sections:
        parent_slices = _split_with_overlap(
            section.text,
            max_chars=parent_max_chars,
            overlap=120,
        )
        for p_slice in parent_slices:
            parent_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.doc_id}:p:{parent_idx}"))
            parent_idx += 1

            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    source_name=doc.source_name,
                    doc_type=doc.doc_type,
                    fund_id=doc.fund_id,
                    ticker=doc.ticker,
                    date=doc.date,
                    title=doc.title,
                    section_title=section.section_title,
                    page_number=section.page_number,
                    text=p_slice,
                )
            )

            child_slices = _split_with_overlap(
                p_slice,
                max_chars=child_max_chars,
                overlap=child_overlap,
            )
            for c_slice in child_slices:
                chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.doc_id}:c:{child_idx}"))
                child_idx += 1
                contextual_text = f"{doc.title} [{label}] ({section.section_title}): {c_slice}"
                children.append(
                    ChildChunk(
                        chunk_id=chunk_id,
                        parent_id=parent_id,
                        doc_id=doc.doc_id,
                        source_name=doc.source_name,
                        doc_type=doc.doc_type,
                        fund_id=doc.fund_id,
                        ticker=doc.ticker,
                        date=doc.date,
                        title=doc.title,
                        section_title=section.section_title,
                        page_number=section.page_number,
                        text=contextual_text,
                    )
                )

    return parents, children
