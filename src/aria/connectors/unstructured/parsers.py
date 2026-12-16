"""Multi-format document parsers for PDF, DOCX, Markdown, TXT, and EML."""

from __future__ import annotations

import hashlib
import json
import re
from email import policy
from email.parser import Parser
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pydantic import BaseModel, Field
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".md", ".txt", ".eml"})

_FUND_ID_RE = re.compile(r"\b(ARIA-\d{4})\b", re.IGNORECASE)
_TICKER_BRACKET_RE = re.compile(r"\[([A-Z]{3,5})\s*/\s*(ARIA-\d{4})\]")
_TICKER_PAREN_RE = re.compile(r"\(([A-Z]{3,5})\)")
_TICKER_CONTEXT_RE = re.compile(r"\b(?:for|ticker|fund)\s+([A-Z]{3,5})\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class ParsedSection(BaseModel):
    """A logical section or page extracted from a document."""

    text: str
    section_title: str = "Body"
    page_number: int | None = None


class ParsedDocument(BaseModel):
    """Normalized parsed document ready for hierarchical chunking."""

    doc_id: str
    content_hash: str
    source_name: str
    source_path: str
    doc_type: str = "uploaded_doc"
    fund_id: str | None = None
    ticker: str | None = None
    date: str | None = None
    title: str
    sections: list[ParsedSection] = Field(default_factory=list)


def load_manifest_index(docs_dir: Path) -> dict[str, dict[str, str]]:
    """Load optional manifest.json metadata keyed by relative path and filename."""
    manifest_path = docs_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    index: dict[str, dict[str, str]] = {}
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and "path" in entry:
                rel = str(entry["path"])
                str_entry = {str(k): str(v) for k, v in entry.items()}
                index[rel] = str_entry
                index[Path(rel).name] = str_entry
    return index


def _infer_doc_type(path: Path) -> str:
    """Infer document type from file path."""
    lower_parts = {p.lower() for p in path.parts}
    suffix = path.suffix.lower()
    if "one_pagers" in lower_parts or "one_pager" in path.stem.lower():
        return "one_pager"
    if "meeting_notes" in lower_parts or "ic_" in path.stem.lower():
        return "meeting_notes"
    if "emails" in lower_parts or suffix == ".eml":
        return "email"
    if "macro_briefs" in lower_parts or "macro" in path.stem.lower():
        return "macro_brief"
    return "uploaded_doc"


def _infer_fund_metadata(text: str, path: Path) -> tuple[str | None, str | None]:
    """Infer fund metadata from text and file path."""
    fund_id: str | None = None
    ticker: str | None = None

    bracket_match = _TICKER_BRACKET_RE.search(text)
    if bracket_match:
        ticker = bracket_match.group(1).upper()
        fund_id = bracket_match.group(2).upper()

    if fund_id is None:
        fund_match = _FUND_ID_RE.search(text)
        if fund_match:
            fund_id = fund_match.group(1).upper()

    if ticker is None:
        paren_match = _TICKER_PAREN_RE.search(text)
        if paren_match:
            ticker = paren_match.group(1).upper()
        else:
            ctx_match = _TICKER_CONTEXT_RE.search(text)
            if ctx_match:
                ticker = ctx_match.group(1).upper()
            else:
                stem_parts = path.stem.split("_")
                for part in stem_parts:
                    if 3 <= len(part) <= 5 and part.isalpha() and part.isupper():
                        ticker = part
                        break
    return fund_id, ticker


def _parse_pdf(path: Path) -> tuple[str | None, list[ParsedSection]]:
    """Parse a PDF file into sections."""
    reader = PdfReader(str(path))
    sections: list[ParsedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            sections.append(
                ParsedSection(
                    text=txt,
                    section_title=f"Page {idx}",
                    page_number=idx,
                )
            )
    title = None
    if reader.metadata and getattr(reader.metadata, "title", None):
        title = str(reader.metadata.title).strip() or None
    return title, sections


def _parse_docx(path: Path) -> tuple[str | None, list[ParsedSection]]:
    """Parse a DOCX file into sections."""
    doc = DocxDocument(str(path))
    sections: list[ParsedSection] = []
    current_heading = "Body"
    buffer: list[str] = []
    doc_title: str | None = None

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style else "") or ""
        if style_name.lower().startswith("heading"):
            if buffer:
                sections.append(
                    ParsedSection(text="\n".join(buffer), section_title=current_heading)
                )
                buffer = []
            current_heading = text
            if doc_title is None and "1" in style_name:
                doc_title = text
        else:
            buffer.append(text)

    if buffer:
        sections.append(ParsedSection(text="\n".join(buffer), section_title=current_heading))

    for tbl_idx, table in enumerate(doc.tables, start=1):
        rows_txt = [
            " | ".join(cell.text.strip() for cell in row.cells)
            for row in table.rows
        ]
        table_text = "\n".join(r for r in rows_txt if r.strip())
        if table_text:
            sections.append(
                ParsedSection(text=table_text, section_title=f"Table {tbl_idx}")
            )

    return doc_title, sections


def _parse_markdown(path: Path) -> tuple[str | None, list[ParsedSection]]:
    """Parse a Markdown file into sections."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    sections: list[ParsedSection] = []
    current_heading = "Overview"
    buffer: list[str] = []
    doc_title: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            # infer heading level
            level = len(stripped) - len(stripped.lstrip("#"))
            heading_text = stripped.lstrip("#").strip()
            if level == 1 and doc_title is None and heading_text:
                doc_title = heading_text
            if buffer:
                text_block = "\n".join(buffer).strip()
                if text_block:
                    sections.append(
                        ParsedSection(text=text_block, section_title=current_heading)
                    )
                buffer = []
            if heading_text:
                current_heading = heading_text
        else:
            buffer.append(line)

    if buffer:
        text_block = "\n".join(buffer).strip()
        if text_block:
            sections.append(ParsedSection(text=text_block, section_title=current_heading))

    return doc_title, sections


def _parse_eml(path: Path) -> tuple[str | None, str | None, list[ParsedSection]]:
    """Parse an EML file into sections."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    msg = Parser(policy=policy.default).parsestr(raw)
    subject = str(msg.get("Subject", "")).strip() or path.stem
    sender = str(msg.get("From", "")).strip()
    recipient = str(msg.get("To", "")).strip()
    msg_date = str(msg.get("Date", "")).strip() or None

    body_text = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                payload = part.get_content()
                if isinstance(payload, str):
                    body_text = payload.strip()
                    break
        if not body_text:
            for part in msg.walk():
                if part.get_content_type() == "text/html":
                    payload = part.get_content()
                    if isinstance(payload, str):
                        body_text = _HTML_TAG_RE.sub(" ", payload).strip()
                        break
    else:
        payload = msg.get_content()
        body_text = payload.strip() if isinstance(payload, str) else str(payload)

    header_lines = [
        f"Subject: {subject}",
        f"From: {sender}" if sender else "",
        f"To: {recipient}" if recipient else "",
        f"Date: {msg_date}" if msg_date else "",
    ]
    header_block = "\n".join(line for line in header_lines if line)
    combined = f"{header_block}\n\n{body_text}".strip()
    return subject, msg_date, [ParsedSection(text=combined, section_title="Email Body")]


def _parse_txt(path: Path) -> tuple[str | None, list[ParsedSection]]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None, []
    return None, [ParsedSection(text=text, section_title="Document")]


def parse_document(
    path: Path,
    *,
    metadata_override: dict[str, Any] | None = None,
    manifest_entry: dict[str, str] | None = None,
) -> ParsedDocument:
    """Parse a supported document file into normalized sections and metadata."""
    resolved = path.resolve()
    suffix = resolved.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document format '{suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    raw_bytes = resolved.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    doc_id = hashlib.sha256(f"{resolved.name}:{content_hash}".encode()).hexdigest()[:16]

    parsed_title: str | None = None
    parsed_date: str | None = None
    sections: list[ParsedSection] = []

    if suffix == ".pdf":
        parsed_title, sections = _parse_pdf(resolved)
    elif suffix == ".docx":
        parsed_title, sections = _parse_docx(resolved)
    elif suffix == ".md":
        parsed_title, sections = _parse_markdown(resolved)
    elif suffix == ".eml":
        parsed_title, parsed_date, sections = _parse_eml(resolved)
    else:
        parsed_title, sections = _parse_txt(resolved)

    full_text = "\n".join(s.text for s in sections)
    inferred_fund_id, inferred_ticker = _infer_fund_metadata(full_text, resolved)

    meta: dict[str, Any] = {}
    if manifest_entry:
        meta.update(manifest_entry)
    if metadata_override:
        meta.update({k: v for k, v in metadata_override.items() if v is not None})

    return ParsedDocument(
        doc_id=doc_id,
        content_hash=content_hash,
        source_name=resolved.name,
        source_path=str(path),
        doc_type=str(meta.get("doc_type") or _infer_doc_type(resolved)),
        fund_id=meta.get("fund_id") or inferred_fund_id,
        ticker=meta.get("ticker") or inferred_ticker,
        date=meta.get("date") or parsed_date,
        title=str(meta.get("title") or parsed_title or resolved.stem),
        sections=sections,
    )
