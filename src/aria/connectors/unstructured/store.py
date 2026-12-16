"""Hybrid Qdrant + BM25 document store with SQLite parent-chunk hydration."""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from aria.connectors.unstructured.chunker import (
    ParentChunk,
    hierarchical_chunk_document,
)
from aria.connectors.unstructured.embeddings import EmbeddingBackend, create_embedding_backend
from aria.connectors.unstructured.parsers import (
    SUPPORTED_EXTENSIONS,
    ParsedDocument,
    load_manifest_index,
    parse_document,
)
from aria.core.config import AriaSettings, get_settings
from aria.core.models import ModelFactory

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class IngestSummary(BaseModel):
    """Statistics returned after ingesting documents into the hybrid store."""

    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped_unchanged: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0


class RetrievedPassage(BaseModel):
    """Hydrated parent passage with citation metadata and hybrid retrieval score."""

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
    score: float
    matched_via: list[str] = Field(default_factory=list)

    def format_citation(self) -> str:
        """Format a compact inline citation string."""
        loc = f"p. {self.page_number}" if self.page_number else self.section_title
        return f"[source: {self.source_name}, {loc}]"


class HybridDocumentStore:
    """Manages hierarchical document indexing and hybrid vector + BM25 retrieval."""

    def __init__(
        self,
        *,
        qdrant_path: Path | str,
        sqlite_path: Path | str,
        embedding_backend: EmbeddingBackend,
        collection_name: str = "aria_documents",
    ) -> None:
        self.collection_name = collection_name
        self.embedding_backend = embedding_backend

        if str(qdrant_path) == ":memory:":
            self._qdrant = QdrantClient(location=":memory:")
        else:
            q_path = Path(qdrant_path)
            q_path.mkdir(parents=True, exist_ok=True)
            self._qdrant = QdrantClient(path=str(q_path))

        if str(sqlite_path) == ":memory:":
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            s_path = Path(sqlite_path)
            s_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(s_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_sqlite()

        self._bm25_dirty = True
        self._bm25: BM25Okapi | None = None
        self._bm25_rows: list[dict[str, Any]] = []

    @classmethod
    def from_settings(
        cls,
        settings: AriaSettings | None = None,
        *,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> HybridDocumentStore:
        """Construct a HybridDocumentStore from AriaSettings and datasources.yaml."""
        cfg = settings or get_settings()
        ds_cfg = cfg.load_datasources_yaml()
        vec_cfg = ds_cfg.get("unstructured", {}).get("vector_store", {})
        collection = str(vec_cfg.get("collection", "aria_documents"))

        backend = embedding_backend
        if backend is None:
            factory = ModelFactory(cfg)
            emb_spec = factory.resolve_embedding_spec()
            backend = create_embedding_backend(emb_spec, cfg)

        return cls(
            qdrant_path=cfg.qdrant_path,
            sqlite_path=cfg.rag_store_db,
            embedding_backend=backend,
            collection_name=collection,
        )

    def _init_sqlite(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ingested_docs (
                doc_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                source_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                fund_id TEXT,
                ticker TEXT,
                doc_date TEXT,
                title TEXT NOT NULL,
                ingested_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS parent_chunks (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                fund_id TEXT,
                ticker TEXT,
                doc_date TEXT,
                title TEXT NOT NULL,
                section_title TEXT NOT NULL,
                page_number INTEGER,
                text TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS child_chunks (
                chunk_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                fund_id TEXT,
                ticker TEXT,
                doc_date TEXT,
                title TEXT NOT NULL,
                section_title TEXT NOT NULL,
                page_number INTEGER,
                text TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def _ensure_collection(self) -> None:
        if not self._qdrant.collection_exists(self.collection_name):
            self._qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_backend.dimension,
                    distance=Distance.COSINE,
                ),
            )

    def _delete_doc(self, doc_id: str) -> None:
        rows = self._conn.execute(
            "SELECT chunk_id FROM child_chunks WHERE doc_id = ?",
            (doc_id,),
        ).fetchall()
        chunk_ids: list[int | str | UUID] = [str(r["chunk_id"]) for r in rows]
        if chunk_ids and self._qdrant.collection_exists(self.collection_name):
            self._qdrant.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=chunk_ids),
            )
        self._conn.execute("DELETE FROM child_chunks WHERE doc_id = ?", (doc_id,))
        self._conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
        self._conn.execute("DELETE FROM ingested_docs WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        self._bm25_dirty = True

    def index_document(self, doc: ParsedDocument) -> tuple[int, int, bool]:
        """Index a ParsedDocument if new or modified; returns (parents, children, indexed)."""
        existing = self._conn.execute(
            "SELECT content_hash FROM ingested_docs WHERE doc_id = ?",
            (doc.doc_id,),
        ).fetchone()
        if existing and str(existing["content_hash"]) == doc.content_hash:
            return 0, 0, False

        if existing:
            self._delete_doc(doc.doc_id)

        parents, children = hierarchical_chunk_document(doc)
        if not children:
            return 0, 0, False

        self._ensure_collection()
        vectors = self.embedding_backend.embed_documents([c.text for c in children])
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "parent_id": chunk.parent_id,
                    "doc_id": chunk.doc_id,
                    "source_name": chunk.source_name,
                    "doc_type": chunk.doc_type,
                    "fund_id": chunk.fund_id,
                    "ticker": chunk.ticker,
                    "date": chunk.date,
                    "title": chunk.title,
                    "section_title": chunk.section_title,
                    "page_number": chunk.page_number,
                },
            )
            for chunk, vec in zip(children, vectors, strict=True)
        ]
        self._qdrant.upsert(collection_name=self.collection_name, points=points)

        self._conn.execute(
            "INSERT INTO ingested_docs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                doc.doc_id,
                doc.source_name,
                doc.source_path,
                doc.content_hash,
                doc.doc_type,
                doc.fund_id,
                doc.ticker,
                doc.date,
                doc.title,
                datetime.now(UTC).isoformat(),
            ),
        )
        self._conn.executemany(
            "INSERT INTO parent_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    p.parent_id,
                    p.doc_id,
                    p.source_name,
                    p.doc_type,
                    p.fund_id,
                    p.ticker,
                    p.date,
                    p.title,
                    p.section_title,
                    p.page_number,
                    p.text,
                )
                for p in parents
            ],
        )
        self._conn.executemany(
            "INSERT INTO child_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    c.chunk_id,
                    c.parent_id,
                    c.doc_id,
                    c.source_name,
                    c.doc_type,
                    c.fund_id,
                    c.ticker,
                    c.date,
                    c.title,
                    c.section_title,
                    c.page_number,
                    c.text,
                )
                for c in children
            ],
        )
        self._conn.commit()
        self._bm25_dirty = True
        return len(parents), len(children), True

    def ingest_path(
        self,
        path: Path,
        *,
        metadata_override: dict[str, Any] | None = None,
    ) -> IngestSummary:
        """Ingest a single file or recursively ingest all supported docs in a directory."""
        summary = IngestSummary()
        if not path.exists():
            raise FileNotFoundError(f"Ingestion path not found: '{path}'")

        if path.is_file():
            files = [path]
            manifest: dict[str, dict[str, str]] = {}
            base_dir = path.parent
        else:
            files = sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            manifest = load_manifest_index(path)
            base_dir = path

        for file_path in files:
            summary.files_scanned += 1
            rel_key = str(file_path.relative_to(base_dir))
            entry = manifest.get(rel_key) or manifest.get(file_path.name)
            parsed = parse_document(
                file_path,
                metadata_override=metadata_override,
                manifest_entry=entry,
            )
            p_cnt, c_cnt, indexed = self.index_document(parsed)
            if indexed:
                summary.files_indexed += 1
                summary.parent_chunks += p_cnt
                summary.child_chunks += c_cnt
            else:
                summary.files_skipped_unchanged += 1
        return summary

    def stats(self) -> dict[str, int]:
        """Return total indexed documents, parent chunks, and child chunks."""
        d_row = self._conn.execute("SELECT COUNT(*) FROM ingested_docs").fetchone()
        p_row = self._conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()
        c_row = self._conn.execute("SELECT COUNT(*) FROM child_chunks").fetchone()
        return {
            "documents": int(d_row[0]) if d_row else 0,
            "parent_chunks": int(p_row[0]) if p_row else 0,
            "child_chunks": int(c_row[0]) if c_row else 0,
        }

    def _refresh_bm25(self) -> None:
        if not self._bm25_dirty:
            return
        rows = self._conn.execute(
            "SELECT chunk_id, parent_id, doc_type, fund_id, ticker, text FROM child_chunks"
        ).fetchall()
        self._bm25_rows = [dict(r) for r in rows]
        if self._bm25_rows:
            corpus = [_tokenize(str(r["text"])) for r in self._bm25_rows]
            self._bm25 = BM25Okapi(corpus)
        else:
            self._bm25 = None
        self._bm25_dirty = False

    def _matches_filters(
        self,
        row: dict[str, Any],
        *,
        ticker: str | None,
        fund_id: str | None,
        doc_type: str | None,
    ) -> bool:
        if ticker and (str(row.get("ticker") or "").upper() != ticker.upper()):
            return False
        if fund_id and (str(row.get("fund_id") or "").upper() != fund_id.upper()):
            return False
        return not (doc_type and (str(row.get("doc_type") or "").lower() != doc_type.lower()))

    def _build_qdrant_filter(
        self,
        *,
        ticker: str | None,
        fund_id: str | None,
        doc_type: str | None,
    ) -> Filter | None:
        must: list[Condition] = []
        if ticker:
            must.append(FieldCondition(key="ticker", match=MatchValue(value=ticker.upper())))
        if fund_id:
            must.append(FieldCondition(key="fund_id", match=MatchValue(value=fund_id.upper())))
        if doc_type:
            must.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type.lower())))
        return Filter(must=must) if must else None

    def _hydrate_parents(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        rows = self._conn.execute(
            f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
            parent_ids,
        ).fetchall()
        result: dict[str, ParentChunk] = {}
        for row in rows:
            parent = ParentChunk(
                parent_id=str(row["parent_id"]),
                doc_id=str(row["doc_id"]),
                source_name=str(row["source_name"]),
                doc_type=str(row["doc_type"]),
                fund_id=row["fund_id"],
                ticker=row["ticker"],
                date=row["doc_date"],
                title=str(row["title"]),
                section_title=str(row["section_title"]),
                page_number=row["page_number"],
                text=str(row["text"]),
            )
            result[parent.parent_id] = parent
        return result

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        ticker: str | None = None,
        fund_id: str | None = None,
        doc_type: str | None = None,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> list[RetrievedPassage]:
        """Hybrid dense + BM25 search with Reciprocal Rank Fusion and parent hydration."""
        if not query.strip():
            return []

        self._refresh_bm25()
        if not self._bm25_rows:
            return []

        candidate_limit = max(top_k * 4, 16)
        rrf_scores: dict[str, float] = {}
        matched_via: dict[str, set[str]] = {}

        # 1. Dense vector search (Qdrant)
        if self._qdrant.collection_exists(self.collection_name):
            q_vec = self.embedding_backend.embed_query(query)
            q_filter = self._build_qdrant_filter(
                ticker=ticker,
                fund_id=fund_id,
                doc_type=doc_type,
            )
            response = self._qdrant.query_points(
                collection_name=self.collection_name,
                query=q_vec,
                query_filter=q_filter,
                limit=candidate_limit,
                with_payload=True,
            )
            for rank, pt in enumerate(response.points, start=1):
                payload = pt.payload or {}
                pid = str(payload.get("parent_id", ""))
                if not pid:
                    continue
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + dense_weight / (rrf_k + rank)
                matched_via.setdefault(pid, set()).add("vector")

        # 2. Sparse lexical search (BM25)
        if self._bm25 is not None:
            q_tokens = _tokenize(query)
            if q_tokens:
                scores = self._bm25.get_scores(q_tokens)
                ranked_indices = sorted(
                    range(len(scores)),
                    key=lambda idx: float(scores[idx]),
                    reverse=True,
                )
                bm25_rank = 0
                for idx in ranked_indices:
                    if float(scores[idx]) <= 0.0:
                        break
                    row = self._bm25_rows[idx]
                    if not self._matches_filters(
                        row,
                        ticker=ticker,
                        fund_id=fund_id,
                        doc_type=doc_type,
                    ):
                        continue
                    bm25_rank += 1
                    pid = str(row["parent_id"])
                    rrf_scores[pid] = rrf_scores.get(pid, 0.0) + bm25_weight / (rrf_k + bm25_rank)
                    matched_via.setdefault(pid, set()).add("bm25")
                    if bm25_rank >= candidate_limit:
                        break

        if not rrf_scores:
            return []

        top_parent_ids = [
            pid
            for pid, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        ]
        parents = self._hydrate_parents(top_parent_ids)

        passages: list[RetrievedPassage] = []
        for pid in top_parent_ids:
            parent = parents.get(pid)
            if parent is None:
                continue
            passages.append(
                RetrievedPassage(
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    source_name=parent.source_name,
                    doc_type=parent.doc_type,
                    fund_id=parent.fund_id,
                    ticker=parent.ticker,
                    date=parent.date,
                    title=parent.title,
                    section_title=parent.section_title,
                    page_number=parent.page_number,
                    text=parent.text,
                    score=round(rrf_scores[pid], 5),
                    matched_via=sorted(matched_via.get(pid, set())),
                )
            )
        return passages

    def close(self) -> None:
        """Close local Qdrant and SQLite handles cleanly."""
        self._qdrant.close()
        self._conn.close()
