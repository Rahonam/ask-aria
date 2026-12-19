"""Tests for document parsers, hierarchical chunking, hybrid RAG store, and RAG routing."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from fpdf import FPDF
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from pydantic import Field

from aria.agents.rag_agent import run_unstructured_rag_agent
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import DuckDBSource, StructuredConnectorRegistry
from aria.connectors.unstructured import (
    EmbeddingBackend,
    HybridDocumentStore,
    hierarchical_chunk_document,
    parse_document,
)
from aria.core.config import AriaSettings
from aria.core.models import AgentRole, ModelFactory, ModelSpec
from aria.graphs import build_aria_graph
from aria.memory import create_checkpointer
from aria.seed import seed_all


class _HashEmbeddingBackend(EmbeddingBackend):
    """Fast deterministic offline embedding backend for unit and integration tests."""

    def __init__(self, dim: int = 64) -> None:
        self.model_name = "test-hash-64d"
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = text.lower().split()
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self._dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _QueuedChatModel(BaseChatModel):
    responses: list[str] = Field(default_factory=list)
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "queued-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.call_count >= len(self.responses):
            raise AssertionError(f"Unexpected LLM call #{self.call_count + 1}")
        text = self.responses[self.call_count]
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class _FakeModelFactory(ModelFactory):
    def __init__(self, models: dict[str, BaseChatModel]) -> None:
        super().__init__(AriaSettings())
        self._models = models

    def get_chat_model(
        self,
        role: AgentRole,
        override: str | ModelSpec | None = None,
        preset_name: str | None = None,
    ) -> BaseChatModel:
        return self._models[role]


def test_parse_all_supported_formats(tmp_path: Path) -> None:
    # 1. PDF
    pdf_path = tmp_path / "AGTG_one_pager.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, "Aria Global Tech Growth Fund (AGTG) ARIA-0001 focuses on AI capex.")
    pdf.output(str(pdf_path))
    parsed_pdf = parse_document(pdf_path)
    assert parsed_pdf.doc_type == "one_pager"
    assert parsed_pdf.ticker == "AGTG"
    assert parsed_pdf.fund_id == "ARIA-0001"
    assert "AI capex" in parsed_pdf.sections[0].text

    # 2. DOCX
    docx_path = tmp_path / "memo.docx"
    doc = DocxDocument()
    doc.add_heading("Liquidity Assessment", level=1)
    doc.add_paragraph("Committee noted 4.2% cash buffer for APCR (ARIA-0007).")
    doc.save(str(docx_path))
    parsed_docx = parse_document(docx_path)
    assert parsed_docx.ticker == "APCR"
    assert parsed_docx.fund_id == "ARIA-0007"
    assert parsed_docx.sections[0].section_title == "Liquidity Assessment"

    # 3. Markdown
    md_path = tmp_path / "IC_2026_Q3_AUSV.md"
    md_path.write_text(
        "# IC Notes (AUSV)\n\n## Risks\nTracking error remained tight at 1.9%.\n",
        encoding="utf-8",
    )
    parsed_md = parse_document(md_path)
    assert parsed_md.doc_type == "meeting_notes"
    assert parsed_md.ticker == "AUSV"
    assert any(s.section_title == "Risks" for s in parsed_md.sections)

    # 4. EML
    eml_path = tmp_path / "rebate.eml"
    eml_path.write_text(
        "From: desk@aria.local\n"
        "To: team@aria.local\n"
        "Date: 2026-10-12\n"
        "Subject: [AGTG / ARIA-0001] Fee Rebate Update\n\n"
        "Manager offered a 7 bps institutional fee rebate.",
        encoding="utf-8",
    )
    parsed_eml = parse_document(eml_path)
    assert parsed_eml.doc_type == "email"
    assert parsed_eml.ticker == "AGTG"
    assert parsed_eml.fund_id == "ARIA-0001"
    assert "7 bps" in parsed_eml.sections[0].text

    # 5. TXT
    txt_path = tmp_path / "note.txt"
    txt_path.write_text("Plain text research memo on ESG mandates.", encoding="utf-8")
    parsed_txt = parse_document(txt_path)
    assert parsed_txt.doc_type == "uploaded_doc"
    assert "ESG mandates" in parsed_txt.sections[0].text


def test_hierarchical_chunker_links_children_to_parents(tmp_path: Path) -> None:
    md_path = tmp_path / "IC_2026_Q3_AGTG.md"
    long_para = " ".join(["Semiconductor concentration risk was reviewed by IC."] * 35)
    md_path.write_text(f"# IC Notes (AGTG)\n\n## Discussion\n{long_para}\n", encoding="utf-8")

    parsed = parse_document(md_path)
    parents, children = hierarchical_chunk_document(
        parsed,
        parent_max_chars=900,
        child_max_chars=260,
        child_overlap=40,
    )
    assert len(parents) >= 2
    assert len(children) > len(parents)
    parent_ids = {p.parent_id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)
    assert all(len(c.text) <= 360 for c in children)


def test_hybrid_store_ingest_idempotency_and_filtered_search(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    db_path = tmp_path / "funds.duckdb"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=30, seed=42)

    store = HybridDocumentStore(
        qdrant_path=tmp_path / "qdrant",
        sqlite_path=tmp_path / "rag.sqlite",
        embedding_backend=_HashEmbeddingBackend(),
    )
    try:
        first = store.ingest_path(docs_dir)
        assert first.files_scanned == 105
        assert first.files_indexed == 105
        assert first.files_skipped_unchanged == 0
        assert first.parent_chunks >= 105
        assert first.child_chunks >= first.parent_chunks

        # Re-ingesting unchanged docs should skip all
        second = store.ingest_path(docs_dir)
        assert second.files_indexed == 0
        assert second.files_skipped_unchanged == 105

        # Filtered hybrid search
        hits = store.search(
            "semiconductor concentration liquidity stress-test",
            top_k=3,
            ticker="AGTG",
            doc_type="meeting_notes",
        )
        assert len(hits) >= 1
        assert hits[0].ticker == "AGTG"
        assert hits[0].doc_type == "meeting_notes"
        assert hits[0].source_name == "IC_2026_Q3_AGTG.md"
        assert "bm25" in hits[0].matched_via or "vector" in hits[0].matched_via
    finally:
        store.close()


def test_rag_agent_synthesizes_citations_and_relaxes_filters(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=tmp_path / "funds.duckdb", docs_dir=docs_dir, num_funds=30, seed=42)

    store = HybridDocumentStore(
        qdrant_path=":memory:",
        sqlite_path=":memory:",
        embedding_backend=_HashEmbeddingBackend(),
    )
    try:
        store.ingest_path(docs_dir / "emails" / "update_AGTG_01.eml")
        rag_llm = _QueuedChatModel(
            responses=[
                # Intentionally request doc_type='meeting_notes' even though only email is indexed
                # to test progressive filter relaxation
                json.dumps(
                    {
                        "search_query": "institutional fee rebate",
                        "ticker": "AGTG",
                        "fund_id": None,
                        "doc_type": "meeting_notes",
                    }
                ),
                (
                    "AGTG offered a 7 bps institutional fee rebate "
                    "[source: update_AGTG_01.eml, Email Body]."
                ),
            ]
        )
        out = run_unstructured_rag_agent(
            query="Did AGTG offer any fee rebate in Q3?",
            llm=rag_llm,
            doc_store=store,
        )
        assert out.passages_count == 1
        assert out.applied_filters == {"ticker": "AGTG"}
        assert out.citations[0].source_name == "update_AGTG_01.eml"
        assert "[source: update_AGTG_01.eml" in out.summary
    finally:
        store.close()


def test_orchestrator_rag_only_and_dual_structured_plus_rag(tmp_path: Path) -> None:
    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=30, seed=42)

    reg = StructuredConnectorRegistry(default_source="aria_duckdb")
    reg.register(DuckDBSource(name="aria_duckdb", path=db_path))

    store = HybridDocumentStore(
        qdrant_path=":memory:",
        sqlite_path=":memory:",
        embedding_backend=_HashEmbeddingBackend(),
    )
    try:
        store.ingest_path(docs_dir / "meeting_notes" / "IC_2026_Q3_AGTG.md")

        # 1. RAG-only route
        sup_rag_only = _QueuedChatModel(
            responses=[
                json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
                json.dumps(
                    {
                        "route": "specific_funds",
                        "target_tickers": ["AGTG"],
                        "needs_structured": False,
                        "needs_rag": True,
                        "rationale": "Qualitative IC meeting note lookup.",
                    }
                ),
            ]
        )
        rag_llm_1 = _QueuedChatModel(
            responses=[
                json.dumps(
                    {
                        "search_query": "IC Q3 concerns liquidity concentration",
                        "ticker": "AGTG",
                        "fund_id": None,
                        "doc_type": "meeting_notes",
                    }
                ),
                (
                    "IC flagged semiconductor concentration "
                    "[source: IC_2026_Q3_AGTG.md, Discussion Summary]."
                ),
            ]
        )
        g1 = build_aria_graph(
            model_factory=_FakeModelFactory({"supervisor": sup_rag_only, "rag": rag_llm_1}),
            registry=reg,
            doc_store=store,
            api_registry=APIConnectorRegistry(),
            checkpointer=create_checkpointer(None),
            enable_reflection=False,
            enable_summarization=False,
        )
        res1 = g1.invoke(
            {"user_query": "What did the IC note about AGTG in Q3?"},
            config=RunnableConfig(configurable={"thread_id": "t-rag-only"}),
        )
        assert res1.get("structured_result") is None
        assert res1["rag_result"]["passages_count"] >= 1
        assert "IC_2026_Q3_AGTG.md" in res1["final_answer"]

        # 2. Combined Structured + RAG route
        sup_both = _QueuedChatModel(
            responses=[
                json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
                json.dumps(
                    {
                        "route": "specific_funds",
                        "target_tickers": ["AGTG"],
                        "needs_structured": True,
                        "needs_rag": True,
                        "rationale": "Needs SQL performance metrics and IC meeting notes.",
                    }
                ),
                (
                    "Combined insight: AGTG Sharpe & Q3 IC note "
                    "[source: IC_2026_Q3_AGTG.md, Discussion Summary]."
                ),
            ]
        )
        sql_llm = _QueuedChatModel(
            responses=[
                json.dumps(
                    {
                        "sql": (
                            "SELECT ticker, sharpe_3y, expense_ratio_pct "
                            "FROM funds WHERE ticker = 'AGTG'"
                        ),
                        "explanation": "Fetch AGTG Sharpe and expense ratio.",
                    }
                ),
                "AGTG quantitative metrics retrieved.",
            ]
        )
        rag_llm_2 = _QueuedChatModel(
            responses=[
                json.dumps(
                    {
                        "search_query": "AGTG Q3 IC concerns",
                        "ticker": "AGTG",
                        "fund_id": None,
                        "doc_type": "meeting_notes",
                    }
                ),
                (
                    "IC flagged semiconductor concentration "
                    "[source: IC_2026_Q3_AGTG.md, Discussion Summary]."
                ),
            ]
        )
        g2 = build_aria_graph(
            model_factory=_FakeModelFactory(
                {"supervisor": sup_both, "structured": sql_llm, "rag": rag_llm_2}
            ),
            registry=reg,
            doc_store=store,
            api_registry=APIConnectorRegistry(),
            checkpointer=create_checkpointer(None),
            enable_reflection=False,
            enable_summarization=False,
        )
        res2 = g2.invoke(
            {"user_query": "Show AGTG Sharpe ratio and summarize Q3 IC meeting concerns."},
            config=RunnableConfig(configurable={"thread_id": "t-both"}),
        )
        assert res2["structured_result"]["rows"][0]["ticker"] == "AGTG"
        assert res2["rag_result"]["passages_count"] >= 1
        assert "Combined insight" in res2["final_answer"]
    finally:
        store.close()
