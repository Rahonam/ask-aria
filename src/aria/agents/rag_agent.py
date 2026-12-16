"""Unstructured Data RAG Agent: filter extraction, hybrid retrieval, and cited synthesis."""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from aria.connectors.unstructured.store import HybridDocumentStore, RetrievedPassage
from aria.core.llm_utils import invoke_structured_with_fallback


class _RagQueryPlan(BaseModel):
    search_query: str = Field(
        description="Concise semantic and keyword query for searching research documents."
    )
    ticker: str | None = Field(
        default=None,
        description="Uppercase fund ticker (e.g. AGTG) if the question targets a specific fund.",
    )
    fund_id: str | None = Field(
        default=None,
        description="Fund ID like ARIA-0001 if explicitly mentioned, else null.",
    )
    doc_type: Literal["one_pager", "meeting_notes", "email", "macro_brief"] | None = Field(
        default=None,
        description="Optional document category filter when targeting a specific doc type.",
    )


class RagCitation(BaseModel):
    """Citation metadata for a retrieved document passage."""

    source_name: str
    doc_type: str
    ticker: str | None = None
    fund_id: str | None = None
    date: str | None = None
    section_title: str
    page_number: int | None = None
    score: float
    excerpt: str
    citation_tag: str


class RagAgentOutput(BaseModel):
    """Structured output produced by the Unstructured Data RAG Agent."""

    search_query: str
    applied_filters: dict[str, str] = Field(default_factory=dict)
    passages_count: int = 0
    citations: list[RagCitation] = Field(default_factory=list)
    summary: str


_QUERY_PLAN_SYSTEM_PROMPT = """You prepare search queries and optional metadata filters for an
investment research document store containing:
- `one_pager`: Fund one-pagers (investment thesis, fees, risks)
- `meeting_notes`: Investment Committee (IC) Q3 meeting notes
- `email`: Analyst & manager due-diligence emails
- `macro_brief`: Macro and sector strategy briefs

Extract a focused `search_query` and set `ticker`, `fund_id`, or `doc_type` ONLY when clearly
specified by the user's question. Leave `doc_type` as null when multiple document types
(e.g. meeting notes and emails) or general research are requested."""

_RAG_SYNTHESIS_SYSTEM_PROMPT = """You are Ask ARIA's Unstructured Research Analyst.
Answer the user's question using ONLY the provided document excerpts.
Rules:
1. Cite every factual claim inline using the exact tag shown on each passage,
   e.g. [source: IC_2026_Q3_AGTG.md, Discussion Summary].
2. Do NOT fabricate facts, numbers, dates, or citations not present in the excerpts.
3. If the excerpts do not fully answer the question, explicitly note what is missing."""


def _search_with_fallback(
    doc_store: HybridDocumentStore,
    *,
    search_query: str,
    ticker: str | None,
    fund_id: str | None,
    doc_type: str | None,
    top_k: int,
) -> tuple[list[RetrievedPassage], dict[str, str]]:
    filters_used: dict[str, str] = {}
    if ticker:
        filters_used["ticker"] = ticker
    if fund_id:
        filters_used["fund_id"] = fund_id
    if doc_type:
        filters_used["doc_type"] = doc_type

    passages = doc_store.search(
        search_query,
        top_k=top_k,
        ticker=ticker,
        fund_id=fund_id,
        doc_type=doc_type,
    )
    if passages:
        return passages, filters_used

    # Relax doc_type first while keeping fund scope
    if doc_type and (ticker or fund_id):
        passages = doc_store.search(
            search_query,
            top_k=top_k,
            ticker=ticker,
            fund_id=fund_id,
            doc_type=None,
        )
        if passages:
            relaxed = {k: v for k, v in filters_used.items() if k != "doc_type"}
            return passages, relaxed

    # Relax all filters if strict metadata match yielded nothing
    if filters_used:
        passages = doc_store.search(search_query, top_k=top_k)
        return passages, {}

    return [], {}


def run_unstructured_rag_agent(
    *,
    query: str,
    llm: BaseChatModel,
    doc_store: HybridDocumentStore,
    target_tickers: list[str] | None = None,
    top_k: int = 4,
) -> RagAgentOutput:
    """Extract metadata filters, retrieve parent passages, and synthesize with citations."""
    plan = invoke_structured_with_fallback(
        llm,
        _RagQueryPlan,
        system_prompt=_QUERY_PLAN_SYSTEM_PROMPT,
        user_prompt=f"Analyst Question: {query}",
    )

    resolved_ticker = plan.ticker.upper() if plan.ticker else None
    if resolved_ticker is None and target_tickers and len(target_tickers) == 1:
        candidate = target_tickers[0].strip().upper()
        if not candidate.startswith("ARIA-"):
            resolved_ticker = candidate

    passages, applied_filters = _search_with_fallback(
        doc_store,
        search_query=plan.search_query or query,
        ticker=resolved_ticker,
        fund_id=plan.fund_id.upper() if plan.fund_id else None,
        doc_type=plan.doc_type,
        top_k=top_k,
    )

    if not passages:
        return RagAgentOutput(
            search_query=plan.search_query or query,
            applied_filters=applied_filters,
            passages_count=0,
            citations=[],
            summary=(
                "No matching documents were found in the unstructured knowledge base. "
                "Run `aria ingest` to index research documents or upload new files."
            ),
        )

    citations: list[RagCitation] = []
    context_blocks: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        tag = passage.format_citation()
        excerpt = passage.text[:260] + ("..." if len(passage.text) > 260 else "")
        citations.append(
            RagCitation(
                source_name=passage.source_name,
                doc_type=passage.doc_type,
                ticker=passage.ticker,
                fund_id=passage.fund_id,
                date=passage.date,
                section_title=passage.section_title,
                page_number=passage.page_number,
                score=passage.score,
                excerpt=excerpt,
                citation_tag=tag,
            )
        )
        context_blocks.append(
            f"Passage {idx} {tag} (type={passage.doc_type}, ticker={passage.ticker or 'N/A'}, "
            f"date={passage.date or 'N/A'}):\n{passage.text}"
        )

    synthesis_prompt = (
        f"Analyst Question: {query}\n\n"
        "Retrieved Document Passages:\n"
        + "\n\n---\n\n".join(context_blocks)
        + "\n\nProvide a concise, well-structured synthesis with inline citations."
    )
    msg = llm.invoke(
        [
            SystemMessage(content=_RAG_SYNTHESIS_SYSTEM_PROMPT),
            HumanMessage(content=synthesis_prompt),
        ]
    )
    summary = msg.content if isinstance(msg.content, str) else str(msg.content)

    return RagAgentOutput(
        search_query=plan.search_query or query,
        applied_filters=applied_filters,
        passages_count=len(passages),
        citations=citations,
        summary=summary,
    )
