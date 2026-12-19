"""Tests for dual subgraphs, parallel Send fan-out, BaseStore memory, reflection, and HITL."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import Field

from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import DuckDBSource, StructuredConnectorRegistry
from aria.connectors.unstructured import EmbeddingBackend, HybridDocumentStore
from aria.core.config import AriaSettings
from aria.core.models import AgentRole, ModelFactory, ModelSpec
from aria.graphs import build_aria_graph
from aria.memory import AriaMemoryManager, SqliteStore, create_checkpointer, create_memory_store
from aria.seed import seed_all


class _HashEmbeddingBackend(EmbeddingBackend):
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


class _ToolAwareQueuedModel(BaseChatModel):
    queued_messages: list[AIMessage] = Field(default_factory=list)
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "tool-queued-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ToolAwareQueuedModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.call_count >= len(self.queued_messages):
            raise AssertionError(f"Unexpected LLM call #{self.call_count + 1}")
        msg = self.queued_messages[self.call_count]
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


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


def _setup_env(tmp_path: Path) -> tuple[StructuredConnectorRegistry, HybridDocumentStore]:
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
    store.ingest_path(docs_dir / "meeting_notes" / "IC_2026_Q3_AGTG.md")
    return reg, store


def test_sqlite_memory_store_persists_across_reopen(tmp_path: Path) -> None:
    mem_path = tmp_path / "memory.sqlite"
    store1 = create_memory_store(mem_path)
    mgr1 = AriaMemoryManager(store1)
    mgr1.update_preferences("analyst_a", {"preferred_format": "bullet_table"})
    mgr1.record_human_feedback(
        user_id="analyst_a",
        query="Check AGTG",
        feedback="Always include expense ratio alongside Sharpe.",
        approved=True,
    )
    mgr1.record_qa_summary(
        user_id="analyst_a",
        thread_id="t1",
        query="Compare AGTG and AUSV",
        summary="AUSV showed lower drawdown (-10.56%) than AGTG.",
        tickers=["AGTG", "AUSV"],
    )
    if isinstance(store1, SqliteStore):
        store1.close()

    store2 = create_memory_store(mem_path)
    try:
        mgr2 = AriaMemoryManager(store2)
        ctx = mgr2.recall_context("analyst_a", "AGTG expense ratio")
        assert ctx.preferences["preferred_format"] == "bullet_table"
        assert len(ctx.feedback_notes) == 1
        assert "expense ratio" in ctx.feedback_notes[0]
        assert len(ctx.historic_qa) == 1
        assert ctx.historic_qa[0]["tickers"] == ["AGTG", "AUSV"]
    finally:
        if isinstance(store2, SqliteStore):
            store2.close()


def test_specific_funds_parallel_send_personalize_reflection_and_summarize(
    tmp_path: Path,
) -> None:
    reg, doc_store = _setup_env(tmp_path)
    mem_store = create_memory_store(None)
    AriaMemoryManager(mem_store).update_preferences(
        "analyst_pro",
        {"preferred_format": "concise_bullets"},
    )

    sup_llm = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps(
                {
                    "rationale": "Specific fund AGTG needs SQL, RAG, and risk analytics.",
                    "route": "specific_funds",
                    "primary_agent": "analytics",
                    "target_tickers": ["AGTG"],
                    "needs_structured": True,
                    "needs_rag": True,
                    "needs_analytics": True,
                    "structured_query": "Fetch AGTG expense ratio and status.",
                    "rag_query": "Summarize Q3 IC notes for AGTG.",
                    "analytics_query": "Compute AGTG risk metrics.",
                }
            ),
            # 3. specific_funds_flow synthesize_draft
            "Draft combined AGTG insight with expense ratio and [source: IC_2026_Q3_AGTG.md].",
            # 4. personalize_answers (since preferences exist)
            "• Personalized AGTG insight [source: IC_2026_Q3_AGTG.md].",
            # 5. conversation_summarization
            json.dumps(
                {
                    "summary": (
                        "Reviewed AGTG fees, Sortino/drawdown, and Q3 IC concentration notes."
                    ),
                    "preferred_format": None,
                    "preferred_metrics": "Sortino",
                }
            ),
        ]
    )
    sql_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "sql": (
                        "SELECT ticker, expense_ratio_pct, status "
                        "FROM funds WHERE ticker = 'AGTG'"
                    ),
                    "explanation": "Fetch AGTG fee and status.",
                }
            ),
            "AGTG expense ratio is 1.16% and status is Open.",
        ]
    )
    rag_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "search_query": "AGTG Q3 IC concentration",
                    "ticker": "AGTG",
                    "fund_id": None,
                    "doc_type": "meeting_notes",
                }
            ),
            "IC flagged mega-cap semiconductor concentration [source: IC_2026_Q3_AGTG.md].",
        ]
    )
    analytics_llm = _ToolAwareQueuedModel(
        queued_messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_fund_risk_metrics",
                        "args": {"ticker": "AGTG", "months": 36},
                        "id": "call_agtg",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="AGTG 36M risk metrics computed."),
        ]
    )
    judge_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "faithfulness_score": 0.95,
                    "numerical_accuracy_score": 0.95,
                    "completeness_score": 0.9,
                    "overall_score": 0.94,
                    "passed": True,
                    "critique": "All figures and citations match collected tool outputs.",
                    "needs_human_escalation": False,
                    "escalation_reason": None,
                }
            )
        ]
    )

    try:
        graph = build_aria_graph(
            model_factory=_FakeModelFactory(
                {
                    "supervisor": sup_llm,
                    "structured": sql_llm,
                    "rag": rag_llm,
                    "analytics": analytics_llm,
                    "reflection": judge_llm,
                }
            ),
            registry=reg,
            doc_store=doc_store,
            api_registry=APIConnectorRegistry(),
            checkpointer=create_checkpointer(None),
            store=mem_store,
        )
        res = graph.invoke(
            {
                "user_id": "analyst_pro",
                "thread_id": "t-full",
                "user_query": "Full review of AGTG fees, risk metrics, and Q3 IC notes",
            },
            config=RunnableConfig(configurable={"thread_id": "t-full"}),
        )

        assert res["route"] == "specific_funds"
        assert res["structured_result"]["rows"][0]["ticker"] == "AGTG"
        assert res["rag_result"]["passages_count"] >= 1
        assert "AGTG" in res["analytics_result"]["metrics"]
        assert res["reflection"]["passed"] is True
        assert res["final_answer"].startswith("• Personalized AGTG insight")
        assert "Reviewed AGTG fees" in res["conversation_summary"]

        # Verify trace_events did not duplicate parent events across subgraph boundary
        nodes = [e.get("node") for e in res["trace_events"]]
        assert nodes.count("intent_check") == 1
        assert nodes.count("planning") == 1
        assert "specific_supervisor" in nodes
        assert "reflection_check" in nodes
        assert "conversation_summarization" in nodes

        # Verify long-term memory was updated
        recalled = AriaMemoryManager(mem_store).recall_context("analyst_pro", "AGTG")
        assert recalled.preferences.get("preferred_metrics") == "Sortino"
        assert len(recalled.historic_qa) == 1
    finally:
        doc_store.close()


def test_reflection_retry_then_pass_in_general_qa_flow(tmp_path: Path) -> None:
    reg, doc_store = _setup_env(tmp_path)
    mem_store = create_memory_store(None)

    sup_llm = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps(
                {
                    "rationale": "Universe screening goes to general_qa_flow.",
                    "route": "general_qa",
                    "primary_agent": "structured",
                    "target_tickers": [],
                    "needs_structured": True,
                    "needs_rag": False,
                    "needs_analytics": False,
                    "structured_query": "Count open Equity funds.",
                }
            ),
            # conversation_summarization
            json.dumps(
                {
                    "summary": "Counted open Equity funds after reflection correction.",
                    "preferred_format": None,
                    "preferred_metrics": None,
                }
            ),
        ]
    )
    sql_llm = _QueuedChatModel(
        responses=[
            # Attempt 1
            json.dumps(
                {
                    "sql": "SELECT COUNT(*) AS cnt FROM funds WHERE asset_class = 'Equity'",
                    "explanation": "Count Equity funds.",
                }
            ),
            "Incomplete draft missing Open filter.",
            # Retry attempt 2 (addresses critique)
            json.dumps(
                {
                    "sql": (
                        "SELECT COUNT(*) AS cnt FROM funds "
                        "WHERE asset_class = 'Equity' AND status = 'Open'"
                    ),
                    "explanation": "Count Open Equity funds.",
                }
            ),
            "Verified count of Open Equity funds returned.",
        ]
    )
    judge_llm = _QueuedChatModel(
        responses=[
            # Fail 1st pass (score < 0.7 -> retry)
            json.dumps(
                {
                    "faithfulness_score": 0.6,
                    "numerical_accuracy_score": 0.7,
                    "completeness_score": 0.4,
                    "overall_score": 0.55,
                    "passed": False,
                    "critique": "Missing status = 'Open' filter in SQL.",
                    "needs_human_escalation": False,
                }
            ),
            # Pass 2nd pass
            json.dumps(
                {
                    "faithfulness_score": 0.95,
                    "numerical_accuracy_score": 1.0,
                    "completeness_score": 0.95,
                    "overall_score": 0.96,
                    "passed": True,
                    "critique": "Verified with Open status filter.",
                    "needs_human_escalation": False,
                }
            ),
        ]
    )

    try:
        graph = build_aria_graph(
            model_factory=_FakeModelFactory(
                {"supervisor": sup_llm, "structured": sql_llm, "reflection": judge_llm}
            ),
            registry=reg,
            doc_store=doc_store,
            api_registry=APIConnectorRegistry(),
            checkpointer=create_checkpointer(None),
            store=mem_store,
        )
        res = graph.invoke(
            {"user_query": "How many Open Equity funds are in the universe?"},
            config=RunnableConfig(configurable={"thread_id": "t-retry"}),
        )
        assert res["reflection_retry_count"] == 1
        assert res["reflection"]["passed"] is True
        assert "Verified count of Open Equity funds" in res["final_answer"]
    finally:
        doc_store.close()


def test_reflection_escalation_and_toolresult_userreview_interrupts(tmp_path: Path) -> None:
    reg, doc_store = _setup_env(tmp_path)
    mem_store = create_memory_store(None)

    sup_llm = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps(
                {
                    "rationale": "Universe query routes to general_qa_flow.",
                    "route": "general_qa",
                    "primary_agent": "structured",
                    "target_tickers": [],
                    "needs_structured": True,
                    "needs_rag": False,
                    "needs_analytics": False,
                    "structured_query": "Get AGTG AUM.",
                }
            ),
            json.dumps(
                {
                    "summary": "Reviewed AGTG AUM with specialist sign-off.",
                    "preferred_format": None,
                    "preferred_metrics": None,
                }
            ),
        ]
    )
    sql_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "sql": "SELECT ticker, aum_millions FROM funds WHERE ticker = 'AGTG'",
                    "explanation": "Fetch AGTG AUM.",
                }
            ),
            "Draft AGTG AUM summary.",
        ]
    )
    judge_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "faithfulness_score": 0.5,
                    "numerical_accuracy_score": 0.5,
                    "completeness_score": 0.5,
                    "overall_score": 0.5,
                    "passed": False,
                    "critique": "Edge case requires human specialist sign-off.",
                    "needs_human_escalation": True,
                    "escalation_reason": "Low confidence edge case.",
                }
            )
        ]
    )

    try:
        graph = build_aria_graph(
            model_factory=_FakeModelFactory(
                {"supervisor": sup_llm, "structured": sql_llm, "reflection": judge_llm}
            ),
            registry=reg,
            doc_store=doc_store,
            api_registry=APIConnectorRegistry(),
            checkpointer=create_checkpointer(None),
            store=mem_store,
        )
        cfg = RunnableConfig(configurable={"thread_id": "t-hitl-escalate"})

        # 1. Pauses at toolresult_userreview
        paused_review = graph.invoke(
            {
                "user_id": "analyst_hitl",
                "user_query": "Check AGTG AUM",
                "hitl_review_results": True,
            },
            config=cfg,
        )
        assert paused_review["__interrupt__"][0].value["type"] == "toolresult_userreview"

        # 2. Resume toolresult_userreview with feedback -> escalates to human_review
        paused_escalate = graph.invoke(
            Command(resume={"approved": True, "feedback": "Double check unit is $M."}),
            config=cfg,
        )
        assert paused_escalate["__interrupt__"][0].value["type"] == "human_review"

        # 3. Specialist edits and approves final answer
        finished = graph.invoke(
            Command(
                resume={
                    "approved": True,
                    "edited_answer": "Specialist-verified AGTG AUM ($M).",
                    "feedback": "Verified against custodian sheet.",
                }
            ),
            config=cfg,
        )
        assert finished["human_review_approved"] is True
        assert finished["final_answer"] == "Specialist-verified AGTG AUM ($M)."

        recalled = AriaMemoryManager(mem_store).recall_context("analyst_hitl", "custodian unit")
        assert len(recalled.feedback_notes) == 2
    finally:
        doc_store.close()
