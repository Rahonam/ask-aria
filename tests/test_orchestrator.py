"""Tests for the LangGraph orchestrator, NL2SQL self-repair, and HITL interrupts."""

from __future__ import annotations

import json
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
from aria.core.config import AriaSettings
from aria.core.models import AgentRole, ModelFactory, ModelSpec
from aria.graphs import build_aria_graph
from aria.memory import create_checkpointer
from aria.seed import seed_all


class _QueuedChatModel(BaseChatModel):
    """Deterministic fake BaseChatModel returning queued string responses."""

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
    """ModelFactory returning role-keyed _QueuedChatModel instances without hitting Ollama."""

    def __init__(
        self,
        models: dict[str, BaseChatModel],
        settings: AriaSettings | None = None,
    ) -> None:
        super().__init__(settings or AriaSettings())
        self._models = models

    def get_chat_model(
        self,
        role: AgentRole,
        override: str | ModelSpec | None = None,
        preset_name: str | None = None,
    ) -> BaseChatModel:
        return self._models[role]


def _make_registry(tmp_path: Path) -> StructuredConnectorRegistry:
    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=30, seed=42)
    reg = StructuredConnectorRegistry(default_source="aria_duckdb")
    reg.register(DuckDBSource(name="aria_duckdb", path=db_path))
    return reg


def test_orchestrator_happy_path_and_sql_self_correction(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    supervisor_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "needs_clarification": False,
                    "question": None,
                    "reason": "Query specifies asset class and metric.",
                }
            ),
            json.dumps(
                {
                    "route": "general_qa",
                    "target_tickers": [],
                    "rationale": "Broad equity fund screening.",
                }
            ),
        ]
    )
    structured_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "sql": "SELECT ticker, nonexistent_col FROM funds LIMIT 3",
                    "explanation": "Initial attempt with invalid column.",
                }
            ),
            json.dumps(
                {
                    "sql": (
                        "SELECT ticker, fund_name, sharpe_3y FROM funds "
                        "WHERE asset_class = 'Equity' ORDER BY sharpe_3y DESC LIMIT 3"
                    ),
                    "explanation": "Top 3 Equity funds ranked by 3-year Sharpe ratio.",
                }
            ),
            "Top 3 Equity funds by 3-year Sharpe ratio retrieved successfully.",
        ]
    )

    factory = _FakeModelFactory({"supervisor": supervisor_llm, "structured": structured_llm})
    graph = build_aria_graph(
        model_factory=factory,
        registry=registry,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        enable_reflection=False,
        enable_summarization=False,
    )

    config: RunnableConfig = {"configurable": {"thread_id": "t-happy"}}
    result = graph.invoke(
        {"user_query": "Top 3 Equity funds by 3-year Sharpe ratio"},
        config=config,
    )

    assert result["route"] == "general_qa"
    assert result["structured_result"]["row_count"] == 3
    assert result["structured_result"]["attempts"] == 2
    assert "Top 3 Equity funds" in result["final_answer"]


def test_orchestrator_clarification_interrupt_and_resume(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    supervisor_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "needs_clarification": True,
                    "question": "Which fund ticker or asset class would you like to check?",
                    "reason": "Missing target fund or metric.",
                }
            ),
            json.dumps(
                {
                    "route": "specific_funds",
                    "target_tickers": ["AGTG"],
                    "rationale": "Analyst clarified ticker AGTG.",
                }
            ),
        ]
    )
    structured_llm = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "sql": (
                        "SELECT ticker, fund_name, return_1y_pct, sharpe_3y "
                        "FROM funds WHERE ticker = 'AGTG'"
                    ),
                    "explanation": "Fetch performance metrics for AGTG.",
                }
            ),
            "AGTG (Aria Global Tech Growth Fund) metrics retrieved.",
        ]
    )

    factory = _FakeModelFactory({"supervisor": supervisor_llm, "structured": structured_llm})
    graph = build_aria_graph(
        model_factory=factory,
        registry=registry,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(tmp_path / "ckpt.sqlite"),
        enable_reflection=False,
        enable_summarization=False,
    )

    config: RunnableConfig = {"configurable": {"thread_id": "t-clarify"}}
    paused = graph.invoke({"user_query": "How is the fund doing?"}, config=config)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "clarification_needed"
    assert supervisor_llm.call_count == 1

    resumed = graph.invoke(Command(resume="Check AGTG"), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["route"] == "specific_funds"
    assert resumed["target_tickers"] == ["AGTG"]
    assert resumed["structured_result"]["rows"][0]["ticker"] == "AGTG"
    assert supervisor_llm.call_count == 2


def test_orchestrator_hitl_sql_confirm_approve_edit_and_decline(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)

    sup1 = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps({"route": "specific_funds", "target_tickers": ["AGTG"], "rationale": "OK"}),
        ]
    )
    str1 = _QueuedChatModel(
        responses=[
            json.dumps(
                {
                    "sql": "SELECT ticker FROM funds WHERE ticker = 'AGTG'",
                    "explanation": "Fetch AGTG ticker.",
                }
            ),
            "Edited SQL returned AGTG and AUSV.",
        ]
    )
    graph1 = build_aria_graph(
        model_factory=_FakeModelFactory({"supervisor": sup1, "structured": str1}),
        registry=registry,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        enable_reflection=False,
        enable_summarization=False,
    )
    cfg1: RunnableConfig = {"configurable": {"thread_id": "t-edit"}}
    paused = graph1.invoke(
        {"user_query": "Show AGTG", "hitl_confirm_sql": True},
        config=cfg1,
    )
    assert paused["__interrupt__"][0].value["type"] == "toolcall_userconfirm"

    resumed = graph1.invoke(
        Command(
            resume={
                "approved": True,
                "edited_sql": (
                    "SELECT ticker FROM funds WHERE ticker IN ('AGTG', 'AUSV') ORDER BY ticker"
                ),
            }
        ),
        config=cfg1,
    )
    assert [r["ticker"] for r in resumed["structured_result"]["rows"]] == ["AGTG", "AUSV"]

    sup2 = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps({"route": "general_qa", "target_tickers": [], "rationale": "OK"}),
        ]
    )
    str2 = _QueuedChatModel(
        responses=[
            json.dumps({"sql": "SELECT COUNT(*) AS n FROM funds", "explanation": "Count funds."}),
        ]
    )
    graph2 = build_aria_graph(
        model_factory=_FakeModelFactory({"supervisor": sup2, "structured": str2}),
        registry=registry,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        enable_reflection=False,
        enable_summarization=False,
    )
    cfg2: RunnableConfig = {"configurable": {"thread_id": "t-decline"}}
    paused2 = graph2.invoke(
        {"user_query": "Count all funds", "hitl_confirm_sql": True},
        config=cfg2,
    )
    assert paused2["__interrupt__"][0].value["type"] == "toolcall_userconfirm"

    declined = graph2.invoke(
        Command(resume={"approved": False, "reason": "Wrong table selected."}),
        config=cfg2,
    )
    assert declined["sql_approved"] is False
    assert "Wrong table selected." in declined["final_answer"]
