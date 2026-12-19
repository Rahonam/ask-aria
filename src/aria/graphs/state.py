"""LangGraph state and decision schemas for Ask ARIA."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


def merge_dict_lists(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Append delta dict items without duplicating parent prefixes across subgraphs."""
    if not left:
        return list(right)
    if len(right) >= len(left) and right[: len(left)] == left:
        return list(right)
    return [*left, *right]


class ClarificationDecision(BaseModel):
    """Result of evaluating whether an analyst query has enough context."""

    needs_clarification: bool = Field(
        description="True only if the query is too vague to search or analyze any funds/metrics."
    )
    question: str | None = Field(
        default=None,
        description="Specific, concise question to ask the analyst when clarification is needed.",
    )
    reason: str = Field(description="Brief justification for the decision.")


class RouteDecision(BaseModel):
    """Top-level planner routing decision."""

    rationale: str = Field(
        description="One concise sentence (max 20 words) explaining which agent(s) are needed."
    )
    route: Literal["general_qa", "specific_funds"] = Field(
        description=(
            "'general_qa' for broad screening, counts, or macro/API questions; "
            "'specific_funds' for deep analysis of named funds/tickers."
        )
    )
    primary_agent: Literal["structured", "rag", "analytics"] = Field(
        default="structured",
        description=(
            "Primary agent: 'structured' (local SQL DB), 'rag' (notes/emails/PDFs), "
            "or 'analytics' (quant metrics, charts, or External API tools)."
        ),
    )
    target_tickers: list[str] = Field(
        default_factory=list,
        description="Explicit fund tickers or IDs mentioned in the query, if any.",
    )
    needs_structured: bool = Field(
        default=False,
        description=(
            "True ONLY if local SQL tables (funds, performance, holdings) can answer the query."
        ),
    )
    needs_rag: bool = Field(
        default=False,
        description=(
            "True if qualitative documents (IC meeting notes, emails, one-pagers, macro briefs) "
            "are needed."
        ),
    )
    needs_analytics: bool = Field(
        default=False,
        description=(
            "True if quantitative risk modeling, charting/plotting, Python calculation, "
            "or ANY Matching External API Tool is needed."
        ),
    )
    structured_query: str | None = Field(
        default=None,
        description="Focused SQL sub-question when needs_structured is true, else null.",
    )
    rag_query: str | None = Field(
        default=None,
        description="Focused document-search sub-question when needs_rag is true, else null.",
    )
    analytics_query: str | None = Field(
        default=None,
        description=(
            "Focused quant/charting/External-API sub-question when needs_analytics is true, "
            "else null."
        ),
    )


class AriaState(TypedDict, total=False):
    """Shared state flowing through the Ask ARIA LangGraph orchestrator."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    thread_id: str
    user_query: str
    clarification_needed: bool
    clarification_resolved: bool
    clarification_question: str | None
    route: Literal["general_qa", "specific_funds"] | None
    target_tickers: list[str]
    needs_structured: bool
    needs_rag: bool
    needs_analytics: bool
    structured_query: str | None
    rag_query: str | None
    analytics_query: str | None
    selected_source: str
    hitl_confirm_sql: bool
    hitl_review_results: bool
    enable_reflection: bool
    enable_summarization: bool
    proposed_sql: str | None
    proposed_sql_explanation: str | None
    schema_context: str | None
    sql_attempts: int
    sql_approved: bool | None
    sql_decline_reason: str | None
    sql_error: str | None
    structured_result: dict[str, Any] | None
    rag_result: dict[str, Any] | None
    analytics_result: dict[str, Any] | None
    artifacts: Annotated[list[dict[str, Any]], merge_dict_lists]
    memory_context: dict[str, Any] | None
    draft_answer: str | None
    final_answer: str | None
    reflection: dict[str, Any] | None
    reflection_retry_count: int
    reflection_critique: str | None
    max_reflection_retries: int
    escalation_score_threshold: float
    human_review_approved: bool | None
    conversation_summary: str | None
    model_overrides: dict[str, str]
    trace_events: Annotated[list[dict[str, Any]], merge_dict_lists]
