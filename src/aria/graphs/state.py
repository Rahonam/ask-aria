"""LangGraph state and decision schemas for Ask ARIA."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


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

    route: Literal["general_qa", "specific_funds"] = Field(
        description=(
            "'general_qa' for broad fund screening, rankings, or universe metadata; "
            "'specific_funds' for deep analysis of named funds/tickers."
        )
    )
    target_tickers: list[str] = Field(
        default_factory=list,
        description="Explicit fund tickers or IDs mentioned in the query, if any.",
    )
    needs_structured: bool = Field(
        default=True,
        description="True if quantitative metrics, screening, or database tables are needed.",
    )
    needs_rag: bool = Field(
        default=False,
        description=(
            "True if qualitative documents (IC meeting notes, emails, one-pagers, macro briefs) "
            "are needed."
        ),
    )
    structured_query: str | None = Field(
        default=None,
        description=(
            "Focused sub-question containing ONLY the quantitative/database part when "
            "needs_structured is true (do NOT include document/email/meeting-note parts)."
        ),
    )
    rag_query: str | None = Field(
        default=None,
        description=(
            "Focused sub-question containing ONLY the qualitative document/email/meeting-note "
            "part when needs_rag is true."
        ),
    )
    rationale: str = Field(description="Short rationale for the selected route.")


class AriaState(TypedDict, total=False):
    """Shared state flowing through the Ask ARIA LangGraph orchestrator."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    clarification_needed: bool
    clarification_resolved: bool
    clarification_question: str | None
    route: Literal["general_qa", "specific_funds"] | None
    target_tickers: list[str]
    needs_structured: bool
    needs_rag: bool
    structured_query: str | None
    rag_query: str | None
    selected_source: str
    hitl_confirm_sql: bool
    proposed_sql: str | None
    proposed_sql_explanation: str | None
    schema_context: str | None
    sql_attempts: int
    sql_approved: bool | None
    sql_decline_reason: str | None
    structured_result: dict[str, Any] | None
    rag_result: dict[str, Any] | None
    final_answer: str | None
    model_overrides: dict[str, str]
    trace_events: Annotated[list[dict[str, Any]], operator.add]
