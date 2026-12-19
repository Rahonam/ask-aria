"""Personalization, LLM-as-a-judge reflection, and conversation summarization."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from aria.core.llm_utils import invoke_structured_with_fallback
from aria.memory.store import AriaMemoryManager, MemoryContext


class ReflectionEvaluation(BaseModel):
    """Structured LLM-as-a-judge quality verification result."""

    faithfulness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="1.0 if every claim is grounded in retrieved tool/SQL/RAG outputs.",
    )
    numerical_accuracy_score: float = Field(
        ge=0.0,
        le=1.0,
        description="1.0 if all numbers, tickers, and metrics exactly match tool outputs.",
    )
    completeness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="1.0 if all parts of the analyst question are addressed (or honestly flagged).",
    )
    overall_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall weighted quality score between 0.0 and 1.0.",
    )
    passed: bool = Field(
        description="True if the draft answer is accurate, grounded, and ready to deliver."
    )
    critique: str = Field(
        description="Concise explanation of any unsupported claims, missing pieces, or pass reason."
    )
    needs_human_escalation: bool = Field(
        default=False,
        description="True only for high-risk discrepancies or edge cases needing human sign-off.",
    )
    escalation_reason: str | None = Field(
        default=None,
        description="Reason for human review escalation when needs_human_escalation is true.",
    )


class ConversationSummaryUpdate(BaseModel):
    """Rolling conversation summary and any newly stated analyst preferences."""

    summary: str = Field(
        description="Concise 1-2 sentence summary of the analyst query and verified answer."
    )
    preferred_format: str | None = Field(
        default=None,
        description="Formatting preference ONLY if explicitly requested (e.g. 'bullet_table').",
    )
    preferred_metrics: str | None = Field(
        default=None,
        description="Metric preference ONLY if explicitly stated by the analyst.",
    )


_PERSONALIZE_SYSTEM_PROMPT = """You tailor a verified investment research answer to an analyst's
saved preferences and prior feedback.
Rules:
1. Preserve EVERY number, ticker, SQL finding, and [source: ...] citation verbatim.
2. NEVER add new facts or numbers not in the draft answer.
3. Apply only the formatting, tone, or emphasis requested in the analyst profile/feedback."""

_REFLECTION_SYSTEM_PROMPT = """You are Ask ARIA's Quality & Oversight LLM-as-a-Judge.
Verify the Draft Answer strictly against the Collected Tool Evidence.

Rules:
1. Check that tickers, metrics, and figures in the Draft Answer match the Collected Evidence.
2. Check that qualitative claims preserve citations or match the retrieved excerpts.
3. If the Draft Answer honestly reports an empty query result, missing DB table, or external API
   HTTP/auth error (e.g. 401/402/403) without inventing numbers, mark `passed = true` with high
   faithfulness (>= 0.85).
4. Mark `passed = false` ONLY if the draft fabricates numbers, contradicts tool outputs, or omits
   a major part of the question that IS present in the evidence."""


def personalize_answer(
    *,
    query: str,
    draft_answer: str,
    memory_ctx: MemoryContext,
    llm: BaseChatModel,
) -> tuple[str, bool]:
    """Adapt draft_answer using stored preferences/feedback; returns (answer, was_personalized)."""
    if not memory_ctx.preferences and not memory_ctx.feedback_notes:
        return draft_answer, False

    pref_block = json.dumps(memory_ctx.preferences, indent=2) if memory_ctx.preferences else "{}"
    fb_block = (
        "\n".join(f"- {note}" for note in memory_ctx.feedback_notes)
        if memory_ctx.feedback_notes
        else "None"
    )
    msg = llm.invoke(
        [
            SystemMessage(content=_PERSONALIZE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Analyst Question: {query}\n\n"
                    f"Saved Preferences:\n{pref_block}\n\n"
                    f"Prior Human Feedback:\n{fb_block}\n\n"
                    f"Draft Answer:\n{draft_answer}"
                )
            ),
        ]
    )
    personalized = msg.content if isinstance(msg.content, str) else str(msg.content)
    return personalized.strip() or draft_answer, True


def _build_evidence_bundle(
    *,
    structured_result: dict[str, Any] | None,
    analytics_result: dict[str, Any] | None,
    rag_result: dict[str, Any] | None,
    sql_error: str | None = None,
) -> str:
    sections: list[str] = []
    if sql_error:
        sections.append(f"SQL Guardrail/Error: {sql_error}")
    if structured_result:
        rows_preview = (structured_result.get("rows") or [])[:15]
        sections.append(
            f"SQL Executed: {structured_result.get('sql', '')}\n"
            f"SQL Rows ({structured_result.get('row_count', 0)}): "
            f"{json.dumps(rows_preview)}"
        )
    if analytics_result:
        sections.append(
            f"Analytics Tools Used: {analytics_result.get('tools_used', [])}\n"
            f"Analytics Metrics: {json.dumps(analytics_result.get('metrics', {}))}\n"
            f"Analytics Summary: {analytics_result.get('summary', '')}"
        )
    if rag_result:
        citations = rag_result.get("citations") or []
        cite_preview = [
            {"tag": c.get("citation_tag"), "excerpt": c.get("excerpt")}
            for c in citations[:6]
        ]
        sections.append(
            f"RAG Passages ({rag_result.get('passages_count', 0)}): "
            f"{json.dumps(cite_preview)}"
        )
    return "\n\n".join(sections) if sections else "No tool outputs collected."


def evaluate_reflection(
    *,
    query: str,
    draft_answer: str,
    llm: BaseChatModel,
    structured_result: dict[str, Any] | None = None,
    analytics_result: dict[str, Any] | None = None,
    rag_result: dict[str, Any] | None = None,
    sql_error: str | None = None,
    score_threshold: float = 0.7,
) -> ReflectionEvaluation:
    """Run LLM-as-a-judge verification against collected SQL, analytics, and RAG evidence."""
    evidence = _build_evidence_bundle(
        structured_result=structured_result,
        analytics_result=analytics_result,
        rag_result=rag_result,
        sql_error=sql_error,
    )
    eval_result = invoke_structured_with_fallback(
        llm,
        ReflectionEvaluation,
        system_prompt=_REFLECTION_SYSTEM_PROMPT,
        user_prompt=(
            f"Analyst Question: {query}\n\n"
            f"Collected Tool Evidence:\n{evidence}\n\n"
            f"Draft Answer:\n{draft_answer}"
        ),
    )
    passed = (
        eval_result.passed
        and eval_result.overall_score >= score_threshold
        and not eval_result.needs_human_escalation
    )
    return eval_result.model_copy(update={"passed": passed})


def summarize_and_persist_turn(
    *,
    user_id: str,
    thread_id: str,
    query: str,
    final_answer: str,
    tickers: list[str],
    llm: BaseChatModel,
    memory_manager: AriaMemoryManager,
) -> ConversationSummaryUpdate:
    """Summarize the completed turn and update long-term BaseStore memory."""
    update = invoke_structured_with_fallback(
        llm,
        ConversationSummaryUpdate,
        system_prompt=(
            "Summarize the investment research turn in 1-2 concise sentences and extract "
            "explicit formatting/metric preferences ONLY if the user directly stated them."
        ),
        user_prompt=f"Query: {query}\n\nAnswer:\n{final_answer[:1500]}",
    )
    memory_manager.record_qa_summary(
        user_id=user_id,
        thread_id=thread_id,
        query=query,
        summary=update.summary,
        tickers=tickers,
    )
    pref_updates: dict[str, Any] = {}
    if update.preferred_format:
        pref_updates["preferred_format"] = update.preferred_format
    if update.preferred_metrics:
        pref_updates["preferred_metrics"] = update.preferred_metrics
    if pref_updates:
        memory_manager.update_preferences(user_id, pref_updates)
    return update
