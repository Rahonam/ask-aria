"""Modular LangGraph subgraphs: general_qa_flow and specific_funds_flow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt

from aria.agents.analytics_agent import run_analytics_agent
from aria.agents.rag_agent import run_unstructured_rag_agent
from aria.agents.reflection import (
    evaluate_reflection,
    personalize_answer,
)
from aria.agents.structured_agent import (
    confirm_sql_with_user,
    execute_structured_sql,
    prepare_structured_sql,
)
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import SQLValidationError, StructuredConnectorRegistry
from aria.connectors.unstructured.store import HybridDocumentStore
from aria.core.models import AgentRole, ModelFactory
from aria.graphs.state import AriaState
from aria.memory.store import AriaMemoryManager, MemoryContext


def latest_user_query(state: AriaState) -> str:
    """Extract the active analyst query from state or message history."""
    explicit = state.get("user_query")
    if explicit:
        return explicit
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def _with_critique(query: str, state: AriaState) -> str:
    critique = state.get("reflection_critique")
    if critique:
        return f"{query}\n\nReflection Critique to Address: {critique}"
    return query


class _SubgraphRuntime:
    """Shared node implementations reused across general_qa_flow and specific_funds_flow."""

    def __init__(
        self,
        *,
        factory: ModelFactory,
        connectors: StructuredConnectorRegistry,
        get_doc_store: Callable[[], HybridDocumentStore],
        apis: APIConnectorRegistry,
        memory_manager: AriaMemoryManager,
        default_enable_reflection: bool,
        default_max_retries: int,
        default_score_threshold: float,
    ) -> None:
        self.factory = factory
        self.connectors = connectors
        self.get_doc_store = get_doc_store
        self.apis = apis
        self.memory_manager = memory_manager
        self.default_enable_reflection = default_enable_reflection
        self.default_max_retries = default_max_retries
        self.default_score_threshold = default_score_threshold

    def model_for(self, role: AgentRole, state: AriaState) -> Any:
        overrides = state.get("model_overrides") or {}
        return self.factory.get_chat_model(role, override=overrides.get(role))

    def recall_memory(self, state: AriaState) -> MemoryContext:
        user_id = state.get("user_id") or "default_analyst"
        query = latest_user_query(state)
        return self.memory_manager.recall_context(user_id, query, limit=3)

    def structured_prepare_node(self, state: AriaState) -> dict[str, Any]:
        query = _with_critique(
            state.get("structured_query") or latest_user_query(state),
            state,
        )
        llm = self.model_for("structured", state)
        try:
            source_name, schema_context, sql, explanation, attempts = prepare_structured_sql(
                query=query,
                llm=llm,
                registry=self.connectors,
                source_name=state.get("selected_source"),
            )
        except SQLValidationError as exc:
            return {
                "selected_source": state.get("selected_source") or self.connectors.default_source,
                "sql_approved": False,
                "sql_error": str(exc),
                "trace_events": [{"node": "structured_prepare", "error": str(exc)}],
            }
        return {
            "selected_source": source_name,
            "schema_context": schema_context,
            "proposed_sql": sql,
            "proposed_sql_explanation": explanation,
            "sql_attempts": attempts,
            "sql_approved": True,
            "sql_error": None,
            "trace_events": [
                {
                    "node": "structured_prepare",
                    "source": source_name,
                    "sql": sql,
                    "attempts": attempts,
                }
            ],
        }

    def toolcall_userconfirm_node(self, state: AriaState) -> dict[str, Any]:
        source = self.connectors.get(state.get("selected_source"))
        sql = state.get("proposed_sql") or ""
        explanation = state.get("proposed_sql_explanation") or ""
        approved, final_sql, decline_reason = confirm_sql_with_user(
            sql=sql,
            explanation=explanation,
            source=source,
        )
        return {
            "sql_approved": approved,
            "proposed_sql": final_sql,
            "sql_decline_reason": decline_reason or None,
            "trace_events": [
                {
                    "node": "toolcall_userconfirm",
                    "approved": approved,
                    "sql": final_sql,
                }
            ],
        }

    def structured_execute_node(self, state: AriaState) -> dict[str, Any]:
        query = _with_critique(
            state.get("structured_query") or latest_user_query(state),
            state,
        )
        llm = self.model_for("structured", state)
        output = execute_structured_sql(
            query=query,
            sql=state.get("proposed_sql") or "",
            explanation=state.get("proposed_sql_explanation") or "",
            schema_context=state.get("schema_context") or "",
            llm=llm,
            registry=self.connectors,
            source_name=state.get("selected_source"),
            initial_attempts=state.get("sql_attempts") or 1,
        )
        return {
            "structured_result": output.model_dump(),
            "trace_events": [
                {
                    "node": "structured_execute",
                    "row_count": output.row_count,
                    "sql": output.sql,
                    "attempts": output.attempts,
                }
            ],
        }

    def structured_worker_node(self, state: AriaState) -> dict[str, Any]:
        prep = self.structured_prepare_node(state)
        if prep.get("sql_error"):
            return prep
        merged_state: AriaState = {**state, **prep}  # type: ignore[typeddict-item]
        exec_out = self.structured_execute_node(merged_state)
        return {
            "proposed_sql": prep["proposed_sql"],
            "proposed_sql_explanation": prep["proposed_sql_explanation"],
            "schema_context": prep["schema_context"],
            "sql_attempts": prep["sql_attempts"],
            "sql_approved": True,
            "sql_error": None,
            "structured_result": exec_out["structured_result"],
            "trace_events": [*prep["trace_events"], *exec_out["trace_events"]],
        }

    def rag_node(self, state: AriaState) -> dict[str, Any]:
        query = _with_critique(
            state.get("rag_query") or latest_user_query(state),
            state,
        )
        llm = self.model_for("rag", state)
        output = run_unstructured_rag_agent(
            query=query,
            llm=llm,
            doc_store=self.get_doc_store(),
            target_tickers=state.get("target_tickers"),
        )
        return {
            "rag_result": output.model_dump(),
            "trace_events": [
                {
                    "node": "rag_retrieve",
                    "search_query": output.search_query,
                    "applied_filters": output.applied_filters,
                    "passages_count": output.passages_count,
                }
            ],
        }

    def analytics_node(self, state: AriaState) -> dict[str, Any]:
        query = _with_critique(
            state.get("analytics_query") or latest_user_query(state),
            state,
        )
        llm = self.model_for("analytics", state)
        output = run_analytics_agent(
            query=query,
            llm=llm,
            registry=self.connectors,
            api_registry=self.apis,
            source_name=state.get("selected_source"),
        )
        artifacts = [
            {"type": "vegalite_chart", "spec": spec}
            for spec in output.chart_specs
        ]
        return {
            "analytics_result": output.model_dump(),
            "artifacts": artifacts,
            "trace_events": [
                {
                    "node": "analytics_run",
                    "tools_used": output.tools_used,
                    "charts_generated": len(output.chart_specs),
                }
            ],
        }

    def toolresult_userreview_node(self, state: AriaState) -> dict[str, Any]:
        if not state.get("hitl_review_results"):
            return {}

        structured = state.get("structured_result") or {}
        analytics = state.get("analytics_result") or {}
        rag = state.get("rag_result") or {}
        payload = {
            "type": "toolresult_userreview",
            "structured_summary": structured.get("summary"),
            "structured_sql": structured.get("sql"),
            "analytics_summary": analytics.get("summary"),
            "rag_summary": rag.get("summary"),
        }
        decision = interrupt(payload)

        user_id = state.get("user_id") or "default_analyst"
        query = latest_user_query(state)
        approved = True
        feedback_note = ""
        if isinstance(decision, bool):
            approved = decision
        elif isinstance(decision, dict):
            approved = bool(decision.get("approved", True))
            feedback_note = str(decision.get("feedback") or "").strip()
        elif isinstance(decision, str):
            norm = decision.strip().lower()
            if norm in {"n", "no", "reject", "rejected", "false"}:
                approved = False
            elif norm not in {"y", "yes", "ok", "approve", "approved", "true", ""}:
                feedback_note = decision.strip()

        if feedback_note:
            self.memory_manager.record_human_feedback(
                user_id=user_id,
                query=query,
                feedback=feedback_note,
                approved=approved,
                stage="toolresult_userreview",
            )
        return {
            "reflection_critique": feedback_note or state.get("reflection_critique"),
            "trace_events": [
                {
                    "node": "toolresult_userreview",
                    "approved": approved,
                    "feedback": feedback_note or None,
                }
            ],
        }

    def synthesize_draft_node(self, state: AriaState) -> dict[str, Any]:
        structured = state.get("structured_result")
        analytics = state.get("analytics_result")
        rag = state.get("rag_result")
        sql_approved = state.get("sql_approved", True)

        active_sections: list[tuple[str, str]] = []
        if structured:
            active_sections.append(("Structured Data Findings", str(structured.get("summary", ""))))
        if analytics:
            active_sections.append(("Quantitative Analytics", str(analytics.get("summary", ""))))
        if rag:
            active_sections.append(("Document Research Findings", str(rag.get("summary", ""))))

        if state.get("sql_error") and not active_sections:
            draft = (
                "The local SQL database does not contain data matching this request "
                f"({state['sql_error']})."
            )
        elif not sql_approved and not active_sections:
            reason = state.get("sql_decline_reason") or "Query execution was declined by the user."
            draft = f"Execution cancelled: {reason}"
        elif len(active_sections) >= 2:
            query = latest_user_query(state)
            llm = self.model_for("supervisor", state)
            sections_text = "\n\n".join(
                f"{title}:\n{body}" for title, body in active_sections
            )
            critique_hint = (
                f"\n\nAddress this review note: {state['reflection_critique']}"
                if state.get("reflection_critique")
                else ""
            )
            msg = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are Ask ARIA's Research Supervisor. Combine all agent findings "
                            "into a single clear, well-structured response. Preserve all exact "
                            "numeric metrics and [source: ...] citations without inventing details."
                        )
                    ),
                    HumanMessage(
                        content=f"Analyst Question: {query}{critique_hint}\n\n{sections_text}"
                    ),
                ]
            )
            draft = msg.content if isinstance(msg.content, str) else str(msg.content)
        elif len(active_sections) == 1:
            draft = active_sections[0][1]
        else:
            draft = "No research outputs were produced."

        return {
            "draft_answer": draft,
            "final_answer": draft,
            "trace_events": [{"node": "synthesize_draft"}],
        }

    def personalize_answers_node(self, state: AriaState) -> dict[str, Any]:
        draft = state.get("draft_answer") or state.get("final_answer") or ""
        raw_mem = state.get("memory_context")
        mem_ctx = (
            MemoryContext.model_validate(raw_mem)
            if isinstance(raw_mem, dict)
            else self.recall_memory(state)
        )
        llm = self.model_for("supervisor", state)
        personalized, applied = personalize_answer(
            query=latest_user_query(state),
            draft_answer=draft,
            memory_ctx=mem_ctx,
            llm=llm,
        )
        return {
            "draft_answer": personalized,
            "final_answer": personalized,
            "trace_events": [{"node": "personalize_answers", "applied": applied}],
        }

    def reflection_check_node(self, state: AriaState) -> dict[str, Any]:
        enabled = state.get("enable_reflection")
        if enabled is None:
            enabled = self.default_enable_reflection
        draft = state.get("draft_answer") or state.get("final_answer") or ""
        if not enabled:
            return {
                "final_answer": draft,
                "messages": [AIMessage(content=draft)],
                "reflection": {"passed": True, "skipped": True},
                "trace_events": [{"node": "reflection_check", "skipped": True}],
            }

        threshold = state.get("escalation_score_threshold")
        if threshold is None:
            threshold = self.default_score_threshold

        llm = self.model_for("reflection", state)
        evaluation = evaluate_reflection(
            query=latest_user_query(state),
            draft_answer=draft,
            llm=llm,
            structured_result=state.get("structured_result"),
            analytics_result=state.get("analytics_result"),
            rag_result=state.get("rag_result"),
            sql_error=state.get("sql_error"),
            score_threshold=float(threshold),
        )
        retries = int(state.get("reflection_retry_count") or 0)
        max_retries = state.get("max_reflection_retries")
        if max_retries is None:
            max_retries = self.default_max_retries

        updates: dict[str, Any] = {
            "reflection": evaluation.model_dump(),
            "trace_events": [
                {
                    "node": "reflection_check",
                    "passed": evaluation.passed,
                    "overall_score": evaluation.overall_score,
                    "needs_human_escalation": evaluation.needs_human_escalation,
                    "retry_count": retries,
                }
            ],
        }
        if evaluation.passed:
            updates["final_answer"] = draft
            updates["messages"] = [AIMessage(content=draft)]
        elif not evaluation.needs_human_escalation and retries < int(max_retries):
            updates["reflection_retry_count"] = retries + 1
            updates["reflection_critique"] = evaluation.critique
        else:
            updates["reflection_critique"] = evaluation.critique
        return updates

    def human_review_node(self, state: AriaState) -> dict[str, Any]:
        draft = state.get("draft_answer") or state.get("final_answer") or ""
        reflection = state.get("reflection") or {}
        decision = interrupt(
            {
                "type": "human_review",
                "draft_answer": draft,
                "score": reflection.get("overall_score"),
                "critique": reflection.get("critique"),
                "reason": reflection.get("escalation_reason")
                or "Reflection accuracy threshold not met.",
            }
        )

        final_text = draft
        approved = True
        feedback = ""
        if isinstance(decision, dict):
            approved = bool(decision.get("approved", True))
            edited = decision.get("edited_answer")
            if isinstance(edited, str) and edited.strip():
                final_text = edited.strip()
            feedback = str(decision.get("feedback") or "").strip()
        elif isinstance(decision, str):
            norm = decision.strip().lower()
            if norm in {"n", "no", "reject", "rejected", "false"}:
                approved = False
                final_text = (
                    "Response held by human reviewer pending further verification."
                )
            elif norm not in {"y", "yes", "approve", "approved", "ok", "true", ""}:
                final_text = decision.strip()
                feedback = f"Human reviewer edited answer: {final_text[:200]}"

        user_id = state.get("user_id") or "default_analyst"
        self.memory_manager.record_human_feedback(
            user_id=user_id,
            query=latest_user_query(state),
            feedback=feedback or str(reflection.get("critique") or "Human review completed."),
            approved=approved,
            stage="human_review",
        )
        return {
            "human_review_approved": approved,
            "final_answer": final_text,
            "messages": [AIMessage(content=final_text)],
            "trace_events": [{"node": "human_review", "approved": approved}],
        }


def _route_after_reflection(
    state: AriaState,
    *,
    supervisor_node: str,
    default_max_retries: int,
) -> Literal["__end__", "human_review", "general_supervisor", "specific_supervisor"]:
    reflection = state.get("reflection") or {}
    if reflection.get("passed", True):
        return "__end__"
    if reflection.get("needs_human_escalation"):
        return "human_review"

    max_retries = state.get("max_reflection_retries")
    if max_retries is None:
        max_retries = default_max_retries

    last_traces = state.get("trace_events") or []
    last_ref: dict[str, Any] = next(
        (t for t in reversed(last_traces) if t.get("node") == "reflection_check"),
        {},
    )
    prior_retries = int(last_ref.get("retry_count") or 0)
    if prior_retries < int(max_retries):
        return supervisor_node  # type: ignore[return-value]
    return "human_review"


def build_general_qa_subgraph(
    rt: _SubgraphRuntime,
) -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
    """Compile the general_qa_flow subgraph (broad screening, counts, macro/API lookups)."""

    def general_supervisor(state: AriaState) -> dict[str, Any]:
        mem_ctx = rt.recall_memory(state)
        return {
            "memory_context": mem_ctx.model_dump(),
            "trace_events": [
                {
                    "node": "general_supervisor",
                    "retry": int(state.get("reflection_retry_count") or 0),
                    "memory_hits": len(mem_ctx.historic_qa) + len(mem_ctx.feedback_notes),
                }
            ],
        }

    def _route_after_supervisor(
        state: AriaState,
    ) -> Literal["structured_prepare", "analytics_run", "rag_retrieve"]:
        if state.get("needs_structured", True):
            return "structured_prepare"
        if state.get("needs_analytics"):
            return "analytics_run"
        return "rag_retrieve"

    def _route_after_prepare(
        state: AriaState,
    ) -> Literal[
        "toolcall_userconfirm",
        "structured_execute",
        "analytics_run",
        "rag_retrieve",
        "toolresult_userreview",
    ]:
        if state.get("sql_error"):
            if state.get("needs_analytics"):
                return "analytics_run"
            if state.get("needs_rag"):
                return "rag_retrieve"
            return "toolresult_userreview"
        if state.get("hitl_confirm_sql"):
            return "toolcall_userconfirm"
        return "structured_execute"

    def _route_after_confirm(
        state: AriaState,
    ) -> Literal["structured_execute", "analytics_run", "rag_retrieve", "toolresult_userreview"]:
        if state.get("sql_approved", True):
            return "structured_execute"
        if state.get("needs_analytics"):
            return "analytics_run"
        if state.get("needs_rag"):
            return "rag_retrieve"
        return "toolresult_userreview"

    def _route_after_structured(
        state: AriaState,
    ) -> Literal["analytics_run", "rag_retrieve", "toolresult_userreview"]:
        if state.get("needs_analytics"):
            return "analytics_run"
        if state.get("needs_rag"):
            return "rag_retrieve"
        return "toolresult_userreview"

    def _route_after_analytics(
        state: AriaState,
    ) -> Literal["rag_retrieve", "toolresult_userreview"]:
        if state.get("needs_rag"):
            return "rag_retrieve"
        return "toolresult_userreview"

    def _route_reflection(
        state: AriaState,
    ) -> Literal["__end__", "human_review", "general_supervisor"]:
        target = _route_after_reflection(
            state,
            supervisor_node="general_supervisor",
            default_max_retries=rt.default_max_retries,
        )
        if target == "general_supervisor":
            return "general_supervisor"
        if target == "human_review":
            return "human_review"
        return "__end__"

    g: StateGraph[AriaState, Any, AriaState, AriaState] = StateGraph(AriaState)
    g.add_node("general_supervisor", general_supervisor)
    g.add_node("structured_prepare", rt.structured_prepare_node)
    g.add_node("toolcall_userconfirm", rt.toolcall_userconfirm_node)
    g.add_node("structured_execute", rt.structured_execute_node)
    g.add_node("analytics_run", rt.analytics_node)
    g.add_node("rag_retrieve", rt.rag_node)
    g.add_node("toolresult_userreview", rt.toolresult_userreview_node)
    g.add_node("synthesize_draft", rt.synthesize_draft_node)
    g.add_node("personalize_answers", rt.personalize_answers_node)
    g.add_node("reflection_check", rt.reflection_check_node)
    g.add_node("human_review", rt.human_review_node)

    g.add_edge(START, "general_supervisor")
    g.add_conditional_edges("general_supervisor", _route_after_supervisor)
    g.add_conditional_edges("structured_prepare", _route_after_prepare)
    g.add_conditional_edges("toolcall_userconfirm", _route_after_confirm)
    g.add_conditional_edges("structured_execute", _route_after_structured)
    g.add_conditional_edges("analytics_run", _route_after_analytics)
    g.add_edge("rag_retrieve", "toolresult_userreview")
    g.add_edge("toolresult_userreview", "synthesize_draft")
    g.add_edge("synthesize_draft", "personalize_answers")
    g.add_edge("personalize_answers", "reflection_check")
    g.add_conditional_edges(
        "reflection_check",
        _route_reflection,
        {
            "__end__": END,
            "human_review": "human_review",
            "general_supervisor": "general_supervisor",
        },
    )
    g.add_edge("human_review", END)
    return g.compile()


def build_specific_funds_subgraph(
    rt: _SubgraphRuntime,
) -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
    """Compile specific_funds_flow subgraph with parallel Send fan-out across sub-agents."""

    def specific_supervisor(state: AriaState) -> dict[str, Any]:
        mem_ctx = rt.recall_memory(state)
        return {
            "memory_context": mem_ctx.model_dump(),
            "trace_events": [
                {
                    "node": "specific_supervisor",
                    "target_tickers": state.get("target_tickers") or [],
                    "retry": int(state.get("reflection_retry_count") or 0),
                    "memory_hits": len(mem_ctx.historic_qa) + len(mem_ctx.feedback_notes),
                }
            ],
        }

    def _dispatch_workers(state: AriaState) -> list[Send] | str:
        # When HITL SQL confirmation is active and SQL is needed, gate SQL sequentially first
        if state.get("hitl_confirm_sql") and state.get("needs_structured"):
            return "structured_prepare"

        sends: list[Send] = []
        if state.get("needs_structured"):
            sends.append(Send("structured_worker", state))
        if state.get("needs_rag"):
            sends.append(Send("rag_worker", state))
        if state.get("needs_analytics"):
            sends.append(Send("analytics_worker", state))
        if not sends:
            sends.append(Send("structured_worker", state))
        return sends

    def _route_after_hitl_prepare(
        state: AriaState,
    ) -> Literal["toolcall_userconfirm", "post_sql_fanout"]:
        if state.get("sql_error"):
            return "post_sql_fanout"
        return "toolcall_userconfirm"

    def _route_after_hitl_confirm(
        state: AriaState,
    ) -> Literal["structured_execute", "post_sql_fanout"]:
        if state.get("sql_approved", True):
            return "structured_execute"
        return "post_sql_fanout"

    def post_sql_fanout(state: AriaState) -> dict[str, Any]:
        return {}

    def _dispatch_remaining_after_sql(state: AriaState) -> list[Send] | str:
        sends: list[Send] = []
        if state.get("needs_rag"):
            sends.append(Send("rag_worker", state))
        if state.get("needs_analytics"):
            sends.append(Send("analytics_worker", state))
        return sends if sends else "toolresult_userreview"

    def _route_reflection(
        state: AriaState,
    ) -> Literal["__end__", "human_review", "specific_supervisor"]:
        target = _route_after_reflection(
            state,
            supervisor_node="specific_supervisor",
            default_max_retries=rt.default_max_retries,
        )
        if target == "specific_supervisor":
            return "specific_supervisor"
        if target == "human_review":
            return "human_review"
        return "__end__"

    g: StateGraph[AriaState, Any, AriaState, AriaState] = StateGraph(AriaState)
    g.add_node("specific_supervisor", specific_supervisor)
    g.add_node("structured_worker", rt.structured_worker_node)
    g.add_node("rag_worker", rt.rag_node)
    g.add_node("analytics_worker", rt.analytics_node)
    g.add_node("structured_prepare", rt.structured_prepare_node)
    g.add_node("toolcall_userconfirm", rt.toolcall_userconfirm_node)
    g.add_node("structured_execute", rt.structured_execute_node)
    g.add_node("post_sql_fanout", post_sql_fanout)
    g.add_node("toolresult_userreview", rt.toolresult_userreview_node)
    g.add_node("synthesize_draft", rt.synthesize_draft_node)
    g.add_node("personalize_answers", rt.personalize_answers_node)
    g.add_node("reflection_check", rt.reflection_check_node)
    g.add_node("human_review", rt.human_review_node)

    g.add_edge(START, "specific_supervisor")
    g.add_conditional_edges(
        "specific_supervisor",
        _dispatch_workers,
        ["structured_worker", "rag_worker", "analytics_worker", "structured_prepare"],
    )
    g.add_conditional_edges("structured_prepare", _route_after_hitl_prepare)
    g.add_conditional_edges("toolcall_userconfirm", _route_after_hitl_confirm)
    g.add_edge("structured_execute", "post_sql_fanout")
    g.add_conditional_edges(
        "post_sql_fanout",
        _dispatch_remaining_after_sql,
        ["rag_worker", "analytics_worker", "toolresult_userreview"],
    )

    g.add_edge("structured_worker", "toolresult_userreview")
    g.add_edge("rag_worker", "toolresult_userreview")
    g.add_edge("analytics_worker", "toolresult_userreview")

    g.add_edge("toolresult_userreview", "synthesize_draft")
    g.add_edge("synthesize_draft", "personalize_answers")
    g.add_edge("personalize_answers", "reflection_check")
    g.add_conditional_edges(
        "reflection_check",
        _route_reflection,
        {
            "__end__": END,
            "human_review": "human_review",
            "specific_supervisor": "specific_supervisor",
        },
    )
    g.add_edge("human_review", END)
    return g.compile()
