"""Core LangGraph orchestrator for Ask ARIA."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from aria.agents.structured_agent import (
    confirm_sql_with_user,
    execute_structured_sql,
    prepare_structured_sql,
)
from aria.connectors.structured import StructuredConnectorRegistry
from aria.core.llm_utils import invoke_structured_with_fallback
from aria.core.models import AgentRole, ModelFactory
from aria.graphs.state import AriaState, ClarificationDecision, RouteDecision
from aria.memory.checkpointer import create_checkpointer

_INTENT_SYSTEM_PROMPT = """You evaluate whether an investment analyst's query has enough context
to search or analyze a fund database.

Mark needs_clarification = false whenever the user mentions:
- A specific fund name, ticker, or ID (e.g. AGTG, ARIA-0001), OR
- Any screening criteria, asset class, category, ranking metric, or count question
  (e.g. "top 5 equity funds by Sharpe ratio", "how many ESG funds are open?").

Mark needs_clarification = true ONLY when the query is genuinely underspecified
(e.g. "How is the fund doing?", "Compare those two", "Check performance") with no
identifiable fund, category, or criteria."""

_PLANNING_SYSTEM_PROMPT = """You route an investment research query to the right workflow.
- Choose 'general_qa' for broad fund screening, rankings, counts, or universe-wide filtering.
- Choose 'specific_funds' when the analyst asks about one or more named funds/tickers.
Extract any explicit fund tickers or ARIA-XXXX IDs into target_tickers."""


def _latest_user_query(state: AriaState) -> str:
    explicit = state.get("user_query")
    if explicit:
        return explicit
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def build_aria_graph(
    *,
    model_factory: ModelFactory | None = None,
    registry: StructuredConnectorRegistry | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
    """Compile the Ask ARIA LangGraph orchestrator."""
    factory = model_factory or ModelFactory()
    connectors = registry or StructuredConnectorRegistry.from_settings(factory.settings)
    saver = checkpointer if checkpointer is not None else create_checkpointer(None)

    def _model_for(role: AgentRole, state: AriaState) -> Any:
        overrides = state.get("model_overrides") or {}
        return factory.get_chat_model(role, override=overrides.get(role))

    def intent_check(state: AriaState) -> dict[str, Any]:
        query = _latest_user_query(state)
        if state.get("clarification_resolved"):
            return {
                "user_query": query,
                "clarification_needed": False,
                "trace_events": [{"node": "intent_check", "status": "resolved"}],
            }

        llm = _model_for("supervisor", state)
        decision = invoke_structured_with_fallback(
            llm,
            ClarificationDecision,
            system_prompt=_INTENT_SYSTEM_PROMPT,
            user_prompt=f"Analyst Query: {query}",
        )
        return {
            "user_query": query,
            "clarification_needed": decision.needs_clarification,
            "clarification_question": decision.question
            or "Which fund(s), asset class, or metrics would you like me to analyze?",
            "trace_events": [
                {
                    "node": "intent_check",
                    "needs_clarification": decision.needs_clarification,
                    "reason": decision.reason,
                }
            ],
        }

    def _route_after_intent(
        state: AriaState,
    ) -> Literal["request_clarification", "planning"]:
        if state.get("clarification_needed"):
            return "request_clarification"
        return "planning"

    def request_clarification(state: AriaState) -> dict[str, Any]:
        question = state.get("clarification_question") or (
            "Could you clarify which fund(s) or metrics you want to research?"
        )
        reply = interrupt(
            {
                "type": "clarification_needed",
                "question": question,
            }
        )
        reply_text = str(reply).strip()
        base_query = _latest_user_query(state)
        combined = f"{base_query}\nClarification: {reply_text}" if base_query else reply_text
        return {
            "user_query": combined,
            "clarification_needed": False,
            "clarification_resolved": True,
            "messages": [HumanMessage(content=reply_text)],
            "trace_events": [
                {
                    "node": "request_clarification",
                    "clarification": reply_text,
                }
            ],
        }

    def planning(state: AriaState) -> dict[str, Any]:
        query = _latest_user_query(state)
        llm = _model_for("supervisor", state)
        decision = invoke_structured_with_fallback(
            llm,
            RouteDecision,
            system_prompt=_PLANNING_SYSTEM_PROMPT,
            user_prompt=f"Analyst Query: {query}",
        )
        return {
            "route": decision.route,
            "target_tickers": decision.target_tickers,
            "trace_events": [
                {
                    "node": "planning",
                    "route": decision.route,
                    "target_tickers": decision.target_tickers,
                    "rationale": decision.rationale,
                }
            ],
        }

    def structured_prepare(state: AriaState) -> dict[str, Any]:
        query = _latest_user_query(state)
        llm = _model_for("structured", state)
        source_name, schema_context, sql, explanation, attempts = prepare_structured_sql(
            query=query,
            llm=llm,
            registry=connectors,
            source_name=state.get("selected_source"),
        )
        return {
            "selected_source": source_name,
            "schema_context": schema_context,
            "proposed_sql": sql,
            "proposed_sql_explanation": explanation,
            "sql_attempts": attempts,
            "sql_approved": True,
            "trace_events": [
                {
                    "node": "structured_prepare",
                    "source": source_name,
                    "sql": sql,
                    "attempts": attempts,
                }
            ],
        }

    def _route_after_prepare(
        state: AriaState,
    ) -> Literal["toolcall_userconfirm", "structured_execute"]:
        if state.get("hitl_confirm_sql"):
            return "toolcall_userconfirm"
        return "structured_execute"

    def toolcall_userconfirm(state: AriaState) -> dict[str, Any]:
        source = connectors.get(state.get("selected_source"))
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

    def _route_after_confirm(
        state: AriaState,
    ) -> Literal["structured_execute", "synthesize_response"]:
        if state.get("sql_approved", True):
            return "structured_execute"
        return "synthesize_response"

    def structured_execute(state: AriaState) -> dict[str, Any]:
        query = _latest_user_query(state)
        llm = _model_for("structured", state)
        output = execute_structured_sql(
            query=query,
            sql=state.get("proposed_sql") or "",
            explanation=state.get("proposed_sql_explanation") or "",
            schema_context=state.get("schema_context") or "",
            llm=llm,
            registry=connectors,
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

    def synthesize_response(state: AriaState) -> dict[str, Any]:
        if not state.get("sql_approved", True):
            reason = state.get("sql_decline_reason") or "Query execution was declined by the user."
            answer = f"Execution cancelled: {reason}"
        else:
            result = state.get("structured_result") or {}
            answer = str(result.get("summary") or "No structured output was produced.")
        return {
            "final_answer": answer,
            "messages": [AIMessage(content=answer)],
            "trace_events": [{"node": "synthesize_response"}],
        }

    graph: StateGraph[AriaState, Any, AriaState, AriaState] = StateGraph(AriaState)
    graph.add_node("intent_check", intent_check)
    graph.add_node("request_clarification", request_clarification)
    graph.add_node("planning", planning)
    graph.add_node("structured_prepare", structured_prepare)
    graph.add_node("toolcall_userconfirm", toolcall_userconfirm)
    graph.add_node("structured_execute", structured_execute)
    graph.add_node("synthesize_response", synthesize_response)

    graph.add_edge(START, "intent_check")
    graph.add_conditional_edges("intent_check", _route_after_intent)
    graph.add_edge("request_clarification", "planning")
    graph.add_edge("planning", "structured_prepare")
    graph.add_conditional_edges("structured_prepare", _route_after_prepare)
    graph.add_conditional_edges("toolcall_userconfirm", _route_after_confirm)
    graph.add_edge("structured_execute", "synthesize_response")
    graph.add_edge("synthesize_response", END)

    return graph.compile(checkpointer=saver)
