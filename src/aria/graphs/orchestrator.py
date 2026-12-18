"""Core LangGraph orchestrator for Ask ARIA."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from aria.agents.analytics_agent import run_analytics_agent, select_relevant_api_tools
from aria.agents.rag_agent import run_unstructured_rag_agent
from aria.agents.structured_agent import (
    confirm_sql_with_user,
    execute_structured_sql,
    prepare_structured_sql,
)
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import SQLValidationError, StructuredConnectorRegistry
from aria.connectors.unstructured.store import HybridDocumentStore
from aria.core.llm_utils import invoke_structured_with_fallback
from aria.core.models import AgentRole, ModelFactory
from aria.graphs.state import AriaState, ClarificationDecision, RouteDecision
from aria.memory.checkpointer import create_checkpointer

_INTENT_SYSTEM_PROMPT = """You evaluate whether an investment analyst's query has enough context
to search or analyze funds, databases, quantitative models, or research documents.

Mark needs_clarification = false whenever the user mentions:
- A specific fund name, ticker, or ID (e.g. AGTG, ARIA-0001), OR
- Any screening criteria, asset class, category, ranking metric, count, chart, or research topic
  (e.g. "top 5 equity funds by Sharpe ratio", "plot drawdown for AGTG", "IC concerns").

Mark needs_clarification = true ONLY when the query is genuinely underspecified
(e.g. "How is the fund doing?", "Compare those two", "Check performance") with no
identifiable fund, category, topic, or criteria."""

_PLANNING_SYSTEM_PROMPT = """Route the analyst query to the right workflow (`route`) and agent(s).
1. `route` (scope only—independent of which agent executes):
   - 'general_qa': broad fund screening, rankings, counts, macro/market/API lookups.
   - 'specific_funds': deep analysis of one or more named funds/tickers.
2. Agent selection (pick the right `primary_agent` and boolean flags):
   - `analytics` (`needs_analytics = true`): quant risk modeling (Sortino, alpha, beta, tracking
     error, IR), charts/plots, Python modeling, OR ANY query answered by Matching External API
     Tools (e.g. central bank interest rates, yield curve, inflation, GDP, stock prices, company
     facts, financial metrics, ETF holdings). Do NOT set `needs_structured = true` for these.
   - `structured` (`needs_structured = true`): ONLY queries answerable by the Local SQL Tables
     (`funds`, `fund_performance_history`, `fund_holdings_exposure`, `fund_status_history`).
   - `rag` (`needs_rag = true`): IC meeting notes, manager emails, one-pagers, macro briefs.
   - Keep `rationale` to one short sentence (<= 20 words)."""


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
    doc_store: HybridDocumentStore | None = None,
    api_registry: APIConnectorRegistry | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
    """Compile the Ask ARIA LangGraph orchestrator."""
    factory = model_factory or ModelFactory()
    connectors = registry or StructuredConnectorRegistry.from_settings(factory.settings)
    apis = api_registry or APIConnectorRegistry.from_settings(factory.settings)
    saver = checkpointer if checkpointer is not None else create_checkpointer(None)
    lazy_doc_store: HybridDocumentStore | None = doc_store

    def _get_doc_store() -> HybridDocumentStore:
        nonlocal lazy_doc_store
        if lazy_doc_store is None:
            lazy_doc_store = HybridDocumentStore.from_settings(factory.settings)
        return lazy_doc_store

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

        # Provide live capability context so planner routes external API questions accurately
        table_names = [
            t.name for t in connectors.get(state.get("selected_source")).list_tables()
        ]
        matching_apis = select_relevant_api_tools(
            apis.get_all_tools(),
            query,
            max_tools=4,
            require_positive_score=True,
        )
        api_context = (
            "\nMatching External API Tools (handled by Analytics Agent, `needs_analytics=true`):\n"
            + "\n".join(f"- {t.name}: {t.description}" for t in matching_apis)
            if matching_apis
            else "\nMatching External API Tools: None"
        )
        planner_prompt = (
            f"Local SQL Tables: {', '.join(table_names)}"
            f"{api_context}\n\n"
            f"Analyst Query: {query}"
        )

        decision = invoke_structured_with_fallback(
            llm,
            RouteDecision,
            system_prompt=_PLANNING_SYSTEM_PROMPT,
            user_prompt=planner_prompt,
        )
        invalid_q = {"", "none", "null", "n/a"}
        structured_q = (decision.structured_query or "").strip()
        rag_q = (decision.rag_query or "").strip()
        analytics_q = (decision.analytics_query or "").strip()

        has_structured_q = structured_q.lower() not in invalid_q
        has_rag_q = rag_q.lower() not in invalid_q
        has_analytics_q = analytics_q.lower() not in invalid_q

        explicit_any = (
            decision.needs_structured
            or decision.needs_rag
            or decision.needs_analytics
            or has_structured_q
            or has_rag_q
            or has_analytics_q
        )
        if explicit_any:
            needs_structured = decision.needs_structured or has_structured_q
            needs_rag = decision.needs_rag or has_rag_q
            needs_analytics = decision.needs_analytics or has_analytics_q
        else:
            needs_structured = decision.primary_agent == "structured"
            needs_rag = decision.primary_agent == "rag"
            needs_analytics = decision.primary_agent == "analytics"

        return {
            "route": decision.route,
            "target_tickers": decision.target_tickers,
            "needs_structured": needs_structured,
            "needs_rag": needs_rag,
            "needs_analytics": needs_analytics,
            "structured_query": structured_q if has_structured_q else query,
            "rag_query": rag_q if has_rag_q else query,
            "analytics_query": analytics_q if has_analytics_q else query,
            "trace_events": [
                {
                    "node": "planning",
                    "route": decision.route,
                    "target_tickers": decision.target_tickers,
                    "needs_structured": needs_structured,
                    "needs_rag": needs_rag,
                    "needs_analytics": needs_analytics,
                    "structured_query": structured_q if has_structured_q else None,
                    "rag_query": rag_q if has_rag_q else None,
                    "analytics_query": analytics_q if has_analytics_q else None,
                    "rationale": decision.rationale,
                }
            ],
        }

    def _route_after_planning(
        state: AriaState,
    ) -> Literal["structured_prepare", "analytics_run", "rag_retrieve"]:
        if state.get("needs_structured", True):
            return "structured_prepare"
        if state.get("needs_analytics"):
            return "analytics_run"
        return "rag_retrieve"

    def structured_prepare(state: AriaState) -> dict[str, Any]:
        query = state.get("structured_query") or _latest_user_query(state)
        llm = _model_for("structured", state)
        try:
            source_name, schema_context, sql, explanation, attempts = prepare_structured_sql(
                query=query,
                llm=llm,
                registry=connectors,
                source_name=state.get("selected_source"),
            )
        except SQLValidationError as exc:
            return {
                "selected_source": state.get("selected_source") or connectors.default_source,
                "sql_approved": False,
                "sql_error": str(exc),
                "trace_events": [
                    {
                        "node": "structured_prepare",
                        "error": str(exc),
                    }
                ],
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

    def _route_after_prepare(
        state: AriaState,
    ) -> Literal[
        "toolcall_userconfirm",
        "structured_execute",
        "analytics_run",
        "rag_retrieve",
        "synthesize_response",
    ]:
        if state.get("sql_error"):
            if state.get("needs_analytics"):
                return "analytics_run"
            if state.get("needs_rag"):
                return "rag_retrieve"
            return "synthesize_response"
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
    ) -> Literal["structured_execute", "analytics_run", "rag_retrieve", "synthesize_response"]:
        if state.get("sql_approved", True):
            return "structured_execute"
        if state.get("needs_analytics"):
            return "analytics_run"
        if state.get("needs_rag"):
            return "rag_retrieve"
        return "synthesize_response"

    def structured_execute(state: AriaState) -> dict[str, Any]:
        query = state.get("structured_query") or _latest_user_query(state)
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

    def _route_after_structured(
        state: AriaState,
    ) -> Literal["analytics_run", "rag_retrieve", "synthesize_response"]:
        if state.get("needs_analytics"):
            return "analytics_run"
        if state.get("needs_rag"):
            return "rag_retrieve"
        return "synthesize_response"

    def analytics_run(state: AriaState) -> dict[str, Any]:
        query = state.get("analytics_query") or _latest_user_query(state)
        llm = _model_for("analytics", state)
        output = run_analytics_agent(
            query=query,
            llm=llm,
            registry=connectors,
            api_registry=apis,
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

    def _route_after_analytics(
        state: AriaState,
    ) -> Literal["rag_retrieve", "synthesize_response"]:
        if state.get("needs_rag"):
            return "rag_retrieve"
        return "synthesize_response"

    def rag_retrieve(state: AriaState) -> dict[str, Any]:
        query = state.get("rag_query") or _latest_user_query(state)
        llm = _model_for("rag", state)
        output = run_unstructured_rag_agent(
            query=query,
            llm=llm,
            doc_store=_get_doc_store(),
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

    def synthesize_response(state: AriaState) -> dict[str, Any]:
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
            answer = (
                "The local SQL database does not contain data matching this request "
                f"({state['sql_error']})."
            )
        elif not sql_approved and not active_sections:
            reason = state.get("sql_decline_reason") or "Query execution was declined by the user."
            answer = f"Execution cancelled: {reason}"
        elif len(active_sections) >= 2:
            query = _latest_user_query(state)
            llm = _model_for("supervisor", state)
            sections_text = "\n\n".join(
                f"{title}:\n{body}" for title, body in active_sections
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
                        content=f"Analyst Question: {query}\n\n{sections_text}"
                    ),
                ]
            )
            answer = msg.content if isinstance(msg.content, str) else str(msg.content)
        elif len(active_sections) == 1:
            answer = active_sections[0][1]
        else:
            answer = "No research outputs were produced."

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
    graph.add_node("analytics_run", analytics_run)
    graph.add_node("rag_retrieve", rag_retrieve)
    graph.add_node("synthesize_response", synthesize_response)

    graph.add_edge(START, "intent_check")
    graph.add_conditional_edges("intent_check", _route_after_intent)
    graph.add_edge("request_clarification", "planning")
    graph.add_conditional_edges("planning", _route_after_planning)
    graph.add_conditional_edges("structured_prepare", _route_after_prepare)
    graph.add_conditional_edges("toolcall_userconfirm", _route_after_confirm)
    graph.add_conditional_edges("structured_execute", _route_after_structured)
    graph.add_conditional_edges("analytics_run", _route_after_analytics)
    graph.add_edge("rag_retrieve", "synthesize_response")
    graph.add_edge("synthesize_response", END)

    return graph.compile(checkpointer=saver)
