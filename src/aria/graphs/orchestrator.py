"""Top-level LangGraph orchestrator composing general_qa_flow and specific_funds_flow."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from aria.agents.analytics_agent import select_relevant_api_tools
from aria.agents.reflection import summarize_and_persist_turn
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import StructuredConnectorRegistry
from aria.connectors.unstructured.store import HybridDocumentStore
from aria.core.llm_utils import invoke_structured_with_fallback
from aria.core.models import ModelFactory
from aria.graphs.state import AriaState, ClarificationDecision, RouteDecision
from aria.graphs.subgraphs import (
    _SubgraphRuntime,
    build_general_qa_subgraph,
    build_specific_funds_subgraph,
    latest_user_query,
)
from aria.memory.checkpointer import create_checkpointer
from aria.memory.store import AriaMemoryManager, create_memory_store

_INTENT_SYSTEM_PROMPT = """You evaluate whether an investment analyst's query has enough context
to search or analyze funds, databases, quantitative models, or research documents.

Mark needs_clarification = false whenever the user mentions:
- A specific fund name, ticker, or ID (e.g. AGTG, ARIA-0001), OR
- Any screening criteria, asset class, category, ranking metric, count, chart, or research topic
  (e.g. "top 5 equity funds by Sharpe ratio", "plot drawdown for AGTG", "IC concerns").

Mark needs_clarification = true ONLY when the query is genuinely underspecified
(e.g. "How is the fund doing?", "Compare those two", "Check performance") with no
identifiable fund, category, topic, or criteria."""

_PLANNING_SYSTEM_PROMPT = """Route the analyst query to the right subgraph (`route`) and agent(s).
1. `route` (always pick 'specific_funds' if ANY fund ticker like AGTG/AUSV or ARIA-XXXX appears):
   - 'specific_funds': queries naming specific fund ticker(s) or ARIA-XXXX IDs.
   - 'general_qa': broad fund screening, counts, rankings, or macro/API lookups without tickers.
2. Agent selection (`needs_structured`, `needs_rag`, `needs_analytics` — set multiple if needed):
   - `needs_structured = true`: SQL lookups/rankings on Local SQL Tables (`funds` has `sharpe_3y`,
     `return_1y_pct`, `return_3y_ann_pct`, `expense_ratio_pct`, `aum_millions`, `status`).
   - `needs_rag = true`: qualitative documents (IC meeting notes, manager emails, one-pagers,
     research memos, macro briefs). ALWAYS set `needs_rag = true` when notes/emails/docs are asked.
   - `needs_analytics = true`: ONLY when the query asks for Sortino/Calmar/alpha/beta/tracking
     error/IR, charts/plots, Python modeling, OR when a Matching External API Tool applies.
   - Sub-queries (`structured_query`, `rag_query`, `analytics_query`) must be plain English,
     NEVER raw SQL. Leave unused sub-queries as null.
   - Keep `rationale` to one short sentence (<= 20 words)."""


def build_aria_graph(
    *,
    model_factory: ModelFactory | None = None,
    registry: StructuredConnectorRegistry | None = None,
    doc_store: HybridDocumentStore | None = None,
    api_registry: APIConnectorRegistry | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
    enable_reflection: bool = True,
    enable_summarization: bool = True,
) -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
    """Compile the Ask ARIA LangGraph orchestrator with subgraphs, memory, and reflection."""
    factory = model_factory or ModelFactory()
    connectors = registry or StructuredConnectorRegistry.from_settings(factory.settings)
    apis = api_registry or APIConnectorRegistry.from_settings(factory.settings)
    saver = checkpointer if checkpointer is not None else create_checkpointer(None)
    mem_store = store if store is not None else create_memory_store(None)
    memory_manager = AriaMemoryManager(mem_store)

    try:
        ds_cfg = factory.settings.load_datasources_yaml()
        hitl_cfg = ds_cfg.get("hitl", {}) if isinstance(ds_cfg, dict) else {}
    except FileNotFoundError:
        hitl_cfg = {}

    default_max_retries = int(hitl_cfg.get("max_reflection_retries", 2))
    default_threshold = float(hitl_cfg.get("escalation_score_threshold", 0.7))

    lazy_doc_store: HybridDocumentStore | None = doc_store

    def _get_doc_store() -> HybridDocumentStore:
        nonlocal lazy_doc_store
        if lazy_doc_store is None:
            lazy_doc_store = HybridDocumentStore.from_settings(factory.settings)
        return lazy_doc_store

    rt = _SubgraphRuntime(
        factory=factory,
        connectors=connectors,
        get_doc_store=_get_doc_store,
        apis=apis,
        memory_manager=memory_manager,
        default_enable_reflection=enable_reflection,
        default_max_retries=default_max_retries,
        default_score_threshold=default_threshold,
    )

    general_qa_subgraph = build_general_qa_subgraph(rt)
    specific_funds_subgraph = build_specific_funds_subgraph(rt)

    def intent_check(state: AriaState) -> dict[str, Any]:
        query = latest_user_query(state)
        if state.get("clarification_resolved"):
            return {
                "user_query": query,
                "clarification_needed": False,
                "trace_events": [{"node": "intent_check", "status": "resolved"}],
            }

        llm = rt.model_for("supervisor", state)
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
        base_query = latest_user_query(state)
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
        query = latest_user_query(state)
        llm = rt.model_for("supervisor", state)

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

    def _route_to_subgraph(
        state: AriaState,
    ) -> Literal["general_qa_flow", "specific_funds_flow"]:
        if state.get("route") == "specific_funds":
            return "specific_funds_flow"
        return "general_qa_flow"

    def conversation_summarization(state: AriaState) -> dict[str, Any]:
        enabled = state.get("enable_summarization")
        if enabled is None:
            enabled = enable_summarization
        if not enabled:
            return {"trace_events": [{"node": "conversation_summarization", "skipped": True}]}

        query = latest_user_query(state)
        final_answer = state.get("final_answer") or ""
        user_id = state.get("user_id") or "default_analyst"
        thread_id = state.get("thread_id") or "default"
        tickers = list(state.get("target_tickers") or [])
        llm = rt.model_for("supervisor", state)

        summary_update = summarize_and_persist_turn(
            user_id=user_id,
            thread_id=thread_id,
            query=query,
            final_answer=final_answer,
            tickers=tickers,
            llm=llm,
            memory_manager=memory_manager,
        )
        return {
            "conversation_summary": summary_update.summary,
            "trace_events": [
                {
                    "node": "conversation_summarization",
                    "summary": summary_update.summary,
                }
            ],
        }

    graph: StateGraph[AriaState, Any, AriaState, AriaState] = StateGraph(AriaState)
    graph.add_node("intent_check", intent_check)
    graph.add_node("request_clarification", request_clarification)
    graph.add_node("planning", planning)
    graph.add_node("general_qa_flow", general_qa_subgraph)
    graph.add_node("specific_funds_flow", specific_funds_subgraph)
    graph.add_node("conversation_summarization", conversation_summarization)

    graph.add_edge(START, "intent_check")
    graph.add_conditional_edges("intent_check", _route_after_intent)
    graph.add_edge("request_clarification", "planning")
    graph.add_conditional_edges("planning", _route_to_subgraph)
    graph.add_edge("general_qa_flow", "conversation_summarization")
    graph.add_edge("specific_funds_flow", "conversation_summarization")
    graph.add_edge("conversation_summarization", END)

    return graph.compile(checkpointer=saver, store=mem_store)
