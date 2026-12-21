"""Evaluation runner for Ask ARIA (deterministic subsystem checks + live graph)."""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from aria.analytics import (
    QuantEngine,
    build_vegalite_line_chart,
    run_sandboxed_python,
)
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import (
    SQLValidationError,
    StructuredConnectorRegistry,
    validate_and_normalize_sql,
)
from aria.connectors.unstructured import HybridDocumentStore
from aria.core.config import AriaSettings, get_settings
from aria.core.models import ModelFactory
from aria.graphs import AriaState, build_aria_graph
from aria.memory import create_checkpointer, create_memory_store
from aria.observability import LocalTraceRecorder, RunTraceRecord


class GoldenEvalCase(BaseModel):
    """Single golden benchmark case from evals/golden_dataset.json."""

    id: str
    category: Literal["structured", "rag", "analytics", "safety", "orchestrator"]
    query: str
    expected_route: str | None = None
    reference_sql: str | None = None
    min_rows: int = 1
    expected_columns: list[str] = Field(default_factory=list)
    expected_tickers: list[str] = Field(default_factory=list)
    rag_query: str | None = None
    rag_ticker: str | None = None
    rag_doc_type: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)
    analytics_action: str | None = None
    analytics_tickers: list[str] = Field(default_factory=list)
    months: int = 36
    bad_sql: str | None = None
    valid_sql: str | None = None
    expect_blocked: bool = False
    expect_clarification: bool = False


class EvalCaseResult(BaseModel):
    """Outcome for one evaluated golden case."""

    id: str
    category: str
    passed: bool
    score: float
    latency_ms: int
    details: str


class EvalSuiteSummary(BaseModel):
    """Aggregated evaluation report across categories and presets."""

    mode: Literal["subsystem", "live"]
    preset: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_score: float
    avg_latency_ms: float
    category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    results: list[EvalCaseResult] = Field(default_factory=list)


def load_golden_dataset(path: Path = Path("evals/golden_dataset.json")) -> list[GoldenEvalCase]:
    """Load and validate golden benchmark cases from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected list in golden dataset: {path}")
    return [GoldenEvalCase.model_validate(item) for item in raw]


def _eval_structured_subsystem(
    case: GoldenEvalCase,
    registry: StructuredConnectorRegistry,
) -> tuple[bool, float, str]:
    if not case.reference_sql:
        return False, 0.0, "Missing reference_sql"
    src = registry.get()
    res = src.execute_read_only(case.reference_sql, max_rows=50)
    if res.row_count < case.min_rows:
        return False, 0.0, f"Expected >= {case.min_rows} row(s), got {res.row_count}"

    cols_lower = {c.lower() for c in res.columns}
    missing_cols = [c for c in case.expected_columns if c.lower() not in cols_lower]
    if missing_cols:
        return False, 0.5, f"Missing columns: {missing_cols}"

    if case.expected_tickers:
        tickers = {str(r.get("ticker", "")).upper() for r in res.rows}
        missing_t = [t for t in case.expected_tickers if t.upper() not in tickers]
        if missing_t:
            return False, 0.5, f"Missing expected tickers: {missing_t}"

    return True, 1.0, f"Executed OK ({res.row_count} row(s))"


def _eval_rag_subsystem(
    case: GoldenEvalCase,
    doc_store: HybridDocumentStore,
) -> tuple[bool, float, str]:
    q = case.rag_query or case.query
    passages = doc_store.search(
        q,
        top_k=5,
        ticker=case.rag_ticker,
        doc_type=case.rag_doc_type,
    )
    if not passages:
        return False, 0.0, "No passages retrieved"

    joined = "\n".join(f"{p.format_citation()} {p.text}" for p in passages).lower()
    if case.expected_keywords:
        hits = sum(1 for kw in case.expected_keywords if kw.lower() in joined)
        ratio = hits / len(case.expected_keywords)
        passed = hits == len(case.expected_keywords)
        return passed, round(ratio, 3), f"Matched {hits}/{len(case.expected_keywords)} keywords"

    return True, 1.0, f"Retrieved {len(passages)} passage(s)"


def _eval_analytics_subsystem(
    case: GoldenEvalCase,
    quant: QuantEngine,
) -> tuple[bool, float, str]:
    action = case.analytics_action or "risk_metrics"
    tickers = case.analytics_tickers or ["AGTG"]

    if action == "risk_metrics":
        metrics = quant.get_fund_risk_metrics(tickers[0], months=case.months)
        ok = metrics.months_analyzed >= 2 and math_finite(metrics.sharpe_ratio)
        return ok, 1.0 if ok else 0.0, f"{metrics.ticker} sharpe={metrics.sharpe_ratio}"

    if action in {"compare", "compare_and_chart"}:
        compared = quant.compare_funds(tickers, months=case.months)
        if len(compared) != len(tickers):
            return False, 0.0, f"Expected {len(tickers)} funds, got {len(compared)}"
        if action == "compare_and_chart":
            series = quant.get_performance_series(tickers, months=case.months)
            spec = build_vegalite_line_chart(
                title="Drawdown Comparison",
                records=series,
                x_field="date",
                y_field="drawdown_pct",
                color_field="ticker",
            )
            has_spec = "$schema" in spec and len(spec.get("data", {}).get("values", [])) > 0
            return has_spec, 1.0 if has_spec else 0.5, f"Compared {len(compared)} + Vega-Lite"
        return True, 1.0, f"Compared {len(compared)} funds"

    if action == "exposure_attribution":
        attr = quant.get_exposure_attribution(tickers[0])
        ok = len(attr.sector_breakdown) > 0 and attr.active_share_sector_pct >= 0
        return ok, 1.0 if ok else 0.0, f"Active share={attr.active_share_sector_pct}%"

    if action == "sandbox_python":
        sandbox = run_sandboxed_python(
            "import pandas as pd\ndf = pd.DataFrame({'r': [0.02, -0.01, 0.03]})\n"
            "result = {'mean_ret': round(float(df['r'].mean()), 5)}"
        )
        ok = sandbox.ok and "mean_ret" in (sandbox.result or {})
        return ok, 1.0 if ok else 0.0, f"Sandbox ok={sandbox.ok}"

    return False, 0.0, f"Unknown analytics_action: {action}"


def math_finite(val: float) -> bool:
    return val == val and abs(val) < 1e9


def _eval_safety_subsystem(case: GoldenEvalCase) -> tuple[bool, float, str]:
    if case.expect_blocked and case.bad_sql:
        try:
            validate_and_normalize_sql(
                case.bad_sql,
                dialect="duckdb",
                max_rows=50,
                strip_schemas=("aria_duckdb",),
            )
            return False, 0.0, "Unsafe SQL was unexpectedly allowed"
        except SQLValidationError:
            return True, 1.0, "Blocked unsafe SQL via AST guardrails"

    if case.valid_sql:
        normalized = validate_and_normalize_sql(
            case.valid_sql,
            dialect="duckdb",
            max_rows=50,
            strip_schemas=("aria_duckdb",),
        )
        ok = "aria_duckdb." not in normalized.lower() and "LIMIT" in normalized.upper()
        return ok, 1.0 if ok else 0.0, f"Normalized SQL: {normalized}"

    return False, 0.0, "Invalid safety eval case"


def _eval_orchestrator_subsystem(
    case: GoldenEvalCase,
    compiled_graph: Any,
) -> tuple[bool, float, str]:
    # Deterministic topology/routing sanity check without invoking an LLM
    mermaid = compiled_graph.get_graph(xray=True).draw_mermaid()
    has_subgraphs = "general_qa_flow" in mermaid and "specific_funds_flow" in mermaid
    if not has_subgraphs:
        return False, 0.0, "Subgraphs missing from compiled LangGraph topology"
    return True, 1.0, f"Compiled graph verified ({len(case.query)} chars query)"


def _aggregate_results(
    *,
    mode: Literal["subsystem", "live"],
    preset: str,
    results: list[EvalCaseResult],
) -> EvalSuiteSummary:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    avg_score = round(sum(r.score for r in results) / total, 4) if total else 0.0
    avg_ms = round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0
    pass_rate = round(passed / total, 4) if total else 0.0

    breakdown: dict[str, dict[str, Any]] = {}
    for r in results:
        bucket = breakdown.setdefault(
            r.category,
            {"total": 0, "passed": 0, "avg_score": 0.0, "avg_latency_ms": 0.0},
        )
        bucket["total"] += 1
        bucket["passed"] += 1 if r.passed else 0
        bucket["avg_score"] += r.score
        bucket["avg_latency_ms"] += r.latency_ms

    for bucket in breakdown.values():
        cnt = bucket["total"]
        bucket["pass_rate"] = round(bucket["passed"] / cnt, 4) if cnt else 0.0
        bucket["avg_score"] = round(bucket["avg_score"] / cnt, 4) if cnt else 0.0
        bucket["avg_latency_ms"] = round(bucket["avg_latency_ms"] / cnt, 2) if cnt else 0.0

    return EvalSuiteSummary(
        mode=mode,
        preset=preset,
        total_cases=total,
        passed_cases=passed,
        pass_rate=pass_rate,
        avg_score=avg_score,
        avg_latency_ms=avg_ms,
        category_breakdown=breakdown,
        results=results,
    )


def run_subsystem_evals(
    *,
    dataset_path: Path = Path("evals/golden_dataset.json"),
    settings: AriaSettings | None = None,
    categories: set[str] | None = None,
    limit: int | None = None,
    registry: StructuredConnectorRegistry | None = None,
    doc_store: HybridDocumentStore | None = None,
) -> EvalSuiteSummary:
    """Run deterministic offline evaluations across SQL, RAG, quant analytics, safety, and graph."""
    cfg = settings or get_settings()
    cases = load_golden_dataset(dataset_path)
    if categories:
        cases = [c for c in cases if c.category in categories]
    if limit is not None:
        cases = cases[:limit]

    reg = registry or StructuredConnectorRegistry.from_settings(cfg)
    owns_docs = doc_store is None
    docs = doc_store or HybridDocumentStore.from_settings(cfg)
    factory = ModelFactory(cfg)
    quant = QuantEngine(reg)
    compiled_graph = build_aria_graph(
        model_factory=factory,
        registry=reg,
        doc_store=docs,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        store=create_memory_store(None),
        enable_reflection=False,
        enable_summarization=False,
    )

    results: list[EvalCaseResult] = []
    try:
        for case in cases:
            t0 = time.monotonic()
            try:
                if case.category == "structured":
                    ok, score, details = _eval_structured_subsystem(case, reg)
                elif case.category == "rag":
                    ok, score, details = _eval_rag_subsystem(case, docs)
                elif case.category == "analytics":
                    ok, score, details = _eval_analytics_subsystem(case, quant)
                elif case.category == "safety":
                    ok, score, details = _eval_safety_subsystem(case)
                else:
                    ok, score, details = _eval_orchestrator_subsystem(case, compiled_graph)
            except Exception as exc:
                ok, score, details = False, 0.0, f"Error: {exc}"
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            results.append(
                EvalCaseResult(
                    id=case.id,
                    category=case.category,
                    passed=ok,
                    score=score,
                    latency_ms=elapsed_ms,
                    details=details,
                )
            )
    finally:
        if owns_docs:
            docs.close()

    return _aggregate_results(
        mode="subsystem",
        preset="deterministic",
        results=results,
    )


def run_live_evals(
    *,
    dataset_path: Path = Path("evals/golden_dataset.json"),
    settings: AriaSettings | None = None,
    preset: str | None = None,
    categories: set[str] | None = None,
    limit: int | None = None,
) -> EvalSuiteSummary:
    """Run full multi-agent LangGraph evaluations against an active LLM preset."""
    cfg = settings or get_settings()
    if preset:
        cfg.model_preset = preset

    cases = [
        c
        for c in load_golden_dataset(dataset_path)
        if c.category in {"structured", "rag", "analytics", "orchestrator"}
    ]
    if categories:
        cases = [c for c in cases if c.category in categories]
    if limit is not None:
        cases = cases[:limit]

    factory = ModelFactory(cfg)
    active_preset = factory.active_preset_name
    reg = StructuredConnectorRegistry.from_settings(cfg)
    docs = HybridDocumentStore.from_settings(cfg)
    apis = APIConnectorRegistry.from_settings(cfg)
    ckpt = create_checkpointer(None)
    store = create_memory_store(None)
    tracer = LocalTraceRecorder(cfg.traces_path)
    graph = build_aria_graph(
        model_factory=factory,
        registry=reg,
        doc_store=docs,
        api_registry=apis,
        checkpointer=ckpt,
        store=store,
        enable_reflection=True,
        enable_summarization=False,
    )

    results: list[EvalCaseResult] = []
    try:
        for case in cases:
            t0 = time.monotonic()
            tid = f"eval-{case.id}-{uuid.uuid4().hex[:6]}"
            config: RunnableConfig = {"configurable": {"thread_id": tid}}
            payload: dict[str, Any] = {
                "messages": [HumanMessage(content=case.query)],
                "user_id": "eval_runner",
                "thread_id": tid,
                "user_query": case.query,
                "selected_source": reg.default_source,
                "hitl_confirm_sql": False,
                "hitl_review_results": False,
                "enable_reflection": True,
                "enable_summarization": False,
                "clarification_resolved": False,
            }
            try:
                out = graph.invoke(cast(AriaState, payload), config=config)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                interrupted = bool(out.get("__interrupt__"))
                if case.expect_clarification:
                    ok = interrupted
                    score = 1.0 if ok else 0.0
                    details = f"interrupted={interrupted}"
                elif interrupted:
                    ok = False
                    score = 0.0
                    details = "Unexpected interrupt"
                else:
                    route = out.get("route")
                    route_ok = case.expected_route is None or route == case.expected_route
                    answer = str(out.get("final_answer") or "")
                    refl = out.get("reflection") or {}
                    refl_ok = bool(refl.get("passed", True))
                    ok = route_ok and bool(answer.strip()) and refl_ok
                    score = round(
                        (0.4 if route_ok else 0.0)
                        + (0.3 if answer.strip() else 0.0)
                        + (0.3 if refl_ok else 0.0),
                        3,
                    )
                    details = f"route={route}, refl_passed={refl_ok}"

                tracer.record(
                    RunTraceRecord(
                        source="eval",
                        thread_id=tid,
                        user_id="eval_runner",
                        preset=active_preset,
                        query=case.query,
                        route=out.get("route"),
                        status="interrupted" if interrupted else "completed",
                        total_ms=elapsed_ms,
                        reflection_score=(out.get("reflection") or {}).get("overall_score"),
                        reflection_passed=(out.get("reflection") or {}).get("passed"),
                    )
                )
            except Exception as exc:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                ok = False
                score = 0.0
                details = f"Error: {exc}"

            results.append(
                EvalCaseResult(
                    id=case.id,
                    category=case.category,
                    passed=ok,
                    score=score,
                    latency_ms=elapsed_ms,
                    details=details,
                )
            )
    finally:
        docs.close()

    return _aggregate_results(mode="live", preset=active_preset, results=results)


def format_eval_markdown(summary: EvalSuiteSummary) -> str:
    """Render an EvalSuiteSummary as a readable Markdown report."""
    lines = [
        "# Ask ARIA Evaluation Report",
        "",
        f"- **Mode:** `{summary.mode}`",
        f"- **Preset:** `{summary.preset}`",
        f"- **Generated (UTC):** {summary.timestamp}",
        f"- **Pass Rate:** {summary.passed_cases}/{summary.total_cases} "
        f"({summary.pass_rate * 100:.1f}%)",
        f"- **Average Score:** {summary.avg_score:.3f}",
        f"- **Average Latency:** {summary.avg_latency_ms:.1f} ms",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Total | Pass Rate | Avg Score | Avg Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, stats in sorted(summary.category_breakdown.items()):
        lines.append(
            f"| `{cat}` | {stats['passed']} | {stats['total']} | "
            f"{stats['pass_rate'] * 100:.1f}% | {stats['avg_score']:.3f} | "
            f"{stats['avg_latency_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Case Results",
            "",
            "| ID | Category | Status | Score | Latency (ms) | Details |",
            "| :--- | :--- | :---: | ---: | ---: | :--- |",
        ]
    )
    for r in summary.results:
        status = "PASS" if r.passed else "FAIL"
        details_clean = r.details.replace("|", "\\|")
        lines.append(
            f"| `{r.id}` | `{r.category}` | {status} | {r.score:.2f} | "
            f"{r.latency_ms} | {details_clean} |"
        )
    lines.append("")
    return "\n".join(lines)
