"""Analytics & Visualization ReAct Agent: quant tools, charting, Python sandbox, and APIs."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from aria.analytics.charts import (
    build_vegalite_bar_chart,
    build_vegalite_line_chart,
    build_vegalite_scatter_chart,
)
from aria.analytics.quant import QuantEngine
from aria.analytics.sandbox import run_sandboxed_python
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import StructuredConnectorRegistry

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class AnalyticsAgentOutput(BaseModel):
    """Structured output returned by the Analytics & Visualization Agent."""

    tools_used: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    chart_specs: list[dict[str, Any]] = Field(default_factory=list)
    python_code: str | None = None
    summary: str


_ANALYTICS_SYSTEM_PROMPT = """You are Ask ARIA's Quantitative Analytics & External Data Agent.
Use your tools to compute financial metrics, compare funds, analyze sector/regional attribution,
build charts, run custom Python/pandas analytics, or query connected external APIs.

Rules:
1. NEVER compute financial ratios or quote market/macro data from memory—ALWAYS call a tool.
2. If an external API tool returns an HTTP, authentication (e.g. 401/403), or network error,
   report that exact error honestly (such as missing API key or connection failure). NEVER guess
   or invent interest rates, prices, yields, or financial figures.
3. When the user asks for a plot, chart, drawdown curve, or comparison visual, call
   `build_performance_chart`.
4. Once you have the tool outputs, report exact numbers from the tools concisely."""


_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "get",
        "how",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "show",
        "the",
        "to",
        "what",
        "which",
        "with",
    }
)


def select_relevant_api_tools(
    api_tools: list[BaseTool],
    query: str,
    *,
    max_tools: int = 6,
    require_positive_score: bool = False,
) -> list[BaseTool]:
    """Prune large OpenAPI toolsets to the top relevant tools for the query."""
    if not api_tools:
        return []
    if len(api_tools) <= max_tools and not require_positive_score:
        return api_tools

    def _tok(text: str) -> list[str]:
        return [
            tok
            for tok in re.findall(r"[a-z0-9]+", text.lower())
            if tok not in _STOP_WORDS and len(tok) > 1
        ]

    corpus = [_tok(f"{t.name.replace('_', ' ')} {t.description}") for t in api_tools]
    q_tokens = _tok(query)
    if not q_tokens:
        return [] if require_positive_score else api_tools[:max_tools]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(q_tokens)
    ranked = sorted(range(len(api_tools)), key=lambda i: float(scores[i]), reverse=True)
    if require_positive_score:
        ranked = [i for i in ranked if float(scores[i]) > 0.0]
    return [api_tools[i] for i in ranked[:max_tools]]


def _build_analytics_tools(
    *,
    quant: QuantEngine,
    registry: StructuredConnectorRegistry,
    source_name: str | None,
    chart_bucket: list[dict[str, Any]],
    metrics_bucket: dict[str, Any],
    code_bucket: list[str],
    query: str = "",
    api_registry: APIConnectorRegistry | None = None,
) -> list[BaseTool]:
    @tool
    def get_fund_risk_metrics(ticker: str, months: int = 36) -> str:
        """Compute CAGR, volatility, Sharpe, Sortino, max drawdown, alpha, beta, and IR."""
        metrics = quant.get_fund_risk_metrics(ticker, months=months)
        payload = metrics.model_dump()
        metrics_bucket[metrics.ticker] = payload
        return json.dumps(payload)

    @tool
    def compare_funds_performance(tickers: list[str], months: int = 36) -> str:
        """Compare risk-adjusted return metrics side-by-side across 2 or more fund tickers."""
        items = [m.model_dump() for m in quant.compare_funds(tickers, months=months)]
        for item in items:
            metrics_bucket[str(item["ticker"])] = item
        return json.dumps(items)

    @tool
    def get_fund_sector_attribution(ticker: str) -> str:
        """Get sector and regional active weights versus benchmark and active share estimate."""
        attr = quant.get_exposure_attribution(ticker)
        payload = attr.model_dump()
        metrics_bucket[f"{attr.ticker}_attribution"] = payload
        return json.dumps(payload)

    @tool
    def build_performance_chart(
        tickers: list[str],
        chart_kind: Literal[
            "cumulative_return",
            "drawdown",
            "risk_return",
            "sector_active_weights",
        ] = "cumulative_return",
        months: int = 36,
    ) -> str:
        """Generate a Vega-Lite chart spec for cumulative return, drawdown, or sectors."""
        if chart_kind in {"cumulative_return", "drawdown"}:
            series = quant.get_performance_series(tickers, months=months)
            y_field = "indexed_nav" if chart_kind == "cumulative_return" else "drawdown_pct"
            y_title = (
                "Indexed NAV (Base 100)"
                if chart_kind == "cumulative_return"
                else "Drawdown (%)"
            )
            title = (
                f"{', '.join(t.upper() for t in tickers)} — "
                f"{'Cumulative Performance' if chart_kind == 'cumulative_return' else 'Drawdown'} "
                f"({months}M)"
            )
            spec = build_vegalite_line_chart(
                title=title,
                records=series,
                x_field="date",
                y_field=y_field,
                color_field="ticker",
                y_title=y_title,
            )
            chart_bucket.append(spec)
            return json.dumps({"status": "chart_created", "title": title, "points": len(series)})

        if chart_kind == "risk_return":
            metrics_list = [m.model_dump() for m in quant.compare_funds(tickers, months=months)]
            title = f"Risk vs Return ({months}M): {', '.join(t.upper() for t in tickers)}"
            spec = build_vegalite_scatter_chart(title=title, records=metrics_list)
            chart_bucket.append(spec)
            return json.dumps(
                {"status": "chart_created", "title": title, "points": len(metrics_list)}
            )

        attr = quant.get_exposure_attribution(tickers[0])
        records = [b.model_dump() for b in attr.sector_breakdown]
        title = f"{attr.ticker} Sector Active Weights vs Benchmark (%)"
        spec = build_vegalite_bar_chart(
            title=title,
            records=records,
            x_field="bucket",
            y_field="active_weight_pct",
            x_title="Sector",
            y_title="Active Weight (%)",
        )
        chart_bucket.append(spec)
        return json.dumps({"status": "chart_created", "title": title, "points": len(records)})

    @tool
    def run_python_analytics(code: str, ticker: str | None = None) -> str:
        """Run restricted Python/pandas/numpy code. Preloads `df` with fund history or universe."""
        src = registry.get(source_name)
        if ticker:
            ident = ticker.strip().upper()
            res = src.execute_read_only(
                "SELECT p.as_of_date, p.nav, p.monthly_return_pct, p.benchmark_return_pct, "
                "p.excess_return_pct, p.aum_millions "
                "FROM fund_performance_history AS p "
                "JOIN funds AS f ON p.fund_id = f.fund_id "
                f"WHERE UPPER(f.ticker) = '{ident}' ORDER BY p.as_of_date ASC",
                max_rows=120,
            )
        else:
            res = src.execute_read_only(
                "SELECT fund_id, ticker, fund_name, asset_class, expense_ratio_pct, "
                "aum_millions, return_1y_pct, return_3y_ann_pct, volatility_3y_pct, "
                "sharpe_3y, max_drawdown_3y_pct FROM funds",
                max_rows=200,
            )
        code_bucket.append(code)
        sb = run_sandboxed_python(code, data=res.rows, timeout_s=10.0)
        if not sb.ok:
            return json.dumps({"ok": False, "error": sb.error})
        if sb.chart_spec is not None:
            chart_bucket.append(sb.chart_spec)
        if sb.result is not None:
            metrics_bucket["python_result"] = sb.result
        return json.dumps(
            {
                "ok": True,
                "result": sb.result,
                "stdout": sb.stdout,
                "chart_created": sb.chart_spec is not None,
            }
        )

    tools: list[BaseTool] = [
        get_fund_risk_metrics,
        compare_funds_performance,
        get_fund_sector_attribution,
        build_performance_chart,
        run_python_analytics,
    ]
    if api_registry is not None:
        tools.extend(select_relevant_api_tools(api_registry.get_all_tools(), query))
    return tools


def run_analytics_agent(
    *,
    query: str,
    llm: BaseChatModel,
    registry: StructuredConnectorRegistry,
    api_registry: APIConnectorRegistry | None = None,
    source_name: str | None = None,
    max_steps: int = 5,
) -> AnalyticsAgentOutput:
    """Run the ReAct Analytics & Visualization Agent over quant, sandbox, and API tools."""
    quant = QuantEngine(registry=registry, source_name=source_name)
    chart_bucket: list[dict[str, Any]] = []
    metrics_bucket: dict[str, Any] = {}
    code_bucket: list[str] = []

    tools = _build_analytics_tools(
        quant=quant,
        registry=registry,
        source_name=source_name,
        chart_bucket=chart_bucket,
        metrics_bucket=metrics_bucket,
        code_bucket=code_bucket,
        query=query,
        api_registry=api_registry,
    )
    tool_map = {t.name: t for t in tools}
    bound_llm = llm.bind_tools(tools)

    messages: list[BaseMessage] = [
        SystemMessage(content=_ANALYTICS_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]
    tools_used: list[str] = []
    final_text = ""

    for _ in range(max_steps):
        ai_msg = bound_llm.invoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []

        if not tool_calls:
            raw_content = (
                ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            )
            final_text = _THINK_BLOCK_RE.sub("", raw_content).strip()
            break

        for tc in tool_calls:
            t_name = str(tc.get("name", ""))
            t_args = tc.get("args") or {}
            t_id = str(tc.get("id") or f"call_{len(tools_used)}")
            tools_used.append(t_name)

            tool_obj = tool_map.get(t_name)
            if tool_obj is None:
                obs = f"Tool error: unknown tool '{t_name}'."
            else:
                try:
                    raw_obs = tool_obj.invoke(t_args)
                    obs = raw_obs if isinstance(raw_obs, str) else json.dumps(raw_obs)
                except Exception as exc:
                    obs = f"Tool error: {exc}"
            messages.append(ToolMessage(content=obs, tool_call_id=t_id))

    if not final_text:
        messages.append(
            HumanMessage(
                content="Summarize all quantitative findings and chart outputs concisely."
            )
        )
        summary_msg = llm.invoke(messages)
        raw_sum = (
            summary_msg.content
            if isinstance(summary_msg.content, str)
            else str(summary_msg.content)
        )
        final_text = _THINK_BLOCK_RE.sub("", raw_sum).strip()

    return AnalyticsAgentOutput(
        tools_used=tools_used,
        metrics=metrics_bucket,
        chart_specs=chart_bucket,
        python_code=code_bucket[-1] if code_bucket else None,
        summary=final_text or "Quantitative analysis completed.",
    )
