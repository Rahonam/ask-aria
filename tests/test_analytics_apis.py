"""Tests for quantitative analytics, Vega-Lite charts, Python sandbox, OpenAPI, and ReAct agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from pydantic import Field

from aria.agents import run_analytics_agent
from aria.analytics import (
    QuantEngine,
    build_vegalite_bar_chart,
    build_vegalite_line_chart,
    build_vegalite_scatter_chart,
    run_sandboxed_python,
)
from aria.analytics.sandbox import SandboxSecurityError
from aria.connectors.apis import APIConnectorRegistry, APISpecConfig
from aria.connectors.structured import DuckDBSource, StructuredConnectorRegistry
from aria.core.config import AriaSettings
from aria.core.models import AgentRole, ModelFactory, ModelSpec
from aria.graphs import build_aria_graph
from aria.memory import create_checkpointer
from aria.seed import seed_all


class _QueuedChatModel(BaseChatModel):
    """Fake BaseChatModel for invoke_structured_with_fallback tests."""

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


class _ToolAwareFakeChatModel(BaseChatModel):
    """Fake BaseChatModel supporting bind_tools and returning queued AIMessage objects."""

    queued_messages: list[AIMessage] = Field(default_factory=list)
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "tool-aware-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ToolAwareFakeChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.call_count >= len(self.queued_messages):
            raise AssertionError(f"Unexpected LLM call #{self.call_count + 1}")
        msg = self.queued_messages[self.call_count]
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class _FakeModelFactory(ModelFactory):
    def __init__(self, models: dict[str, BaseChatModel]) -> None:
        super().__init__(AriaSettings())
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


def test_quant_engine_risk_comparison_and_attribution(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    quant = QuantEngine(registry)

    metrics = quant.get_fund_risk_metrics("AGTG", months=36)
    assert metrics.ticker == "AGTG"
    assert metrics.months_analyzed == 36
    assert metrics.annualized_volatility_pct > 0
    assert metrics.max_drawdown_pct <= 0
    assert metrics.peak_date <= metrics.trough_date or metrics.max_drawdown_pct == 0

    compared = quant.compare_funds(["AGTG", "AUSV"], months=24)
    assert [m.ticker for m in compared] == ["AGTG", "AUSV"]
    assert all(m.months_analyzed == 24 for m in compared)

    series = quant.get_performance_series(["AGTG", "AUSV"], months=12)
    assert len(series) == 24
    assert {"date", "ticker", "indexed_nav", "drawdown_pct"}.issubset(series[0].keys())

    attr = quant.get_exposure_attribution("AGTG")
    assert attr.ticker == "AGTG"
    assert len(attr.sector_breakdown) == 6
    assert len(attr.region_breakdown) == 4
    assert attr.active_share_sector_pct >= 0


def test_vegalite_chart_builders(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    quant = QuantEngine(registry)

    series = quant.get_performance_series(["AGTG"], months=12)
    line = build_vegalite_line_chart(title="AGTG NAV", records=series)
    assert line["mark"]["type"] == "line"
    assert len(line["data"]["values"]) == 12

    attr = quant.get_exposure_attribution("AGTG")
    bar = build_vegalite_bar_chart(
        title="AGTG Sectors",
        records=[b.model_dump() for b in attr.sector_breakdown],
        x_field="bucket",
        y_field="active_weight_pct",
    )
    assert bar["mark"]["type"] == "bar"

    comp = [m.model_dump() for m in quant.compare_funds(["AGTG", "AUSV"], months=24)]
    scatter = build_vegalite_scatter_chart(title="Risk Return", records=comp)
    assert len(scatter["layer"]) == 2


def test_python_sandbox_executes_pandas_and_blocks_unsafe_code() -> None:
    sample_rows = [
        {"date": "2026-01-31", "monthly_return_pct": 2.0},
        {"date": "2026-02-28", "monthly_return_pct": -1.0},
        {"date": "2026-03-31", "monthly_return_pct": 3.5},
    ]
    res = run_sandboxed_python(
        "avg_ret = float(df['monthly_return_pct'].mean())\n"
        "result = {'mean_pct': round(avg_ret, 3), 'rows': len(df)}\n"
        "chart = {'$schema': 'https://vega.github.io/schema/vega-lite/v5.json', 'title': 'Custom'}",
        data=sample_rows,
    )
    assert res.ok is True
    assert res.result == {"mean_pct": 1.5, "rows": 3}
    assert res.chart_spec is not None and res.chart_spec["title"] == "Custom"

    for unsafe in [
        "import os\nresult = os.listdir('.')",
        "import subprocess\nsubprocess.run(['ls'])",
        "import socket",
        "f = open('/etc/passwd')",
        "eval('1+1')",
        "x = ().__class__.__bases__",
    ]:
        with pytest.raises(SandboxSecurityError):
            run_sandboxed_python(unsafe, data=[])

    timeout_res = run_sandboxed_python("while True:\n    pass", data=[], timeout_s=0.4)
    assert timeout_res.ok is False
    assert "timed out" in (timeout_res.error or "").lower()


def test_openapi_registry_builds_and_invokes_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_path = tmp_path / "market_api.yaml"
    spec_path.write_text(
        """
openapi: 3.0.3
info:
  title: Market Data API
  version: 1.0.0
servers:
  - url: https://api.market.local/v1
paths:
  /funds/{ticker}/quote:
    get:
      operationId: get_fund_quote
      summary: Fetch live fund NAV quote and daily change.
      parameters:
        - name: ticker
          in: path
          required: true
          schema:
            type: string
        - name: currency
          in: query
          required: false
          schema:
            type: string
  /funds/{ticker}:
    delete:
      operationId: delete_fund
      summary: Should be excluded by GET-only policy.
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("TEST_MARKET_KEY", "secret-token-123")
    captured_auth: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("Authorization", ""))
        return httpx.Response(
            200,
            json={"url": str(request.url), "nav": 142.85, "currency": "USD"},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    api_reg = APIConnectorRegistry()
    endpoints = api_reg.register_spec(
        APISpecConfig(
            name="market",
            spec_path=spec_path,
            auth_env_var="TEST_MARKET_KEY",
        ),
        http_client=client,
    )
    assert len(endpoints) == 1
    assert endpoints[0].tool_name == "api_market_get_fund_quote"

    tool = api_reg.get_all_tools()[0]
    raw = tool.invoke({"ticker": "AGTG", "currency": "USD"})
    parsed = json.loads(raw)
    assert parsed["nav"] == 142.85
    assert "currency=USD" in parsed["url"]
    assert captured_auth == ["Bearer secret-token-123"]


def test_analytics_agent_and_orchestrator_routing(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)

    # 1. Direct Analytics Agent ReAct loop (computes metrics + builds chart)
    react_llm = _ToolAwareFakeChatModel(
        queued_messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "compare_funds_performance",
                        "args": {"tickers": ["AGTG", "AUSV"], "months": 24},
                        "id": "call_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "build_performance_chart",
                        "args": {
                            "tickers": ["AGTG", "AUSV"],
                            "chart_kind": "drawdown",
                            "months": 24,
                        },
                        "id": "call_2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="AGTG and AUSV 24M drawdown comparison & chart generated."),
        ]
    )
    out = run_analytics_agent(
        query="Compare AGTG and AUSV over 24 months and plot their drawdown.",
        llm=react_llm,
        registry=registry,
    )
    assert out.tools_used == ["compare_funds_performance", "build_performance_chart"]
    assert "AGTG" in out.metrics and "AUSV" in out.metrics
    assert len(out.chart_specs) == 1
    assert "Drawdown" in out.chart_specs[0]["title"]

    # 2. Orchestrator routing directly to analytics_run (analytics-only)
    sup_llm = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps(
                {
                    "route": "specific_funds",
                    "target_tickers": ["AGTG", "AUSV"],
                    "needs_structured": False,
                    "needs_rag": False,
                    "needs_analytics": True,
                    "structured_query": None,
                    "rag_query": None,
                    "analytics_query": "Compare AGTG and AUSV 24M performance and plot drawdown.",
                    "rationale": "Quantitative risk comparison and charting requested.",
                }
            ),
        ]
    )
    analytics_llm = _ToolAwareFakeChatModel(
        queued_messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "build_performance_chart",
                        "args": {
                            "tickers": ["AGTG", "AUSV"],
                            "chart_kind": "drawdown",
                            "months": 24,
                        },
                        "id": "call_a1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Drawdown comparison chart for AGTG and AUSV is ready."),
        ]
    )
    graph = build_aria_graph(
        model_factory=_FakeModelFactory({"supervisor": sup_llm, "analytics": analytics_llm}),
        registry=registry,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        enable_reflection=False,
        enable_summarization=False,
    )
    res = graph.invoke(
        {"user_query": "Plot 24-month drawdown comparing AGTG and AUSV"},
        config=RunnableConfig(configurable={"thread_id": "t-analytics"}),
    )
    assert res.get("structured_result") is None
    assert len(res["artifacts"]) == 1
    assert res["artifacts"][0]["type"] == "vegalite_chart"
    assert "Drawdown comparison chart" in res["final_answer"]


def test_financial_datasets_openapi_pruning_and_apikey_autodetect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aria.agents.analytics_agent import select_relevant_api_tools

    # 1. Verify X-API-KEY securityScheme auto-detection when auth_header is omitted
    spec_path = tmp_path / "apikey.json"
    spec_path.write_text(
        json.dumps(
            {
                "openapi": "3.0.1",
                "servers": [{"url": "https://api.example.local"}],
                "components": {
                    "securitySchemes": {
                        "X-API-KEY": {"type": "apiKey", "in": "header", "name": "X-API-KEY"}
                    }
                },
                "paths": {
                    "/macro/yield-curve/snapshot": {
                        "get": {
                            "operationId": "getYieldCurveSnapshot",
                            "summary": "Treasury Yields Snapshot",
                            "parameters": [],
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("FD_KEY", "fd-secret-99")
    seen_headers: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json={"tenors": {"10y": 4.15}})

    reg = APIConnectorRegistry()
    reg.register_spec(
        APISpecConfig(name="fd", spec_path=spec_path, auth_env_var="FD_KEY"),
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    out = reg.get_all_tools()[0].invoke({})
    assert "4.15" in out
    assert seen_headers[0].get("x-api-key") == "fd-secret-99"
    assert "authorization" not in seen_headers[0]

    # 2. Verify full Financial Datasets spec loads and BM25 prunes to relevant tools
    fd_spec = Path("configs/apis/financial_datasets_openapi.json")
    if fd_spec.exists():
        full_reg = APIConnectorRegistry()
        endpoints = full_reg.register_spec(
            APISpecConfig(name="Financial Datasets API", spec_path=fd_spec)
        )
        assert len(endpoints) >= 80
        pruned = select_relevant_api_tools(
            full_reg.get_all_tools(),
            "What is the latest US Treasury yield curve and central bank interest rates snapshot?",
            max_tools=6,
            require_positive_score=True,
        )
        assert len(pruned) == 6
        names = " ".join(t.name for t in pruned)
        assert "yieldcurve" in names or "interestrate" in names

        unrelated = select_relevant_api_tools(
            full_reg.get_all_tools(),
            "zzzz_nonexistent_token_xyz",
            max_tools=6,
            require_positive_score=True,
        )
        assert unrelated == []
