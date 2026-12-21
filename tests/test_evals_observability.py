"""Tests for local observability traces, golden dataset, and deterministic evals."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from fastapi.testclient import TestClient

from aria.api import AriaAppRuntime, create_app
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import DuckDBSource, StructuredConnectorRegistry
from aria.connectors.unstructured import EmbeddingBackend, HybridDocumentStore
from aria.core.config import AriaSettings
from aria.core.models import ModelFactory
from aria.evals import format_eval_markdown, load_golden_dataset, run_subsystem_evals
from aria.memory import create_checkpointer, create_memory_store
from aria.observability import LocalTraceRecorder, NodeTraceRecord, RunTraceRecord
from aria.seed import seed_all


class _HashEmbeddingBackend(EmbeddingBackend):
    def __init__(self, dim: int = 64) -> None:
        self.model_name = "test-hash-64d"
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in text.lower().split():
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self._dim
            vec[idx] += 1.0 if digest[2] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_local_trace_recorder_and_api_endpoints(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl"
    recorder = LocalTraceRecorder(traces_path)
    recorder.record(
        RunTraceRecord(
            source="cli",
            thread_id="t-1",
            query="Top equity funds",
            route="general_qa",
            status="completed",
            total_ms=120,
            nodes=[NodeTraceRecord(node="planning", elapsed_ms=40)],
            reflection_score=0.92,
            reflection_passed=True,
        )
    )
    recorder.record(
        RunTraceRecord(
            source="api",
            thread_id="t-2",
            query="Compare AGTG and AUSV",
            route="specific_funds",
            status="completed",
            total_ms=340,
            reflection_score=0.88,
            reflection_passed=True,
        )
    )

    reopened = LocalTraceRecorder(traces_path)
    recent = reopened.list_recent(limit=5)
    assert len(recent) == 2
    assert recent[0].thread_id == "t-2"

    stats = reopened.summary_stats()
    assert stats.total_runs == 2
    assert stats.completed_runs == 2
    assert stats.avg_latency_ms == 230.0
    assert stats.p95_latency_ms == 340.0
    assert stats.avg_reflection_score == 0.9
    assert stats.route_counts == {"general_qa": 1, "specific_funds": 1}

    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=30, seed=42)
    settings = AriaSettings(
        duckdb_path=db_path,
        docs_dir=docs_dir,
        traces_path=traces_path,
    )
    reg = StructuredConnectorRegistry(default_source="aria_duckdb")
    reg.register(DuckDBSource(name="aria_duckdb", path=db_path))
    doc_store = HybridDocumentStore(
        qdrant_path=":memory:",
        sqlite_path=":memory:",
        embedding_backend=_HashEmbeddingBackend(),
    )
    rt = AriaAppRuntime(
        settings=settings,
        model_factory=ModelFactory(settings),
        registry=reg,
        doc_store=doc_store,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        store=create_memory_store(None),
        tracer=reopened,
    )
    try:
        with TestClient(create_app(rt)) as client:
            res = client.get("/api/traces?limit=10")
            assert res.status_code == 200
            assert res.json()["count"] == 2

            stats_res = client.get("/api/traces/stats")
            assert stats_res.status_code == 200
            assert stats_res.json()["total_runs"] == 2
            assert stats_res.json()["avg_reflection_score"] == 0.9
    finally:
        rt.close()


def test_golden_dataset_and_subsystem_eval_suite(tmp_path: Path) -> None:
    dataset_path = Path("evals/golden_dataset.json")
    cases = load_golden_dataset(dataset_path)
    assert len(cases) >= 30
    assert {c.category for c in cases} == {
        "structured",
        "rag",
        "analytics",
        "safety",
        "orchestrator",
    }

    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=30, seed=42)

    settings = AriaSettings(duckdb_path=db_path, docs_dir=docs_dir)
    reg = StructuredConnectorRegistry(default_source="aria_duckdb")
    reg.register(DuckDBSource(name="aria_duckdb", path=db_path))
    doc_store = HybridDocumentStore(
        qdrant_path=":memory:",
        sqlite_path=":memory:",
        embedding_backend=_HashEmbeddingBackend(),
    )
    doc_store.ingest_path(docs_dir)
    try:
        summary = run_subsystem_evals(
            dataset_path=dataset_path,
            settings=settings,
            registry=reg,
            doc_store=doc_store,
        )
    finally:
        doc_store.close()

    assert summary.total_cases == len(cases)
    assert summary.pass_rate == 1.0, [r for r in summary.results if not r.passed]
    assert summary.avg_score == 1.0

    md = format_eval_markdown(summary)
    assert "# Ask ARIA Evaluation Report" in md
    assert "Category Breakdown" in md
