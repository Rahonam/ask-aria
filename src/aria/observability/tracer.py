"""Structured run trace persistence (JSONL) and optional Langfuse forwarding."""

from __future__ import annotations

import math
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class NodeTraceRecord(BaseModel):
    """Single LangGraph node step inside a run trace."""

    node: str
    elapsed_ms: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class RunTraceRecord(BaseModel):
    """End-to-end execution trace for one analyst query or resume turn."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    source: Literal["cli", "api", "eval"] = "api"
    thread_id: str
    user_id: str = "default_analyst"
    preset: str = "local-default"
    query: str = ""
    route: str | None = None
    status: Literal["completed", "interrupted", "error"] = "completed"
    total_ms: int = 0
    nodes: list[NodeTraceRecord] = Field(default_factory=list)
    reflection_score: float | None = None
    reflection_passed: bool | None = None
    sql_executed: str | None = None
    tools_used: list[str] = Field(default_factory=list)
    citations_count: int = 0
    artifacts_count: int = 0
    error: str | None = None


class TraceStats(BaseModel):
    """Aggregate latency, routing, and reflection metrics over recorded runs."""

    total_runs: int = 0
    completed_runs: int = 0
    interrupted_runs: int = 0
    error_runs: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_reflection_score: float | None = None
    route_counts: dict[str, int] = Field(default_factory=dict)


class LocalTraceRecorder:
    """Thread-safe JSONL trace store with optional Langfuse sink."""

    def __init__(
        self,
        traces_path: Path | None = None,
        *,
        langfuse_public_key: str | None = None,
        langfuse_secret_key: str | None = None,
        langfuse_host: str | None = None,
    ) -> None:
        self.traces_path = traces_path
        self._lock = threading.Lock()
        self._memory_records: list[RunTraceRecord] = []
        self._langfuse: Any = None
        if langfuse_public_key and langfuse_secret_key:
            self._langfuse = self._init_langfuse(
                public_key=langfuse_public_key,
                secret_key=langfuse_secret_key,
                host=langfuse_host,
            )

    @staticmethod
    def _init_langfuse(
        *,
        public_key: str,
        secret_key: str,
        host: str | None,
    ) -> Any:
        try:
            from langfuse import Langfuse  # type: ignore[import-not-found]
        except ImportError:
            return None
        kwargs: dict[str, Any] = {"public_key": public_key, "secret_key": secret_key}
        if host:
            kwargs["host"] = host
        try:
            return Langfuse(**kwargs)
        except Exception:
            return None

    def record(self, trace: RunTraceRecord) -> RunTraceRecord:
        """Persist a run trace to disk (JSONL) or memory and optionally Langfuse."""
        line = trace.model_dump_json()
        with self._lock:
            if self.traces_path is not None:
                self.traces_path.parent.mkdir(parents=True, exist_ok=True)
                with self.traces_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            else:
                self._memory_records.append(trace)

        if self._langfuse is not None:
            self._forward_to_langfuse(trace)
        return trace

    def _forward_to_langfuse(self, trace: RunTraceRecord) -> None:
        try:
            lf_trace = self._langfuse.trace(
                id=trace.run_id,
                name="ask_aria_query",
                user_id=trace.user_id,
                session_id=trace.thread_id,
                input={"query": trace.query, "preset": trace.preset},
                output={
                    "route": trace.route,
                    "status": trace.status,
                    "reflection_score": trace.reflection_score,
                },
                metadata={
                    "source": trace.source,
                    "total_ms": trace.total_ms,
                    "tools_used": trace.tools_used,
                    "citations_count": trace.citations_count,
                },
            )
            for node in trace.nodes:
                lf_trace.span(
                    name=node.node,
                    metadata={"elapsed_ms": node.elapsed_ms, **node.details},
                )
        except Exception:
            # Telemetry forwarding must never break analyst queries.
            return

    def list_recent(self, limit: int = 20) -> list[RunTraceRecord]:
        """Return up to `limit` most recent traces (newest first)."""
        records = self._load_all()
        if limit <= 0:
            return []
        return list(reversed(records[-limit:]))

    def summary_stats(self) -> TraceStats:
        """Compute aggregate latency, status, route, and reflection metrics."""
        records = self._load_all()
        if not records:
            return TraceStats()

        latencies = sorted(r.total_ms for r in records if r.total_ms >= 0)
        avg_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        p95_ms = 0.0
        if latencies:
            idx = max(0, min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1))
            p95_ms = float(latencies[idx])

        refl_scores = [
            float(r.reflection_score)
            for r in records
            if r.reflection_score is not None
        ]
        avg_refl = (
            round(sum(refl_scores) / len(refl_scores), 3) if refl_scores else None
        )

        routes: dict[str, int] = {}
        completed = 0
        interrupted = 0
        errored = 0
        for rec in records:
            if rec.status == "completed":
                completed += 1
            elif rec.status == "interrupted":
                interrupted += 1
            else:
                errored += 1
            if rec.route:
                routes[rec.route] = routes.get(rec.route, 0) + 1

        return TraceStats(
            total_runs=len(records),
            completed_runs=completed,
            interrupted_runs=interrupted,
            error_runs=errored,
            avg_latency_ms=avg_ms,
            p95_latency_ms=p95_ms,
            avg_reflection_score=avg_refl,
            route_counts=routes,
        )

    def _load_all(self) -> list[RunTraceRecord]:
        with self._lock:
            if self.traces_path is None:
                return list(self._memory_records)
            if not self.traces_path.exists():
                return []
            items: list[RunTraceRecord] = []
            with self.traces_path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        items.append(RunTraceRecord.model_validate_json(raw))
                    except Exception:
                        continue
            return items
