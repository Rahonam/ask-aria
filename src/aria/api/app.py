"""FastAPI SSE streaming and management API for Ask ARIA."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from aria.api.runtime import AriaAppRuntime
from aria.api.schemas import (
    ChatResumeRequest,
    ChatStreamRequest,
    CreateAnalystRequest,
    DiscoverModelsRequest,
    DocSearchRequest,
    RegisterAPIRequest,
    RegisterSourceRequest,
    SetPresetRequest,
    UpdatePreferencesRequest,
)
from aria.connectors.apis import APISpecConfig
from aria.connectors.structured import (
    CSVDirectorySource,
    DuckDBSource,
    SQLiteSource,
)
from aria.connectors.unstructured import SUPPORTED_EXTENSIONS
from aria.core.models import AgentRole
from aria.observability import NodeTraceRecord, RunTraceRecord

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SAFE_USER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_ROLES: tuple[AgentRole, ...] = ("supervisor", "structured", "rag", "analytics", "reflection")

_OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "System & Graph",
        "description": "Service health, runtime status, and compiled LangGraph topology.",
    },
    {
        "name": "Chat & Streaming",
        "description": "Real-time LangGraph SSE streaming turns and HITL interrupt resumption.",
    },
    {
        "name": "Structured Data Sources",
        "description": "Inspect, register, and upload DuckDB, SQLite, CSV, and Parquet tables.",
    },
    {
        "name": "Unstructured Documents",
        "description": "Upload, index, and hybrid-search research memos, filings, and emails.",
    },
    {
        "name": "OpenAPI Connectors",
        "description": "Inspect and dynamically register external OpenAPI 3.x tool specs.",
    },
    {
        "name": "Models & Routing",
        "description": "Inspect presets, installed Ollama models, and per-agent LLM overrides.",
    },
    {
        "name": "Analyst Profiles & Memory",
        "description": "Manage analyst profiles, preferences, feedback, and historic Q&A.",
    },
    {
        "name": "Observability",
        "description": "Inspect persisted run traces, latency percentiles, and reflection stats.",
    },
]


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or f"upload_{uuid.uuid4().hex[:8]}"


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _extract_node_summary(node_name: str, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"node": node_name}
    summary: dict[str, Any] = {"node": node_name}
    for key in (
        "route",
        "target_tickers",
        "needs_structured",
        "needs_rag",
        "needs_analytics",
        "selected_source",
        "proposed_sql",
        "sql_approved",
        "sql_error",
        "structured_result",
        "rag_result",
        "analytics_result",
        "artifacts",
        "reflection",
        "reflection_retry_count",
        "conversation_summary",
        "trace_events",
    ):
        if key in payload and payload[key] is not None:
            summary[key] = payload[key]
    return summary


async def _stream_graph_events(
    runtime: AriaAppRuntime,
    graph_input: Any,
    thread_id: str,
    user_id: str,
    *,
    query_text: str = "",
) -> AsyncIterator[str]:
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    graph = runtime.get_graph()
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    def _emit(event: str, data: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, data))

    def _worker() -> None:
        started_at = time.monotonic()
        last_tick = started_at
        recorded_nodes: list[NodeTraceRecord] = []
        observed_route: str | None = None
        _emit("run_started", {"thread_id": thread_id, "user_id": user_id})
        try:
            interrupt_payload: Any = None
            for update in graph.stream(graph_input, config=config, stream_mode="updates"):
                now = time.monotonic()
                elapsed_ms = int((now - last_tick) * 1000)
                last_tick = now

                if "__interrupt__" in update and update["__interrupt__"]:
                    interrupt_obj = update["__interrupt__"][0]
                    interrupt_payload = getattr(interrupt_obj, "value", interrupt_obj)
                    _emit(
                        "interrupt",
                        {
                            "thread_id": thread_id,
                            "interrupt": interrupt_payload,
                        },
                    )
                    continue

                for node_name, node_payload in update.items():
                    data = _extract_node_summary(str(node_name), node_payload)
                    data["elapsed_ms"] = elapsed_ms
                    data["thread_id"] = thread_id
                    if data.get("route"):
                        observed_route = str(data["route"])
                    recorded_nodes.append(
                        NodeTraceRecord(node=str(node_name), elapsed_ms=elapsed_ms)
                    )
                    _emit("node_update", data)

            total_ms = int((time.monotonic() - started_at) * 1000)
            if interrupt_payload is not None:
                runtime.tracer.record(
                    RunTraceRecord(
                        source="api",
                        thread_id=thread_id,
                        user_id=user_id,
                        preset=runtime.model_factory.active_preset_name,
                        query=query_text,
                        route=observed_route,
                        status="interrupted",
                        total_ms=total_ms,
                        nodes=recorded_nodes,
                    )
                )
            else:
                snapshot = graph.get_state(config)
                values = dict(snapshot.values)
                structured_res = values.get("structured_result") or {}
                rag_res = values.get("rag_result") or {}
                analytics_res = values.get("analytics_result") or {}
                reflection = values.get("reflection") or {}
                artifacts = values.get("artifacts") or []
                runtime.tracer.record(
                    RunTraceRecord(
                        source="api",
                        thread_id=thread_id,
                        user_id=user_id,
                        preset=runtime.model_factory.active_preset_name,
                        query=query_text or str(values.get("user_query") or ""),
                        route=values.get("route") or observed_route,
                        status="completed",
                        total_ms=total_ms,
                        nodes=recorded_nodes,
                        reflection_score=reflection.get("overall_score"),
                        reflection_passed=reflection.get("passed"),
                        sql_executed=structured_res.get("sql"),
                        tools_used=list(analytics_res.get("tools_used") or []),
                        citations_count=len(rag_res.get("citations") or []),
                        artifacts_count=len(artifacts),
                    )
                )
                _emit(
                    "completed",
                    {
                        "thread_id": thread_id,
                        "total_ms": total_ms,
                        "route": values.get("route"),
                        "target_tickers": values.get("target_tickers") or [],
                        "final_answer": values.get("final_answer") or "",
                        "structured_result": values.get("structured_result"),
                        "rag_result": values.get("rag_result"),
                        "analytics_result": values.get("analytics_result"),
                        "artifacts": artifacts,
                        "reflection": values.get("reflection"),
                        "reflection_retry_count": values.get("reflection_retry_count") or 0,
                        "conversation_summary": values.get("conversation_summary"),
                        "trace_events": values.get("trace_events") or [],
                    },
                )
        except Exception as exc:
            runtime.tracer.record(
                RunTraceRecord(
                    source="api",
                    thread_id=thread_id,
                    user_id=user_id,
                    preset=runtime.model_factory.active_preset_name,
                    query=query_text,
                    route=observed_route,
                    status="error",
                    total_ms=int((time.monotonic() - started_at) * 1000),
                    nodes=recorded_nodes,
                    error=str(exc),
                )
            )
            _emit("error", {"thread_id": thread_id, "detail": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    while True:
        item = await queue.get()
        if item is None:
            break
        event_name, payload = item
        yield _sse_event(event_name, payload)


def create_app(runtime: AriaAppRuntime | None = None) -> FastAPI:
    """Create and configure the Ask ARIA FastAPI application."""
    owns_runtime = runtime is None
    state_holder: dict[str, AriaAppRuntime] = {}
    if runtime is not None:
        state_holder["runtime"] = runtime

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if "runtime" not in state_holder:
            state_holder["runtime"] = AriaAppRuntime()
        try:
            yield
        finally:
            if owns_runtime and "runtime" in state_holder:
                state_holder["runtime"].close()

    def _rt() -> AriaAppRuntime:
        if "runtime" not in state_holder:
            state_holder["runtime"] = AriaAppRuntime()
        return state_holder["runtime"]

    app = FastAPI(
        title="Ask ARIA API",
        version="0.1.0",
        description="Streaming multi-agent LangGraph research API for Ask ARIA.",
        openapi_tags=_OPENAPI_TAGS,
        lifespan=_lifespan,
    )

    cors_raw = (
        runtime.settings.cors_origins
        if runtime is not None
        else "http://localhost:3000,http://127.0.0.1:3000"
    )
    origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", tags=["System & Graph"])
    def health(check_ollama: bool = Query(default=True)) -> dict[str, Any]:
        rt = _rt()
        ollama = (
            rt.model_factory.check_ollama_health(timeout_s=1.5).model_dump()
            if check_ollama
            else None
        )
        return {
            "status": "ok",
            "active_preset": rt.model_factory.active_preset_name,
            "sources_count": len(rt.registry.list_sources()),
            "documents": rt.doc_store.stats(),
            "api_endpoints_count": len(rt.api_registry.list_endpoints()),
            "ollama": ollama,
        }

    @app.get("/api/graph/diagram", tags=["System & Graph"])
    def graph_diagram() -> dict[str, str]:
        rt = _rt()
        mermaid = rt.get_graph().get_graph(xray=True).draw_mermaid()
        return {"mermaid": mermaid}

    @app.post("/api/chat/stream", tags=["Chat & Streaming"])
    async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        rt = _rt()
        tid = req.thread_id or str(uuid.uuid4())
        merged_overrides = {**rt.default_model_overrides, **req.model_overrides}
        payload: dict[str, Any] = {
            "messages": [HumanMessage(content=req.query)],
            "user_id": req.user_id,
            "thread_id": tid,
            "user_query": req.query,
            "selected_source": req.source or rt.registry.default_source,
            "hitl_confirm_sql": req.confirm_sql,
            "hitl_review_results": req.review_results,
            "enable_reflection": req.reflect,
            "enable_summarization": req.summarize,
            "clarification_resolved": False,
            "model_overrides": merged_overrides,
        }
        return StreamingResponse(
            _stream_graph_events(rt, payload, tid, req.user_id, query_text=req.query),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/resume", tags=["Chat & Streaming"])
    async def chat_resume(req: ChatResumeRequest) -> StreamingResponse:
        rt = _rt()
        return StreamingResponse(
            _stream_graph_events(
                rt,
                Command(resume=req.resume),
                req.thread_id,
                "resumed",
                query_text="resume",
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/sources", tags=["Structured Data Sources"])
    def list_sources() -> dict[str, Any]:
        rt = _rt()
        items: list[dict[str, Any]] = []
        for info in rt.registry.list_sources():
            src = rt.registry.get(info["name"])
            try:
                tables = [t.model_dump() for t in src.list_tables()]
            except FileNotFoundError:
                tables = []
            items.append({**info, "tables": tables})
        return {"default_source": rt.registry.default_source, "sources": items}

    @app.post("/api/sources/register", tags=["Structured Data Sources"])
    def register_source(req: RegisterSourceRequest) -> dict[str, Any]:
        rt = _rt()
        path = Path(req.path)
        if not path.exists():
            raise HTTPException(status_code=400, detail=f"Path not found: '{req.path}'")
        if req.type == "duckdb":
            source: Any = DuckDBSource(name=req.name, path=path, description=req.description)
        elif req.type == "sqlite":
            source = SQLiteSource(name=req.name, path=path, description=req.description)
        else:
            source = CSVDirectorySource(name=req.name, path=path, description=req.description)
        rt.registry.register(source, make_default=req.make_default)
        tables = [t.model_dump() for t in source.list_tables()]
        return {"status": "registered", "name": req.name, "tables": tables}

    @app.post("/api/sources/upload-csv", tags=["Structured Data Sources"])
    async def upload_csv(
        file: UploadFile = File(...),  # noqa: B008
        source_name: str | None = Form(default=None),
        make_default: bool = Form(default=False),
    ) -> dict[str, Any]:
        rt = _rt()
        filename = _safe_filename(file.filename or "dataset.csv")
        suffix = Path(filename).suffix.lower()
        if suffix not in {".csv", ".parquet"}:
            raise HTTPException(
                status_code=400,
                detail="Only .csv and .parquet files are supported for structured upload.",
            )
        dest_dir = rt.settings.uploads_dir / "structured"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename
        content = await file.read()
        dest_path.write_bytes(content)

        reg_name = source_name or Path(filename).stem
        source = CSVDirectorySource(
            name=reg_name,
            path=dest_path,
            description=f"Uploaded dataset ({filename})",
        )
        rt.registry.register(source, make_default=make_default)
        tables = [t.model_dump() for t in source.list_tables()]
        return {"status": "uploaded", "name": reg_name, "path": str(dest_path), "tables": tables}

    @app.get("/api/documents/stats", tags=["Unstructured Documents"])
    def document_stats() -> dict[str, Any]:
        rt = _rt()
        return {
            "stats": rt.doc_store.stats(),
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        }

    @app.post("/api/documents/upload", tags=["Unstructured Documents"])
    async def upload_document(
        file: UploadFile = File(...),  # noqa: B008
        ticker: str | None = Form(default=None),
        fund_id: str | None = Form(default=None),
        doc_type: str | None = Form(default=None),
    ) -> dict[str, Any]:
        rt = _rt()
        filename = _safe_filename(file.filename or "document.txt")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported format '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        dest_dir = rt.settings.uploads_dir / "docs"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename
        dest_path.write_bytes(await file.read())

        override = {
            k: v
            for k, v in {
                "ticker": ticker.strip().upper() if ticker else None,
                "fund_id": fund_id.strip().upper() if fund_id else None,
                "doc_type": doc_type.strip().lower() if doc_type else None,
            }.items()
            if v
        }
        summary = rt.doc_store.ingest_path(dest_path, metadata_override=override or None)
        return {
            "status": "indexed",
            "filename": filename,
            "summary": summary.model_dump(),
            "stats": rt.doc_store.stats(),
        }

    @app.post("/api/documents/search", tags=["Unstructured Documents"])
    def search_documents(req: DocSearchRequest) -> dict[str, Any]:
        rt = _rt()
        passages = rt.doc_store.search(
            req.query,
            top_k=req.top_k,
            ticker=req.ticker,
            doc_type=req.doc_type,
        )
        return {
            "count": len(passages),
            "passages": [
                {**p.model_dump(), "citation_tag": p.format_citation()}
                for p in passages
            ],
        }

    @app.get("/api/apis", tags=["OpenAPI Connectors"])
    def list_apis(
        filter_text: str | None = Query(default=None, alias="filter"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        rt = _rt()
        endpoints = rt.api_registry.list_endpoints()
        if filter_text:
            needle = filter_text.strip().lower()
            endpoints = [
                ep
                for ep in endpoints
                if needle in ep.path.lower()
                or needle in ep.tool_name.lower()
                or needle in ep.summary.lower()
            ]
        return {
            "total": len(endpoints),
            "endpoints": [ep.model_dump() for ep in endpoints[:limit]],
        }

    @app.post("/api/apis/register", tags=["OpenAPI Connectors"])
    def register_api(req: RegisterAPIRequest) -> dict[str, Any]:
        rt = _rt()
        cfg = APISpecConfig(
            name=req.name,
            spec_url=req.spec_url,
            base_url=req.base_url,
            auth_env_var=req.auth_env_var,
            auth_header=req.auth_header,
            auth_prefix=req.auth_prefix,
            include_tags=req.include_tags,
        )
        endpoints = rt.api_registry.register_spec(cfg, spec_dict=req.spec_json)
        rt.invalidate_graph()
        return {
            "status": "registered",
            "name": req.name,
            "endpoints_count": len(endpoints),
            "endpoints": [ep.model_dump() for ep in endpoints],
        }

    @app.get("/api/models", tags=["Models & Routing"])
    def list_models() -> dict[str, Any]:
        rt = _rt()
        preset = rt.model_factory.active_preset_name
        resolved = {
            role: rt.model_factory.resolve_spec(
                role,
                override=rt.default_model_overrides.get(role),
                preset_name=preset,
            ).model_dump()
            for role in _ROLES
        }
        health = rt.model_factory.check_ollama_health(timeout_s=1.0)
        last = rt.model_factory._last_discovery
        if last is not None:
            discovery = last.model_dump()
        else:
            discovery = {
                "reachable": health.reachable,
                "source_url": health.base_url,
                "source_kind": "ollama" if health.reachable else "unknown",
                "models": [f"ollama/{m}" for m in health.installed_models],
                "error": health.error,
            }
        return {
            "active_preset": preset,
            "presets": rt.model_factory.list_presets(),
            "agents": resolved,
            "overrides": rt.default_model_overrides,
            "ollama_models": health.installed_models,
            "ollama_base_url": health.base_url,
            "ollama_reachable": health.reachable,
            "catalog_models": rt.model_factory.list_catalog_models(),
            "discovery": discovery,
        }

    @app.post("/api/models/discover", tags=["Models & Routing"])
    def discover_models(req: DiscoverModelsRequest) -> dict[str, Any]:
        rt = _rt()
        discovery = rt.model_factory.discover_models(
            req.source_url,
            timeout_s=2.5,
            update_runtime=True,
        )
        if discovery.reachable:
            rt.invalidate_graph()
        return {
            "discovery": discovery.model_dump(),
            "catalog_models": rt.model_factory.list_catalog_models(),
        }

    @app.put("/api/models/preset", tags=["Models & Routing"])
    def update_models(req: SetPresetRequest) -> dict[str, Any]:
        rt = _rt()
        available = rt.model_factory.list_presets()
        if req.preset not in available:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown preset '{req.preset}'. Available: {sorted(available.keys())}",
            )
        rt.settings.model_preset = req.preset
        rt.default_model_overrides = {
            k: v.strip()
            for k, v in req.overrides.items()
            if k in _ROLES and v and v.strip()
        }
        rt.invalidate_graph()
        return list_models()

    @app.get("/api/memory/users", tags=["Analyst Profiles & Memory"])
    def list_analyst_users() -> dict[str, Any]:
        rt = _rt()
        return {"users": rt.memory_manager.list_users()}

    @app.post("/api/memory/users", tags=["Analyst Profiles & Memory"])
    def create_analyst_user(req: CreateAnalystRequest) -> dict[str, Any]:
        rt = _rt()
        clean_id = req.user_id.strip()
        if clean_id.lower() == "users" or not _SAFE_USER_ID_RE.match(clean_id):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Analyst profile ID must start with a letter/digit and contain only "
                    "letters, digits, underscores, or hyphens (cannot be 'users')."
                ),
            )
        prefs = rt.memory_manager.ensure_user(
            clean_id,
            initial_preferences={
                "preferred_format": req.preferred_format,
                "preferred_metrics": req.preferred_metrics,
            },
        )
        return {
            "user_id": clean_id,
            "users": rt.memory_manager.list_users(),
            "preferences": prefs,
        }

    @app.get("/api/memory/{user_id}", tags=["Analyst Profiles & Memory"])
    def get_memory(
        user_id: str,
        query: str = Query(default=""),
        limit: int = Query(default=10, ge=1, le=50),
    ) -> dict[str, Any]:
        rt = _rt()
        return rt.memory_manager.recall_context(user_id, query, limit=limit).model_dump()

    @app.put("/api/memory/{user_id}/preferences", tags=["Analyst Profiles & Memory"])
    def update_preferences(user_id: str, req: UpdatePreferencesRequest) -> dict[str, Any]:
        rt = _rt()
        updates = {
            "preferred_format": req.preferred_format,
            "preferred_metrics": req.preferred_metrics,
            **req.extra,
        }
        merged = rt.memory_manager.update_preferences(user_id, updates)
        return {"user_id": user_id, "preferences": merged}

    @app.get("/api/traces", tags=["Observability"])
    def list_traces(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        rt = _rt()
        records = rt.tracer.list_recent(limit=limit)
        return {
            "count": len(records),
            "traces": [r.model_dump() for r in records],
        }

    @app.get("/api/traces/stats", tags=["Observability"])
    def trace_stats() -> dict[str, Any]:
        rt = _rt()
        return rt.tracer.summary_stats().model_dump()

    return app
