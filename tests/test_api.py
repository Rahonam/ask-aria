"""Tests for the FastAPI SSE streaming, HITL resume, uploads, and management API."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from aria.api import AriaAppRuntime, create_app
from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import DuckDBSource, StructuredConnectorRegistry
from aria.connectors.unstructured import EmbeddingBackend, HybridDocumentStore
from aria.core.config import AriaSettings
from aria.core.models import AgentRole, ModelFactory, ModelSpec
from aria.memory import create_checkpointer, create_memory_store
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


class _QueuedChatModel(BaseChatModel):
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


class _FakeModelFactory(ModelFactory):
    def __init__(self, models: dict[str, BaseChatModel], settings: AriaSettings) -> None:
        super().__init__(settings)
        self._models = models

    def get_chat_model(
        self,
        role: AgentRole,
        override: str | ModelSpec | None = None,
        preset_name: str | None = None,
    ) -> BaseChatModel:
        return self._models[role]


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def _make_test_runtime(
    tmp_path: Path,
    models: dict[str, BaseChatModel] | None = None,
) -> AriaAppRuntime:
    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=30, seed=42)

    settings = AriaSettings(
        duckdb_path=db_path,
        docs_dir=docs_dir,
        checkpoint_db=tmp_path / "ckpt.sqlite",
        memory_db=tmp_path / "mem.sqlite",
        uploads_dir=tmp_path / "uploads",
    )
    reg = StructuredConnectorRegistry(default_source="aria_duckdb")
    reg.register(DuckDBSource(name="aria_duckdb", path=db_path))

    doc_store = HybridDocumentStore(
        qdrant_path=":memory:",
        sqlite_path=":memory:",
        embedding_backend=_HashEmbeddingBackend(),
    )
    factory: ModelFactory = (
        _FakeModelFactory(models, settings) if models is not None else ModelFactory(settings)
    )
    return AriaAppRuntime(
        settings=settings,
        model_factory=factory,
        registry=reg,
        doc_store=doc_store,
        api_registry=APIConnectorRegistry(),
        checkpointer=create_checkpointer(None),
        store=create_memory_store(None),
        enable_reflection=False,
        enable_summarization=False,
    )


def test_api_health_sources_uploads_models_and_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_test_runtime(tmp_path)
    app = create_app(rt)
    try:
        with TestClient(app) as client:
            health = client.get("/api/health?check_ollama=false")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["sources_count"] == 1

            diagram = client.get("/api/graph/diagram")
            assert diagram.status_code == 200
            assert "general_qa_flow" in diagram.json()["mermaid"]
            assert "specific_funds_flow" in diagram.json()["mermaid"]

            # Upload CSV structured source
            csv_res = client.post(
                "/api/sources/upload-csv",
                files={"file": ("custom_fees.csv", b"ticker,fee_bps\nAGTG,35\n", "text/csv")},
                data={"source_name": "custom_fees"},
            )
            assert csv_res.status_code == 200
            assert csv_res.json()["tables"][0]["row_count"] == 1

            # Upload & search unstructured document
            doc_res = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "ic_memo.md",
                        b"# Memo\nCommittee reviewed AGTG liquidity stress-test buffer.\n",
                        "text/markdown",
                    )
                },
                data={"ticker": "AGTG", "doc_type": "meeting_notes"},
            )
            assert doc_res.status_code == 200
            assert doc_res.json()["stats"]["documents"] == 1

            search_res = client.post(
                "/api/documents/search",
                json={"query": "liquidity stress-test", "ticker": "AGTG", "top_k": 3},
            )
            assert search_res.status_code == 200
            assert search_res.json()["count"] == 1

            # Register OpenAPI spec dynamically
            api_res = client.post(
                "/api/apis/register",
                json={
                    "name": "demo_api",
                    "spec_json": {
                        "openapi": "3.0.1",
                        "servers": [{"url": "https://api.example.local"}],
                        "paths": {
                            "/ping": {
                                "get": {
                                    "operationId": "ping",
                                    "summary": "Health check",
                                    "parameters": [],
                                }
                            }
                        },
                    },
                },
            )
            assert api_res.status_code == 200
            assert api_res.json()["endpoints_count"] == 1
            assert client.get("/api/apis?filter=ping").json()["total"] == 1

            # OpenAPI tag categorization
            openapi = client.get("/openapi.json").json()
            tag_names = [t["name"] for t in openapi["tags"]]
            assert "Chat & Streaming" in tag_names
            assert "Analyst Profiles & Memory" in tag_names
            assert openapi["paths"]["/api/health"]["get"]["tags"] == ["System & Graph"]

            # Models & Analyst profile / Memory endpoints
            preset_res = client.put(
                "/api/models/preset",
                json={"preset": "local-specialized", "overrides": {"rag": "ollama/qwen3.5:4b-mlx"}},
            )
            assert preset_res.status_code == 200
            assert preset_res.json()["active_preset"] == "local-specialized"
            assert preset_res.json()["agents"]["rag"]["model"] == "qwen3.5:4b-mlx"
            assert "ollama/qwen3.5:4b-mlx" in preset_res.json()["catalog_models"]

            class _FakeResp:
                def __init__(self, payload: dict[str, Any]) -> None:
                    self._payload = payload

                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict[str, Any]:
                    return self._payload

            def _fake_get(url: str, timeout: float = 2.0) -> _FakeResp:
                if url.endswith("/api/tags"):
                    return _FakeResp(
                        {"models": [{"name": "qwen3.5:4b-mlx"}, {"name": "qwen2.5:14b"}]}
                    )
                if url.endswith("/models"):
                    return _FakeResp({"data": [{"id": "local-lm-7b"}]})
                raise AssertionError(f"Unexpected URL: {url}")

            monkeypatch.setattr(httpx, "get", _fake_get)
            disc_ollama = client.post(
                "/api/models/discover",
                json={"source_url": "http://127.0.0.1:11434"},
            )
            assert disc_ollama.status_code == 200
            assert disc_ollama.json()["discovery"]["source_kind"] == "ollama"
            assert "ollama/qwen3.5:4b-mlx" in disc_ollama.json()["discovery"]["models"]

            disc_openai = client.post(
                "/api/models/discover",
                json={"source_url": "http://127.0.0.1:1234/v1"},
            )
            assert disc_openai.status_code == 200
            assert disc_openai.json()["discovery"]["source_kind"] == "openai_compatible"
            assert disc_openai.json()["discovery"]["models"] == ["vllm/local-lm-7b"]

            users_initial = client.get("/api/memory/users")
            assert users_initial.status_code == 200
            assert users_initial.json()["users"] == ["default_analyst"]

            create_user_res = client.post(
                "/api/memory/users",
                json={
                    "user_id": "quant_desk",
                    "preferred_format": "concise_table",
                },
            )
            assert create_user_res.status_code == 200
            assert create_user_res.json()["user_id"] == "quant_desk"
            assert "quant_desk" in create_user_res.json()["users"]

            pref_res = client.put(
                "/api/memory/u1/preferences",
                json={"preferred_format": "bullet_table", "preferred_metrics": "Sharpe"},
            )
            assert pref_res.status_code == 200
            mem_res = client.get("/api/memory/u1")
            assert mem_res.status_code == 200
            assert mem_res.json()["preferences"]["preferred_format"] == "bullet_table"
            assert set(client.get("/api/memory/users").json()["users"]) == {
                "default_analyst",
                "quant_desk",
                "u1",
            }
    finally:
        rt.close()


def test_api_sse_stream_and_hitl_resume(tmp_path: Path) -> None:
    sup = _QueuedChatModel(
        responses=[
            json.dumps({"needs_clarification": False, "question": None, "reason": "Clear"}),
            json.dumps(
                {
                    "rationale": "Structured SQL lookup.",
                    "route": "general_qa",
                    "primary_agent": "structured",
                    "needs_structured": True,
                    "needs_rag": False,
                    "needs_analytics": False,
                    "structured_query": "Count funds.",
                }
            ),
        ]
    )
    sql = _QueuedChatModel(
        responses=[
            json.dumps({"sql": "SELECT COUNT(*) AS cnt FROM funds", "explanation": "Count funds"}),
            "There are 30 funds in the universe.",
        ]
    )
    rt = _make_test_runtime(tmp_path, models={"supervisor": sup, "structured": sql})
    app = create_app(rt)
    try:
        with TestClient(app) as client:
            stream_res = client.post(
                "/api/chat/stream",
                json={
                    "query": "Count funds",
                    "thread_id": "t-sse-hitl",
                    "confirm_sql": True,
                    "reflect": False,
                    "summarize": False,
                },
            )
            assert stream_res.status_code == 200
            events = _parse_sse(stream_res.text)
            names = [e[0] for e in events]
            assert "run_started" in names
            assert "interrupt" in names
            interrupt_ev = next(p for n, p in events if n == "interrupt")
            assert interrupt_ev["interrupt"]["type"] == "toolcall_userconfirm"

            # Resume approved SQL over SSE
            resume_res = client.post(
                "/api/chat/resume",
                json={"thread_id": "t-sse-hitl", "resume": {"approved": True}},
            )
            assert resume_res.status_code == 200
            res_events = _parse_sse(resume_res.text)
            completed = next(p for n, p in res_events if n == "completed")
            assert "30 funds" in completed["final_answer"]
            assert completed["structured_result"]["rows"][0]["cnt"] == 30
    finally:
        rt.close()
