"""Pydantic request and response schemas for the Ask ARIA FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatStreamRequest(BaseModel):
    """Payload to start a new research turn or continue an existing thread."""

    query: str = Field(..., min_length=1)
    thread_id: str | None = None
    user_id: str = "default_analyst"
    source: str | None = None
    confirm_sql: bool = False
    review_results: bool = False
    reflect: bool = True
    summarize: bool = True
    model_overrides: dict[str, str] = Field(default_factory=dict)


class ChatResumeRequest(BaseModel):
    """Payload to resume an interrupted LangGraph thread."""

    thread_id: str = Field(..., min_length=1)
    resume: Any


class RegisterSourceRequest(BaseModel):
    """Register an existing local DuckDB, SQLite, or CSV/Parquet path."""

    name: str = Field(..., min_length=1)
    type: Literal["duckdb", "sqlite", "csv"]
    path: str = Field(..., min_length=1)
    description: str = ""
    make_default: bool = False


class RegisterAPIRequest(BaseModel):
    """Register an external OpenAPI 3.x specification."""

    name: str = Field(..., min_length=1)
    spec_url: str | None = None
    spec_json: dict[str, Any] | None = None
    base_url: str | None = None
    auth_env_var: str | None = None
    auth_header: str | None = None
    auth_prefix: str | None = None
    include_tags: list[str] | None = None


class SetPresetRequest(BaseModel):
    """Switch the active model preset or set default per-agent overrides."""

    preset: str
    overrides: dict[str, str] = Field(default_factory=dict)


class DiscoverModelsRequest(BaseModel):
    """Probe an Ollama or OpenAI-compatible endpoint for available models."""

    source_url: str = Field(..., min_length=1)


class UpdatePreferencesRequest(BaseModel):
    """Update long-term analyst preferences in BaseStore."""

    preferred_format: str | None = None
    preferred_metrics: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CreateAnalystRequest(BaseModel):
    """Create or register a new analyst profile in BaseStore."""

    user_id: str = Field(..., min_length=1, max_length=64)
    preferred_format: str | None = None
    preferred_metrics: str | None = None


class DocSearchRequest(BaseModel):
    """Hybrid vector + BM25 document search request."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    ticker: str | None = None
    doc_type: str | None = None
