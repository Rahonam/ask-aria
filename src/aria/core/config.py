"""Application settings and YAML configuration loaders."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AriaSettings(BaseSettings):
    """Central settings loaded from environment variables and YAML configs."""

    model_config = SettingsConfigDict(
        env_prefix="ARIA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_preset: str = Field(default="local-default")
    models_config_path: Path = Field(default=Path("configs/models.yaml"))
    datasources_config_path: Path = Field(default=Path("configs/datasources.yaml"))

    # Per-agent optional overrides in "provider/model" format
    supervisor_model: str | None = Field(default=None)
    structured_model: str | None = Field(default=None)
    rag_model: str | None = Field(default=None)
    analytics_model: str | None = Field(default=None)
    reflection_model: str | None = Field(default=None)

    # Local storage paths
    duckdb_path: Path = Field(default=Path("data/runtime/aria_funds.duckdb"))
    docs_dir: Path = Field(default=Path("data/runtime/docs"))
    checkpoint_db: Path = Field(default=Path("data/runtime/aria_state.sqlite"))
    memory_db: Path = Field(default=Path("data/runtime/aria_memory.sqlite"))
    qdrant_path: Path = Field(default=Path("data/runtime/qdrant"))
    rag_store_db: Path = Field(default=Path("data/runtime/aria_rag.sqlite"))
    uploads_dir: Path = Field(default=Path("data/runtime/uploads"))
    traces_path: Path = Field(default=Path("data/runtime/traces.jsonl"))
    cors_origins: str = Field(default="http://localhost:3000,http://127.0.0.1:3000")

    # Provider endpoints / keys (non-ARIA prefixed standard env vars read explicitly if needed)
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        validation_alias="OLLAMA_BASE_URL",
    )
    groq_api_key: str | None = Field(default=None, validation_alias="GROQ_API_KEY")
    openrouter_api_key: str | None = Field(default=None, validation_alias="OPENROUTER_API_KEY")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    langfuse_public_key: str | None = Field(
        default=None, validation_alias="LANGFUSE_PUBLIC_KEY"
    )
    langfuse_secret_key: str | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_host: str | None = Field(default=None, validation_alias="LANGFUSE_HOST")

    def load_models_yaml(self) -> dict[str, Any]:
        """Load the models YAML configuration file."""
        if not self.models_config_path.exists():
            raise FileNotFoundError(f"Models config not found: {self.models_config_path}")
        with self.models_config_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid YAML structure in {self.models_config_path}")
        return data

    def load_datasources_yaml(self) -> dict[str, Any]:
        """Load the datasources YAML configuration file."""
        if not self.datasources_config_path.exists():
            raise FileNotFoundError(
                f"Datasources config not found: {self.datasources_config_path}"
            )
        with self.datasources_config_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid YAML structure in {self.datasources_config_path}")
        return data


@lru_cache(maxsize=1)
def get_settings() -> AriaSettings:
    """Return cached AriaSettings singleton."""
    return AriaSettings()
