"""Per-agent model resolution and LangChain chat model factory."""

from __future__ import annotations

import os
from typing import Any, Literal, cast

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from aria.core.config import AriaSettings, get_settings

AgentRole = Literal["supervisor", "structured", "rag", "analytics", "reflection"]


class ModelSpec(BaseModel):
    """Resolved model configuration for a single agent role."""

    provider: str
    model: str
    temperature: float = 0.1
    num_ctx: int = 8192
    reasoning: bool | None = None
    base_url: str | None = None

    @classmethod
    def from_string(
        cls,
        value: str,
        *,
        temperature: float = 0.1,
        num_ctx: int = 8192,
    ) -> ModelSpec:
        """Parse 'provider/model_name' string into a ModelSpec (defaults to ollama)."""
        if "/" in value:
            provider, model = value.split("/", 1)
        else:
            provider, model = "ollama", value
        return cls(
            provider=provider.strip().lower(),
            model=model.strip(),
            temperature=temperature,
            num_ctx=num_ctx,
        )


class EmbeddingSpec(BaseModel):
    """Resolved embedding configuration."""

    provider: str = "fastembed"
    model: str = "BAAI/bge-small-en-v1.5"
    fallback_provider: str = "ollama"
    fallback_model: str = "nomic-embed-text"


class OllamaHealth(BaseModel):
    """Health status for local Ollama daemon and configured models."""

    reachable: bool
    base_url: str
    installed_models: list[str] = Field(default_factory=list)
    missing_models: list[str] = Field(default_factory=list)
    error: str | None = None


class ModelDiscoveryResult(BaseModel):
    """Result of probing an Ollama or OpenAI-compatible model endpoint."""

    reachable: bool
    source_url: str
    source_kind: Literal["ollama", "openai_compatible", "unknown"] = "unknown"
    models: list[str] = Field(default_factory=list)
    error: str | None = None


class ModelFactory:
    """Factory that resolves per-agent LLMs from presets, env vars, or runtime overrides."""

    def __init__(self, settings: AriaSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self._raw_config = self.settings.load_models_yaml()
        self._custom_openai_base_url: str | None = None
        self._last_discovery: ModelDiscoveryResult | None = None

    @property
    def active_preset_name(self) -> str:
        """Return active preset name (env var takes precedence over YAML)."""
        env_preset = os.getenv("ARIA_MODEL_PRESET")
        if env_preset:
            return env_preset
        return str(
            self.settings.model_preset
            or self._raw_config.get("active_preset", "local-default")
        )

    def list_presets(self) -> dict[str, str]:
        """Return preset names mapped to their descriptions."""
        presets = self._raw_config.get("presets", {})
        return {
            name: str(cfg.get("description", ""))
            for name, cfg in presets.items()
            if isinstance(cfg, dict)
        }

    def _preset_dict(self, preset_name: str | None = None) -> dict[str, Any]:
        name = preset_name or self.active_preset_name
        presets = self._raw_config.get("presets", {})
        if name not in presets:
            available = ", ".join(sorted(presets.keys()))
            raise ValueError(f"Unknown model preset '{name}'. Available: {available}")
        preset = presets[name]
        if not isinstance(preset, dict):
            raise ValueError(f"Invalid preset configuration for '{name}'")
        return preset

    def resolve_spec(
        self,
        role: AgentRole,
        override: str | ModelSpec | None = None,
        preset_name: str | None = None,
    ) -> ModelSpec:
        """Resolve the ModelSpec for a given agent role with override precedence."""
        preset = self._preset_dict(preset_name)
        defaults = dict(preset.get("defaults", {}))
        agent_cfg = dict(preset.get("agents", {}).get(role, {}))
        merged: dict[str, Any] = {**defaults, **agent_cfg}

        raw_reasoning = merged.get("reasoning")
        base_spec = ModelSpec(
            provider=str(merged.get("provider", "ollama")).lower(),
            model=str(merged.get("model", "qwen3.5:4b-mlx")),
            temperature=float(merged.get("temperature", 0.1)),
            num_ctx=int(merged.get("num_ctx", 8192)),
            reasoning=bool(raw_reasoning) if raw_reasoning is not None else None,
            base_url=merged.get("base_url"),
        )

        # Environment override per role
        env_override = getattr(self.settings, f"{role}_model", None)
        if env_override:
            base_spec = ModelSpec.from_string(
                env_override,
                temperature=base_spec.temperature,
                num_ctx=base_spec.num_ctx,
            )

        # Runtime override (e.g. from UI or graph state)
        if isinstance(override, ModelSpec):
            return override
        if isinstance(override, str) and override.strip():
            return ModelSpec.from_string(
                override,
                temperature=base_spec.temperature,
                num_ctx=base_spec.num_ctx,
            )

        if base_spec.provider == "ollama" and not base_spec.base_url:
            base_spec.base_url = self.settings.ollama_base_url

        return base_spec

    def resolve_embedding_spec(self, preset_name: str | None = None) -> EmbeddingSpec:
        """Resolve the embedding configuration for the active preset."""
        preset = self._preset_dict(preset_name)
        emb = preset.get("embeddings", {})
        return EmbeddingSpec.model_validate(emb)

    def get_chat_model(
        self,
        role: AgentRole,
        override: str | ModelSpec | None = None,
        preset_name: str | None = None,
    ) -> BaseChatModel:
        """Instantiate a LangChain BaseChatModel for the given agent role."""
        spec = self.resolve_spec(role=role, override=override, preset_name=preset_name)
        return self.build_chat_model(spec)

    def build_chat_model(self, spec: ModelSpec) -> BaseChatModel:
        """Instantiate a LangChain BaseChatModel from an explicit ModelSpec."""
        provider = spec.provider.lower()

        if provider == "ollama":
            ollama_kwargs: dict[str, Any] = {
                "model": spec.model,
                "base_url": spec.base_url or self.settings.ollama_base_url,
                "temperature": spec.temperature,
                "num_ctx": spec.num_ctx,
            }
            if spec.reasoning is not None:
                ollama_kwargs["reasoning"] = spec.reasoning
            return ChatOllama(**ollama_kwargs)

        if provider == "groq":
            try:
                from langchain_groq import ChatGroq  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Groq provider requires 'langchain-groq'. Run: uv sync --extra cloud"
                ) from exc
            groq_key = self.settings.groq_api_key or os.getenv("GROQ_API_KEY")
            if not groq_key:
                raise ValueError("GROQ_API_KEY is not set for Groq model provider.")
            return cast(
                BaseChatModel,
                ChatGroq(model=spec.model, temperature=spec.temperature, api_key=groq_key),
            )

        if provider in {"openai", "openrouter", "vllm"}:
            try:
                from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    f"Provider '{provider}' requires 'langchain-openai'. Run: uv sync --extra cloud"
                ) from exc
            base_url = spec.base_url
            openai_key: str | None = (
                self.settings.openai_api_key or os.getenv("OPENAI_API_KEY")
            )
            if provider == "openrouter":
                base_url = base_url or "https://openrouter.ai/api/v1"
                openai_key = (
                    self.settings.openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
                )
            elif provider == "vllm":
                base_url = (
                    base_url or self._custom_openai_base_url or "http://127.0.0.1:8000/v1"
                )
                openai_key = openai_key or "EMPTY"
            if not openai_key:
                raise ValueError(f"API key missing for provider '{provider}'.")
            return cast(
                BaseChatModel,
                ChatOpenAI(
                    model=spec.model,
                    temperature=spec.temperature,
                    base_url=base_url,
                    api_key=openai_key,
                ),
            )

        if provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Anthropic provider requires 'langchain-anthropic'. Run: uv sync --extra cloud"
                ) from exc
            anthropic_key = self.settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
            if not anthropic_key:
                raise ValueError("ANTHROPIC_API_KEY is not set for Anthropic provider.")
            return cast(
                BaseChatModel,
                ChatAnthropic(
                    model=spec.model,
                    temperature=spec.temperature,
                    api_key=anthropic_key,
                ),
            )

        raise ValueError(f"Unsupported model provider: '{spec.provider}'")

    def check_ollama_health(self, timeout_s: float = 3.0) -> OllamaHealth:
        """Check if local Ollama is running and all required Ollama models are installed."""
        base_url = self.settings.ollama_base_url.rstrip("/")
        roles: tuple[AgentRole, ...] = (
            "supervisor",
            "structured",
            "rag",
            "analytics",
            "reflection",
        )
        required_ollama_models = sorted(
            {
                spec.model
                for role in roles
                if (spec := self.resolve_spec(role)).provider == "ollama"
            }
        )

        try:
            resp = httpx.get(f"{base_url}/api/tags", timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            installed = [
                str(item["name"])
                for item in payload.get("models", [])
                if isinstance(item, dict) and "name" in item
            ]
        except Exception as exc:
            return OllamaHealth(
                reachable=False,
                base_url=base_url,
                installed_models=[],
                missing_models=required_ollama_models,
                error=str(exc),
            )

        installed_set = set(installed)
        missing = [
            model
            for model in required_ollama_models
            if model not in installed_set and f"{model}:latest" not in installed_set
        ]
        return OllamaHealth(
            reachable=True,
            base_url=base_url,
            installed_models=installed,
            missing_models=missing,
        )

    def list_catalog_models(self) -> list[str]:
        """Return deduplicated provider/model strings defined across YAML presets."""
        seen: list[str] = []
        presets = self._raw_config.get("presets", {})
        if not isinstance(presets, dict):
            return seen
        for cfg in presets.values():
            if not isinstance(cfg, dict):
                continue
            defaults = cfg.get("defaults", {})
            if isinstance(defaults, dict) and defaults.get("model"):
                prov = str(defaults.get("provider", "ollama")).strip().lower()
                spec_str = f"{prov}/{str(defaults['model']).strip()}"
                if spec_str not in seen:
                    seen.append(spec_str)
            agents = cfg.get("agents", {})
            if isinstance(agents, dict):
                for acfg in agents.values():
                    if not isinstance(acfg, dict) or not acfg.get("model"):
                        continue
                    prov = str(
                        acfg.get("provider", defaults.get("provider", "ollama"))
                    ).strip().lower()
                    spec_str = f"{prov}/{str(acfg['model']).strip()}"
                    if spec_str not in seen:
                        seen.append(spec_str)
        return seen

    def discover_models(
        self,
        source_url: str | None = None,
        *,
        timeout_s: float = 2.0,
        update_runtime: bool = False,
    ) -> ModelDiscoveryResult:
        """Probe an Ollama (/api/tags) or OpenAI-compatible (/v1/models) endpoint."""
        clean_url = (source_url or self.settings.ollama_base_url).strip().rstrip("/")
        if not clean_url:
            result = ModelDiscoveryResult(
                reachable=False,
                source_url="",
                error="Empty model source URL.",
            )
            self._last_discovery = result
            return result

        last_error: str | None = None
        if not clean_url.endswith(("/v1", "/models")):
            try:
                resp = httpx.get(f"{clean_url}/api/tags", timeout=timeout_s)
                resp.raise_for_status()
                payload = resp.json()
                raw_models = payload.get("models", [])
                if isinstance(raw_models, list):
                    models: list[str] = []
                    for item in raw_models:
                        if isinstance(item, dict) and item.get("name"):
                            spec_str = f"ollama/{str(item['name']).strip()}"
                            if spec_str not in models:
                                models.append(spec_str)
                    if update_runtime:
                        self.settings.ollama_base_url = clean_url
                    result = ModelDiscoveryResult(
                        reachable=True,
                        source_url=clean_url,
                        source_kind="ollama",
                        models=models,
                    )
                    self._last_discovery = result
                    return result
            except Exception as exc:
                last_error = str(exc)

        if clean_url.endswith("/models"):
            openai_url = clean_url
            base_v1 = clean_url[: -len("/models")]
        elif clean_url.endswith("/v1"):
            openai_url = f"{clean_url}/models"
            base_v1 = clean_url
        else:
            openai_url = f"{clean_url}/v1/models"
            base_v1 = f"{clean_url}/v1"

        try:
            resp = httpx.get(openai_url, timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data", [])
            if isinstance(data, list):
                models = []
                for item in data:
                    if isinstance(item, dict) and item.get("id"):
                        mid = str(item["id"]).strip()
                        spec_str = mid if "/" in mid else f"vllm/{mid}"
                        if spec_str not in models:
                            models.append(spec_str)
                if update_runtime:
                    self._custom_openai_base_url = base_v1
                result = ModelDiscoveryResult(
                    reachable=True,
                    source_url=clean_url,
                    source_kind="openai_compatible",
                    models=models,
                )
                self._last_discovery = result
                return result
        except Exception as exc:
            last_error = last_error or str(exc)

        result = ModelDiscoveryResult(
            reachable=False,
            source_url=clean_url,
            source_kind="unknown",
            models=[],
            error=last_error or "Endpoint did not return Ollama or OpenAI model lists.",
        )
        self._last_discovery = result
        return result
