"""Tests for AriaSettings, ModelFactory presets, and per-agent overrides."""

from __future__ import annotations

import pytest

from aria.core.config import AriaSettings
from aria.core.models import ModelFactory, ModelSpec


def test_default_preset_uses_single_qwen35_4b_mlx() -> None:
    settings = AriaSettings()
    factory = ModelFactory(settings)

    assert factory.active_preset_name == "local-default"
    for role in ("supervisor", "structured", "rag", "analytics", "reflection"):
        spec = factory.resolve_spec(role)  # type: ignore[arg-type]
        assert spec.provider == "ollama"
        assert spec.model == "qwen3.5:4b-mlx"
        assert spec.num_ctx == 8192


def test_per_agent_env_and_runtime_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARIA_STRUCTURED_MODEL", "ollama/qwen2.5-coder:7b")
    settings = AriaSettings()
    factory = ModelFactory(settings)

    structured = factory.resolve_spec("structured")
    assert structured.provider == "ollama"
    assert structured.model == "qwen2.5-coder:7b"

    runtime = factory.resolve_spec("supervisor", override="groq/llama-3.3-70b-versatile")
    assert runtime.provider == "groq"
    assert runtime.model == "llama-3.3-70b-versatile"

    explicit = factory.resolve_spec(
        "analytics",
        override=ModelSpec(provider="ollama", model="qwen3.5:4b-mlx", temperature=0.0),
    )
    assert explicit.temperature == 0.0


def test_higher_presets_resolve_cleanly() -> None:
    factory = ModelFactory(AriaSettings())
    spec = factory.resolve_spec("structured", preset_name="local-specialized")
    assert spec.model == "qwen2.5-coder:14b"

    cloud_spec = factory.resolve_spec("supervisor", preset_name="cloud-openweight")
    assert cloud_spec.provider == "groq"
    assert cloud_spec.model == "llama-3.3-70b-versatile"
