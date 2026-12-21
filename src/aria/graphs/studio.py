"""LangGraph Studio entrypoint exporting a compiled Ask ARIA graph."""

from __future__ import annotations

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import StructuredConnectorRegistry
from aria.connectors.unstructured import HybridDocumentStore
from aria.core.config import get_settings
from aria.core.models import ModelFactory
from aria.graphs import AriaState, build_aria_graph


def make_studio_graph() -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
    """Build Ask ARIA graph without custom checkpointer for LangGraph Studio."""
    settings = get_settings()
    return build_aria_graph(
        model_factory=ModelFactory(settings),
        registry=StructuredConnectorRegistry.from_settings(settings),
        doc_store=HybridDocumentStore.from_settings(settings),
        api_registry=APIConnectorRegistry.from_settings(settings),
        checkpointer=None,
        store=None,
    )


graph = make_studio_graph()
