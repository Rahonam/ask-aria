"""Runtime dependency container for the Ask ARIA FastAPI application."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from aria.connectors.apis import APIConnectorRegistry
from aria.connectors.structured import StructuredConnectorRegistry
from aria.connectors.unstructured import HybridDocumentStore
from aria.core.config import AriaSettings, get_settings
from aria.core.models import ModelFactory
from aria.graphs import AriaState, build_aria_graph
from aria.memory import (
    AriaMemoryManager,
    SqliteStore,
    create_checkpointer,
    create_memory_store,
)
from aria.observability import LocalTraceRecorder


class AriaAppRuntime:
    """Holds shared registries, persistence stores, and compiled LangGraph instance."""

    def __init__(
        self,
        *,
        settings: AriaSettings | None = None,
        model_factory: ModelFactory | None = None,
        registry: StructuredConnectorRegistry | None = None,
        doc_store: HybridDocumentStore | None = None,
        api_registry: APIConnectorRegistry | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        store: BaseStore | None = None,
        tracer: LocalTraceRecorder | None = None,
        enable_reflection: bool = True,
        enable_summarization: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_factory = model_factory or ModelFactory(self.settings)
        self.registry = registry or StructuredConnectorRegistry.from_settings(self.settings)
        self.doc_store = doc_store or HybridDocumentStore.from_settings(self.settings)
        self.api_registry = api_registry or APIConnectorRegistry.from_settings(self.settings)
        self.checkpointer = checkpointer or create_checkpointer(self.settings.checkpoint_db)
        self.store = store or create_memory_store(self.settings.memory_db)
        self.memory_manager = AriaMemoryManager(self.store)
        self.tracer = tracer or LocalTraceRecorder(
            self.settings.traces_path,
            langfuse_public_key=self.settings.langfuse_public_key,
            langfuse_secret_key=self.settings.langfuse_secret_key,
            langfuse_host=self.settings.langfuse_host,
        )
        self.enable_reflection = enable_reflection
        self.enable_summarization = enable_summarization
        self.default_model_overrides: dict[str, str] = {}
        self._graph: CompiledStateGraph[AriaState, Any, AriaState, AriaState] | None = None

    def get_graph(self) -> CompiledStateGraph[AriaState, Any, AriaState, AriaState]:
        """Return cached compiled graph, rebuilding if invalidated."""
        if self._graph is None:
            self._graph = build_aria_graph(
                model_factory=self.model_factory,
                registry=self.registry,
                doc_store=self.doc_store,
                api_registry=self.api_registry,
                checkpointer=self.checkpointer,
                store=self.store,
                enable_reflection=self.enable_reflection,
                enable_summarization=self.enable_summarization,
            )
        return self._graph

    def invalidate_graph(self) -> None:
        """Force graph rebuild after connector, API, or preset changes."""
        self._graph = None

    def close(self) -> None:
        """Release underlying storage handles cleanly."""
        self.doc_store.close()
        if isinstance(self.store, SqliteStore):
            self.store.close()
