"""Embedding backends for local zero-cost dense vector indexing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from aria.core.config import AriaSettings
from aria.core.models import EmbeddingSpec


class EmbeddingBackend(ABC):
    """Abstract dense embedding provider."""

    model_name: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding vector dimensionality."""


class FastEmbedBackend(EmbeddingBackend):
    """In-process ONNX embeddings via fastembed (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._dim: int | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = [list(map(float, vec)) for vec in model.embed(texts)]
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        if hasattr(model, "query_embed"):
            vec = next(iter(model.query_embed(text)))
        else:
            vec = next(iter(model.embed([text])))
        result = [float(x) for x in vec]
        if self._dim is None:
            self._dim = len(result)
        return result

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed_query("dimension probe")
            self._dim = len(vec)
        return self._dim


class OllamaEmbeddingBackend(EmbeddingBackend):
    """Ollama-backed embeddings (e.g. nomic-embed-text)."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        from langchain_ollama import OllamaEmbeddings

        self.model_name = model_name
        self._client = OllamaEmbeddings(model=model_name, base_url=base_url)
        self._dim: int | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._client.embed_documents(texts)
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vec = self._client.embed_query(text)
        if self._dim is None:
            self._dim = len(vec)
        return vec

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed_query("dimension probe")
            self._dim = len(vec)
        return self._dim


def create_embedding_backend(
    spec: EmbeddingSpec,
    settings: AriaSettings,
) -> EmbeddingBackend:
    """Instantiate the configured EmbeddingBackend."""
    provider = spec.provider.lower()
    if provider == "fastembed":
        return FastEmbedBackend(model_name=spec.model)
    if provider == "ollama":
        return OllamaEmbeddingBackend(
            model_name=spec.model,
            base_url=settings.ollama_base_url,
        )
    raise ValueError(f"Unsupported embedding provider: '{spec.provider}'")
