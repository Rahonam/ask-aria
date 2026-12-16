"""Unstructured document parsers, hierarchical chunker, and hybrid RAG store."""

from aria.connectors.unstructured.chunker import (
    ChildChunk,
    ParentChunk,
    hierarchical_chunk_document,
)
from aria.connectors.unstructured.embeddings import (
    EmbeddingBackend,
    FastEmbedBackend,
    OllamaEmbeddingBackend,
    create_embedding_backend,
)
from aria.connectors.unstructured.parsers import (
    SUPPORTED_EXTENSIONS,
    ParsedDocument,
    ParsedSection,
    parse_document,
)
from aria.connectors.unstructured.store import (
    HybridDocumentStore,
    IngestSummary,
    RetrievedPassage,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ChildChunk",
    "EmbeddingBackend",
    "FastEmbedBackend",
    "HybridDocumentStore",
    "IngestSummary",
    "OllamaEmbeddingBackend",
    "ParentChunk",
    "ParsedDocument",
    "ParsedSection",
    "RetrievedPassage",
    "create_embedding_backend",
    "hierarchical_chunk_document",
    "parse_document",
]
