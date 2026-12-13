"""Structured data connectors and SQL guardrails."""

from aria.connectors.structured.base import (
    ColumnInfo,
    QueryResult,
    StructuredDataSource,
    TableSchema,
)
from aria.connectors.structured.guardrails import (
    SQLValidationError,
    validate_and_normalize_sql,
)
from aria.connectors.structured.registry import (
    CSVDirectorySource,
    DuckDBSource,
    SQLiteSource,
    StructuredConnectorRegistry,
)

__all__ = [
    "CSVDirectorySource",
    "ColumnInfo",
    "DuckDBSource",
    "QueryResult",
    "SQLValidationError",
    "SQLiteSource",
    "StructuredConnectorRegistry",
    "StructuredDataSource",
    "TableSchema",
    "validate_and_normalize_sql",
]
