"""Base models and interfaces for structured data connectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    """Schema metadata for a single column."""

    name: str
    data_type: str


class TableSchema(BaseModel):
    """Schema and sample preview for a table or view."""

    name: str
    columns: list[ColumnInfo] = Field(default_factory=list)
    row_count: int = 0
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class QueryResult(BaseModel):
    """Normalized result returned from executing a read-only SQL query."""

    source_name: str
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False


class StructuredDataSource(ABC):
    """Abstract interface for pluggable read-only structured data sources."""

    name: str
    source_type: str
    dialect: str
    description: str

    @abstractmethod
    def list_tables(self) -> list[TableSchema]:
        """Return schemas and sample rows for tables in this source."""

    @abstractmethod
    def execute_read_only(self, sql: str, *, max_rows: int = 50) -> QueryResult:
        """Validate and execute a read-only SQL query."""

    def format_schema_prompt(
        self,
        *,
        relevant_tables: list[str] | None = None,
        include_samples: bool = True,
    ) -> str:
        """Render a concise schema description suitable for LLM SQL generation."""
        tables = self.list_tables()
        if relevant_tables:
            allowed = {t.lower() for t in relevant_tables}
            filtered = [t for t in tables if t.name.lower() in allowed]
            if filtered:
                tables = filtered

        lines: list[str] = [
            f"Source: {self.name} (dialect: {self.dialect}; "
            f"use unqualified table names only, e.g. `FROM funds`, NOT `{self.name}.funds`)"
        ]
        for table in tables:
            cols = ", ".join(f"{c.name} ({c.data_type})" for c in table.columns)
            lines.append(f"- Table `{table.name}` (~{table.row_count:,} rows): {cols}")
            if include_samples and table.sample_rows:
                sample = table.sample_rows[0]
                preview = ", ".join(f"{k}={v!r}" for k, v in list(sample.items())[:8])
                lines.append(f"  Sample row: {preview}")
        return "\n".join(lines)
