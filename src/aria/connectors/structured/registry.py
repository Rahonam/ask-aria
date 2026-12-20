"""Concrete structured data sources (DuckDB, SQLite, CSV/Parquet) and registry."""

from __future__ import annotations

import datetime
import decimal
import sqlite3
from pathlib import Path
from typing import Any

import duckdb

from aria.connectors.structured.base import (
    ColumnInfo,
    QueryResult,
    StructuredDataSource,
    TableSchema,
)
from aria.connectors.structured.guardrails import validate_and_normalize_sql
from aria.core.config import AriaSettings, get_settings


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return float(value)
    return value


def _rows_to_dicts(columns: list[str], raw_rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    return [
        {col: _json_safe_value(val) for col, val in zip(columns, row, strict=True)}
        for row in raw_rows
    ]


class DuckDBSource(StructuredDataSource):
    """Read-only DuckDB file connector."""

    def __init__(self, name: str, path: Path, description: str = "") -> None:
        self.name = name
        self.source_type = "duckdb"
        self.dialect = "duckdb"
        self.path = Path(path)
        self.description = description

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.path.exists():
            raise FileNotFoundError(
                f"DuckDB file not found at '{self.path}'. "
                "Run `aria seed` or check datasources.yaml."
            )
        return duckdb.connect(str(self.path), read_only=True)

    def list_tables(self) -> list[TableSchema]:
        con = self._connect()
        try:
            col_rows = con.execute(
                """
                SELECT table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'main'
                ORDER BY table_name, ordinal_position
                """
            ).fetchall()
            grouped: dict[str, list[ColumnInfo]] = {}
            for table_name, col_name, data_type in col_rows:
                grouped.setdefault(str(table_name), []).append(
                    ColumnInfo(name=str(col_name), data_type=str(data_type))
                )

            schemas: list[TableSchema] = []
            for table_name, cols in grouped.items():
                cnt_row = con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
                row_count = int(cnt_row[0]) if cnt_row else 0
                cur = con.execute(f'SELECT * FROM "{table_name}" LIMIT 2')
                sample_cols = [d[0] for d in (cur.description or [])]
                sample_raw = cur.fetchall()
                schemas.append(
                    TableSchema(
                        name=table_name,
                        columns=cols,
                        row_count=row_count,
                        sample_rows=_rows_to_dicts(sample_cols, sample_raw),
                    )
                )
            return schemas
        finally:
            con.close()

    def execute_read_only(self, sql: str, *, max_rows: int = 50) -> QueryResult:
        safe_sql = validate_and_normalize_sql(
            sql,
            dialect=self.dialect,
            max_rows=max_rows,
            strip_schemas=(self.name, "public", "default"),
        )
        con = self._connect()
        try:
            cur = con.execute(safe_sql)
            columns = [str(d[0]) for d in (cur.description or [])]
            raw_rows = cur.fetchall()
            rows = _rows_to_dicts(columns, raw_rows)
            return QueryResult(
                source_name=self.name,
                sql=safe_sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=len(rows) >= max_rows,
            )
        finally:
            con.close()


class SQLiteSource(StructuredDataSource):
    """Read-only SQLite database connector."""

    def __init__(self, name: str, path: Path, description: str = "") -> None:
        self.name = name
        self.source_type = "sqlite"
        self.dialect = "sqlite"
        self.path = Path(path)
        self.description = description

    def _connect(self) -> sqlite3.Connection:
        if not self.path.exists():
            raise FileNotFoundError(f"SQLite file not found at '{self.path}'.")
        return sqlite3.connect(f"file:{self.path.resolve()}?mode=ro", uri=True)

    def list_tables(self) -> list[TableSchema]:
        con = self._connect()
        try:
            tables = [
                str(r[0])
                for r in con.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            schemas: list[TableSchema] = []
            for table_name in tables:
                info = con.execute(f'PRAGMA table_info("{table_name}")').fetchall()
                cols = [ColumnInfo(name=str(r[1]), data_type=str(r[2] or "TEXT")) for r in info]
                cnt_row = con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
                row_count = int(cnt_row[0]) if cnt_row else 0
                cur = con.execute(f'SELECT * FROM "{table_name}" LIMIT 2')
                sample_cols = [str(d[0]) for d in (cur.description or [])]
                sample_raw = cur.fetchall()
                schemas.append(
                    TableSchema(
                        name=table_name,
                        columns=cols,
                        row_count=row_count,
                        sample_rows=_rows_to_dicts(sample_cols, sample_raw),
                    )
                )
            return schemas
        finally:
            con.close()

    def execute_read_only(self, sql: str, *, max_rows: int = 50) -> QueryResult:
        safe_sql = validate_and_normalize_sql(
            sql,
            dialect=self.dialect,
            max_rows=max_rows,
            strip_schemas=(self.name, "public", "default"),
        )
        con = self._connect()
        try:
            cur = con.execute(safe_sql)
            columns = [str(d[0]) for d in (cur.description or [])]
            raw_rows = cur.fetchall()
            rows = _rows_to_dicts(columns, raw_rows)
            return QueryResult(
                source_name=self.name,
                sql=safe_sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=len(rows) >= max_rows,
            )
        finally:
            con.close()


class CSVDirectorySource(StructuredDataSource):
    """Expose a CSV/Parquet file or directory of files as read-only SQL tables via DuckDB."""

    def __init__(self, name: str, path: Path, description: str = "") -> None:
        self.name = name
        self.source_type = "csv"
        self.dialect = "duckdb"
        self.path = Path(path)
        self.description = description
        self._con: duckdb.DuckDBPyConnection | None = None

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        if self._con is not None:
            return self._con
        if not self.path.exists():
            raise FileNotFoundError(f"CSV/Parquet path not found: '{self.path}'")

        con = duckdb.connect(":memory:")
        files = (
            [self.path]
            if self.path.is_file()
            else sorted(
                p
                for p in self.path.iterdir()
                if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}
            )
        )
        if not files:
            raise ValueError(f"No .csv or .parquet files found at '{self.path}'")

        for file_path in files:
            table_name = file_path.stem.replace("-", "_").replace(" ", "_")
            if file_path.suffix.lower() == ".csv":
                con.execute(
                    f'CREATE TABLE "{table_name}" AS SELECT * FROM read_csv_auto(?)',
                    [str(file_path)],
                )
            else:
                con.execute(
                    f'CREATE TABLE "{table_name}" AS SELECT * FROM read_parquet(?)',
                    [str(file_path)],
                )
        con.execute("SET enable_external_access = false")
        self._con = con
        return con

    def list_tables(self) -> list[TableSchema]:
        con = self._get_connection()
        col_rows = con.execute(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'main'
            ORDER BY table_name, ordinal_position
            """
        ).fetchall()
        grouped: dict[str, list[ColumnInfo]] = {}
        for table_name, col_name, data_type in col_rows:
            grouped.setdefault(str(table_name), []).append(
                ColumnInfo(name=str(col_name), data_type=str(data_type))
            )

        schemas: list[TableSchema] = []
        for table_name, cols in grouped.items():
            cnt_row = con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
            row_count = int(cnt_row[0]) if cnt_row else 0
            cur = con.execute(f'SELECT * FROM "{table_name}" LIMIT 2')
            sample_cols = [str(d[0]) for d in (cur.description or [])]
            sample_raw = cur.fetchall()
            schemas.append(
                TableSchema(
                    name=table_name,
                    columns=cols,
                    row_count=row_count,
                    sample_rows=_rows_to_dicts(sample_cols, sample_raw),
                )
            )
        return schemas

    def execute_read_only(self, sql: str, *, max_rows: int = 50) -> QueryResult:
        safe_sql = validate_and_normalize_sql(
            sql,
            dialect=self.dialect,
            max_rows=max_rows,
            strip_schemas=(self.name, "public", "default"),
        )
        con = self._get_connection()
        cur = con.execute(safe_sql)
        columns = [str(d[0]) for d in (cur.description or [])]
        raw_rows = cur.fetchall()
        rows = _rows_to_dicts(columns, raw_rows)
        return QueryResult(
            source_name=self.name,
            sql=safe_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=len(rows) >= max_rows,
        )


class StructuredConnectorRegistry:
    """Registry of named structured data sources configured via YAML or runtime API."""

    def __init__(self, default_source: str = "aria_duckdb") -> None:
        self.default_source = default_source
        self._sources: dict[str, StructuredDataSource] = {}

    @classmethod
    def from_settings(cls, settings: AriaSettings | None = None) -> StructuredConnectorRegistry:
        cfg_settings = settings or get_settings()
        raw = cfg_settings.load_datasources_yaml()
        structured_cfg = raw.get("structured", {})
        default_source = str(structured_cfg.get("default_source", "aria_duckdb"))
        registry = cls(default_source=default_source)

        for item in structured_cfg.get("sources", []):
            if not isinstance(item, dict):
                continue
            name = str(item["name"])
            src_type = str(item.get("type", "duckdb")).lower()
            desc = str(item.get("description", ""))
            raw_path = item.get("path")
            # Respect runtime setting override for primary aria_duckdb
            path = (
                cfg_settings.duckdb_path
                if name == "aria_duckdb"
                else Path(str(raw_path))
            )
            if src_type == "duckdb":
                registry.register(DuckDBSource(name=name, path=path, description=desc))
            elif src_type == "sqlite":
                registry.register(SQLiteSource(name=name, path=path, description=desc))
            elif src_type == "csv":
                registry.register(CSVDirectorySource(name=name, path=path, description=desc))
            else:
                raise ValueError(f"Unsupported structured source type: '{src_type}'")
        return registry

    def register(self, source: StructuredDataSource, *, make_default: bool = False) -> None:
        """Register or replace a structured data source."""
        self._sources[source.name] = source
        if make_default:
            self.default_source = source.name

    def get(self, name: str | None = None) -> StructuredDataSource:
        """Fetch a registered source by name or fall back to default_source."""
        target = name or self.default_source
        if target not in self._sources:
            available = ", ".join(sorted(self._sources.keys()))
            raise KeyError(f"Unknown structured source '{target}'. Available: {available}")
        return self._sources[target]

    def list_sources(self) -> list[dict[str, str]]:
        """List registered source metadata."""
        return [
            {
                "name": src.name,
                "type": src.source_type,
                "dialect": src.dialect,
                "description": src.description,
            }
            for src in self._sources.values()
        ]
