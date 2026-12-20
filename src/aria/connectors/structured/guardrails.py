"""AST-level read-only SQL validation and normalization using sqlglot."""

from __future__ import annotations

import re
from collections.abc import Iterable

import sqlglot
from sqlglot import exp

_FENCE_RE = re.compile(r"^```(?:sql)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)

_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    t
    for t in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Create", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Set", None),
        getattr(exp, "Use", None),
        getattr(exp, "Values", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
    )
    if t is not None
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "copy_to",
        "load_extension",
        "install_extension",
        "duckdb_secrets",
        "http_get",
        "http_post",
        "attach_database",
        "sqlite_attach",
        "getenv",
    }
)


class SQLValidationError(ValueError):
    """Raised when generated SQL violates read-only or safety constraints."""


def strip_sql_fences(sql: str) -> str:
    """Remove optional markdown SQL code fences and surrounding whitespace."""
    cleaned = sql.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    return cleaned


def validate_and_normalize_sql(
    sql: str,
    *,
    dialect: str = "duckdb",
    max_rows: int = 50,
    strip_schemas: Iterable[str] | None = None,
) -> str:
    """Validate that SQL is a single read-only SELECT/UNION query and enforce LIMIT."""
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")

    cleaned = strip_sql_fences(sql)
    if not cleaned:
        raise SQLValidationError("Empty SQL query.")

    try:
        statements = sqlglot.parse(cleaned, read=dialect)
    except Exception as exc:
        raise SQLValidationError(f"SQL syntax error ({dialect}): {exc}") from exc

    non_empty = [stmt for stmt in statements if stmt is not None]
    if len(non_empty) != 1:
        raise SQLValidationError(
            f"Expected exactly 1 SQL statement, found {len(non_empty)}."
        )

    stmt = non_empty[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise SQLValidationError(
            f"Only read-only SELECT/UNION queries are allowed (got {type(stmt).__name__})."
        )

    for node in stmt.walk():
        if _FORBIDDEN_NODE_TYPES and isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SQLValidationError(
                f"Forbidden SQL operation detected: {type(node).__name__}"
            )
        if isinstance(node, exp.Anonymous):
            anon_name = node.name.lower()
            if anon_name in _FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(
                    f"Forbidden SQL function detected: {anon_name}"
                )
        elif isinstance(node, exp.Func):
            func_name = (node.sql_name() or node.name or "").lower()
            if func_name in _FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(
                    f"Forbidden SQL function detected: {func_name}"
                )

    if stmt.find(exp.Table) is None:
        raise SQLValidationError(
            "SQL query must reference at least one real table (literal/VALUES queries are blocked)."
        )

    if strip_schemas is not None:
        schema_set = {s.strip().lower() for s in strip_schemas if s and s.strip()}
        if schema_set:
            for table in stmt.find_all(exp.Table):
                db_name = (table.db or "").strip().lower()
                catalog_name = (table.catalog or "").strip().lower()
                if db_name in schema_set:
                    table.set("db", None)
                if catalog_name in schema_set:
                    table.set("catalog", None)

    limit_node = stmt.args.get("limit")
    should_set_limit = False
    if limit_node is None:
        should_set_limit = True
    else:
        limit_expr = limit_node.expression
        if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
            try:
                requested = int(limit_expr.this)
                if requested > max_rows or requested < 1:
                    should_set_limit = True
            except (TypeError, ValueError):
                should_set_limit = True
        else:
            should_set_limit = True

    if should_set_limit:
        stmt = stmt.limit(max_rows)

    return stmt.sql(dialect=dialect)
