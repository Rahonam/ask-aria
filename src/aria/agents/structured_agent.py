"""Structured Data Agent: schema linking, read-only NL2SQL, self-correction, and summary."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from aria.connectors.structured import (
    QueryResult,
    SQLValidationError,
    StructuredConnectorRegistry,
    StructuredDataSource,
    validate_and_normalize_sql,
)
from aria.core.llm_utils import invoke_structured_with_fallback


class _TableSelection(BaseModel):
    tables: list[str] = Field(
        description="List of relevant table names needed to answer the query."
    )


class _GeneratedSQL(BaseModel):
    sql: str = Field(description="Single read-only SELECT query valid for the target SQL dialect.")
    explanation: str = Field(
        description="Brief plain-English explanation of what the query computes."
    )


class StructuredAgentOutput(BaseModel):
    """Structured result returned by the Structured Data Agent."""

    source_name: str
    sql: str
    explanation: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    summary: str
    approved: bool = True
    attempts: int = 1


_SQL_SYSTEM_PROMPT = """You are a senior financial data engineer writing read-only SQL queries.
Rules:
1. Write ONLY a single read-only SELECT (or WITH ... SELECT) query in the specified SQL dialect.
2. NEVER write INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or multiple statements.
3. Use ONLY exact UNQUALIFIED table and column names present in the provided schema
   (write `FROM funds`, NEVER `FROM aria_duckdb.funds` or `schema.table`).
4. NEVER fabricate synthetic rows using literal SELECTs without a FROM table or VALUES (...).
5. Use case-insensitive matching (ILIKE or LOWER(...)) for fund names, categories, or text filters.
6. Always include an explicit LIMIT (<= 50) unless computing a single-row aggregate.
7. Prefer summary metrics on `funds` when available; join `fund_performance_history`,
   `fund_holdings_exposure`, or `fund_status_history` only when time-series, sector/region,
   or status transition details are required."""


def _select_schema_context(
    llm: BaseChatModel,
    source: StructuredDataSource,
    query: str,
) -> str:
    tables = source.list_tables()
    if len(tables) <= 4:
        return source.format_schema_prompt(include_samples=True)

    table_list = "\n".join(
        f"- {t.name}: {', '.join(c.name for c in t.columns)}"
        for t in tables
    )
    selection = invoke_structured_with_fallback(
        llm,
        _TableSelection,
        system_prompt="Select only the database tables needed to answer the user's question.",
        user_prompt=f"Question: {query}\n\nAvailable tables:\n{table_list}",
    )
    chosen = selection.tables or [t.name for t in tables[:4]]
    return source.format_schema_prompt(relevant_tables=chosen, include_samples=True)


def _generate_sql_with_repair(
    llm: BaseChatModel,
    source: StructuredDataSource,
    schema_context: str,
    query: str,
    *,
    max_retries: int = 2,
    max_rows: int = 50,
) -> tuple[str, str, int]:
    last_sql = ""
    last_error = ""

    for attempt in range(1, max_retries + 2):
        error_feedback = (
            f"\nPrevious SQL failed validation:\nSQL: {last_sql}\nError: {last_error}\n"
            "Fix the SQL using only valid column and table names.\n"
            if last_error
            else ""
        )
        user_prompt = (
            f"Dialect: {source.dialect}\n"
            f"Schema:\n{schema_context}\n"
            f"{error_feedback}\n"
            f"Analyst Question: {query}"
        )
        generated = invoke_structured_with_fallback(
            llm,
            _GeneratedSQL,
            system_prompt=_SQL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        try:
            validated = validate_and_normalize_sql(
                generated.sql,
                dialect=source.dialect,
                max_rows=max_rows,
                strip_schemas=(source.name, "public", "default"),
            )
            return validated, generated.explanation, attempt
        except SQLValidationError as exc:
            last_sql = generated.sql
            last_error = str(exc)

    raise SQLValidationError(
        f"Failed to generate valid read-only SQL after {max_retries + 1} attempts: {last_error}"
    )


def confirm_sql_with_user(
    sql: str,
    explanation: str,
    source: StructuredDataSource,
    *,
    max_rows: int = 50,
) -> tuple[bool, str, str]:
    decision = interrupt(
        {
            "type": "toolcall_userconfirm",
            "source_name": source.name,
            "dialect": source.dialect,
            "sql": sql,
            "explanation": explanation,
        }
    )
    if isinstance(decision, bool):
        return decision, sql, "" if decision else "SQL execution declined by analyst."
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        if not approved:
            reason = str(decision.get("reason", "SQL execution declined by analyst."))
            return False, sql, reason
        edited_sql = decision.get("edited_sql")
        if isinstance(edited_sql, str) and edited_sql.strip():
            validated = validate_and_normalize_sql(
                edited_sql,
                dialect=source.dialect,
                max_rows=max_rows,
                strip_schemas=(source.name, "public", "default"),
            )
            return True, validated, ""
        return True, sql, ""
    if isinstance(decision, str):
        normalized = decision.strip().lower()
        approved = normalized in {"y", "yes", "approve", "approved", "true", "ok"}
        return approved, sql, "" if approved else "SQL execution declined by analyst."
    return False, sql, "Unsupported confirmation payload."


def _summarize_result(
    llm: BaseChatModel,
    query: str,
    result: QueryResult,
) -> str:
    if result.row_count == 0:
        return (
            f"The query ran successfully against `{result.source_name}`, "
            "but no matching records were found for the requested criteria."
        )

    preview_rows = result.rows[:20]
    rows_json = json.dumps(preview_rows, indent=2)
    prompt = (
        f"Analyst Question: {query}\n\n"
        f"Executed SQL ({result.source_name}, {result.row_count} row(s) returned):\n"
        f"{result.sql}\n\n"
        f"Query Result Rows:\n{rows_json}\n\n"
        "Summarize the findings clearly and concisely for an investment analyst. "
        "Cite exact tickers, fund names, and numeric figures directly from the rows above. "
        "Do NOT invent any numbers or funds not present in the rows."
    )
    msg = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are Ask ARIA's Structured Data Analyst. "
                    "Report only verified figures present in the SQL query output."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    return msg.content if isinstance(msg.content, str) else str(msg.content)


def prepare_structured_sql(
    *,
    query: str,
    llm: BaseChatModel,
    registry: StructuredConnectorRegistry,
    source_name: str | None = None,
    max_rows: int = 50,
    max_retries: int = 2,
) -> tuple[str, str, str, str, int]:
    """Link schema and generate + validate read-only SQL without executing it."""
    source = registry.get(source_name)
    schema_context = _select_schema_context(llm, source, query)
    sql, explanation, attempts = _generate_sql_with_repair(
        llm,
        source,
        schema_context,
        query,
        max_retries=max_retries,
        max_rows=max_rows,
    )
    return source.name, schema_context, sql, explanation, attempts


def execute_structured_sql(
    *,
    query: str,
    sql: str,
    explanation: str,
    schema_context: str,
    llm: BaseChatModel,
    registry: StructuredConnectorRegistry,
    source_name: str | None = None,
    max_rows: int = 50,
    max_retries: int = 2,
    initial_attempts: int = 1,
) -> StructuredAgentOutput:
    """Execute validated SQL with runtime repair loop and summarize results."""
    source = registry.get(source_name)
    current_sql = validate_and_normalize_sql(
        sql,
        dialect=source.dialect,
        max_rows=max_rows,
        strip_schemas=(source.name, "public", "default"),
    )
    current_explanation = explanation
    total_attempts = initial_attempts
    result: QueryResult | None = None

    for retry in range(max_retries + 1):
        try:
            result = source.execute_read_only(current_sql, max_rows=max_rows)
            break
        except Exception as exc:
            if retry >= max_retries:
                raise
            total_attempts += 1
            repaired = invoke_structured_with_fallback(
                llm,
                _GeneratedSQL,
                system_prompt=_SQL_SYSTEM_PROMPT,
                user_prompt=(
                    f"Dialect: {source.dialect}\n"
                    f"Schema:\n{schema_context}\n\n"
                    f"Previous SQL failed at runtime:\nSQL: {current_sql}\n"
                    f"Error: {exc}\n\n"
                    f"Repair the SQL for Analyst Question: {query}"
                ),
            )
            current_sql = validate_and_normalize_sql(
                repaired.sql,
                dialect=source.dialect,
                max_rows=max_rows,
                strip_schemas=(source.name, "public", "default"),
            )
            current_explanation = repaired.explanation

    assert result is not None
    summary = _summarize_result(llm, query, result)
    return StructuredAgentOutput(
        source_name=result.source_name,
        sql=result.sql,
        explanation=current_explanation,
        columns=result.columns,
        rows=result.rows,
        row_count=result.row_count,
        truncated=result.truncated,
        summary=summary,
        approved=True,
        attempts=total_attempts,
    )


def run_structured_data_agent(
    *,
    query: str,
    llm: BaseChatModel,
    registry: StructuredConnectorRegistry,
    source_name: str | None = None,
    confirm_sql: bool = False,
    max_rows: int = 50,
    max_retries: int = 2,
) -> StructuredAgentOutput:
    """Execute NL2SQL schema linking, validation, optional HITL gate, execution, and summary."""
    resolved_source, schema_context, sql, explanation, attempts = prepare_structured_sql(
        query=query,
        llm=llm,
        registry=registry,
        source_name=source_name,
        max_rows=max_rows,
        max_retries=max_retries,
    )
    source = registry.get(resolved_source)

    if confirm_sql:
        approved, sql, decline_reason = confirm_sql_with_user(
            sql,
            explanation,
            source,
            max_rows=max_rows,
        )
        if not approved:
            return StructuredAgentOutput(
                source_name=source.name,
                sql=sql,
                explanation=explanation,
                summary=decline_reason,
                approved=False,
                attempts=attempts,
            )

    return execute_structured_sql(
        query=query,
        sql=sql,
        explanation=explanation,
        schema_context=schema_context,
        llm=llm,
        registry=registry,
        source_name=resolved_source,
        max_rows=max_rows,
        max_retries=max_retries,
        initial_attempts=attempts,
    )
