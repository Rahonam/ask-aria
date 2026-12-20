"""Tests for SQL read-only AST guardrails and structured data connectors."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from aria.connectors.structured import (
    CSVDirectorySource,
    DuckDBSource,
    SQLiteSource,
    SQLValidationError,
    validate_and_normalize_sql,
)
from aria.seed import seed_all


def test_sql_guardrails_allow_and_normalize_selects() -> None:
    sql = validate_and_normalize_sql(
        "```sql\nSELECT ticker, sharpe_3y FROM funds ORDER BY sharpe_3y DESC\n```",
        dialect="duckdb",
        max_rows=50,
    )
    assert "LIMIT 50" in sql.upper()
    assert sql.upper().startswith("SELECT")

    clamped = validate_and_normalize_sql(
        "SELECT ticker FROM funds LIMIT 500",
        dialect="duckdb",
        max_rows=25,
    )
    assert "LIMIT 25" in clamped.upper()

    cte = validate_and_normalize_sql(
        "WITH eq AS (SELECT ticker, sharpe_3y FROM funds WHERE asset_class = 'Equity') "
        "SELECT * FROM eq",
        dialect="duckdb",
        max_rows=10,
    )
    assert "WITH" in cte.upper()
    assert "LIMIT 10" in cte.upper()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE funds",
        "DELETE FROM funds WHERE ticker = 'AGTG'",
        "INSERT INTO funds (ticker) VALUES ('TEST')",
        "UPDATE funds SET status = 'Closed'",
        "ALTER TABLE funds ADD COLUMN x INT",
        "SELECT * FROM funds; DROP TABLE funds",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT 5.25 AS rate_pct",
        "SELECT entity, rate FROM (VALUES ('FED', 5.25)) AS t(entity, rate)",
    ],
)
def test_sql_guardrails_reject_unsafe_queries(bad_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_and_normalize_sql(bad_sql, dialect="duckdb", max_rows=50)


def test_connectors_duckdb_sqlite_and_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"
    seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=25, seed=42)

    duck = DuckDBSource(name="duck", path=db_path)
    tables = duck.list_tables()
    assert {t.name for t in tables} == {
        "funds",
        "fund_performance_history",
        "fund_holdings_exposure",
        "fund_status_history",
    }
    res = duck.execute_read_only("SELECT ticker, asset_class FROM funds WHERE ticker = 'AGTG'")
    assert res.row_count == 1
    assert res.rows[0]["ticker"] == "AGTG"

    # Source-qualified table names like `duck.funds` should normalize to unqualified `funds`
    qualified_res = duck.execute_read_only(
        "SELECT ticker FROM duck.funds WHERE ticker = 'AGTG'"
    )
    assert qualified_res.row_count == 1
    assert "duck.funds" not in qualified_res.sql

    # SQLite source
    sqlite_path = tmp_path / "sample.sqlite"
    con = sqlite3.connect(sqlite_path)
    con.execute("CREATE TABLE custom_funds (ticker TEXT, fee_bps INT)")
    con.execute("INSERT INTO custom_funds VALUES ('AGTG', 35), ('AUSV', 20)")
    con.commit()
    con.close()

    sq_src = SQLiteSource(name="custom_sq", path=sqlite_path)
    sq_res = sq_src.execute_read_only("SELECT ticker FROM custom_funds ORDER BY fee_bps ASC")
    assert [r["ticker"] for r in sq_res.rows] == ["AUSV", "AGTG"]

    # CSV source
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    (csv_dir / "fees.csv").write_text("ticker,fee_bps\nAGTG,35\nAUSV,20\n", encoding="utf-8")
    csv_src = CSVDirectorySource(name="csvs", path=csv_dir)
    csv_res = csv_src.execute_read_only("SELECT COUNT(*) AS cnt FROM fees")
    assert csv_res.rows[0]["cnt"] == 2
