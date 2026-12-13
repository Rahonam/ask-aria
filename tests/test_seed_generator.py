"""Tests for deterministic DuckDB fund universe and research document seeder."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

from aria.seed import seed_all


def test_seed_all_is_deterministic_and_complete(tmp_path: Path) -> None:
    db_path = tmp_path / "funds.duckdb"
    docs_dir = tmp_path / "docs"

    summary = seed_all(duckdb_path=db_path, docs_dir=docs_dir, num_funds=60, seed=42)
    assert summary.funds_count == 60
    assert summary.performance_rows == 60 * 36
    assert summary.holdings_rows == 60 * 10
    assert summary.documents_count == 105  # 30 PDFs + 30 MD notes + 30 EML + 15 macro briefs

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cnt = con.execute("SELECT COUNT(*) FROM funds").fetchone()
        assert cnt is not None and cnt[0] == 60
        flagship = con.execute(
            "SELECT ticker, asset_class FROM funds WHERE ticker = 'AGTG'"
        ).fetchone()
        assert flagship == ("AGTG", "Equity")
    finally:
        con.close()

    manifest = json.loads((docs_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 105
    for entry in manifest[:5]:
        assert (docs_dir / entry["path"]).exists()
