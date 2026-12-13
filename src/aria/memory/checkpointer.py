"""LangGraph short-term state checkpointer helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver


def create_checkpointer(db_path: Path | None = None) -> BaseCheckpointSaver[Any]:
    """Create a persistent SqliteSaver checkpointer, or InMemorySaver when db_path is None."""
    if db_path is None:
        return InMemorySaver()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
