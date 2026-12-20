"""Persistent SQLite-backed LangGraph BaseStore and long-term memory manager."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _matches_filter(value: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    if not flt:
        return True
    for k, cond in flt.items():
        actual = value.get(k)
        if isinstance(cond, dict):
            for op_name, target in cond.items():
                if op_name == "$eq" and actual != target:
                    return False
                if op_name == "$ne" and actual == target:
                    return False
                if op_name == "$gt" and (actual is None or actual <= target):
                    return False
                if op_name == "$gte" and (actual is None or actual < target):
                    return False
                if op_name == "$lt" and (actual is None or actual >= target):
                    return False
                if op_name == "$lte" and (actual is None or actual > target):
                    return False
        elif actual != cond:
            return False
    return True


def _lexical_score(query: str, value: dict[str, Any]) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    if not q_tokens:
        return 0.0
    doc_tokens = set(_TOKEN_RE.findall(json.dumps(value).lower()))
    if not doc_tokens:
        return 0.0
    overlap = len(q_tokens & doc_tokens)
    return overlap / len(q_tokens)


class SqliteStore(BaseStore):
    """Lightweight persistent SQLite implementation of LangGraph's BaseStore."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_items (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, key)
            )
            """
        )
        self._conn.commit()

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        results: list[Result] = []
        for op in ops:
            if isinstance(op, GetOp):
                results.append(self._handle_get(op))
            elif isinstance(op, PutOp):
                self._handle_put(op)
                results.append(None)
            elif isinstance(op, SearchOp):
                results.append(self._handle_search(op))
            elif isinstance(op, ListNamespacesOp):
                results.append(self._handle_list_namespaces(op))
            else:
                raise NotImplementedError(f"Unsupported store op: {type(op).__name__}")
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await asyncio.to_thread(self.batch, list(ops))

    def _handle_get(self, op: GetOp) -> Item | None:
        ns_key = json.dumps(list(op.namespace))
        row = self._conn.execute(
            "SELECT * FROM memory_items WHERE namespace = ? AND key = ?",
            (ns_key, op.key),
        ).fetchone()
        if row is None:
            return None
        return Item(
            namespace=tuple(json.loads(str(row["namespace"]))),
            key=str(row["key"]),
            value=json.loads(str(row["value_json"])),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    def _handle_put(self, op: PutOp) -> None:
        ns_key = json.dumps(list(op.namespace))
        if op.value is None:
            self._conn.execute(
                "DELETE FROM memory_items WHERE namespace = ? AND key = ?",
                (ns_key, op.key),
            )
            self._conn.commit()
            return

        now = datetime.now(UTC).isoformat()
        existing = self._conn.execute(
            "SELECT created_at FROM memory_items WHERE namespace = ? AND key = ?",
            (ns_key, op.key),
        ).fetchone()
        created_at = str(existing["created_at"]) if existing else now
        self._conn.execute(
            """
            INSERT INTO memory_items (namespace, key, value_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            (ns_key, op.key, json.dumps(op.value), created_at, now),
        )
        self._conn.commit()

    def _handle_search(self, op: SearchOp) -> list[SearchItem]:
        rows = self._conn.execute(
            "SELECT * FROM memory_items ORDER BY updated_at DESC"
        ).fetchall()
        prefix = tuple(op.namespace_prefix)
        scored: list[tuple[float, SearchItem]] = []

        for row in rows:
            ns = tuple(json.loads(str(row["namespace"])))
            if len(ns) < len(prefix) or ns[: len(prefix)] != prefix:
                continue
            val = json.loads(str(row["value_json"]))
            if not _matches_filter(val, op.filter):
                continue
            score = _lexical_score(op.query, val) if op.query else 1.0
            scored.append(
                (
                    score,
                    SearchItem(
                        namespace=ns,
                        key=str(row["key"]),
                        value=val,
                        created_at=datetime.fromisoformat(str(row["created_at"])),
                        updated_at=datetime.fromisoformat(str(row["updated_at"])),
                        score=round(score, 4),
                    ),
                )
            )

        if op.query:
            scored.sort(key=lambda pair: pair[0], reverse=True)
        items = [item for _, item in scored]
        return items[op.offset : op.offset + op.limit]

    def _handle_list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        rows = self._conn.execute("SELECT DISTINCT namespace FROM memory_items").fetchall()
        all_ns = [tuple(json.loads(str(r["namespace"]))) for r in rows]
        if op.max_depth is not None:
            all_ns = sorted({ns[: op.max_depth] for ns in all_ns})
        return all_ns[op.offset : op.offset + op.limit]

    def close(self) -> None:
        self._conn.close()


def create_memory_store(db_path: Path | None = None) -> BaseStore:
    """Create a persistent SqliteStore, or an InMemoryStore when db_path is None."""
    if db_path is None:
        return InMemoryStore()
    return SqliteStore(db_path)


class MemoryContext(BaseModel):
    """Long-term memory recalled for personalizing and grounding a turn."""

    user_id: str
    preferences: dict[str, Any] = Field(default_factory=dict)
    feedback_notes: list[str] = Field(default_factory=list)
    historic_qa: list[dict[str, Any]] = Field(default_factory=list)


class AriaMemoryManager:
    """High-level interface over LangGraph BaseStore for preferences, feedback, and Q&A."""

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    def get_preferences(self, user_id: str) -> dict[str, Any]:
        """Return stored preferences for a given analyst user_id."""
        item = self.store.get(("preferences", user_id), "profile")
        return dict(item.value) if item else {}

    def list_users(
        self,
        *,
        default_users: tuple[str, ...] = ("default_analyst",),
    ) -> list[str]:
        """Return all known analyst user_ids from BaseStore namespaces plus defaults."""
        discovered: set[str] = set(default_users)
        for ns in self.store.list_namespaces(max_depth=2):
            if len(ns) >= 2 and ns[0] in {"preferences", "feedback", "qa_history"}:
                uid = str(ns[1]).strip()
                if uid:
                    discovered.add(uid)
        ordered = [u for u in default_users if u in discovered]
        others = sorted(discovered - set(default_users))
        return ordered + others

    def ensure_user(
        self,
        user_id: str,
        initial_preferences: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ensure an analyst profile exists in BaseStore and return its preferences."""
        current = self.get_preferences(user_id)
        if not current or initial_preferences:
            updates = {
                k: v for k, v in (initial_preferences or {}).items() if v is not None
            }
            merged = {**current, **updates}
            self.store.put(("preferences", user_id), "profile", merged)
            return merged
        return current

    def update_preferences(self, user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        """Merge and persist analyst preferences."""
        current = self.get_preferences(user_id)
        merged = {**current, **{k: v for k, v in updates.items() if v is not None}}
        self.store.put(("preferences", user_id), "profile", merged)
        return merged

    def record_human_feedback(
        self,
        *,
        user_id: str,
        query: str,
        feedback: str,
        approved: bool,
        stage: str = "human_review",
    ) -> str:
        """Persist human review feedback or corrections into long-term memory."""
        key = str(uuid.uuid4())[:12]
        self.store.put(
            ("feedback", user_id),
            key,
            {
                "query": query,
                "feedback": feedback,
                "approved": approved,
                "stage": stage,
                "recorded_at": datetime.now(UTC).isoformat(),
            },
        )
        return key

    def record_qa_summary(
        self,
        *,
        user_id: str,
        thread_id: str,
        query: str,
        summary: str,
        tickers: list[str] | None = None,
    ) -> str:
        """Persist a compressed Q&A summary for future recall."""
        key = f"{thread_id[:8]}_{str(uuid.uuid4())[:6]}"
        self.store.put(
            ("qa_history", user_id),
            key,
            {
                "thread_id": thread_id,
                "query": query,
                "summary": summary,
                "tickers": tickers or [],
                "recorded_at": datetime.now(UTC).isoformat(),
            },
        )
        return key

    def recall_context(self, user_id: str, query: str, *, limit: int = 3) -> MemoryContext:
        """Retrieve user preferences, recent human feedback, and relevant past Q&A."""
        prefs = self.get_preferences(user_id)
        fb_items = self.store.search(("feedback", user_id), query=query, limit=limit)
        qa_items = self.store.search(("qa_history", user_id), query=query, limit=limit)
        feedback_notes = [
            str(it.value.get("feedback", "")).strip()
            for it in fb_items
            if it.value.get("feedback")
        ]
        historic_qa = [
            {
                "query": it.value.get("query"),
                "summary": it.value.get("summary"),
                "tickers": it.value.get("tickers", []),
            }
            for it in qa_items
        ]
        return MemoryContext(
            user_id=user_id,
            preferences=prefs,
            feedback_notes=feedback_notes,
            historic_qa=historic_qa,
        )
