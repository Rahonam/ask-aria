"""Resilient structured-output invocation helpers for open-weight LLMs."""

from __future__ import annotations

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _extract_json_candidate(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def invoke_structured_with_fallback[T: BaseModel](
    llm: BaseChatModel,
    schema: type[T],
    *,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 2,
) -> T:
    """Invoke LLM for a Pydantic schema, falling back to JSON extraction if needed."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    # 1. Try native structured output first
    try:
        structured = llm.with_structured_output(schema)
        result = structured.invoke(messages)
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception:
        pass

    # 2. Fallback: explicit JSON-only prompt + extraction + validation retry
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    last_error = "Unknown structured parsing error"
    for attempt in range(max_retries + 1):
        retry_hint = (
            f"\nPrevious attempt failed validation: {last_error}\n"
            if attempt > 0
            else ""
        )
        fallback_prompt = (
            f"{user_prompt}\n{retry_hint}\n"
            "Respond ONLY with valid JSON matching this schema (no markdown, no extra text):\n"
            f"{schema_json}"
        )
        raw_msg = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=fallback_prompt),
            ]
        )
        content = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
        candidate = _extract_json_candidate(content)
        try:
            return schema.model_validate_json(candidate)
        except Exception as exc:
            last_error = str(exc)

    raise ValueError(f"Failed to parse structured output for {schema.__name__}: {last_error}")
