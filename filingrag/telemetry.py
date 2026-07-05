from __future__ import annotations

import json
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

_MAX_LOG_CHARS = 300


class AskLoggingHandler(BaseCallbackHandler):
    """Prints liteparse-style timing/trace lines for tool calls and LLM calls."""

    def __init__(self) -> None:
        self._tool_names: dict[UUID, str] = {}
        self._tool_starts: dict[UUID, float] = {}
        self._llm_names: dict[UUID, str] = {}
        self._llm_starts: dict[UUID, float] = {}

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = _tool_name(serialized, kwargs)
        self._tool_names[run_id] = name
        self._tool_starts[run_id] = time.perf_counter()
        if name == "search_filings":
            query, filters, top_k = _parse_search_input(input_str, kwargs.get("inputs"))
            print(f"[ask] search_filings: query={query!r} filters={filters} top_k={top_k}")
        else:
            print(f"[ask] tool_start: {name} input={_truncate(input_str)}")

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        name = self._tool_names.pop(run_id, "tool")
        elapsed_ms = _elapsed_ms(self._tool_starts, run_id)
        output_text = _tool_output_text(output)
        if name == "search_filings":
            hit_count, top_hits = _summarize_search_output(output_text)
            print(
                f"[ask] search_filings: hits={hit_count} top={top_hits} ({elapsed_ms:.1f}ms)"
            )
        else:
            print(f"[ask] tool_end: {name} ({elapsed_ms:.1f}ms) output={_truncate(output_text)}")

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        name = self._tool_names.pop(run_id, "tool")
        elapsed_ms = _elapsed_ms(self._tool_starts, run_id)
        print(f"[ask] tool_error: {name} ({elapsed_ms:.1f}ms) error={error}")

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _model_name(serialized, metadata)
        self._llm_names[run_id] = name
        self._llm_starts[run_id] = time.perf_counter()
        message_count = sum(len(batch) for batch in messages)
        print(f"[ask] llm_start: model={name} messages={message_count}")

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        name = self._llm_names.pop(run_id, "llm")
        elapsed_ms = _elapsed_ms(self._llm_starts, run_id)
        usage = _extract_usage(response)
        print(f"[ask] llm_end: model={name} ({elapsed_ms:.1f}ms) {usage}")

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        name = self._llm_names.pop(run_id, "llm")
        elapsed_ms = _elapsed_ms(self._llm_starts, run_id)
        print(f"[ask] llm_error: model={name} ({elapsed_ms:.1f}ms) error={error}")


def _elapsed_ms(starts: dict[UUID, float], run_id: UUID) -> float:
    start = starts.pop(run_id, None)
    if start is None:
        return 0.0
    return (time.perf_counter() - start) * 1000


def _truncate(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_LOG_CHARS:
        return text
    return text[:_MAX_LOG_CHARS].rstrip() + "..."


def _tool_name(serialized: dict[str, Any], kwargs: dict[str, Any]) -> str:
    name = kwargs.get("name")
    if isinstance(name, str) and name:
        return name
    if isinstance(serialized, dict):
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name
    return "tool"


def _model_name(serialized: dict[str, Any], metadata: dict[str, Any] | None) -> str:
    metadata = metadata or {}
    for key in ("ls_model_name", "ls_provider"):
        value = metadata.get(key)
        if value:
            return str(value)
    if isinstance(serialized, dict):
        kwargs = serialized.get("kwargs")
        if isinstance(kwargs, dict):
            model = kwargs.get("model") or kwargs.get("model_name")
            if model:
                return str(model)
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name
    return "unknown"


def _parse_search_input(
    input_str: str, inputs: dict[str, Any] | None
) -> tuple[str, dict[str, Any], int]:
    payload: dict[str, Any] = {}
    if isinstance(inputs, dict):
        payload = inputs
    elif input_str:
        try:
            parsed = json.loads(input_str)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            pass

    query = str(payload.get("query", input_str))
    filters_json = payload.get("filters_json", "{}")
    try:
        filters = json.loads(filters_json) if isinstance(filters_json, str) else filters_json
    except json.JSONDecodeError:
        filters = {}
    top_k = payload.get("top_k", 8)
    return query, filters, top_k


def _tool_output_text(output: Any) -> str:
    content = getattr(output, "content", None)
    if isinstance(content, str):
        return content
    return str(output)


def _summarize_search_output(output: str) -> tuple[int, list[dict[str, Any]]]:
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return 0, []
    hits = payload.get("hits", []) if isinstance(payload, dict) else []
    top_hits = [
        {"chunk_id": hit.get("chunk_id"), "score": hit.get("score")}
        for hit in hits[:3]
        if isinstance(hit, dict)
    ]
    return len(hits), top_hits


def _extract_usage(response: Any) -> str:
    try:
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        usage_metadata = getattr(message, "usage_metadata", None)
        if usage_metadata:
            input_tokens = usage_metadata.get("input_tokens")
            output_tokens = usage_metadata.get("output_tokens")
            return f"tokens_in={input_tokens} tokens_out={output_tokens}"
    except (AttributeError, IndexError):
        pass

    llm_output = getattr(response, "llm_output", None) or {}
    usage = llm_output.get("token_usage") or llm_output.get("usage")
    if isinstance(usage, dict):
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
        return f"tokens_in={input_tokens} tokens_out={output_tokens}"

    return "tokens=unknown"
