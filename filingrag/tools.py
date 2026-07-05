from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable
from importlib import import_module
from typing import Any

from filingrag.indexing import LocalIndexes
from filingrag.retrieval import HybridRetriever
from filingrag.store import FilingStore

WHITESPACE_RE = re.compile(r"\s+")
MAX_EXCERPT_CHARS = 500
SEARCH_CACHE_SIZE = 256


def build_retrieval_tools(settings: Any) -> list[Any]:
    store = FilingStore(settings.sqlite_path)
    store.initialize()
    indexes = LocalIndexes(settings.indexes_dir)
    retriever = HybridRetriever(indexes)

    @functools.lru_cache(maxsize=SEARCH_CACHE_SIZE)
    def cached_search(query: str, filters_json: str, top_k: int) -> str:
        filters = _parse_filters(filters_json)
        hits = retriever.search(query=query, filters=filters, top_k=top_k)
        payload = {
            "hits": [
                {
                    "chunk_id": hit.chunk.chunk_id,
                    "doc_id": hit.chunk.doc_id,
                    "filing_type": hit.chunk.filing_type,
                    "company": hit.chunk.company,
                    "ticker": hit.chunk.ticker,
                    "section": hit.chunk.section,
                    "page_start": hit.chunk.page_start,
                    "page_end": hit.chunk.page_end,
                    "score": round(hit.hybrid_score, 6),
                    "reason": hit.reason,
                    "excerpt": _compact_excerpt(hit.chunk.text),
                }
                for hit in hits
            ]
        }
        return json.dumps(payload, separators=(",", ":"))

    def search_filings(query: str, filters_json: str = "{}", top_k: int = 8) -> str:
        return cached_search(query, filters_json, top_k)

    tools = [_as_tool(search_filings)]
    if getattr(settings, "headroom_enabled", False):
        return _wrap_tools_with_headroom(tools)
    return tools


def _parse_filters(filters_json: str) -> dict[str, Any]:
    try:
        filters = json.loads(filters_json)
    except json.JSONDecodeError as exc:
        raise ValueError("filters_json must be a JSON object") from exc
    if not isinstance(filters, dict):
        raise ValueError("filters_json must be a JSON object")
    return filters


def _compact_excerpt(text: str) -> str:
    excerpt = WHITESPACE_RE.sub(" ", text).strip()
    if len(excerpt) <= MAX_EXCERPT_CHARS:
        return excerpt
    return excerpt[:MAX_EXCERPT_CHARS].rstrip()


def _as_tool(func: Callable[..., str]) -> Any:
    try:
        from langchain_core.tools import StructuredTool
    except ImportError:
        return func

    return StructuredTool.from_function(
        func=func,
        name="search_filings",
        description="Search indexed SEC filing chunks and return compact JSON hits.",
    )


def _wrap_tools_with_headroom(tools: list[Any]) -> list[Any]:
    for module_name in (
        "headroom_ai.langchain",
        "headroom.langchain",
        "headroom_langchain",
    ):
        try:
            module = import_module(module_name)
        except Exception:
            continue

        for wrapper_name in ("wrap_tools_with_headroom", "wrap_tools"):
            wrapper = getattr(module, wrapper_name, None)
            if wrapper is None:
                continue
            try:
                wrapped_tools = wrapper(tools)
            except Exception:
                return tools
            try:
                return list(wrapped_tools)
            except Exception:
                return tools
    return tools


def headroom_tools_available() -> bool:
    try:
        import_module("headroom_ai.langchain")
    except Exception:
        return False
    return True
