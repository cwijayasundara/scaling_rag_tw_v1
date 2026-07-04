from __future__ import annotations

from typing import Any

from deepagents import create_deep_agent

from filingrag.llms import build_chat_model
from filingrag.prompts import TOP_LEVEL_SYSTEM_PROMPT
from filingrag.subagents import FILING_SUBAGENTS
from filingrag.tools import build_retrieval_tools


def build_agent(
    settings: Any,
    provider: str,
    headroom: bool = False,
    workflow: bool = True,
    model: Any | None = None,
) -> Any:
    """Build the filing research agent without invoking the LLM."""

    chat_model = model
    if chat_model is None:
        chat_model = build_chat_model(settings, provider, headroom=headroom)

    kwargs: dict[str, Any] = {
        "model": chat_model,
        "tools": build_retrieval_tools(settings),
        "system_prompt": TOP_LEVEL_SYSTEM_PROMPT,
        "middleware": _workflow_middleware(workflow),
        "subagents": FILING_SUBAGENTS,
    }

    backend = _filesystem_backend(settings)
    if backend is not None:
        kwargs["backend"] = backend

    try:
        return create_deep_agent(**kwargs)
    except TypeError as exc:
        if "backend" not in kwargs:
            raise
        retry_kwargs = dict(kwargs)
        retry_kwargs.pop("backend", None)
        try:
            return create_deep_agent(**retry_kwargs)
        except TypeError:
            raise exc


def _workflow_middleware(workflow: bool) -> list[Any]:
    if not workflow:
        return []

    from langchain_quickjs import CodeInterpreterMiddleware

    return [CodeInterpreterMiddleware()]


def _filesystem_backend(settings: Any) -> Any | None:
    try:
        from deepagents.backends import FilesystemBackend
    except ImportError:
        return None

    workspace = getattr(settings, "workspace", None)
    if workspace is None:
        return None
    return FilesystemBackend(root_dir=workspace, virtual_mode=True)
