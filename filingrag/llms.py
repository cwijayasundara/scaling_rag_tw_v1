from __future__ import annotations

import time
from importlib import import_module
from typing import Any


SUPPORTED_PROVIDERS = {"fireworks", "ollama"}

# Live runs against glm-5p2 on Fireworks intermittently return a bare
# `412 Precondition Failed` from concurrent subagent dispatch (several
# `task()` calls in flight at once against the same deployment) - it recurs
# at widely varying, moderate input-token counts (~20k-60k), so it is not a
# context-length problem. Two of three occurrences in one run were followed
# by an unrelated call succeeding moments later, so it reads as transient;
# the third had no fallback and killed the whole `ask` invocation. Retry it
# a few times with a short delay before giving up.
_FIREWORKS_RETRY_STATUS_CODES = frozenset({412, 429})
_FIREWORKS_RETRY_ATTEMPTS = 3
_FIREWORKS_RETRY_DELAY_SECONDS = 2.0

# langchain-fireworks ships a static model->profile table that lags newer
# Fireworks releases (e.g. glm-5p2 isn't in it yet). Without a profile,
# deepagents' summarization middleware can't compute a fraction-based
# context-usage trigger and falls back to a fixed 170k-token threshold
# (see deepagents.middleware.summarization.compute_summarization_defaults).
# That fallback is higher than this model's real context window: a live run
# hit a hard 412 from Fireworks after one subagent's conversation grew past
# ~147k input tokens (from repeatedly re-paginating a large parsed filing),
# well before summarization ever triggered. Setting a conservative profile
# here makes deepagents compact the conversation proactively instead.
_FIREWORKS_CONSERVATIVE_MAX_INPUT_TOKENS = 110_000


def model_provider_name(local: bool, requested: str) -> str:
    if local:
        return "ollama"

    provider = requested.strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported model provider: {requested}")
    return provider


def _headroom_available() -> bool:
    for module_name in (
        "headroom_ai.langchain",
        "headroom.langchain",
        "headroom_langchain",
    ):
        try:
            import_module(module_name)
        except ImportError:
            continue
        return True
    return False


def should_enable_headroom(enabled: bool) -> bool:
    return bool(enabled and _headroom_available())


def _build_retrying_chat_fireworks() -> Any:
    from langchain_fireworks import ChatFireworks

    try:
        import httpx
    except ImportError:
        return ChatFireworks

    class _RetryingChatFireworks(ChatFireworks):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            attempt = 0
            while True:
                try:
                    return super()._generate(*args, **kwargs)
                except httpx.HTTPStatusError as exc:
                    attempt += 1
                    status_code = exc.response.status_code if exc.response is not None else None
                    if status_code not in _FIREWORKS_RETRY_STATUS_CODES:
                        raise
                    if attempt >= _FIREWORKS_RETRY_ATTEMPTS:
                        body = exc.response.text if exc.response is not None else "<no response>"
                        print(f"[ask] fireworks {status_code} body: {body[:2000]!r}")
                        raise
                    time.sleep(_FIREWORKS_RETRY_DELAY_SECONDS * attempt)

    return _RetryingChatFireworks


def build_chat_model(settings: Any, provider: str, headroom: bool = False) -> Any:
    provider_name = model_provider_name(local=False, requested=provider)
    if provider_name == "fireworks":
        chat_fireworks_cls = _build_retrying_chat_fireworks()

        base_model = chat_fireworks_cls(model=settings.fireworks_model, temperature=0)
        if getattr(base_model, "profile", None) is None:
            base_model.profile = {
                "max_input_tokens": _FIREWORKS_CONSERVATIVE_MAX_INPUT_TOKENS
            }
    else:
        from langchain_ollama import ChatOllama

        base_model = ChatOllama(model=settings.ollama_model, temperature=0)

    try:
        if headroom and _headroom_available():
            return _wrap_with_headroom(base_model)
    except Exception:
        return base_model
    return base_model


def _wrap_with_headroom(base_model: Any) -> Any:
    for module_name in (
        "headroom_ai.langchain",
        "headroom.langchain",
        "headroom_langchain",
    ):
        try:
            module = import_module(module_name)
        except ImportError:
            continue

        wrapper = getattr(module, "HeadroomChatModel", None)
        if wrapper is None:
            continue
        try:
            return wrapper(base_model)
        except Exception:
            try:
                return wrapper(chat_model=base_model)
            except Exception:
                return base_model
    return base_model
