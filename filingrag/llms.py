from __future__ import annotations

from importlib import import_module
from typing import Any


SUPPORTED_PROVIDERS = {"fireworks", "ollama"}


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


def build_chat_model(settings: Any, provider: str, headroom: bool = False) -> Any:
    provider_name = model_provider_name(local=False, requested=provider)
    if provider_name == "fireworks":
        from langchain_fireworks import ChatFireworks

        base_model = ChatFireworks(model=settings.fireworks_model, temperature=0)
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
