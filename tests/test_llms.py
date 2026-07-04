import json
import sys
import types
from pathlib import Path

import pytest

from filingrag.config import Settings
import filingrag.tools
from filingrag.indexing import LocalIndexes
from filingrag.llms import build_chat_model, model_provider_name, should_enable_headroom
from filingrag.models import Chunk
from filingrag.store import FilingStore


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        source_path=Path("docs/sample.pdf"),
        filing_type="8-K",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        section="Item 8.01",
        page_start=1,
        page_end=1,
        text=text,
    )


class FakeEmbedder:
    def embed(self, texts):
        vectors = []
        for text in texts:
            vectors.append([1.0, 0.0] if "notes" in text.lower() else [0.0, 1.0])
        return vectors


def test_model_provider_name_normalizes_local_flag():
    assert model_provider_name(local=True, requested="fireworks") == "ollama"
    assert model_provider_name(local=False, requested="ollama") == "ollama"
    assert model_provider_name(local=False, requested="fireworks") == "fireworks"


def test_should_enable_headroom_requires_flag_and_package(monkeypatch):
    monkeypatch.setattr("filingrag.llms._headroom_available", lambda: True)
    assert should_enable_headroom(True) is True
    assert should_enable_headroom(False) is False


def test_model_provider_name_rejects_invalid_provider():
    with pytest.raises(ValueError, match="Unsupported model provider"):
        model_provider_name(local=False, requested="anthropic")


def test_should_enable_headroom_returns_false_when_package_unavailable(monkeypatch):
    monkeypatch.setattr("filingrag.llms._headroom_available", lambda: False)
    assert should_enable_headroom(True) is False


def test_build_chat_model_returns_base_model_when_headroom_check_fails(monkeypatch):
    class FakeChatFireworks:
        def __init__(self, model: str, temperature: int):
            self.model = model
            self.temperature = temperature

    fake_module = types.SimpleNamespace(ChatFireworks=FakeChatFireworks)
    monkeypatch.setitem(sys.modules, "langchain_fireworks", fake_module)
    monkeypatch.setattr(
        "filingrag.llms._headroom_available",
        lambda: (_ for _ in ()).throw(RuntimeError("headroom failed")),
    )

    model = build_chat_model(Settings(), provider="fireworks", headroom=True)

    assert isinstance(model, FakeChatFireworks)
    assert model.model == Settings().fireworks_model


def test_build_chat_model_returns_base_model_when_headroom_wrap_fails(monkeypatch):
    class FakeChatOllama:
        def __init__(self, model: str, temperature: int):
            self.model = model
            self.temperature = temperature

    fake_module = types.SimpleNamespace(ChatOllama=FakeChatOllama)
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)
    monkeypatch.setattr("filingrag.llms._headroom_available", lambda: True)
    monkeypatch.setattr(
        "filingrag.llms._wrap_with_headroom",
        lambda base_model: (_ for _ in ()).throw(RuntimeError("wrap failed")),
    )

    model = build_chat_model(Settings(), provider="ollama", headroom=True)

    assert isinstance(model, FakeChatOllama)
    assert model.model == Settings().ollama_model


def test_retrieval_tool_returns_compact_json_without_llm(tmp_path: Path, monkeypatch):
    from filingrag.tools import build_retrieval_tools

    assert not hasattr(filingrag.tools, "build_chat_model")
    settings = Settings(workspace=tmp_path)
    settings.ensure_dirs()

    chunks = [
        _chunk(
            "chunk1",
            "NVIDIA issued notes.   The proceeds will be used for general corporate purposes."
            * 20,
        ),
        _chunk("chunk2", "The report discusses revenue trends."),
    ]

    store = FilingStore(settings.sqlite_path)
    store.initialize()
    store.replace_chunks("doc1", chunks)
    LocalIndexes(settings.indexes_dir, embedder=FakeEmbedder()).build(chunks)
    monkeypatch.setattr("filingrag.indexing.FastEmbedder", lambda: FakeEmbedder())

    tool = build_retrieval_tools(settings)[0]
    assert not hasattr(filingrag.tools, "build_chat_model")
    if hasattr(tool, "invoke"):
        output = tool.invoke(
            {"query": "What notes did NVIDIA issue?", "filters_json": "{}", "top_k": 1}
        )
    else:
        output = tool("What notes did NVIDIA issue?", "{}", 1)

    payload = json.loads(output)
    assert payload == {
        "hits": [
            {
                "chunk_id": "chunk1",
                "doc_id": "doc1",
                "filing_type": "8-K",
                "company": "NVIDIA CORPORATION",
                "ticker": "NVDA",
                "section": "Item 8.01",
                "page_start": 1,
                "page_end": 1,
                "score": payload["hits"][0]["score"],
                "reason": payload["hits"][0]["reason"],
                "excerpt": payload["hits"][0]["excerpt"],
            }
        ]
    }
    assert len(output) < 900
    assert len(payload["hits"][0]["excerpt"]) <= 500
    assert "  " not in payload["hits"][0]["excerpt"]


def test_retrieval_tool_rejects_invalid_filters_json(tmp_path: Path):
    from filingrag.tools import build_retrieval_tools

    settings = Settings(workspace=tmp_path)
    settings.ensure_dirs()
    LocalIndexes(settings.indexes_dir, embedder=FakeEmbedder()).build([])

    tool = build_retrieval_tools(settings)[0]
    with pytest.raises(ValueError, match="filters_json must be a JSON object"):
        if hasattr(tool, "invoke"):
            tool.invoke({"query": "notes", "filters_json": "[]", "top_k": 1})
        else:
            tool("notes", "[]", 1)
    with pytest.raises(ValueError, match="filters_json must be a JSON object"):
        if hasattr(tool, "invoke"):
            tool.invoke({"query": "notes", "filters_json": "{", "top_k": 1})
        else:
            tool("notes", "{", 1)


def test_retrieval_tools_skip_headroom_wrapping_when_disabled(tmp_path: Path, monkeypatch):
    from filingrag.tools import build_retrieval_tools

    monkeypatch.setattr("filingrag.tools._as_tool", lambda func: "tool")
    monkeypatch.setattr(
        "filingrag.tools._wrap_tools_with_headroom",
        lambda tools: pytest.fail("Headroom wrapping should be disabled"),
        raising=False,
    )

    tools = build_retrieval_tools(Settings(workspace=tmp_path, headroom_enabled=False))

    assert tools == ["tool"]


def test_retrieval_tools_wrap_with_headroom_when_enabled(tmp_path: Path, monkeypatch):
    from filingrag.tools import build_retrieval_tools

    fake_headroom = types.SimpleNamespace(
        wrap_tools_with_headroom=lambda tools: ["wrapped", *tools]
    )

    def fake_import_module(module_name: str):
        assert module_name == "headroom_ai.langchain"
        return fake_headroom

    monkeypatch.setattr("filingrag.tools._as_tool", lambda func: "tool")
    monkeypatch.setattr("filingrag.tools.import_module", fake_import_module)

    tools = build_retrieval_tools(Settings(workspace=tmp_path, headroom_enabled=True))

    assert tools == ["wrapped", "tool"]


def test_retrieval_tools_return_original_tools_when_headroom_wrapping_fails(
    tmp_path: Path, monkeypatch
):
    from filingrag.tools import build_retrieval_tools

    fake_headroom = types.SimpleNamespace(
        wrap_tools_with_headroom=lambda tools: (_ for _ in ()).throw(RuntimeError("fail"))
    )
    monkeypatch.setattr("filingrag.tools._as_tool", lambda func: "tool")
    monkeypatch.setattr(
        "filingrag.tools.import_module",
        lambda module_name: fake_headroom,
    )

    tools = build_retrieval_tools(Settings(workspace=tmp_path, headroom_enabled=True))

    assert tools == ["tool"]
