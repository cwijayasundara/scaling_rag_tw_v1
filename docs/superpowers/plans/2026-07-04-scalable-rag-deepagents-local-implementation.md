# Scalable RAG DeepAgents Local Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local runnable DeepAgents financial-filings RAG prototype over the PDFs in `docs/`, using LiteParse 2 for parsing, Fireworks GLM-5.2 as the primary LLM, Ollama `qwen3:4b` as the local fallback, and optional Headroom compression.

**Architecture:** The app has deterministic ingestion/retrieval services and a DeepAgents orchestration layer on top. Ingestion parses PDFs into Markdown and JSON, chunks by page/section, stores metadata in SQLite, builds local lexical and dense indexes, then exposes retrieval/fact tools to the agent. The agent uses RLM-style dynamic subagents for fan-out and reflection while keeping retrieval logic testable outside the LLM.

**Tech Stack:** Python 3.11+, uv, Typer, LiteParse 2, SQLite, NumPy, FastEmbed, rank-bm25, DeepAgents, langchain-fireworks, langchain-ollama, langchain-quickjs, optional Headroom.

---

## File Structure

Create:

- `pyproject.toml` - project metadata, dependencies, CLI entry point, pytest config.
- `.env.example` - Fireworks/Ollama/Headroom configuration examples.
- `README.md` - local setup, ingest, ask, eval, production mapping.
- `filingrag/__init__.py` - package marker and version.
- `filingrag/config.py` - runtime settings and model/index paths.
- `filingrag/models.py` - dataclasses/Pydantic models shared across modules.
- `filingrag/liteparse_adapter.py` - LiteParse wrapper for Markdown/JSON parsing.
- `filingrag/metadata.py` - SEC filing metadata extraction from parsed text and filenames.
- `filingrag/chunking.py` - page/section-aware chunk generation.
- `filingrag/store.py` - SQLite schema and document/chunk/fact persistence.
- `filingrag/indexing.py` - local dense vector and lexical index creation/loading.
- `filingrag/retrieval.py` - hybrid retrieval, filtering, score fusion, reranking.
- `filingrag/llms.py` - Fireworks, Ollama, and Headroom model factory.
- `filingrag/tools.py` - LangChain-compatible retrieval/fact tools.
- `filingrag/prompts.py` - top-level and subagent prompts.
- `filingrag/subagents.py` - DeepAgents subagent definitions.
- `filingrag/agent.py` - `create_deep_agent` construction.
- `filingrag/evals.py` - deterministic eval questions and scoring.
- `filingrag/cli.py` - Typer CLI commands: `ingest`, `ask`, `eval`.
- `tests/fixtures/sample_parse.py` - small LiteParse-like fixtures.
- `tests/test_metadata.py`
- `tests/test_chunking.py`
- `tests/test_store.py`
- `tests/test_indexing_retrieval.py`
- `tests/test_llms.py`
- `tests/test_cli.py`

Generated at runtime:

- `.rag/parsed/`
- `.rag/chunks/`
- `.rag/indexes/`
- `.rag/sqlite/`
- `.rag/reports/`

## Implementation Decisions

- Dense local index: `fastembed` embeddings stored as `.npy` vectors with `.json` chunk id metadata; exact cosine search via NumPy. This is enough for the demo and maps cleanly to OpenSearch/Milvus later.
- Lexical local index: `rank-bm25` in memory, persisted as tokenized JSON. SQLite FTS5 can be added later, but BM25 keeps the first version simple and testable.
- Chunk size: target 900 words, overlap 120 words, never crossing document boundaries, prefer section/page boundaries.
- Reranking: deterministic lightweight rerank using hybrid score plus exact phrase/entity boosts in v1. External cross-encoder reranking is out of scope for the first runnable local version.
- LiteParse dependency: production code uses `liteparse.LiteParse`; tests use fake parse objects to avoid depending on PDF parsing in unit tests.

---

### Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `filingrag/__init__.py`
- Create: `filingrag/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing config test**

Create `tests/test_config.py`:

```python
from pathlib import Path

from filingrag.config import Settings


def test_settings_defaults_to_workspace_paths(tmp_path: Path):
    settings = Settings(workspace=tmp_path)

    assert settings.docs_dir == tmp_path / "docs"
    assert settings.rag_dir == tmp_path / ".rag"
    assert settings.sqlite_path == tmp_path / ".rag" / "sqlite" / "filingrag.db"
    assert settings.fireworks_model == "accounts/fireworks/models/glm-5p2"
    assert settings.ollama_model == "qwen3:4b"
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
uv run pytest tests/test_config.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'filingrag'`.

- [ ] **Step 3: Add project files**

Create `pyproject.toml`:

```toml
[project]
name = "filingrag"
version = "0.1.0"
description = "Local DeepAgents RAG prototype for scalable SEC filing research."
requires-python = ">=3.11"
dependencies = [
    "deepagents[quickjs]>=0.6.12",
    "fastembed>=0.4.2",
    "langchain-core>=0.3.0",
    "langchain-fireworks>=0.3.3",
    "langchain-ollama>=0.2.0",
    "liteparse>=2.0.0",
    "numpy>=1.26.0",
    "pydantic>=2.8.0",
    "python-dotenv>=1.0.1",
    "rank-bm25>=0.2.2",
    "rich>=13.7.0",
    "typer>=0.15.1",
]

[project.optional-dependencies]
headroom = ["headroom-ai[langchain]>=0.1.0"]
dev = ["pytest>=8.3.0"]

[project.scripts]
filingrag = "filingrag.cli:app"

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "live: tests that call external LLM providers or parse real PDFs",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["filingrag"]
```

Create `.env.example`:

```bash
FIREWORKS_API_KEY=
FILINGRAG_MODEL=fireworks
FILINGRAG_FIREWORKS_MODEL=accounts/fireworks/models/glm-5p2
FILINGRAG_OLLAMA_MODEL=qwen3:4b
FILINGRAG_HEADROOM=0
```

Create `filingrag/__init__.py`:

```python
"""Local DeepAgents RAG prototype for SEC filing research."""

__version__ = "0.1.0"
```

Create `filingrag/config.py`:

```python
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    workspace: Path = Path.cwd()
    fireworks_model: str = os.getenv(
        "FILINGRAG_FIREWORKS_MODEL", "accounts/fireworks/models/glm-5p2"
    )
    ollama_model: str = os.getenv("FILINGRAG_OLLAMA_MODEL", "qwen3:4b")
    default_model: str = os.getenv("FILINGRAG_MODEL", "fireworks")
    headroom_enabled: bool = os.getenv("FILINGRAG_HEADROOM", "0") == "1"

    @property
    def docs_dir(self) -> Path:
        return self.workspace / "docs"

    @property
    def rag_dir(self) -> Path:
        return self.workspace / ".rag"

    @property
    def parsed_dir(self) -> Path:
        return self.rag_dir / "parsed"

    @property
    def chunks_dir(self) -> Path:
        return self.rag_dir / "chunks"

    @property
    def indexes_dir(self) -> Path:
        return self.rag_dir / "indexes"

    @property
    def sqlite_dir(self) -> Path:
        return self.rag_dir / "sqlite"

    @property
    def sqlite_path(self) -> Path:
        return self.sqlite_dir / "filingrag.db"

    @property
    def reports_dir(self) -> Path:
        return self.rag_dir / "reports"

    def ensure_dirs(self) -> None:
        for path in (
            self.parsed_dir,
            self.chunks_dir,
            self.indexes_dir,
            self.sqlite_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 4: Run the test to verify it passes**

Run:

```bash
uv run pytest tests/test_config.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .env.example filingrag/__init__.py filingrag/config.py tests/test_config.py
git commit -m "chore: scaffold filingrag project"
```

---

### Task 2: Data Models And LiteParse Adapter

**Files:**
- Create: `filingrag/models.py`
- Create: `filingrag/liteparse_adapter.py`
- Create: `tests/fixtures/sample_parse.py`
- Test: `tests/test_liteparse_adapter.py`

- [ ] **Step 1: Write the failing adapter test**

Create `tests/test_liteparse_adapter.py`:

```python
from pathlib import Path

from filingrag.liteparse_adapter import ParsedDocument, parse_pdf_with_liteparse


class FakeTextItem:
    text = "FORM 10-Q"
    x = 10
    y = 20
    width = 100
    height = 12


class FakePage:
    page_num = 1
    text_items = [FakeTextItem()]


class FakeResult:
    text = "# FORM 10-Q\n\nNVIDIA CORPORATION"
    pages = [FakePage()]


class FakeParser:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def parse(self, path: str):
        assert Path(path).name == "sample.pdf"
        return FakeResult()


def test_parse_pdf_with_liteparse_converts_markdown_and_pages(tmp_path: Path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF")

    parsed = parse_pdf_with_liteparse(pdf, parser_cls=FakeParser)

    assert isinstance(parsed, ParsedDocument)
    assert parsed.markdown.startswith("# FORM 10-Q")
    assert parsed.pages[0].page_num == 1
    assert parsed.pages[0].items[0].text == "FORM 10-Q"
    assert parsed.pages[0].items[0].bbox == [10.0, 20.0, 100.0, 12.0]
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
uv run pytest tests/test_liteparse_adapter.py -q
```

Expected: FAIL because `filingrag.liteparse_adapter` does not exist.

- [ ] **Step 3: Implement models and adapter**

Create `filingrag/models.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TextItem:
    text: str
    bbox: list[float]


@dataclass(frozen=True)
class ParsedPage:
    page_num: int
    text: str
    items: list[TextItem] = field(default_factory=list)


@dataclass(frozen=True)
class ParsedDocument:
    source_path: Path
    markdown: str
    pages: list[ParsedPage]


@dataclass(frozen=True)
class FilingMetadata:
    doc_id: str
    source_path: str
    company: str
    ticker: str | None
    filing_type: str
    filing_date: str | None
    period_end: str | None
    page_count: int
    content_hash: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    filing_type: str
    company: str
    ticker: str | None
    filing_date: str | None
    period_end: str | None
    section: str
    page_start: int
    page_end: int
    text: str
    bbox_refs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievalHit:
    chunk: Chunk
    dense_score: float
    lexical_score: float
    hybrid_score: float
    reason: str
```

Create `filingrag/liteparse_adapter.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from filingrag.models import ParsedDocument, ParsedPage, TextItem


def _get_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def parse_pdf_with_liteparse(
    pdf_path: Path,
    *,
    parser_cls: type | None = None,
    ocr_enabled: bool = False,
) -> ParsedDocument:
    if parser_cls is None:
        try:
            from liteparse import LiteParse
        except ImportError as exc:
            raise RuntimeError(
                "LiteParse is required for PDF ingestion. Install with `uv sync` "
                "or `pip install liteparse`."
            ) from exc
        parser_cls = LiteParse

    parser = parser_cls(
        output_format="markdown",
        image_mode="placeholder",
        extract_links=True,
        ocr_enabled=ocr_enabled,
    )
    result = parser.parse(str(pdf_path))

    pages: list[ParsedPage] = []
    for page in _get_attr(result, "pages", default=[]):
        items: list[TextItem] = []
        page_text_parts: list[str] = []
        for item in _get_attr(page, "text_items", "textItems", default=[]):
            text = str(_get_attr(item, "text", default="")).strip()
            if not text:
                continue
            bbox = [
                float(_get_attr(item, "x", default=0.0)),
                float(_get_attr(item, "y", default=0.0)),
                float(_get_attr(item, "width", default=0.0)),
                float(_get_attr(item, "height", default=0.0)),
            ]
            items.append(TextItem(text=text, bbox=bbox))
            page_text_parts.append(text)

        pages.append(
            ParsedPage(
                page_num=int(_get_attr(page, "page_num", "pageNum", default=len(pages) + 1)),
                text="\n".join(page_text_parts),
                items=items,
            )
        )

    return ParsedDocument(
        source_path=pdf_path,
        markdown=str(_get_attr(result, "text", default="")),
        pages=pages,
    )
```

- [ ] **Step 4: Run adapter tests**

Run:

```bash
uv run pytest tests/test_liteparse_adapter.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add filingrag/models.py filingrag/liteparse_adapter.py tests/test_liteparse_adapter.py
git commit -m "feat: add liteparse adapter"
```

---

### Task 3: Metadata Extraction And Chunking

**Files:**
- Create: `filingrag/metadata.py`
- Create: `filingrag/chunking.py`
- Test: `tests/test_metadata.py`
- Test: `tests/test_chunking.py`

- [ ] **Step 1: Write failing metadata and chunking tests**

Create `tests/test_metadata.py`:

```python
from pathlib import Path

from filingrag.metadata import extract_metadata
from filingrag.models import ParsedDocument, ParsedPage


def test_extract_metadata_from_sec_filing_text(tmp_path: Path):
    pdf = tmp_path / "nvidia-10q.pdf"
    pdf.write_text("fake")
    parsed = ParsedDocument(
        source_path=pdf,
        markdown=(
            "FORM 10-Q\n"
            "For the quarterly period ended April 26, 2026\n"
            "NVIDIA CORPORATION\n"
            "Trading Symbol(s)\nNVDA\n"
            "Date: May 20, 2026\n"
        ),
        pages=[ParsedPage(page_num=1, text="FORM 10-Q NVIDIA CORPORATION")],
    )

    metadata = extract_metadata(parsed)

    assert metadata.company == "NVIDIA CORPORATION"
    assert metadata.ticker == "NVDA"
    assert metadata.filing_type == "10-Q"
    assert metadata.period_end == "2026-04-26"
    assert metadata.filing_date == "2026-05-20"
    assert metadata.page_count == 1
```

Create `tests/test_chunking.py`:

```python
from filingrag.chunking import chunk_document
from filingrag.models import FilingMetadata, ParsedDocument, ParsedPage


def test_chunk_document_keeps_page_and_section_metadata():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="# FORM 8-K\n\nItem 8.01. Other Events.\n\nNVIDIA issued notes.",
        pages=[
            ParsedPage(page_num=1, text="FORM 8-K Item 8.01"),
            ParsedPage(page_num=2, text="NVIDIA issued notes."),
        ],
    )
    metadata = FilingMetadata(
        doc_id="doc1",
        source_path="docs/sample.pdf",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_type="8-K",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        page_count=2,
        content_hash="abc",
    )

    chunks = chunk_document(parsed, metadata, target_words=8, overlap_words=2)

    assert chunks
    assert chunks[0].doc_id == "doc1"
    assert chunks[0].filing_type == "8-K"
    assert "Item 8.01" in chunks[0].section
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
uv run pytest tests/test_metadata.py tests/test_chunking.py -q
```

Expected: FAIL because modules do not exist.

- [ ] **Step 3: Implement metadata and chunking**

Create `filingrag/metadata.py` with regex-based extraction for `FORM 10-Q`,
`FORM 8-K`, `NVIDIA CORPORATION`, ticker `NVDA`, filing date, period end, page
count, content hash, and stable `doc_id`.

Create `filingrag/chunking.py` with:

```python
def chunk_document(
    parsed: ParsedDocument,
    metadata: FilingMetadata,
    *,
    target_words: int = 900,
    overlap_words: int = 120,
) -> list[Chunk]:
    ...
```

Implementation requirements:

- Section detection recognizes Markdown headings and SEC item headings like
  `Item 8.01`, `Item 1A`, `Notes to Condensed Consolidated Financial Statements`.
- Chunk ids use `sha256(f"{doc_id}:{section}:{page_start}:{offset}")[:16]`.
- Chunks inherit all metadata fields.
- Page range is estimated from page text membership when Markdown does not carry
  page delimiters.

- [ ] **Step 4: Run tests**

Run:

```bash
uv run pytest tests/test_metadata.py tests/test_chunking.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add filingrag/metadata.py filingrag/chunking.py tests/test_metadata.py tests/test_chunking.py
git commit -m "feat: extract filing metadata and chunks"
```

---

### Task 4: SQLite Store

**Files:**
- Create: `filingrag/store.py`
- Test: `tests/test_store.py`

- [ ] **Step 1: Write failing store test**

Create `tests/test_store.py`:

```python
from pathlib import Path

from filingrag.models import Chunk, FilingMetadata
from filingrag.store import FilingStore


def test_store_round_trips_metadata_and_chunks(tmp_path: Path):
    store = FilingStore(tmp_path / "rag.db")
    store.initialize()

    metadata = FilingMetadata(
        doc_id="doc1",
        source_path="docs/sample.pdf",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_type="8-K",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        page_count=2,
        content_hash="abc",
    )
    chunk = Chunk(
        chunk_id="chunk1",
        doc_id="doc1",
        source_path="docs/sample.pdf",
        filing_type="8-K",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        section="Item 8.01",
        page_start=1,
        page_end=2,
        text="NVIDIA issued notes.",
        bbox_refs=[],
    )

    store.upsert_document(metadata)
    store.replace_chunks("doc1", [chunk])

    assert store.get_document("doc1") == metadata
    assert store.list_chunks()[0] == chunk
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_store.py -q
```

Expected: FAIL because `filingrag.store` does not exist.

- [ ] **Step 3: Implement SQLite persistence**

Create `filingrag/store.py` with:

- `FilingStore.initialize()`
- `FilingStore.upsert_document(metadata)`
- `FilingStore.get_document(doc_id)`
- `FilingStore.replace_chunks(doc_id, chunks)`
- `FilingStore.list_chunks(filters=None)`
- `FilingStore.get_chunks_by_ids(chunk_ids)`

Tables:

- `documents(doc_id primary key, source_path, company, ticker, filing_type, filing_date, period_end, page_count, content_hash)`
- `chunks(chunk_id primary key, doc_id, source_path, filing_type, company, ticker, filing_date, period_end, section, page_start, page_end, text, bbox_refs_json)`

- [ ] **Step 4: Run store test**

Run:

```bash
uv run pytest tests/test_store.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add filingrag/store.py tests/test_store.py
git commit -m "feat: add sqlite filing store"
```

---

### Task 5: Indexing And Hybrid Retrieval

**Files:**
- Create: `filingrag/indexing.py`
- Create: `filingrag/retrieval.py`
- Test: `tests/test_indexing_retrieval.py`

- [ ] **Step 1: Write failing retrieval test**

Create `tests/test_indexing_retrieval.py`:

```python
from pathlib import Path

from filingrag.indexing import LocalIndexes
from filingrag.models import Chunk
from filingrag.retrieval import HybridRetriever


def _chunk(chunk_id: str, text: str, filing_type: str = "8-K") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        source_path="docs/sample.pdf",
        filing_type=filing_type,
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


def test_hybrid_retrieval_returns_relevant_chunks(tmp_path: Path):
    chunks = [
        _chunk("c1", "NVIDIA completed an offering of 4.250% Notes due 2028."),
        _chunk("c2", "The quarterly report includes revenue and cost of revenue.", "10-Q"),
    ]
    indexes = LocalIndexes(tmp_path, embedder=FakeEmbedder())
    indexes.build(chunks)

    retriever = HybridRetriever(indexes)
    hits = retriever.search("What notes did NVIDIA issue?", top_k=1)

    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].hybrid_score > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_indexing_retrieval.py -q
```

Expected: FAIL because indexing modules do not exist.

- [ ] **Step 3: Implement indexes and retrieval**

Create `filingrag/indexing.py`:

- `FastEmbedder` using `fastembed.TextEmbedding`.
- `LocalIndexes.build(chunks)`.
- `LocalIndexes.load()`.
- Persist:
  - `vectors.npy`
  - `chunks.json`
  - `bm25_tokens.json`
- Tokenizer: lowercase alphanumeric tokens.

Create `filingrag/retrieval.py`:

- `HybridRetriever.search(query, filters=None, top_k=10, dense_weight=0.7)`.
- Apply metadata filters before scoring.
- Normalize dense and BM25 scores to 0..1.
- Fuse scores.
- Add phrase boost for exact query terms and ticker/company matches.

- [ ] **Step 4: Run retrieval tests**

Run:

```bash
uv run pytest tests/test_indexing_retrieval.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add filingrag/indexing.py filingrag/retrieval.py tests/test_indexing_retrieval.py
git commit -m "feat: add local hybrid retrieval"
```

---

### Task 6: Ingestion Pipeline And CLI Ingest

**Files:**
- Create: `filingrag/ingest.py`
- Create: `filingrag/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI ingest smoke test**

Create `tests/test_cli.py`:

```python
from pathlib import Path

from typer.testing import CliRunner

from filingrag.cli import app


def test_cli_help_runs():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "ask" in result.output
    assert "eval" in result.output
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_cli.py -q
```

Expected: FAIL because `filingrag.cli` does not exist.

- [ ] **Step 3: Implement ingest service and CLI skeleton**

Create `filingrag/ingest.py` with:

```python
def ingest_docs(docs_dir: Path, settings: Settings) -> IngestResult:
    settings.ensure_dirs()
    store = FilingStore(settings.sqlite_path)
    store.initialize()
    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        parsed = parse_pdf_with_liteparse(pdf_path)
        metadata = extract_metadata(parsed)
        chunks = chunk_document(parsed, metadata)
        write parsed markdown/json artifacts
        store.upsert_document(metadata)
        store.replace_chunks(metadata.doc_id, chunks)
    LocalIndexes(settings.indexes_dir).build(store.list_chunks())
    return IngestResult(document_count=..., chunk_count=...)
```

Create `filingrag/cli.py` with Typer commands:

- `ingest(path: Path = Path("docs"))`
- `ask(question: str, model: str = "fireworks", local: bool = False, headroom: bool = False, no_workflow: bool = False)`
- `eval()`

For this task, `ask` can print a clear message if indexes are missing:

```text
Indexes not found. Run: uv run python -m filingrag.cli ingest docs
```

- [ ] **Step 4: Run CLI test**

Run:

```bash
uv run pytest tests/test_cli.py -q
```

Expected: PASS.

- [ ] **Step 5: Run real ingest against local PDFs**

Run:

```bash
uv run python -m filingrag.cli ingest docs
```

Expected:

- command exits 0
- `.rag/sqlite/filingrag.db` exists
- `.rag/parsed/` contains Markdown artifacts
- `.rag/indexes/vectors.npy` exists

- [ ] **Step 6: Commit**

```bash
git add filingrag/ingest.py filingrag/cli.py tests/test_cli.py
git commit -m "feat: add ingestion cli"
```

---

### Task 7: LLM Factory, Headroom Optional Integration, And Tools

**Files:**
- Create: `filingrag/llms.py`
- Create: `filingrag/tools.py`
- Test: `tests/test_llms.py`

- [ ] **Step 1: Write failing LLM selection test**

Create `tests/test_llms.py`:

```python
from filingrag.llms import model_provider_name, should_enable_headroom


def test_model_provider_name_normalizes_local_flag():
    assert model_provider_name(local=True, requested="fireworks") == "ollama"
    assert model_provider_name(local=False, requested="ollama") == "ollama"
    assert model_provider_name(local=False, requested="fireworks") == "fireworks"


def test_should_enable_headroom_requires_flag_and_package(monkeypatch):
    monkeypatch.setattr("filingrag.llms._headroom_available", lambda: True)
    assert should_enable_headroom(True) is True
    assert should_enable_headroom(False) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_llms.py -q
```

Expected: FAIL because `filingrag.llms` does not exist.

- [ ] **Step 3: Implement LLM factory and tools**

Create `filingrag/llms.py`:

- `model_provider_name(local: bool, requested: str) -> str`
- `_headroom_available() -> bool`
- `should_enable_headroom(enabled: bool) -> bool`
- `build_chat_model(settings, provider, headroom=False)`

Provider behavior:

- Fireworks: `ChatFireworks(model=settings.fireworks_model, temperature=0)`
- Ollama: `ChatOllama(model=settings.ollama_model, temperature=0)`
- Headroom: wrap with `HeadroomChatModel` only if import succeeds.

Create `filingrag/tools.py`:

- `build_retrieval_tools(settings) -> list`
- `search_filings(query: str, filters_json: str = "{}", top_k: int = 8) -> str`
- Tool output is compact JSON with chunk ids, citations, scores, and excerpts.
- If Headroom is enabled and available, wrap verbose tools with
  `wrap_tools_with_headroom`.

- [ ] **Step 4: Run LLM tests**

Run:

```bash
uv run pytest tests/test_llms.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add filingrag/llms.py filingrag/tools.py tests/test_llms.py
git commit -m "feat: add llm factory and retrieval tools"
```

---

### Task 8: DeepAgents Orchestration

**Files:**
- Create: `filingrag/prompts.py`
- Create: `filingrag/subagents.py`
- Create: `filingrag/agent.py`
- Modify: `filingrag/cli.py`
- Test: extend `tests/test_cli.py`

- [ ] **Step 1: Add a non-live agent construction test**

Extend `tests/test_cli.py`:

```python
def test_ask_without_index_explains_ingest_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["ask", "What did NVIDIA issue?", "--model", "ollama"])
    assert result.exit_code == 0
    assert "Run" in result.output
    assert "ingest" in result.output
```

- [ ] **Step 2: Run test to verify current behavior**

Run:

```bash
uv run pytest tests/test_cli.py -q
```

Expected: PASS if Task 6 already added the missing-index guard; otherwise FAIL
and then add the guard before continuing.

- [ ] **Step 3: Implement prompts, subagents, and agent builder**

Create `filingrag/prompts.py`:

- `TOP_LEVEL_SYSTEM_PROMPT`
- `FILING_RETRIEVER_PROMPT`
- `TABLE_FACTS_PROMPT`
- `EVIDENCE_REFLECTOR_PROMPT`
- `DEFAULT_QUERY_TEMPLATE`

Create `filingrag/subagents.py`:

- `FILING_RETRIEVER_SUBAGENT`
- `TABLE_FACTS_SUBAGENT`
- `EVIDENCE_REFLECTOR_SUBAGENT`
- `FILING_COMPARISON_SUBAGENT`

Create `filingrag/agent.py`:

- `build_agent(settings, provider, headroom=False, workflow=True)`
- Use `create_deep_agent`.
- Add retrieval tools from `filingrag.tools`.
- Add subagents from `filingrag.subagents`.
- Attach `CodeInterpreterMiddleware()` when `workflow=True`.
- Use a filesystem backend rooted at the workspace with read access to `.rag`
  artifacts and `docs`.

Modify `filingrag/cli.py ask`:

- Load settings.
- If indexes missing, print ingest guidance.
- Build the agent.
- Invoke with `{"messages": [{"role": "user", "content": question}]}`
- Print final message content.
- Write a report to `.rag/reports/<timestamp>-ask.md`.

- [ ] **Step 4: Run tests**

Run:

```bash
uv run pytest tests/test_cli.py tests/test_llms.py -q
```

Expected: PASS.

- [ ] **Step 5: Run local ask with Ollama after ingest**

Prerequisite:

```bash
ollama pull qwen3:4b
uv run python -m filingrag.cli ingest docs
```

Run:

```bash
uv run python -m filingrag.cli ask --local "What debt securities did NVIDIA issue in June 2026?"
```

Expected: answer cites the NVIDIA 8-K and names the note maturities or principal amounts.

- [ ] **Step 6: Commit**

```bash
git add filingrag/prompts.py filingrag/subagents.py filingrag/agent.py filingrag/cli.py tests/test_cli.py
git commit -m "feat: add deepagents filing researcher"
```

---

### Task 9: Evaluation Harness

**Files:**
- Create: `filingrag/evals.py`
- Modify: `filingrag/cli.py`
- Test: `tests/test_evals.py`

- [ ] **Step 1: Write failing eval scoring test**

Create `tests/test_evals.py`:

```python
from filingrag.evals import score_answer


def test_score_answer_checks_required_terms_and_citations():
    result = score_answer(
        answer="NVIDIA issued 4.250% Notes due 2028. Citation: NVIDIA 8-K page 2.",
        required_terms=["4.250% Notes", "2028"],
        citation_terms=["8-K", "page"],
    )

    assert result.correct is True
    assert result.cited is True
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_evals.py -q
```

Expected: FAIL because `filingrag.evals` does not exist.

- [ ] **Step 3: Implement eval harness**

Create `filingrag/evals.py`:

- `EvalQuestion`
- `EvalScore`
- `DEFAULT_EVALS`
- `score_answer(answer, required_terms, citation_terms)`
- `run_deterministic_evals(settings, provider="ollama")`

Default questions:

- NVIDIA revenue for quarter ended April 26, 2026.
- Aggregate principal amount of notes completed June 18, 2026.
- Debt maturities included in the 2026 offering.
- Net income for quarter ended April 26, 2026.
- Share repurchase activity in the 10-Q.

Modify `filingrag/cli.py eval`:

- Ensure indexes exist.
- Run evals.
- Print a table with correctness, citation, latency, and report path.

- [ ] **Step 4: Run eval tests**

Run:

```bash
uv run pytest tests/test_evals.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add filingrag/evals.py filingrag/cli.py tests/test_evals.py
git commit -m "feat: add deterministic eval harness"
```

---

### Task 10: Documentation And Verification

**Files:**
- Create: `README.md`
- Modify: `.gitignore`
- Modify: `docs/superpowers/specs/2026-07-04-scalable-rag-deepagents-local-design.md` only if implementation decisions changed materially.

- [ ] **Step 1: Add `.gitignore`**

Create `.gitignore`:

```gitignore
.env
.venv/
.rag/
__pycache__/
.pytest_cache/
*.pyc
```

- [ ] **Step 2: Write README**

Create `README.md` with:

- project goal
- setup
- Fireworks GLM-5.2 usage
- Ollama `qwen3:4b` fallback
- LiteParse parser note
- Headroom optional usage
- commands for ingest, ask, eval
- production-scale mapping table
- known limitations

- [ ] **Step 3: Run full unit tests**

Run:

```bash
uv run pytest -q
```

Expected: PASS.

- [ ] **Step 4: Run real local smoke**

Run:

```bash
uv run python -m filingrag.cli ingest docs
uv run python -m filingrag.cli ask --local "What was NVIDIA's revenue in the quarter ended April 26, 2026?"
```

Expected:

- Ingest completes and reports 2 documents.
- Ask returns a cited answer from the 10-Q.

- [ ] **Step 5: Commit**

```bash
git add .gitignore README.md docs/superpowers/plans/2026-07-04-scalable-rag-deepagents-local-implementation.md
git commit -m "docs: add implementation plan and usage notes"
```

---

## Self-Review

### Spec Coverage

- LiteParse 2 parser: Task 2 and Task 6.
- GLM-5.2 Fireworks primary LLM: Task 1 and Task 7.
- Ollama `qwen3:4b` fallback: Task 1, Task 7, Task 8.
- DeepAgents orchestration: Task 8.
- RLM-style dynamic subagents: Task 8.
- Headroom optional compression: Task 7.
- Local stores and retrieval: Tasks 4 and 5.
- CLI runnable example: Tasks 6, 8, and 9.
- Evaluation: Task 9.
- Production-scale notes: Task 10 README and existing design spec.

### Placeholder Scan

No unresolved placeholders are intentionally left in this plan. The implementation
steps specify concrete files, functions, commands, and expected outcomes.

### Type Consistency

Core shared types are defined in Task 2 and used consistently:

- `ParsedDocument`
- `ParsedPage`
- `TextItem`
- `FilingMetadata`
- `Chunk`
- `RetrievalHit`

Service names are consistent:

- `FilingStore`
- `LocalIndexes`
- `HybridRetriever`
- `build_chat_model`
- `build_agent`

