# FilingRAG

A local-first, DeepAgents-based RAG prototype for scalable SEC filing research (10-Q, 8-K). It parses filing PDFs, builds hybrid (dense + lexical) local indexes, and answers questions through a multi-agent research pipeline with citation-first, evidence-grounded answers.

## How it works

FilingRAG has two phases: **ingest** (offline, builds local indexes from PDFs) and **ask** (runs a DeepAgents agent that retrieves evidence and answers questions).

```
docs/*.pdf
    │
    ▼
┌─────────────────────┐
│ liteparse_adapter.py │  parse PDF -> ParsedDocument (markdown + per-page text/bbox items)
└─────────┬────────────┘
          ▼
┌─────────────────────┐
│    metadata.py       │  extract FilingMetadata (company, ticker, filing type, dates, doc_id)
└─────────┬────────────┘
          ▼
┌─────────────────────┐
│    chunking.py       │  section-aware chunking (Item N / headings), ~900 words, 120 overlap
└─────────┬────────────┘        each Chunk maps back to its page range
          ▼
┌──────────────┬──────────────────┐
│  store.py    │   indexing.py    │  FilingStore (SQLite: documents + chunks)
│  (SQLite)    │ (FastEmbed dense │  LocalIndexes (vectors.npy, chunks.json, bm25_tokens.json)
│              │  vectors + BM25) │
└──────────────┴──────────────────┘
          │
    ingest.py orchestrates the above, writing to a temp dir and
    atomically swapping into .rag/{parsed,indexes,sqlite}/
```

At **ask** time:

```
question
    │
    ▼
filingrag.cli ask ──► llms.build_chat_model (Fireworks or Ollama, optional Headroom wrap)
    │
    ▼
filingrag.agent.build_agent ──► deepagents.create_deep_agent
    │  ├─ tools:     search_filings (tools.py -> HybridRetriever over LocalIndexes)
    │  ├─ subagents: filing_retriever, table_facts, evidence_reflector, filing_comparison
    │  ├─ middleware: CodeInterpreterMiddleware (quickjs), unless --no-workflow
    │  └─ backend:   FilesystemBackend (virtual, rooted at workspace), if available
    │
    ▼
agent.invoke({"messages": [...]}) ──► answer text, printed and written to
                                       .rag/reports/<timestamp>-ask.md
```

### Key modules

| Module | Responsibility |
|---|---|
| `filingrag/config.py` | `Settings` dataclass: workspace paths (`.rag/parsed`, `.rag/chunks`, `.rag/indexes`, `.rag/sqlite`, `.rag/reports`), model/provider defaults from env vars |
| `filingrag/models.py` | Frozen dataclasses: `TextItem`, `ParsedPage`, `ParsedDocument`, `FilingMetadata`, `Chunk`, `RetrievalHit` |
| `filingrag/liteparse_adapter.py` | Wraps `liteparse.LiteParse` to produce a `ParsedDocument` (markdown + per-page text items with bounding boxes) |
| `filingrag/metadata.py` | Regex-based extraction of filing type (10-Q/8-K), company, ticker, filing/period dates, content hash, `doc_id` |
| `filingrag/chunking.py` | Splits markdown into sections by heading/`Item N` markers, then into overlapping word-bounded chunks; estimates page ranges per chunk |
| `filingrag/store.py` | `FilingStore`: SQLite persistence for `documents` and `chunks` tables |
| `filingrag/indexing.py` | `LocalIndexes`: builds/loads dense vectors (FastEmbed, L2-normalized) + BM25 tokens + chunk JSON to disk |
| `filingrag/retrieval.py` | `HybridRetriever`: combines normalized dense cosine similarity and BM25 lexical score (default 0.7/0.3 weighting) with metadata filters and small ticker/company boosts |
| `filingrag/ingest.py` | Orchestrates parse → metadata → chunk → store → index, staging in a temp dir and atomically replacing `.rag/{parsed,indexes,sqlite}` |
| `filingrag/tools.py` | Exposes `search_filings` as a LangChain `StructuredTool` calling `HybridRetriever`; optional Headroom tool-wrapping |
| `filingrag/llms.py` | Builds the chat model for `fireworks` (default) or `ollama` (`--local`) providers, with optional Headroom middleware wrapping |
| `filingrag/prompts.py` | System prompts: top-level agent prompt plus subagent prompts (retriever, table-facts, evidence-reflector) — all enforce citation-first, evidence-grounded answers |
| `filingrag/subagents.py` | DeepAgents subagent specs: `filing_retriever`, `table_facts`, `evidence_reflector`, `filing_comparison` |
| `filingrag/agent.py` | `build_agent`: assembles the DeepAgents agent (model, tools, subagents, system prompt, optional code-interpreter middleware, optional filesystem backend) |
| `filingrag/cli.py` | Typer CLI: `ingest`, `ask`, `eval` (stub) |

### Design principles

- **Evidence-first answers.** All prompts instruct the agent to answer only from indexed filing evidence, cite chunk/section/page for every material claim, and explicitly flag missing or conflicting evidence rather than filling gaps from model memory.
- **Narrow-then-broad retrieval.** The agent is directed to filter by company/ticker/filing type/date/section before falling back to broad hybrid search, keeping context small and answers traceable.
- **Multi-agent fan-out.** Dedicated subagents separate concerns: `filing_retriever` (targeted search), `table_facts` (numeric/table extraction), `filing_comparison` (cross-filing comparison), and `evidence_reflector` (citation/coverage QA on the draft answer).
- **Hybrid retrieval.** Dense embeddings (FastEmbed) and BM25 lexical scoring are blended (not either/or), with small metadata-match boosts, so both semantic and exact-term queries work well against short filing excerpts.
- **Local-first, swappable models.** All indexes are local files (SQLite + `.npy`/`.json`); the LLM layer is pluggable (Fireworks cloud model or local Ollama model), so the retrieval pipeline works independently of which model answers.
- **Atomic, idempotent ingest.** `ingest_docs` builds everything in a scratch directory and only replaces the live `.rag/parsed`, `.rag/indexes`, and `.rag/sqlite` directories after a full successful build, so a failed or partial ingest never corrupts the existing index.
- **Optional integrations degrade gracefully.** Headroom (tool/context optimization) and the DeepAgents filesystem backend / code-interpreter middleware are all opportunistic — if not installed or incompatible, the code falls back to the base behavior instead of failing.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A Fireworks AI API key (default provider), and/or a local [Ollama](https://ollama.com/) install for `--local` mode

## Setup

```bash
# Install dependencies (uses uv and pyproject.toml / uv.lock)
uv sync

# Configure environment
cp .env.example .env
```

Edit `.env`:

```dotenv
FIREWORKS_API_KEY=your-key-here
FILINGRAG_MODEL=fireworks                                   # or "ollama"
FILINGRAG_FIREWORKS_MODEL=accounts/fireworks/models/glm-5p2  # override Fireworks model
FILINGRAG_OLLAMA_MODEL=qwen3:4b                              # override local Ollama model
FILINGRAG_HEADROOM=0                                         # set 1 to enable Headroom, if installed
```

For local models, install Ollama and pull the model:

```bash
ollama pull qwen3:4b
```

To enable the optional Headroom tool/context-optimization integration:

```bash
uv sync --extra headroom
```

## Running the app

1. **Place filing PDFs** (10-Q, 8-K) in `docs/` (default location).

2. **Ingest** — parse PDFs and build local indexes:

   ```bash
   uv run filingrag ingest docs
   # or
   uv run python -m filingrag.cli ingest docs
   ```

   This populates `.rag/parsed/`, `.rag/chunks/` (via SQLite in `.rag/sqlite/`), and `.rag/indexes/` (vectors, BM25 tokens, chunk metadata).

3. **Ask** — query the ingested filings:

   ```bash
   uv run filingrag ask "What was total revenue for the reported quarter?"
   ```

   Options:

   | Flag | Default | Description |
   |---|---|---|
   | `--model` | `fireworks` | Model provider (`fireworks` or `ollama`) |
   | `--local` | off | Shortcut for `--model ollama` |
   | `--headroom` | off | Enable Headroom-wrapped model/tools if the package is installed |
   | `--no-workflow` | off | Disable the code-interpreter (quickjs) middleware |

   The answer is printed to the console and saved as a Markdown report under `.rag/reports/<timestamp>-ask.md`.

4. **Eval** (stub):

   ```bash
   uv run filingrag eval
   ```

## Development

```bash
# Run tests (skips tests marked "live", which hit real LLM providers or parse real PDFs)
uv run pytest

# Include live tests
uv run pytest -m live
```

Project layout:

```
filingrag/       # library + CLI source
tests/           # unit tests (mirrors filingrag/ modules)
docs/            # input filing PDFs for ingest
.rag/            # generated: parsed docs, SQLite store, local indexes, ask reports
```
