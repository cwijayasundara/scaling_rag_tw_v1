# Scalable RAG Local DeepAgents Design

Date: 2026-07-04

## Goal

Build a local runnable example that replicates the Thoughtworks/Bayer PRINCE
pattern for scalable, reliable RAG, adapted to the SEC filing PDFs in `docs/`.
The prototype should run over the local example corpus now, while keeping clear
production-scale boundaries for millions of similar documents and few-second
answers.

The local domain is a financial filings research assistant. The example corpus
currently contains NVIDIA SEC filings:

- `docs/927dc2d6-a76c-4006-9f34-8769b2c665fb.pdf`: Form 10-Q, 45 pages.
- `docs/d2d57522-ae58-4a1d-a655-8551916c18e1.pdf`: Form 8-K, 146 pages.

## Source Pattern

The design follows the PRINCE architecture described in Martin Fowler and
Thoughtworks' Bayer case study:

- Search -> Ask -> Do product evolution.
- Agentic RAG instead of a single prompt.
- Intent clarification before retrieval.
- A planning step that decides tools and retrieval strategy.
- Researcher agents for unstructured RAG and structured facts.
- Reflection over evidence sufficiency before writing.
- Writer stage that synthesizes answers with citations.
- Persisted state, retries, fallbacks, observability, and evaluation.
- Strong context discipline: each stage receives only the context it needs.

For the local prototype, DeepAgents replaces direct LangGraph authoring as the
agent harness. DeepAgents still provides the needed planning, subagents,
filesystem, context management, streaming, and durable-agent shape.

## Approved Technical Choices

### PDF Parser

Use LiteParse 2 for document parsing.

LiteParse will be used in two modes:

- Markdown output for chunking and LLM-ready context.
- JSON output with page text items and bounding boxes for citations,
  page-aware retrieval, and future visual citation support.

OCR is disabled by default for the current SEC PDFs and enabled only when text
yield is low or document complexity checks indicate scanned content.

### LLMs

Primary model:

- Fireworks GLM-5.2 via `langchain-fireworks`.
- Default model id: `accounts/fireworks/models/glm-5p2`.
- Used for the top-level DeepAgents planner, writer, and complex reflection.

Local fallback:

- Ollama `qwen3:4b`.
- Used when no Fireworks key is configured, or for local-only demos.
- Good fit for query classification, metadata filter extraction, summarization,
  and simple cited answers.

Optional local visual/multimodal fallback:

- Ollama `gemma3:4b`.
- Useful later if visual citation pages or screenshots become part of the demo.

### Agent Harness

Use DeepAgents with the RLM-style dynamic subagent pattern from
`cwijayasundara/rlm_deepagents_v1`.

The top-level agent uses `CodeInterpreterMiddleware` so it can write small
orchestration programs that fan out subagent calls concurrently and reduce the
results. This is the local equivalent of running distributed retrieval,
evidence checking, and document analysis across a large corpus.

### Token Reduction

Use Headroom as the context compression layer.

The prototype should support these integration points:

- `HeadroomChatModel` around LangChain chat models where compatible.
- `HeadroomDocumentCompressor` after high-recall retrieval.
- `wrap_tools_with_headroom` for verbose retrieval and parser tool outputs.
- Optional Headroom proxy mode for OpenAI-compatible provider calls.

Headroom should be optional at runtime. The app must still run without it, but
when installed and enabled it should report token savings or compression stats.

## Local Architecture

### Modules

The implementation should use a Python package structure similar to:

```text
filingrag/
  cli.py
  config.py
  ingest.py
  liteparse_adapter.py
  chunking.py
  metadata.py
  indexing.py
  retrieval.py
  agent.py
  subagents.py
  prompts.py
  citations.py
  evals.py
  report.py
```

Generated artifacts should live under:

```text
.rag/
  parsed/
  chunks/
  indexes/
  sqlite/
  reports/
```

### CLI

The minimum local commands:

```bash
uv run python -m filingrag.cli ingest docs
uv run python -m filingrag.cli ask "What debt securities did NVIDIA issue in June 2026?"
uv run python -m filingrag.cli ask --local "What was NVIDIA's revenue in the quarter ended April 26, 2026?"
uv run python -m filingrag.cli eval
```

CLI flags:

- `--model fireworks|ollama`
- `--ollama-model qwen3:4b`
- `--fireworks-model accounts/fireworks/models/glm-5p2`
- `--headroom`
- `--no-workflow` to disable dynamic subagent orchestration for comparison
- `--top-k`
- `--rerank-k`

### Ingestion Flow

1. Discover PDFs under `docs/`.
2. Compute stable document ids from filename and content hash.
3. Parse each PDF with LiteParse Markdown output.
4. Parse each PDF with LiteParse JSON output for pages, text items, and
   bounding boxes.
5. Extract SEC metadata:
   - company name
   - ticker
   - filing type
   - filing date
   - period end date
   - accession-like identifier when available
   - page count
6. Split into section-aware chunks:
   - SEC item headings
   - exhibits
   - notes to financial statements
   - tables
   - page boundaries
7. Store chunk records with:
   - `chunk_id`
   - `doc_id`
   - `source_path`
   - `filing_type`
   - `company`
   - `ticker`
   - `filing_date`
   - `period_end`
   - `section`
   - `page_start`
   - `page_end`
   - `bbox_refs`
   - `text`
8. Embed chunks.
9. Build local dense and lexical indexes.
10. Store metadata and extracted facts in SQLite.

### Local Stores

Use local stores that map cleanly to production systems:

| Local | Purpose | Production equivalent |
| --- | --- | --- |
| `.rag/parsed/*.md` | LiteParse Markdown | S3/object storage parsed layer |
| `.rag/parsed/*.json` | page text + bounding boxes | S3/object storage structured parse |
| SQLite | document metadata and extracted facts | Postgres, Athena, Snowflake |
| FAISS or Chroma | dense vector index | OpenSearch, Milvus, Qdrant, Vespa |
| SQLite FTS5 or BM25 | lexical index | OpenSearch BM25 |
| `.rag/reports/` | query/eval reports | observability and audit store |

### Retrieval Flow

The query-time flow should be:

1. Classify intent:
   - factual lookup
   - table/financial metric question
   - filing comparison
   - risk/regulatory question
   - summarization
   - broad research
2. Extract filters:
   - company/ticker
   - filing type
   - filing date or period
   - SEC item
   - exhibit
   - page range
   - named entities and financial metrics
3. Expand query terms when useful.
4. Run dense retrieval over candidate chunks.
5. Run lexical retrieval over candidate chunks.
6. Fuse results with weighted hybrid scoring.
7. Rerank top candidates.
8. Compress candidates with Headroom if enabled.
9. Reflect on evidence sufficiency.
10. Generate a cited answer.

The retrieval layer should be deterministic and callable as a normal Python
tool. The agent should orchestrate retrieval strategy, not hide all retrieval
logic inside prompts.

## DeepAgents Design

### Top-Level Agent

Name: `filing-researcher`

Responsibilities:

- Interpret user intent.
- Decide which retrieval and fact tools to call.
- Use dynamic subagents for fan-out over many filings or sections.
- Ask for clarification when the query is ambiguous.
- Aggregate evidence.
- Route to the writer after reflection passes.

The top-level prompt should explicitly require:

- cite every material claim
- do not answer from model memory when filings are available
- prefer extracted facts/tables for numeric financial answers
- say when evidence is missing or conflicting
- keep context narrow by using filters before broad retrieval

### Subagents

`filing-retriever`

- Given a focused retrieval task and filters, returns top evidence chunks.
- Reports chunk ids, pages, sections, scores, and short rationale.

`table-facts-researcher`

- Handles financial table and metric questions.
- Uses SQLite facts when available and falls back to chunks.
- Returns normalized numeric facts with source chunks/pages.

`evidence-reflector`

- Checks whether retrieved evidence supports the requested answer.
- Flags missing coverage, contradictions, weak citations, or over-broad context.
- Can request more retrieval with narrower terms.

`filing-comparison-researcher`

- Handles questions requiring multiple documents, periods, or sections.
- Uses dynamic subagent fan-out when comparing across filings.

`writer`

- Produces the final answer in concise markdown.
- Includes citations with document, filing type, section, and page.

### Dynamic Subagent Pattern

For multi-document or broad questions, the top-level agent should use the same
pattern as `rlm_deepagents_v1`:

1. Enumerate relevant documents or sections.
2. Write JavaScript in the QuickJS interpreter.
3. Dispatch subagent tasks concurrently with `Promise.all`.
4. Collect structured subagent outputs.
5. Reduce findings into a compact evidence table.
6. Produce the final answer only after reflection.

This demonstrates how the design scales from two PDFs to millions of documents:
large work is partitioned into independent evidence tasks, then reduced.

## Citation Design

Every chunk must carry enough provenance for citations:

```text
NVIDIA 8-K, filed 2026-06-18, Item 8.01, page 2
NVIDIA 10-Q, quarter ended 2026-04-26, Financial Statements, page 3
```

If LiteParse bounding boxes are available, citations should also keep internal
references to line or bounding-box ids. The first local UI may show text
citations only. Visual citations can be added later by rendering a page image
and highlighting bounding boxes.

## Error Handling

Local ingestion should be resumable:

- Skip unchanged PDFs based on content hash.
- Rebuild only affected chunks and indexes.
- Store parse errors per document.
- Preserve raw parse output for debugging.

Query-time error handling:

- If the primary model fails, fall back to Ollama when configured.
- If dense index is missing, fall back to lexical retrieval.
- If Headroom is unavailable, run without compression.
- If evidence is insufficient, return a clear insufficient-evidence answer
  rather than guessing.

## Evaluation

Create a small local eval set focused on the two SEC filings. Example questions:

- What was NVIDIA's revenue for the quarter ended April 26, 2026?
- What aggregate principal amount of notes did NVIDIA complete on June 18,
  2026?
- Which debt maturities were included in the 2026 offering?
- What was NVIDIA's net income in the quarter ended April 26, 2026?
- What share repurchase activity is described in the 10-Q?

Metrics:

- retrieval hit rate
- context precision
- citation correctness
- answer correctness
- faithfulness
- latency p50/p95
- token usage with and without Headroom

Use RAGAS-style metrics where practical, but keep deterministic tests for known
facts so the local example can run without judge-model cost.

## Production-Scale Architecture Notes

For millions of PDFs, the same boundaries become:

### Ingestion

- Object storage for raw PDFs.
- Queue-driven parsing workers.
- LiteParse workers for digital PDFs.
- OCR worker pool for scanned or low-yield documents.
- Content-hash based idempotency.
- Delta indexing for new and amended filings.

### Storage

- Raw PDFs in S3 or equivalent object storage.
- Parsed Markdown/JSON in a data lake.
- Structured metadata in Postgres, Athena, Snowflake, or a lakehouse table.
- Dense and lexical indexes in OpenSearch, Milvus, Qdrant, Vespa, or a similar
  distributed retrieval system.
- Separate hot and cold indexes by company, date, filing type, and tenant.

### Retrieval

- Always apply metadata filters before vector search when possible.
- Partition by tenant, document class, year, and company.
- Use ANN indexes such as HNSW or IVF/PQ depending on latency and memory budget.
- Use hybrid dense + BM25 retrieval.
- Rerank only a bounded candidate set.
- Cache query embeddings, frequent retrievals, summaries, and final answers when
  policy allows.
- Precompute filing summaries and structured facts for common queries.

### Agent Runtime

- DeepAgents remains the harness for high-level orchestration.
- Domain subagents split by filing type, financial tables, risk factors,
  exhibits, contracts, and cross-period comparisons.
- Dynamic subagents map naturally to distributed fan-out over shards, companies,
  or document sets.
- Persist run state for retries and human review.

### Latency Budget

Target few-second interactive answers:

- intent/filter extraction: 100-500 ms with a small model
- hybrid retrieval: 100-500 ms after metadata narrowing
- reranking: 200-800 ms for bounded candidates
- reflection: optional for simple lookups, required for complex answers
- final answer: model-dependent, usually the dominant cost

For broad questions, return an initial answer quickly and offer a deeper async
research run.

### Observability

Track:

- parse success/failure
- chunk counts and token distributions
- index freshness
- retrieval latency
- retrieval recall on eval sets
- answer latency
- model/provider fallback rate
- Headroom compression savings
- citation errors
- hallucination and unsupported-claim rates

LangSmith, Langfuse, OpenTelemetry, or equivalent traces should capture the
agent plan, tool calls, retrieved chunks, reflection decisions, and final answer.

## Out of Scope For First Local Version

- Full browser UI.
- Multi-tenant auth.
- Production OpenSearch deployment.
- Human review workflow.
- Visual page highlighting UI.
- Large-scale distributed ingestion.
- Fine-tuned extraction models.

## Acceptance Criteria

The first local runnable version is successful when:

1. `uv run python -m filingrag.cli ingest docs` parses both PDFs with LiteParse.
2. The app creates local parsed artifacts, chunks, metadata, and indexes.
3. `ask` answers factual questions from the two filings with citations.
4. The DeepAgents workflow can run with Fireworks GLM-5.2.
5. The app can fall back to Ollama `qwen3:4b` for local-only operation.
6. The dynamic-subagent mode can be toggled against a no-workflow baseline.
7. Headroom can be enabled without making the app dependent on it.
8. The eval command reports correctness, citation, latency, and token metrics.
9. The README explains how each local component maps to production scale.

## Open Implementation Decisions

These can be resolved during the implementation plan:

- Whether to use FAISS or Chroma for the first dense index.
- Whether lexical retrieval uses SQLite FTS5 or a Python BM25 package.
- Whether embeddings are local by default or provider-backed.
- Whether the first API surface is CLI-only or CLI plus FastAPI.
- How much of the writer should be a subagent versus final top-level behavior.

