from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from filingrag.chunking import chunk_document
from filingrag.config import Settings
from filingrag.indexing import LocalIndexes
from filingrag.liteparse_adapter import parse_pdf_with_liteparse
from filingrag.metadata import extract_metadata
from filingrag.models import ParsedDocument, ParsedPage, TextItem
from filingrag.store import FilingStore


@dataclass(frozen=True)
class IngestResult:
    document_count: int
    chunk_count: int


def ingest_docs(
    docs_dir: Path,
    settings: Settings,
    *,
    parser: Callable[[Path], ParsedDocument] = parse_pdf_with_liteparse,
    indexes: LocalIndexes | None = None,
) -> IngestResult:
    settings.ensure_dirs()

    store = FilingStore(settings.sqlite_path)
    store.initialize()

    document_count = 0
    chunk_count = 0
    for pdf_path in sorted(Path(docs_dir).glob("*.pdf")):
        parsed = parser(pdf_path)
        metadata = extract_metadata(parsed)
        chunks = chunk_document(parsed, metadata)

        _write_parsed_artifacts(settings.parsed_dir, metadata.doc_id, parsed)
        store.upsert_document(metadata)
        store.replace_chunks(metadata.doc_id, chunks)

        document_count += 1
        chunk_count += len(chunks)

    local_indexes = indexes or LocalIndexes(settings.indexes_dir)
    local_indexes.build(store.list_chunks())
    return IngestResult(document_count=document_count, chunk_count=chunk_count)


def _write_parsed_artifacts(parsed_dir: Path, doc_id: str, parsed: ParsedDocument) -> None:
    parsed_dir.mkdir(parents=True, exist_ok=True)
    (parsed_dir / f"{doc_id}.md").write_text(parsed.markdown, encoding="utf-8")
    (parsed_dir / f"{doc_id}.json").write_text(
        json.dumps(_parsed_document_json(parsed), separators=(",", ":")),
        encoding="utf-8",
    )


def _parsed_document_json(parsed: ParsedDocument) -> dict:
    return {
        "source_path": str(parsed.source_path),
        "markdown": parsed.markdown,
        "pages": [_page_json(page) for page in parsed.pages],
    }


def _page_json(page: ParsedPage) -> dict:
    return {
        "page_num": page.page_num,
        "text": page.text,
        "items": [_item_json(item) for item in page.items],
    }


def _item_json(item: TextItem) -> dict:
    return {
        "text": item.text,
        "bbox": list(item.bbox),
    }
