from __future__ import annotations

import json
import shutil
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
    index_factory: Callable[[Path], LocalIndexes] = LocalIndexes,
) -> IngestResult:
    settings.ensure_dirs()

    tmp_parsed_dir = settings.rag_dir / ".tmp-parsed"
    tmp_indexes_dir = settings.rag_dir / ".tmp-indexes"
    tmp_sqlite_dir = settings.rag_dir / ".tmp-sqlite"
    tmp_dirs = (tmp_parsed_dir, tmp_indexes_dir, tmp_sqlite_dir)
    for tmp_dir in tmp_dirs:
        _remove_dir(tmp_dir)

    tmp_parsed_dir.mkdir(parents=True, exist_ok=True)
    tmp_sqlite_path = tmp_sqlite_dir / "filingrag.db"
    store = FilingStore(tmp_sqlite_path)
    store.initialize()

    document_count = 0
    chunk_count = 0
    try:
        for pdf_path in sorted(Path(docs_dir).glob("*.pdf")):
            parsed = parser(pdf_path)
            metadata = extract_metadata(parsed)
            chunks = chunk_document(parsed, metadata)

            _write_parsed_artifacts(tmp_parsed_dir, metadata.doc_id, parsed)
            store.upsert_document(metadata)
            store.replace_chunks(metadata.doc_id, chunks)

            document_count += 1
            chunk_count += len(chunks)

        previous_indexes = _load_previous_indexes(settings, index_factory)
        local_indexes = index_factory(tmp_indexes_dir)
        local_indexes.build(store.list_chunks(), previous=previous_indexes)
        _replace_final_dirs(
            staged_dirs={
                settings.parsed_dir: tmp_parsed_dir,
                settings.indexes_dir: tmp_indexes_dir,
                settings.sqlite_dir: tmp_sqlite_dir,
            }
        )
        return IngestResult(document_count=document_count, chunk_count=chunk_count)
    finally:
        for tmp_dir in tmp_dirs:
            _remove_dir(tmp_dir)


def _load_previous_indexes(
    settings: Settings, index_factory: Callable[[Path], LocalIndexes]
) -> LocalIndexes | None:
    previous = index_factory(settings.indexes_dir)
    if not (previous.vectors_path.exists() and previous.chunks_path.exists()):
        return None
    try:
        previous.load()
    except (OSError, ValueError):
        return None
    return previous


def _write_parsed_artifacts(parsed_dir: Path, doc_id: str, parsed: ParsedDocument) -> None:
    parsed_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(parsed_dir / f"{doc_id}.md", parsed.markdown)
    _atomic_write_text(
        parsed_dir / f"{doc_id}.json",
        json.dumps(_parsed_document_json(parsed), separators=(",", ":")),
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _replace_final_dirs(staged_dirs: dict[Path, Path]) -> None:
    missing_staged_dirs = [
        staged_dir for staged_dir in staged_dirs.values() if not staged_dir.is_dir()
    ]
    if missing_staged_dirs:
        missing = ", ".join(str(path) for path in missing_staged_dirs)
        raise FileNotFoundError(f"Missing staged ingest directories: {missing}")

    for final_dir in staged_dirs:
        _remove_dir(final_dir)
    for final_dir, staged_dir in staged_dirs.items():
        staged_dir.replace(final_dir)


def _remove_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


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
