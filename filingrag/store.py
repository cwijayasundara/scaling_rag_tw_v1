from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from filingrag.models import Chunk, FilingMetadata


class FilingStore:
    def __init__(self, sqlite_path: Path) -> None:
        self.sqlite_path = Path(sqlite_path)

    def initialize(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    company TEXT NOT NULL,
                    ticker TEXT,
                    filing_type TEXT NOT NULL,
                    filing_date TEXT,
                    period_end TEXT,
                    page_count INTEGER NOT NULL,
                    content_hash TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    filing_type TEXT NOT NULL,
                    company TEXT NOT NULL,
                    ticker TEXT,
                    filing_date TEXT,
                    period_end TEXT,
                    section TEXT NOT NULL,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    bbox_refs_json TEXT NOT NULL
                )
                """
            )

    def upsert_document(self, metadata: FilingMetadata) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_path, company, ticker, filing_type,
                    filing_date, period_end, page_count, content_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    company = excluded.company,
                    ticker = excluded.ticker,
                    filing_type = excluded.filing_type,
                    filing_date = excluded.filing_date,
                    period_end = excluded.period_end,
                    page_count = excluded.page_count,
                    content_hash = excluded.content_hash
                """,
                self._document_values(metadata),
            )

    def get_document(self, doc_id: str) -> FilingMetadata | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT doc_id, source_path, company, ticker, filing_type,
                       filing_date, period_end, page_count, content_hash
                FROM documents
                WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_document(row)

    def replace_chunks(self, doc_id: str, chunks: list[Chunk]) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, source_path, filing_type, company, ticker,
                    filing_date, period_end, section, page_start, page_end,
                    text, bbox_refs_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [self._chunk_values(chunk) for chunk in chunks],
            )

    def list_chunks(self, filters: dict | None = None) -> list[Chunk]:
        allowed_filters = {"doc_id", "filing_type", "ticker", "company", "section"}
        clauses: list[str] = []
        params: list[Any] = []
        for key, value in (filters or {}).items():
            if key not in allowed_filters:
                raise ValueError(f"Unsupported chunk filter: {key}")
            if value is None:
                clauses.append(f"{key} IS NULL")
            else:
                clauses.append(f"{key} = ?")
                params.append(value)

        sql = (
            """
            SELECT chunk_id, doc_id, source_path, filing_type, company, ticker,
                   filing_date, period_end, section, page_start, page_end,
                   text, bbox_refs_json
            FROM chunks
            """
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY rowid"

        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []

        placeholders = ", ".join("?" for _ in chunk_ids)
        sql = (
            """
            SELECT chunk_id, doc_id, source_path, filing_type, company, ticker,
                   filing_date, period_end, section, page_start, page_end,
                   text, bbox_refs_json
            FROM chunks
            WHERE chunk_id IN (
            """
            + placeholders
            + ")"
        )
        with self._connection() as conn:
            rows = conn.execute(sql, chunk_ids).fetchall()

        chunks_by_id = {row["chunk_id"]: self._row_to_chunk(row) for row in rows}
        return [
            chunks_by_id[chunk_id]
            for chunk_id in chunk_ids
            if chunk_id in chunks_by_id
        ]

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _document_values(metadata: FilingMetadata) -> tuple[Any, ...]:
        return (
            metadata.doc_id,
            str(metadata.source_path),
            metadata.company,
            metadata.ticker,
            metadata.filing_type,
            metadata.filing_date,
            metadata.period_end,
            metadata.page_count,
            metadata.content_hash,
        )

    @staticmethod
    def _chunk_values(chunk: Chunk) -> tuple[Any, ...]:
        return (
            chunk.chunk_id,
            chunk.doc_id,
            str(chunk.source_path),
            chunk.filing_type,
            chunk.company,
            chunk.ticker,
            chunk.filing_date,
            chunk.period_end,
            chunk.section,
            chunk.page_start,
            chunk.page_end,
            chunk.text,
            json.dumps(list(chunk.bbox_refs)),
        )

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> FilingMetadata:
        return FilingMetadata(
            doc_id=row["doc_id"],
            source_path=Path(row["source_path"]),
            company=row["company"],
            ticker=row["ticker"],
            filing_type=row["filing_type"],
            filing_date=row["filing_date"],
            period_end=row["period_end"],
            page_count=row["page_count"],
            content_hash=row["content_hash"],
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            source_path=Path(row["source_path"]),
            filing_type=row["filing_type"],
            company=row["company"],
            ticker=row["ticker"],
            filing_date=row["filing_date"],
            period_end=row["period_end"],
            section=row["section"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            text=row["text"],
            bbox_refs=json.loads(row["bbox_refs_json"]),
        )
