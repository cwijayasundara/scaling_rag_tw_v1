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
    source_path: Path
    company: str
    ticker: str
    filing_type: str
    filing_date: str
    period_end: str
    page_count: int
    content_hash: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: Path
    filing_type: str
    company: str
    ticker: str
    filing_date: str
    period_end: str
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
