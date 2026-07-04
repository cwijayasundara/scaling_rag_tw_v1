from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TextItem:
    text: str
    bbox: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        bbox = tuple(float(value) for value in self.bbox)
        if len(bbox) != 4:
            raise ValueError("TextItem.bbox must contain exactly four values")
        object.__setattr__(self, "bbox", bbox)


@dataclass(frozen=True)
class ParsedPage:
    page_num: int
    text: str
    items: tuple[TextItem, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))


@dataclass(frozen=True)
class ParsedDocument:
    source_path: Path
    markdown: str
    pages: tuple[ParsedPage, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pages", tuple(self.pages))


@dataclass(frozen=True)
class FilingMetadata:
    doc_id: str
    source_path: Path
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
    source_path: Path
    filing_type: str
    company: str
    ticker: str | None
    filing_date: str | None
    period_end: str | None
    section: str
    page_start: int
    page_end: int
    text: str
    bbox_refs: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bbox_refs", tuple(self.bbox_refs))


@dataclass(frozen=True)
class RetrievalHit:
    chunk: Chunk
    dense_score: float
    lexical_score: float
    hybrid_score: float
    reason: str
