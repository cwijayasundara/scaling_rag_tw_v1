from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from filingrag.models import Chunk, FilingMetadata, ParsedDocument


_HEADING_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+(?P<title>.+?)\s*$", re.MULTILINE)
_ITEM_PATTERN = re.compile(
    r"^\s{0,3}(?:#{1,6}\s*)?(?P<title>Item\s+\d+[A-Z]?(?:\.\d+)?\.?(?:\s+[^\n]+)?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_NOTES_PATTERN = re.compile(
    r"^\s{0,3}(?:#{1,6}\s*)?"
    r"(?P<title>Notes\s+to\s+Condensed\s+Consolidated\s+Financial\s+Statements)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_WORD_PATTERN = re.compile(r"\b[\w.-]+\b")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "the",
    "to",
    "we",
    "with",
}


@dataclass(frozen=True)
class _PageIndex:
    page_num: int
    normalized_text: str
    distinctive_words: frozenset[str]


def chunk_document(
    parsed: ParsedDocument,
    metadata: FilingMetadata,
    *,
    target_words: int = 900,
    overlap_words: int = 120,
) -> list[Chunk]:
    text = parsed.markdown.strip()
    if not text:
        return []

    target_words = max(1, target_words)
    overlap_words = max(0, min(overlap_words, target_words - 1))
    sections = _sections(text)
    page_index = _build_page_index(parsed)

    chunks: list[Chunk] = []
    for section, section_text in sections:
        words = _word_spans(section_text)
        if not words:
            continue

        if len(words) <= target_words:
            chunks.append(
                _make_chunk(
                    metadata,
                    page_index,
                    section,
                    section_text.strip(),
                    0,
                    len(chunks),
                )
            )
            continue

        offset = 0
        step = target_words - overlap_words
        while offset < len(words):
            end = min(offset + target_words, len(words))
            start_char = words[offset][1]
            end_char = words[end - 1][2]
            chunk_text = section_text[start_char:end_char].strip()
            if chunk_text:
                chunks.append(
                    _make_chunk(
                        metadata,
                        page_index,
                        section,
                        chunk_text,
                        offset,
                        len(chunks),
                    )
                )
            if end == len(words):
                break
            offset += step

    return chunks


def _build_page_index(parsed: ParsedDocument) -> list[_PageIndex]:
    return [
        _PageIndex(
            page_num=page.page_num,
            normalized_text=_normalize_space(page.text),
            distinctive_words=frozenset(_distinctive_words(page.text)),
        )
        for page in parsed.pages
    ]


def _sections(text: str) -> list[tuple[str, str]]:
    markers = _section_markers(text)
    if not markers:
        return [("Document", text)]

    sections: list[tuple[str, str]] = []
    first_start = markers[0][0]
    if first_start > 0:
        prefix = text[:first_start].strip()
        if prefix:
            sections.append(("Document", prefix))

    for index, (start, title) in enumerate(markers):
        end = markers[index + 1][0] if index + 1 < len(markers) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append((title, section_text))
    return sections


def _section_markers(text: str) -> list[tuple[int, str]]:
    markers: list[tuple[int, str]] = []

    for match in _HEADING_PATTERN.finditer(text):
        title = match.group("title").strip()
        if not re.fullmatch(r"FORM\s+\d+-[A-Z]", title, re.IGNORECASE):
            markers.append((match.start(), title))

    for pattern in (_ITEM_PATTERN, _NOTES_PATTERN):
        for match in pattern.finditer(text):
            title = " ".join(match.group("title").strip().split())
            markers.append((match.start(), title))

    markers.sort(key=lambda marker: marker[0])
    deduped: list[tuple[int, str]] = []
    for start, title in markers:
        if deduped and start == deduped[-1][0]:
            deduped[-1] = (start, _prefer_section_title(deduped[-1][1], title))
        else:
            deduped.append((start, title))
    return deduped


def _prefer_section_title(left: str, right: str) -> str:
    if right.lower().startswith("item "):
        return right
    return left


def _word_spans(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in _WORD_PATTERN.finditer(text)]


def _make_chunk(
    metadata: FilingMetadata,
    page_index: list[_PageIndex],
    section: str,
    text: str,
    offset: int,
    ordinal: int,
) -> Chunk:
    page_start, page_end = _estimate_page_range(page_index, text)
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    chunk_id = hashlib.sha256(
        f"{metadata.doc_id}:{section}:{page_start}:{offset}:{ordinal}:{text_hash}".encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=metadata.doc_id,
        source_path=metadata.source_path,
        filing_type=metadata.filing_type,
        company=metadata.company,
        ticker=metadata.ticker,
        filing_date=metadata.filing_date,
        period_end=metadata.period_end,
        section=section,
        page_start=page_start,
        page_end=page_end,
        text=text,
    )


def _estimate_page_range(page_index: list[_PageIndex], chunk_text: str) -> tuple[int, int]:
    exact_matches = _exact_page_matches(page_index, chunk_text)
    if exact_matches:
        return min(exact_matches), max(exact_matches)

    chunk_words = _distinctive_words(chunk_text)
    if not chunk_words:
        if page_index:
            return page_index[0].page_num, page_index[-1].page_num
        return 1, 1

    matched_pages: set[int] = set()
    for page in page_index:
        if not page.distinctive_words:
            continue
        overlap = chunk_words & page.distinctive_words
        if _has_meaningful_overlap(chunk_words, overlap):
            matched_pages.add(page.page_num)

    if matched_pages:
        return min(matched_pages), max(matched_pages)
    if page_index:
        return page_index[0].page_num, page_index[-1].page_num
    return 1, 1


def _exact_page_matches(page_index: list[_PageIndex], chunk_text: str) -> list[int]:
    snippets = _meaningful_snippets(chunk_text)
    if not snippets:
        return []

    matched_pages: list[int] = []
    for page in page_index:
        if any(snippet in page.normalized_text for snippet in snippets):
            matched_pages.append(page.page_num)
    return matched_pages


def _meaningful_snippets(text: str) -> list[str]:
    snippets: list[str] = []
    for candidate in re.split(r"(?:\n+|(?<=[.!?])\s+)", text):
        normalized = _normalize_space(candidate.strip(" ."))
        if len(normalized) < 12:
            continue
        if _is_section_heading_snippet(normalized):
            continue
        if len(_distinctive_words(normalized)) >= 3:
            snippets.append(normalized)
    return snippets


def _is_section_heading_snippet(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"item\s+\d+[a-z]?(?:\.\d+)?\.?(?:\s+[a-z][a-z0-9.-]*){0,4}",
            text,
            re.IGNORECASE,
        )
    )


def _normalize_space(text: str) -> str:
    return " ".join(text.lower().split())


def _distinctive_words(text: str) -> set[str]:
    words: set[str] = set()
    for match in _WORD_PATTERN.finditer(text):
        word = match.group(0).lower().strip(".")
        if len(word) <= 1 or word in _STOPWORDS:
            continue
        words.add(word)
    return words


def _has_meaningful_overlap(chunk_words: set[str], overlap: set[str]) -> bool:
    if not overlap:
        return False
    if len(chunk_words) <= 2:
        return bool(overlap)
    if len(chunk_words) <= 5:
        return len(overlap) >= 2
    return len(overlap) >= 2 and len(overlap) / len(chunk_words) >= 0.25
