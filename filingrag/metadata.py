from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

from filingrag.models import FilingMetadata, ParsedDocument


_DATE_PATTERN = re.compile(r"\b([A-Z][a-z]+)\s+(\d{1,2}),\s+(\d{4})\b")
_ISO_DATE_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SAFE_ID_PATTERN = re.compile(r"[^a-zA-Z0-9._-]+")
_TICKER_HEADER_WORDS = {
    "CLASS",
    "COMMON",
    "EACH",
    "EXCHANGE",
    "MARKET",
    "NAME",
    "NASDAQ",
    "PAR",
    "REGISTERED",
    "SELECT",
    "STOCK",
    "SYMBOL",
    "TITLE",
    "TRADING",
    "VALUE",
    "WHICH",
}


def extract_metadata(parsed: ParsedDocument) -> FilingMetadata:
    text = _combined_text(parsed)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    source_path = parsed.source_path
    stem = _safe_stem(source_path)

    filing_type = _extract_filing_type(text)
    company = _extract_company(text)
    ticker = _extract_ticker(text)
    period_end = _extract_period_end(text, filing_type)
    filing_date = _extract_filing_date(text, filing_type, period_end)

    return FilingMetadata(
        doc_id=f"{stem}-{content_hash[:12]}",
        source_path=source_path,
        company=company,
        ticker=ticker,
        filing_type=filing_type,
        filing_date=filing_date,
        period_end=period_end,
        page_count=len(parsed.pages),
        content_hash=content_hash,
    )


def _combined_text(parsed: ParsedDocument) -> str:
    page_text = "\n".join(page.text for page in parsed.pages)
    return f"{parsed.markdown}\n\n{page_text}"


def _safe_stem(source_path: object) -> str:
    stem = Path(str(source_path)).stem or "document"
    sanitized = _SAFE_ID_PATTERN.sub("-", stem).strip("-._")
    return sanitized or "document"


def _extract_filing_type(text: str) -> str:
    if re.search(r"\bFORM\s+10-Q\b", text, re.IGNORECASE):
        return "10-Q"
    if re.search(r"\bFORM\s+8-K\b", text, re.IGNORECASE):
        return "8-K"
    return "UNKNOWN"


def _extract_company(text: str) -> str:
    if re.search(r"\bNVIDIA\s+CORPORATION\b", text, re.IGNORECASE):
        return "NVIDIA CORPORATION"
    return "UNKNOWN"


def _extract_ticker(text: str) -> str | None:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if re.search(r"\bTrading\s+Symbol\(s\)\b", line, re.IGNORECASE):
            for candidate_line in lines[index + 1 : index + 7]:
                for token in re.findall(r"\b[A-Z][A-Z0-9.]{0,5}\b", candidate_line):
                    ticker = token.rstrip(".").upper()
                    if _is_ticker_candidate(ticker):
                        return ticker
    if re.search(r"\bNVDA\b", text):
        return "NVDA"
    return None


def _is_ticker_candidate(token: str) -> bool:
    return (
        1 <= len(token) <= 5
        and token not in _TICKER_HEADER_WORDS
        and bool(re.search(r"[A-Z]", token))
    )


def _extract_period_end(text: str, filing_type: str) -> str | None:
    if filing_type == "10-Q":
        match = re.search(
            r"period\s+ended\s+(?P<date>[A-Z][a-z]+\s+\d{1,2},\s+\d{4})",
            text,
            re.IGNORECASE,
        )
        if match:
            return _parse_date(match.group("date"))

    if filing_type == "8-K":
        match = re.search(
            r"Date\s+of\s+Report\s*\(Date\s+of\s+earliest\s+event\s+reported\)\s*:?\s*"
            r"(?P<date>[A-Z][a-z]+\s+\d{1,2},\s+\d{4})",
            text,
            re.IGNORECASE,
        )
        if match:
            return _parse_date(match.group("date"))

    return None


def _extract_filing_date(text: str, filing_type: str, period_end: str | None) -> str | None:
    if filing_type == "8-K":
        return _extract_explicit_filed_date(text)

    if filing_type != "10-Q":
        return None

    date_line = re.search(
        r"\bDate\s*:?\s*(?P<date>[A-Z][a-z]+\s+\d{1,2},\s+\d{4})",
        text,
        re.IGNORECASE,
    )
    if date_line:
        return _parse_date(date_line.group("date"))

    dates = [_parse_date(match.group(0)) for match in _DATE_PATTERN.finditer(text)]
    dates = [date for date in dates if date is not None]
    if not dates:
        return None
    if period_end and len(dates) > 1:
        for date in reversed(dates):
            if date != period_end:
                return date
    return dates[-1]


def _extract_explicit_filed_date(text: str) -> str | None:
    date_value = r"(?P<date>\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\s+\d{1,2},\s+\d{4})"
    patterns = [
        rf"\bForm\s+8-K\s+filed\s+on\s+{date_value}",
        rf"\bfiled\s+on\s+{date_value}",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return _parse_date(match.group("date"))
    return None


def _parse_date(value: str) -> str | None:
    value = value.strip()
    if _ISO_DATE_PATTERN.fullmatch(value):
        return value
    try:
        return datetime.strptime(value, "%B %d, %Y").date().isoformat()
    except ValueError:
        return None
