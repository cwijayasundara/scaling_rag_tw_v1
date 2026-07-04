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


def test_extract_metadata_from_8k_report_and_explicit_filed_date(tmp_path: Path):
    pdf = tmp_path / "nvidia-8k.pdf"
    pdf.write_text("fake")
    parsed = ParsedDocument(
        source_path=pdf,
        markdown=(
            "FORM 8-K\n"
            "NVIDIA CORPORATION\n"
            "Trading Symbol(s)\nNVDA\n"
            "Date of Report (Date of earliest event reported): June 15, 2026\n"
            "Form 8-K filed on 2026-06-18\n"
            "Date: June 20, 2026\n"
        ),
        pages=[ParsedPage(page_num=1, text="FORM 8-K NVIDIA CORPORATION")],
    )

    metadata = extract_metadata(parsed)

    assert metadata.filing_type == "8-K"
    assert metadata.period_end == "2026-06-15"
    assert metadata.filing_date == "2026-06-18"


def test_extract_metadata_ticker_ignores_cover_table_headers():
    parsed = ParsedDocument(
        source_path="docs/nvidia-10q.pdf",
        markdown=(
            "FORM 10-Q\n"
            "NVIDIA CORPORATION\n"
            "Title of each class\n"
            "Trading Symbol(s)\n"
            "Name of each exchange on which registered\n"
            "Common Stock, $0.001 par value\n"
            "NVDA\n"
            "The Nasdaq Global Select Market\n"
        ),
        pages=[ParsedPage(page_num=1, text="Trading Symbol(s) Name NVDA")],
    )

    metadata = extract_metadata(parsed)

    assert metadata.ticker == "NVDA"


def test_extract_metadata_ticker_ignores_single_letter_class_labels():
    parsed = ParsedDocument(
        source_path="docs/alphabet-10q.pdf",
        markdown=(
            "FORM 10-Q\n"
            "Trading Symbol(s)\n"
            "Class A Common Stock\n"
            "GOOGL\n"
            "The Nasdaq Global Select Market\n"
        ),
        pages=[ParsedPage(page_num=1, text="Trading Symbol(s) Class A GOOGL")],
    )

    metadata = extract_metadata(parsed)

    assert metadata.ticker == "GOOGL"


def test_extract_metadata_unknown_fallbacks_are_unknown_or_none():
    parsed = ParsedDocument(
        source_path="docs/unknown.pdf",
        markdown="A plain document with no SEC metadata.",
        pages=[ParsedPage(page_num=1, text="No useful metadata here.")],
    )

    metadata = extract_metadata(parsed)

    assert metadata.company == "UNKNOWN"
    assert metadata.filing_type == "UNKNOWN"
    assert metadata.ticker is None
    assert metadata.filing_date is None
    assert metadata.period_end is None


def test_extract_metadata_hash_and_doc_id_are_stable_for_same_content(tmp_path: Path):
    pdf = tmp_path / "stable filing.pdf"
    pdf.write_text("fake")
    parsed = ParsedDocument(
        source_path=pdf,
        markdown="FORM 10-Q\nNVIDIA CORPORATION\nDate: May 20, 2026",
        pages=[ParsedPage(page_num=1, text="FORM 10-Q NVIDIA CORPORATION")],
    )

    first = extract_metadata(parsed)
    second = extract_metadata(parsed)

    assert first.content_hash == second.content_hash
    assert first.doc_id == second.doc_id
    assert first.doc_id.startswith("stable-filing-")
