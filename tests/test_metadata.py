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
