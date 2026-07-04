from filingrag.chunking import chunk_document
from filingrag.models import FilingMetadata, ParsedDocument, ParsedPage


def test_chunk_document_keeps_page_and_section_metadata():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="# FORM 8-K\n\nItem 8.01. Other Events.\n\nNVIDIA issued notes.",
        pages=[
            ParsedPage(page_num=1, text="FORM 8-K Item 8.01"),
            ParsedPage(page_num=2, text="NVIDIA issued notes."),
        ],
    )
    metadata = FilingMetadata(
        doc_id="doc1",
        source_path="docs/sample.pdf",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_type="8-K",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        page_count=2,
        content_hash="abc",
    )
    chunks = chunk_document(parsed, metadata, target_words=8, overlap_words=2)
    assert chunks
    assert chunks[0].doc_id == "doc1"
    assert chunks[0].filing_type == "8-K"
    assert "Item 8.01" in chunks[0].section
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
