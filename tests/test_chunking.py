from typing import get_type_hints

from filingrag.chunking import chunk_document
from filingrag.models import Chunk, FilingMetadata, ParsedDocument, ParsedPage


def _metadata() -> FilingMetadata:
    return FilingMetadata(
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


def test_chunk_document_keeps_page_and_section_metadata():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="# FORM 8-K\n\nItem 8.01. Other Events.\n\nNVIDIA issued notes.",
        pages=[
            ParsedPage(page_num=1, text="FORM 8-K Item 8.01"),
            ParsedPage(page_num=2, text="NVIDIA issued notes."),
        ],
    )
    metadata = _metadata()
    chunks = chunk_document(parsed, metadata, target_words=8, overlap_words=2)
    assert chunks
    item_chunk = next(chunk for chunk in chunks if "Item 8.01" in chunk.section)
    assert item_chunk.doc_id == "doc1"
    assert item_chunk.filing_type == "8-K"
    assert item_chunk.page_start == 2
    assert chunks[-1].page_end == 2


def test_chunk_document_markdown_headings_become_sections():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="# Overview\n\nIntro text.\n\n## Risk Factors\n\nRisk detail.",
        pages=[ParsedPage(page_num=1, text="Intro text. Risk detail.")],
    )

    chunks = chunk_document(parsed, _metadata(), target_words=20)

    assert [chunk.section for chunk in chunks] == ["Overview", "Risk Factors"]


def test_chunk_document_prose_item_reference_does_not_create_section():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="This paragraph says see Item 1A for risks, but it is not a heading.",
        pages=[ParsedPage(page_num=1, text="This paragraph says see Item 1A for risks.")],
    )

    chunks = chunk_document(parsed, _metadata(), target_words=50)

    assert len(chunks) == 1
    assert chunks[0].section == "Document"


def test_chunk_document_prefix_before_first_marker_is_document_section():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="Cover material before items.\n\nItem 1A. Risk Factors\n\nRisk detail.",
        pages=[ParsedPage(page_num=1, text="Cover material before items. Item 1A Risk Factors")],
    )

    chunks = chunk_document(parsed, _metadata(), target_words=50)

    assert chunks[0].section in {"Document", "Cover Page"}
    assert chunks[0].text == "Cover material before items."
    assert chunks[1].section.startswith("Item 1A")


def test_chunk_document_long_text_overlap_produces_unique_chunk_ids():
    repeated_words = " ".join(f"term{i}" for i in range(20))
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown=f"Item 8.01. Other Events.\n\n{repeated_words}",
        pages=[ParsedPage(page_num=1, text=repeated_words)],
    )

    chunks = chunk_document(parsed, _metadata(), target_words=8, overlap_words=3)
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunks) > 1
    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_document_exact_body_match_is_not_broadened_by_heading_overlap():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="Item 8.01. Other Events.\n\nNVIDIA issued senior notes today.",
        pages=[
            ParsedPage(page_num=1, text="Table of Contents Item 8.01 Other Events"),
            ParsedPage(page_num=2, text="NVIDIA issued senior notes today."),
        ],
    )

    chunks = chunk_document(parsed, _metadata(), target_words=50)

    assert chunks[0].page_start == 2
    assert chunks[0].page_end == 2


def test_chunk_document_common_words_do_not_create_page_false_positive():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="Item 8.01. Other Events.\n\nThe zyxwvu acquisition closed today.",
        pages=[
            ParsedPage(page_num=1, text="The and of in to for ordinary cover words."),
            ParsedPage(page_num=2, text="The zyxwvu acquisition closed today."),
        ],
    )

    chunks = chunk_document(parsed, _metadata(), target_words=50)

    assert chunks[0].page_start == 2
    assert chunks[0].page_end == 2


def test_chunk_models_allow_nullable_metadata_annotations():
    filing_hints = get_type_hints(FilingMetadata)
    chunk_hints = get_type_hints(Chunk)

    assert filing_hints["ticker"] == str | None
    assert filing_hints["filing_date"] == str | None
    assert filing_hints["period_end"] == str | None
    assert chunk_hints["ticker"] == str | None
    assert chunk_hints["filing_date"] == str | None
    assert chunk_hints["period_end"] == str | None


def test_chunk_document_accepts_tuple_model_fields():
    parsed = ParsedDocument(
        source_path="docs/sample.pdf",
        markdown="Item 8.01. Other Events.\n\nNVIDIA issued notes.",
        pages=(ParsedPage(page_num=1, text="NVIDIA issued notes."),),
    )

    chunks = chunk_document(parsed, _metadata(), target_words=20)

    assert isinstance(parsed.pages, tuple)
    assert chunks[0].bbox_refs == ()
