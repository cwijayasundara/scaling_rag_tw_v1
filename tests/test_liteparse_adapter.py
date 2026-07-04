from pathlib import Path

import pytest

from filingrag.liteparse_adapter import ParsedDocument, parse_pdf_with_liteparse
from filingrag.models import Chunk, ParsedPage, TextItem


class FakeTextItem:
    text = "FORM 10-Q"
    x = 10
    y = 20
    width = 100
    height = 12


class FakePage:
    page_num = 1
    text_items = [FakeTextItem()]


class FakeResult:
    text = "# FORM 10-Q\n\nNVIDIA CORPORATION"
    pages = [FakePage()]


class FakeParser:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def parse(self, path: str):
        assert Path(path).name == "sample.pdf"
        return FakeResult()


def test_parse_pdf_with_liteparse_converts_markdown_and_pages(tmp_path: Path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF")

    parsed = parse_pdf_with_liteparse(pdf, parser_cls=FakeParser)

    assert isinstance(parsed, ParsedDocument)
    assert parsed.markdown.startswith("# FORM 10-Q")
    assert parsed.pages[0].page_num == 1
    assert parsed.pages[0].items[0].text == "FORM 10-Q"
    assert list(parsed.pages[0].items[0].bbox) == [10.0, 20.0, 100.0, 12.0]


def test_parsed_models_normalize_input_lists_to_immutable_tuples(tmp_path: Path):
    text_item = TextItem(text="FORM 10-Q", bbox=[10, 20, 100, 12])
    page = ParsedPage(page_num=1, text="FORM 10-Q", items=[text_item])
    document = ParsedDocument(
        source_path=tmp_path / "sample.pdf",
        markdown="# FORM 10-Q",
        pages=[page],
    )
    chunk = Chunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        source_path=tmp_path / "sample.pdf",
        filing_type="10-Q",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_date="2026-01-01",
        period_end="2025-12-31",
        section="overview",
        page_start=1,
        page_end=1,
        text="FORM 10-Q",
        bbox_refs=["1:0"],
    )

    assert text_item.bbox == (10.0, 20.0, 100.0, 12.0)
    assert page.items == (text_item,)
    assert document.pages == (page,)
    assert chunk.bbox_refs == ("1:0",)

    with pytest.raises(AttributeError):
        page.items.append(text_item)
    with pytest.raises(AttributeError):
        document.pages.append(page)
    with pytest.raises(AttributeError):
        chunk.bbox_refs.append("1:1")

    with pytest.raises(ValueError, match="exactly four"):
        TextItem(text="bad", bbox=[1, 2, 3])
