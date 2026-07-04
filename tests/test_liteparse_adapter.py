from pathlib import Path

from filingrag.liteparse_adapter import ParsedDocument, parse_pdf_with_liteparse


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
    assert parsed.pages[0].items[0].bbox == [10.0, 20.0, 100.0, 12.0]
