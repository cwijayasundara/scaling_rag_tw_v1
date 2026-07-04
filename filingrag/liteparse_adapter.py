from __future__ import annotations

from pathlib import Path
from typing import Any

from filingrag.models import ParsedDocument, ParsedPage, TextItem


def _get_attr(obj: object, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def parse_pdf_with_liteparse(
    pdf_path: Path,
    *,
    parser_cls: type | None = None,
    ocr_enabled: bool = False,
) -> ParsedDocument:
    if parser_cls is None:
        try:
            from liteparse import LiteParse
        except ImportError as exc:
            raise RuntimeError(
                "LiteParse is required to parse PDFs. Install it with `uv add liteparse` "
                "or `pip install liteparse`."
            ) from exc
        parser_cls = LiteParse

    parser = parser_cls(
        output_format="markdown",
        image_mode="placeholder",
        extract_links=True,
        ocr_enabled=ocr_enabled,
    )
    result = parser.parse(str(pdf_path))

    pages: list[ParsedPage] = []
    for index, page in enumerate(_get_attr(result, "pages", default=[]) or [], start=1):
        raw_items = _get_attr(page, "text_items", "textItems", default=[]) or []
        items = [_to_text_item(item) for item in raw_items]
        page_text = _get_attr(page, "text", default=None)
        if page_text is None:
            page_text = "\n".join(item.text for item in items)
        pages.append(
            ParsedPage(
                page_num=int(_get_attr(page, "page_num", "pageNum", default=index)),
                text=str(page_text),
                items=items,
            )
        )

    return ParsedDocument(
        source_path=pdf_path,
        markdown=str(_get_attr(result, "text", default="") or ""),
        pages=pages,
    )


def _to_text_item(item: object) -> TextItem:
    return TextItem(
        text=str(_get_attr(item, "text", default="")),
        bbox=[
            float(_get_attr(item, "x", default=0.0) or 0.0),
            float(_get_attr(item, "y", default=0.0) or 0.0),
            float(_get_attr(item, "width", default=0.0) or 0.0),
            float(_get_attr(item, "height", default=0.0) or 0.0),
        ],
    )
