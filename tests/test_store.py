from pathlib import Path

from filingrag.models import Chunk, FilingMetadata
from filingrag.store import FilingStore


def test_store_round_trips_metadata_and_chunks(tmp_path: Path):
    store = FilingStore(tmp_path / "rag.db")
    store.initialize()
    metadata = FilingMetadata(
        doc_id="doc1",
        source_path=Path("docs/sample.pdf"),
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_type="8-K",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        page_count=2,
        content_hash="abc",
    )
    chunk = Chunk(
        chunk_id="chunk1",
        doc_id="doc1",
        source_path=Path("docs/sample.pdf"),
        filing_type="8-K",
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        section="Item 8.01",
        page_start=1,
        page_end=2,
        text="NVIDIA issued notes.",
        bbox_refs=[],
    )
    store.upsert_document(metadata)
    store.replace_chunks("doc1", [chunk])
    assert store.get_document("doc1") == metadata
    assert store.list_chunks()[0] == chunk


def test_store_filters_chunks_and_fetches_ids_in_input_order(tmp_path: Path):
    store = FilingStore(tmp_path / "nested" / "rag.db")
    store.initialize()
    chunks = [
        Chunk(
            chunk_id="chunk1",
            doc_id="doc1",
            source_path=Path("docs/doc1.pdf"),
            filing_type="10-K",
            company="NVIDIA CORPORATION",
            ticker="NVDA",
            filing_date=None,
            period_end=None,
            section="Risk Factors",
            page_start=1,
            page_end=1,
            text="Risk one.",
            bbox_refs=("p1:1",),
        ),
        Chunk(
            chunk_id="chunk2",
            doc_id="doc1",
            source_path=Path("docs/doc1.pdf"),
            filing_type="10-K",
            company="NVIDIA CORPORATION",
            ticker="NVDA",
            filing_date=None,
            period_end=None,
            section="MD&A",
            page_start=2,
            page_end=2,
            text="Management discussion.",
            bbox_refs=(),
        ),
        Chunk(
            chunk_id="chunk3",
            doc_id="doc2",
            source_path=Path("docs/doc2.pdf"),
            filing_type="8-K",
            company="Advanced Micro Devices, Inc.",
            ticker="AMD",
            filing_date="2026-07-01",
            period_end=None,
            section="Item 8.01",
            page_start=1,
            page_end=2,
            text="AMD update.",
            bbox_refs=("p1:1", "p2:4"),
        ),
        Chunk(
            chunk_id="chunk4",
            doc_id="doc3",
            source_path=Path("docs/doc3.pdf"),
            filing_type="10-Q",
            company="Unknown Company",
            ticker=None,
            filing_date=None,
            period_end=None,
            section="Overview",
            page_start=1,
            page_end=1,
            text="No ticker.",
            bbox_refs=(),
        ),
    ]
    store.replace_chunks("doc1", chunks[:2])
    store.replace_chunks("doc2", chunks[2:3])
    store.replace_chunks("doc3", chunks[3:])

    assert store.list_chunks({"ticker": "NVDA", "section": "MD&A"}) == [chunks[1]]
    assert store.list_chunks({"ticker": None}) == [chunks[3]]
    assert store.get_chunks_by_ids(["chunk3", "missing", "chunk1"]) == [
        chunks[2],
        chunks[0],
    ]
