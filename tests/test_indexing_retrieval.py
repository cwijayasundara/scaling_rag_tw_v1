from pathlib import Path

import pytest

from filingrag.indexing import LocalIndexes
from filingrag.models import Chunk
from filingrag.retrieval import HybridRetriever


def _chunk(chunk_id: str, text: str, filing_type: str = "8-K") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        source_path=Path("docs/sample.pdf"),
        filing_type=filing_type,
        company="NVIDIA CORPORATION",
        ticker="NVDA",
        filing_date="2026-06-18",
        period_end="2026-06-15",
        section="Item 8.01",
        page_start=1,
        page_end=1,
        text=text,
    )


class FakeEmbedder:
    def embed(self, texts):
        vectors = []
        for text in texts:
            vectors.append([1.0, 0.0] if "notes" in text.lower() else [0.0, 1.0])
        return vectors


def test_hybrid_retrieval_returns_relevant_chunks(tmp_path: Path):
    chunks = [
        _chunk("c1", "NVIDIA completed an offering of 4.250% Notes due 2028."),
        _chunk("c2", "The quarterly report includes revenue and cost of revenue.", "10-Q"),
    ]
    indexes = LocalIndexes(tmp_path, embedder=FakeEmbedder())
    indexes.build(chunks)
    retriever = HybridRetriever(indexes)
    hits = retriever.search("What notes did NVIDIA issue?", top_k=1)
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].hybrid_score > 0


def test_metadata_filtering_excludes_wrong_filing_type(tmp_path: Path):
    chunks = [
        _chunk("c1", "NVIDIA completed an offering of 4.250% Notes due 2028."),
        _chunk("c2", "NVIDIA quarterly notes on revenue.", "10-Q"),
    ]
    indexes = LocalIndexes(tmp_path, embedder=FakeEmbedder())
    indexes.build(chunks)
    retriever = HybridRetriever(indexes)
    hits = retriever.search(
        "NVIDIA notes",
        filters={"filing_type": "10-Q"},
        top_k=5,
    )
    assert [hit.chunk.chunk_id for hit in hits] == ["c2"]


def test_none_filter_values_are_ignored(tmp_path: Path):
    chunks = [
        _chunk("c1", "NVIDIA completed an offering of 4.250% Notes due 2028."),
    ]
    indexes = LocalIndexes(tmp_path, embedder=FakeEmbedder())
    indexes.build(chunks)
    retriever = HybridRetriever(indexes)
    hits = retriever.search("NVIDIA notes", filters={"ticker": None}, top_k=5)
    assert [hit.chunk.chunk_id for hit in hits] == ["c1"]


def test_persisted_indexes_can_be_loaded_and_retrieved(tmp_path: Path):
    chunks = [
        _chunk("c1", "NVIDIA completed an offering of 4.250% Notes due 2028."),
        _chunk("c2", "The quarterly report includes revenue and cost of revenue.", "10-Q"),
    ]
    LocalIndexes(tmp_path, embedder=FakeEmbedder()).build(chunks)
    indexes = LocalIndexes(tmp_path, embedder=FakeEmbedder())
    indexes.load()
    retriever = HybridRetriever(indexes)
    hits = retriever.search("What notes did NVIDIA issue?", top_k=1)
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].chunk.source_path == Path("docs/sample.pdf")


def test_empty_index_returns_empty_hits(tmp_path: Path):
    indexes = LocalIndexes(tmp_path, embedder=FakeEmbedder())
    indexes.build([])
    retriever = HybridRetriever(indexes)
    assert retriever.search("NVIDIA notes") == []


@pytest.mark.parametrize("dense_weight", [-0.1, 1.1, float("nan"), float("inf"), "0.7"])
def test_invalid_dense_weight_raises_value_error(tmp_path: Path, dense_weight):
    indexes = LocalIndexes(
        tmp_path,
        embedder=FakeEmbedder(),
    )
    indexes.build([_chunk("c1", "NVIDIA completed an offering of Notes.")])
    retriever = HybridRetriever(indexes)
    with pytest.raises(ValueError):
        retriever.search("NVIDIA notes", dense_weight=dense_weight)


@pytest.mark.parametrize("top_k", [1.5, "1"])
def test_invalid_top_k_raises_value_error(tmp_path: Path, top_k):
    indexes = LocalIndexes(
        tmp_path,
        embedder=FakeEmbedder(),
    )
    indexes.build([_chunk("c1", "NVIDIA completed an offering of Notes.")])
    retriever = HybridRetriever(indexes)
    with pytest.raises(ValueError):
        retriever.search("NVIDIA notes", top_k=top_k)
