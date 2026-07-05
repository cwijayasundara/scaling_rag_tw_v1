from __future__ import annotations

import json
import re
from collections import Counter, OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from filingrag.models import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
FILTER_FIELDS = ("doc_id", "filing_type", "ticker", "company", "section")
_QUERY_EMBEDDING_CACHE_SIZE = 256


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class FastEmbedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name
        self._model: Any | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from fastembed import TextEmbedding

            if self.model_name is None:
                self._model = TextEmbedding()
            else:
                self._model = TextEmbedding(model_name=self.model_name)
        return [list(vector) for vector in self._model.embed(texts)]


class LocalIndexes:
    def __init__(self, index_dir: Path, embedder: object | None = None) -> None:
        self.index_dir = Path(index_dir)
        self.embedder = embedder
        self.vectors: np.ndarray | None = None
        self.chunks: list[Chunk] = []
        self.bm25_tokens: list[list[str]] = []
        self.term_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        self.token_sets: list[frozenset[str]] = []
        self.inverted_index: dict[str, frozenset[int]] = {}
        self.filter_index: dict[str, dict[Any, frozenset[int]]] = {}
        self._query_embedding_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()

    @property
    def vectors_path(self) -> Path:
        return self.index_dir / "vectors.npy"

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def bm25_tokens_path(self) -> Path:
        return self.index_dir / "bm25_tokens.json"

    def build(self, chunks: list[Chunk], *, previous: "LocalIndexes | None" = None) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks = list(chunks)
        self.bm25_tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.vectors = self._embed_reusing_previous(self.chunks, previous)
        self._finalize()

        np.save(self.vectors_path, self.vectors)
        self.chunks_path.write_text(
            json.dumps([self._chunk_to_json(chunk) for chunk in self.chunks], indent=2),
            encoding="utf-8",
        )
        self.bm25_tokens_path.write_text(
            json.dumps(self.bm25_tokens, indent=2),
            encoding="utf-8",
        )

    def load(self) -> None:
        self.vectors = np.load(self.vectors_path)
        chunks_json = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.chunks = [self._chunk_from_json(item) for item in chunks_json]
        self.bm25_tokens = json.loads(self.bm25_tokens_path.read_text(encoding="utf-8"))
        self._finalize()

    def ensure_loaded(self) -> None:
        if self.vectors is None:
            self.load()

    def _finalize(self) -> None:
        """Precompute per-chunk data once so query time never redoes fixed work."""
        self.term_freqs = [Counter(tokens) for tokens in self.bm25_tokens]
        self.doc_lengths = [len(tokens) for tokens in self.bm25_tokens]
        self.token_sets = [frozenset(tokens) for tokens in self.bm25_tokens]

        inverted: dict[str, set[int]] = {}
        for index, tokens in enumerate(self.bm25_tokens):
            for token in set(tokens):
                inverted.setdefault(token, set()).add(index)
        self.inverted_index = {token: frozenset(indices) for token, indices in inverted.items()}

        filter_index: dict[str, dict[Any, set[int]]] = {field: {} for field in FILTER_FIELDS}
        for index, chunk in enumerate(self.chunks):
            for field in FILTER_FIELDS:
                value = getattr(chunk, field)
                filter_index[field].setdefault(value, set()).add(index)
        self.filter_index = {
            field: {value: frozenset(indices) for value, indices in values.items()}
            for field, values in filter_index.items()
        }
        self._query_embedding_cache.clear()

    def embed_query(self, query: str) -> np.ndarray:
        cached = self._query_embedding_cache.get(query)
        if cached is not None:
            self._query_embedding_cache.move_to_end(query)
            return cached

        embedder = self._embedder()
        vector = np.asarray(embedder.embed([query])[0], dtype=np.float32)
        norm = np.linalg.norm(vector)
        normalized = vector if norm == 0 else vector / norm

        self._query_embedding_cache[query] = normalized
        if len(self._query_embedding_cache) > _QUERY_EMBEDDING_CACHE_SIZE:
            self._query_embedding_cache.popitem(last=False)
        return normalized

    def _embed_reusing_previous(
        self, chunks: list[Chunk], previous: "LocalIndexes | None"
    ) -> np.ndarray:
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)

        reusable: dict[tuple[str, str], np.ndarray] = {}
        if previous is not None and previous.vectors is not None:
            reusable = {
                (chunk.chunk_id, chunk.text): previous.vectors[index]
                for index, chunk in enumerate(previous.chunks)
            }

        vectors: list[np.ndarray | None] = [None] * len(chunks)
        to_embed_indices: list[int] = []
        to_embed_texts: list[str] = []
        for index, chunk in enumerate(chunks):
            reused = reusable.get((chunk.chunk_id, chunk.text))
            if reused is not None:
                vectors[index] = reused
            else:
                to_embed_indices.append(index)
                to_embed_texts.append(chunk.text)

        if to_embed_texts:
            new_vectors = self._embed_and_normalize(to_embed_texts)
            for position, chunk_index in enumerate(to_embed_indices):
                vectors[chunk_index] = new_vectors[position]

        return np.vstack(vectors).astype(np.float32)

    def _embed_and_normalize(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        embedder = self._embedder()
        vectors = np.asarray(embedder.embed(texts), dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)

    def _embedder(self) -> object:
        if self.embedder is None:
            self.embedder = FastEmbedder()
        return self.embedder

    @staticmethod
    def _chunk_to_json(chunk: Chunk) -> dict[str, Any]:
        data = asdict(chunk)
        data["source_path"] = str(chunk.source_path)
        data["bbox_refs"] = list(chunk.bbox_refs)
        return data

    @staticmethod
    def _chunk_from_json(data: dict[str, Any]) -> Chunk:
        return Chunk(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            source_path=Path(data["source_path"]),
            filing_type=data["filing_type"],
            company=data["company"],
            ticker=data["ticker"],
            filing_date=data["filing_date"],
            period_end=data["period_end"],
            section=data["section"],
            page_start=data["page_start"],
            page_end=data["page_end"],
            text=data["text"],
            bbox_refs=tuple(data.get("bbox_refs") or ()),
        )
