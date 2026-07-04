from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from filingrag.models import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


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

    @property
    def vectors_path(self) -> Path:
        return self.index_dir / "vectors.npy"

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def bm25_tokens_path(self) -> Path:
        return self.index_dir / "bm25_tokens.json"

    def build(self, chunks: list[Chunk]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks = list(chunks)
        self.bm25_tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.vectors = self._embed_and_normalize(self.chunks)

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

    def ensure_loaded(self) -> None:
        if self.vectors is None:
            self.load()

    def embed_query(self, query: str) -> np.ndarray:
        embedder = self._embedder()
        vector = np.asarray(embedder.embed([query])[0], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def _embed_and_normalize(self, chunks: list[Chunk]) -> np.ndarray:
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        embedder = self._embedder()
        vectors = np.asarray(embedder.embed([chunk.text for chunk in chunks]), dtype=np.float32)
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
