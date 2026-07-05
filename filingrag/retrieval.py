from __future__ import annotations

import math

import numpy as np

from filingrag.indexing import FILTER_FIELDS, LocalIndexes, tokenize
from filingrag.models import Chunk, RetrievalHit

FILTER_FIELDS = set(FILTER_FIELDS)


class HybridRetriever:
    def __init__(self, indexes: LocalIndexes) -> None:
        self.indexes = indexes

    def search(
        self,
        query: str,
        filters: dict | None = None,
        top_k: int = 10,
        dense_weight: float = 0.7,
    ) -> list[RetrievalHit]:
        self._validate_top_k(top_k)
        dense_weight = self._validate_dense_weight(dense_weight)
        if top_k <= 0:
            return []
        self.indexes.ensure_loaded()
        if not self.indexes.chunks:
            return []

        filtered_indices = self._filtered_indices(filters)
        if not filtered_indices:
            return []

        query_tokens = tokenize(query)
        query_token_set = set(query_tokens)
        dense_scores = self._dense_scores(query, filtered_indices)
        lexical_scores = self._bm25_scores(query_tokens, filtered_indices)
        dense_norm = self._normalize(dense_scores)
        lexical_norm = self._normalize(lexical_scores)

        hits: list[RetrievalHit] = []
        for position, index in enumerate(filtered_indices):
            chunk = self.indexes.chunks[index]
            boost = self._boost(
                query, query_token_set, chunk, self.indexes.token_sets[index]
            )
            hybrid_score = (
                dense_weight * dense_norm[position]
                + (1.0 - dense_weight) * lexical_norm[position]
                + boost
            )
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    dense_score=dense_norm[position],
                    lexical_score=lexical_norm[position],
                    hybrid_score=min(hybrid_score, 1.0),
                    reason=self._reason(dense_norm[position], lexical_norm[position], boost),
                )
            )

        hits.sort(key=lambda hit: hit.hybrid_score, reverse=True)
        return [hit for hit in hits[:top_k] if hit.hybrid_score > 0]

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")

    @staticmethod
    def _validate_dense_weight(dense_weight: float) -> float:
        if isinstance(dense_weight, bool) or not isinstance(dense_weight, (int, float)):
            raise ValueError("dense_weight must be a finite number between 0.0 and 1.0")
        dense_weight = float(dense_weight)
        if not math.isfinite(dense_weight) or not 0.0 <= dense_weight <= 1.0:
            raise ValueError("dense_weight must be a finite number between 0.0 and 1.0")
        return dense_weight

    def _filtered_indices(self, filters: dict | None) -> list[int]:
        filters = {key: value for key, value in (filters or {}).items() if value is not None}
        unsupported = set(filters) - FILTER_FIELDS
        if unsupported:
            raise ValueError(f"Unsupported retrieval filter: {sorted(unsupported)[0]}")

        if not filters:
            return list(range(len(self.indexes.chunks)))

        matched: set[int] | None = None
        for key, value in filters.items():
            field_index = self.indexes.filter_index.get(key, {})
            candidates = field_index.get(value, frozenset())
            matched = set(candidates) if matched is None else (matched & candidates)
            if not matched:
                return []
        return sorted(matched)

    def _dense_scores(self, query: str, indices: list[int]) -> list[float]:
        vectors = self.indexes.vectors
        if vectors is None or vectors.size == 0:
            return [0.0 for _ in indices]
        query_vector = self.indexes.embed_query(query)
        if query_vector.size == 0 or query_vector.shape[0] != vectors.shape[1]:
            return [0.0 for _ in indices]
        scores = np.dot(vectors[indices], query_vector)
        return [float(max(score, 0.0)) for score in scores]

    def _bm25_scores(self, query_tokens: list[str], indices: list[int]) -> list[float]:
        if not query_tokens:
            return [0.0 for _ in indices]

        doc_count = len(indices)
        if doc_count == 0:
            return []

        doc_lengths = self.indexes.doc_lengths
        total_len = sum(doc_lengths[index] for index in indices)
        avgdl = total_len / doc_count if doc_count else 0.0

        full_corpus = doc_count == len(self.indexes.chunks)
        index_set = None if full_corpus else set(indices)

        doc_freqs: dict[str, int] = {}
        for token in set(query_tokens):
            postings = self.indexes.inverted_index.get(token)
            if not postings:
                doc_freqs[token] = 0
            elif full_corpus:
                doc_freqs[token] = len(postings)
            else:
                doc_freqs[token] = len(postings & index_set)

        k1 = 1.5
        b = 0.75
        scores: list[float] = []
        for index in indices:
            term_counts = self.indexes.term_freqs[index]
            doc_len = doc_lengths[index]
            score = 0.0
            for token in query_tokens:
                frequency = term_counts.get(token, 0)
                if frequency == 0:
                    continue
                df = doc_freqs[token]
                idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1.0 - b + b * (doc_len / avgdl if avgdl else 0.0))
                score += idf * (frequency * (k1 + 1.0)) / denominator
            scores.append(score)
        return scores

    @staticmethod
    def _normalize(scores: list[float]) -> list[float]:
        if not scores:
            return []
        max_score = max(scores)
        min_score = min(scores)
        if max_score <= 0:
            return [0.0 for _ in scores]
        if math.isclose(max_score, min_score):
            return [1.0 if score > 0 else 0.0 for score in scores]
        span = max_score - min_score
        return [(score - min_score) / span for score in scores]

    @staticmethod
    def _boost(
        query: str, query_token_set: set[str], chunk: Chunk, chunk_token_set: frozenset[str]
    ) -> float:
        boost = 0.0
        if query_token_set:
            boost += 0.05 * (len(query_token_set & chunk_token_set) / len(query_token_set))

        query_lower = query.lower()
        if chunk.ticker and chunk.ticker.lower() in query_lower:
            boost += 0.05
        company_tokens = set(tokenize(chunk.company))
        if company_tokens and company_tokens & query_token_set:
            boost += 0.05
        return min(boost, 0.15)

    @staticmethod
    def _reason(dense_score: float, lexical_score: float, boost: float) -> str:
        reasons: list[str] = []
        if dense_score > 0:
            reasons.append("dense")
        if lexical_score > 0:
            reasons.append("lexical")
        if boost > 0:
            reasons.append("metadata")
        return ", ".join(reasons) or "no score"
