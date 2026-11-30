"""Dependency-light TF-IDF retrieval with JSON persistence."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .ingestion import DocumentChunk

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float


class LocalIndex:
    def __init__(self, chunks: list[DocumentChunk] | None = None) -> None:
        self.chunks: list[DocumentChunk] = chunks or []
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.vectors: list[dict[int, float]] = []
        if chunks:
            self.build(chunks)

    def build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        document_frequency: dict[str, int] = {}
        tokenized = []
        for chunk in self.chunks:
            terms = set(_tokens(chunk.text))
            tokenized.append(terms)
            for term in terms:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        self.vocabulary = {term: index for index, term in enumerate(sorted(document_frequency))}
        count = len(self.chunks)
        self.idf = [math.log((1 + count) / (1 + document_frequency[term])) + 1 for term in sorted(document_frequency)]
        self.vectors = [self._vector(_tokens(chunk.text)) for chunk in self.chunks]

    def _vector(self, tokens: list[str]) -> dict[int, float]:
        if not tokens:
            return {}
        counts: dict[str, int] = {}
        for token in tokens:
            if token in self.vocabulary:
                counts[token] = counts.get(token, 0) + 1
        total = len(tokens)
        vector = {
            self.vocabulary[token]: (count / total) * self.idf[self.vocabulary[token]]
            for token, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        return {key: value / norm for key, value in vector.items()} if norm else {}

    def search(self, query: str, *, top_k: int = 5, min_score: float = 0.05) -> list[SearchResult]:
        if not self.chunks or not query.strip():
            return []
        query_vector = self._vector(_tokens(query))
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = sum(query_vector.get(key, 0.0) * value for key, value in vector.items())
            if score >= min_score:
                scored.append(SearchResult(chunk, score))
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "vocabulary": self.vocabulary,
            "idf": self.idf,
            "vectors": [{str(key): value for key, value in vector.items()} for vector in self.vectors],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LocalIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls()
        index.chunks = [DocumentChunk.from_dict(item) for item in payload["chunks"]]
        index.vocabulary = {str(key): int(value) for key, value in payload["vocabulary"].items()}
        index.idf = [float(value) for value in payload["idf"]]
        index.vectors = [{int(key): float(value) for key, value in vector.items()} for vector in payload["vectors"]]
        return index
