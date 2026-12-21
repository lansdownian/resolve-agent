"""Hybrid retrieval over the knowledge base.

Documents are loaded and chunked with LangChain, then indexed with a
TF-IDF + keyword-overlap hybrid scorer. This keeps the demo fully offline
and deterministic; swapping in a vector store (pgvector, Qdrant, Chroma)
only means replacing ``HybridIndex.search`` behind the same interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "i",
    "you", "my", "me", "we", "it", "to", "of", "for", "in", "on", "and",
    "or", "if", "how", "what", "when", "where", "can", "could", "please",
    "with", "after", "before", "this", "that", "have", "has", "will",
    "where", "offer", "get", "got",
}


def _stem(token: str) -> str:
    """Very small stemmer so refund/refunds and approved/approval match."""
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("al"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        _stem(t)
        for t in _TOKEN_RE.findall(text.lower())
        if t not in _STOPWORDS and not t.isdigit()
    ]


@dataclass
class RetrievedChunk:
    text: str
    source: str
    title: str
    score: float
    coverage: float = 0.0

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "title": self.title,
            "score": round(self.score, 4),
            "coverage": round(self.coverage, 4),
        }


def load_documents(kb_path: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(kb_path.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next(
            (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("# ")),
            path.stem,
        )
        documents.append(
            Document(page_content=text, metadata={"source": path.name, "title": title})
        )
    if not documents:
        raise FileNotFoundError(f"No markdown documents found in {kb_path}")
    return documents


class HybridIndex:
    """TF-IDF cosine similarity blended with keyword coverage."""

    def __init__(self, documents: list[Document], chunk_size: int = 700, chunk_overlap: int = 120):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.chunks: list[Document] = splitter.split_documents(documents)
        self._chunk_tokens = [tokenize(c.page_content) for c in self.chunks]

        doc_freq: Counter[str] = Counter()
        for tokens in self._chunk_tokens:
            doc_freq.update(set(tokens))
        n = max(len(self.chunks), 1)
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()
        }
        self._vectors = [self._vectorize(tokens) for tokens in self._chunk_tokens]

    @classmethod
    def from_path(cls, kb_path: Path) -> "HybridIndex":
        return cls(load_documents(kb_path))

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {
            term: (count / total) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(value * b.get(term, 0.0) for term, value in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_vector = self._vectorize(query_tokens)
        query_terms = set(query_tokens)

        scored: list[RetrievedChunk] = []
        for chunk, tokens, vector in zip(self.chunks, self._chunk_tokens, self._vectors):
            tfidf = self._cosine(query_vector, vector)
            coverage = len(query_terms & set(tokens)) / len(query_terms)
            title_terms = set(tokenize(chunk.metadata.get("title", "")))
            title_boost = 0.1 * (len(query_terms & title_terms) / len(query_terms))
            score = 0.7 * tfidf + 0.3 * coverage + title_boost
            if score > 0.05:
                scored.append(
                    RetrievedChunk(
                        text=chunk.page_content.strip(),
                        source=chunk.metadata.get("source", "unknown"),
                        title=chunk.metadata.get("title", "Untitled"),
                        score=score,
                        coverage=coverage,
                    )
                )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
