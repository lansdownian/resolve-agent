"""Qdrant vector database + embedding providers.

Default stack (no API key required):
- Embeddings: FastEmbed running BAAI/bge-small-en-v1.5 locally (ONNX).
  The model downloads once and is cached by FastEmbed.
- Vector DB: Qdrant. Embedded/persistent on disk by default
  (``RESOLVE_QDRANT_PATH``), or a real Qdrant server when
  ``RESOLVE_QDRANT_URL`` is set (see docker-compose.yml).

Alternatives: OpenAI embeddings (``RESOLVE_EMBEDDINGS=openai``) or a
deterministic hashing embedder for tests (``RESOLVE_EMBEDDINGS=hashing``).
"""

from __future__ import annotations

import hashlib
import math

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from .config import Settings
from .retrieval import tokenize


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embedder (tests / offline fallback)."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            digest = hashlib.md5(token.encode()).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbeddings(Embeddings):
    """Local semantic embeddings via FastEmbed (BGE small by default)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the BGE query instruction prefix.
        return next(iter(self._model.query_embed([text]))).tolist()


def get_embeddings(settings: Settings) -> Embeddings:
    provider = settings.embedding_provider.lower()
    if provider == "fastembed":
        return FastEmbedEmbeddings(settings.embedding_model)
    if provider == "hashing":
        return HashingEmbeddings()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model)
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")


def _client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    if settings.qdrant_path is None or str(settings.qdrant_path) == ":memory:":
        return QdrantClient(location=":memory:")
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def build_vector_store(
    settings: Settings, chunks: list[Document]
) -> QdrantVectorStore:
    """Create or reuse the Qdrant collection for the knowledge-base chunks.

    The collection is reused when it already holds the same number of
    points; set ``RESOLVE_REINDEX=1`` to force a rebuild after editing
    documents in place.
    """
    embeddings = get_embeddings(settings)
    client = _client(settings)
    collection = settings.qdrant_collection

    exists = client.collection_exists(collection)
    count = client.count(collection).count if exists else 0
    if exists and count == len(chunks) and not settings.reindex:
        return QdrantVectorStore(
            client=client, collection_name=collection, embedding=embeddings
        )

    if exists:
        client.delete_collection(collection)
    dimension = len(embeddings.embed_query("dimension probe"))
    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(
            size=dimension, distance=models.Distance.COSINE
        ),
    )
    store = QdrantVectorStore(
        client=client, collection_name=collection, embedding=embeddings
    )
    store.add_documents(chunks)
    return store
