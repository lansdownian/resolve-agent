from dataclasses import replace
from pathlib import Path

from conftest import make_service
from conftest import test_settings as make_test_settings
from resolve_agent.retrieval import HybridIndex, HybridRetriever
from resolve_agent.vector_store import HashingEmbeddings, build_vector_store


def test_hashing_embeddings_are_deterministic_and_normalised():
    embedder = HashingEmbeddings()
    first = embedder.embed_query("refund policy")
    second = embedder.embed_query("refund policy")
    assert first == second
    assert len(first) == 384
    assert abs(sum(v * v for v in first) - 1.0) < 1e-6


def test_qdrant_vector_store_round_trip():
    settings = make_test_settings()
    lexical = HybridIndex.from_path(settings.kb_path)
    store = build_vector_store(settings, lexical.chunks)
    assert store.client.count(settings.qdrant_collection).count == len(lexical.chunks)

    results = store.similarity_search_with_score("refund money back", k=3)
    assert results
    assert results[0][0].metadata["source"] == "refunds.md"


def test_qdrant_persistence_reuses_collection(tmp_path: Path):
    settings = replace(make_test_settings(), qdrant_path=tmp_path / "qdrant")
    lexical = HybridIndex.from_path(settings.kb_path)
    first = build_vector_store(settings, lexical.chunks)
    first_ids = {p.id for p in first.client.scroll(settings.qdrant_collection)[0]}
    first.client.close()

    second = build_vector_store(settings, lexical.chunks)
    second_ids = {p.id for p in second.client.scroll(settings.qdrant_collection)[0]}
    assert first_ids == second_ids  # reused, not re-embedded


def test_hybrid_retriever_fuses_semantic_and_lexical():
    service = make_service()
    assert isinstance(service.retriever, HybridRetriever)
    assert service.vector_store is not None
    results = service.retriever.search("How long do refunds take after approval?")
    assert results[0].source == "refunds.md"


def test_service_reports_vector_backend():
    service = make_service()
    assert service.settings.vector_backend == "qdrant"
    result = service.ask("How do I reset my password?")
    assert result["status"] == "resolved"
