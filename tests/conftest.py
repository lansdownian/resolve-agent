"""Shared test helpers: fast, offline settings (hashing embeddings,
in-memory Qdrant) so tests never download a model or touch disk."""

from dataclasses import replace
from pathlib import Path

from resolve_agent.config import Settings
from resolve_agent.service import ResolveService


def test_settings() -> Settings:
    return replace(
        Settings.from_env(),
        embedding_provider="hashing",
        qdrant_path=Path(":memory:"),
        qdrant_url=None,
    )


def make_service() -> ResolveService:
    return ResolveService(test_settings())
