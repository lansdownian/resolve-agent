"""Runtime configuration, resolved from the environment with sane defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _project_root() -> Path:
    # src/resolve_agent/config.py -> project root is three levels up in a
    # source checkout. When installed, fall back to the working directory.
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data" / "knowledge_base").exists():
        return candidate
    return Path.cwd()


@dataclass(frozen=True)
class Settings:
    kb_path: Path
    orders_path: Path
    use_llm: bool = False
    llm_model: str = "gpt-4o-mini"
    top_k: int = 4
    confidence_threshold: float = 0.5
    # Vector database (Qdrant). backend: "qdrant" (default) or "lexical".
    vector_backend: str = "qdrant"
    qdrant_path: Path | None = None  # embedded/local persistence
    qdrant_url: str | None = None  # e.g. http://localhost:6333 (server mode)
    qdrant_collection: str = "resolve_kb"
    reindex: bool = False
    # Embeddings: "fastembed" (default, local BGE), "openai", or "hashing"
    # (deterministic, dependency-free; used in tests).
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    @classmethod
    def from_env(cls) -> "Settings":
        root = _project_root()
        qdrant_url = os.getenv("RESOLVE_QDRANT_URL") or None
        return cls(
            kb_path=Path(os.getenv("RESOLVE_KB_PATH", root / "data" / "knowledge_base")),
            orders_path=Path(os.getenv("RESOLVE_ORDERS_PATH", root / "data" / "orders.json")),
            use_llm=os.getenv("RESOLVE_USE_LLM", "0") == "1",
            llm_model=os.getenv("RESOLVE_LLM_MODEL", "gpt-4o-mini"),
            vector_backend=os.getenv("RESOLVE_VECTOR_BACKEND", "qdrant"),
            qdrant_path=Path(os.getenv("RESOLVE_QDRANT_PATH", root / "data" / "qdrant")),
            qdrant_url=qdrant_url,
            qdrant_collection=os.getenv("RESOLVE_QDRANT_COLLECTION", "resolve_kb"),
            reindex=os.getenv("RESOLVE_REINDEX", "0") == "1",
            embedding_provider=os.getenv("RESOLVE_EMBEDDINGS", "fastembed"),
            embedding_model=os.getenv(
                "RESOLVE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
            ),
        )
