"""(Re)build the Qdrant vector index from the knowledge base.

Run: python scripts/ingest.py
Honours RESOLVE_QDRANT_URL / RESOLVE_QDRANT_PATH / RESOLVE_EMBEDDINGS.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from resolve_agent.config import Settings  # noqa: E402
from resolve_agent.retrieval import HybridIndex  # noqa: E402
from resolve_agent.vector_store import build_vector_store  # noqa: E402


def main() -> None:
    settings = replace(Settings.from_env(), reindex=True)
    lexical = HybridIndex.from_path(settings.kb_path)
    store = build_vector_store(settings, lexical.chunks)
    count = store.client.count(settings.qdrant_collection).count
    target = settings.qdrant_url or str(settings.qdrant_path)
    print(
        f"Indexed {count} chunks into Qdrant collection "
        f"'{settings.qdrant_collection}' at {target} "
        f"using {settings.embedding_provider} embeddings "
        f"({settings.embedding_model})."
    )


if __name__ == "__main__":
    main()
