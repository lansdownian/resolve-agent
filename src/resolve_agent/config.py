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
    confidence_threshold: float = 0.45

    @classmethod
    def from_env(cls) -> "Settings":
        root = _project_root()
        return cls(
            kb_path=Path(os.getenv("RESOLVE_KB_PATH", root / "data" / "knowledge_base")),
            orders_path=Path(os.getenv("RESOLVE_ORDERS_PATH", root / "data" / "orders.json")),
            use_llm=os.getenv("RESOLVE_USE_LLM", "0") == "1",
            llm_model=os.getenv("RESOLVE_LLM_MODEL", "gpt-4o-mini"),
        )
