"""Offline evaluation harness.

Measures retrieval hit-rate, citation coverage, and routing accuracy
(resolved vs needs_approval vs escalated) against data/eval/questions.jsonl.
Run: python scripts/evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from resolve_agent.config import Settings  # noqa: E402
from resolve_agent.service import ResolveService  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    service = ResolveService(settings)
    eval_path = settings.kb_path.parent / "eval" / "questions.jsonl"
    cases = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]

    retrieval_hits = retrieval_total = 0
    routing_hits = 0
    cited = 0
    for case in cases:
        chunks = service.retriever.search(case["question"], top_k=4)
        if case["expected_source"]:
            retrieval_total += 1
            retrieval_hits += any(c.source == case["expected_source"] for c in chunks)
        result = service.ask(case["question"])
        routing_hits += result["status"] == case["expected_status"]
        cited += bool(result.get("citations"))
        print(f"[{result['status']:>15}] {case['question']}")

    print(
        json.dumps(
            {
                "cases": len(cases),
                "retrieval_hit_rate": round(retrieval_hits / max(retrieval_total, 1), 3),
                "routing_accuracy": round(routing_hits / len(cases), 3),
                "citation_coverage": round(cited / len(cases), 3),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
