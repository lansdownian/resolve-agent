"""Command-line demo: python -m resolve_agent.cli "your question" """

from __future__ import annotations

import argparse
import json

from .service import ResolveService


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the ResolveAI support agent.")
    parser.add_argument("question", nargs="+", help="Customer question")
    parser.add_argument("--thread-id", default=None)
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Auto-approve human-review actions (demo only)",
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON result")
    args = parser.parse_args()

    service = ResolveService()
    result = service.ask(" ".join(args.question), thread_id=args.thread_id)
    if result["status"] == "needs_approval" and args.approve:
        result = service.resume(result["thread_id"], approved=True)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"Status: {result['status']}  (intent={result.get('intent')}, confidence={result.get('confidence')})")
    if result["status"] == "needs_approval":
        print(f"Human approval needed: {result['approval']}")
        print("Re-run with --approve to approve it in this demo.")
    else:
        print(f"\n{result['answer']}")
        if result.get("citations"):
            print("\nSources:")
            for citation in result["citations"]:
                print(f"  [{citation['index']}] {citation['title']} ({citation['source']})")
    print("\nTrace: " + " -> ".join(result.get("trace", [])))


if __name__ == "__main__":
    main()
