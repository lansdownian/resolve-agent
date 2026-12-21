"""Service layer wrapping the graph for the API, CLI, and evaluations."""

from __future__ import annotations

import uuid

from langgraph.types import Command

from .config import Settings
from .graph import build_graph
from .retrieval import HybridIndex, HybridRetriever
from .tools import OrderStore


class ResolveService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.lexical = HybridIndex.from_path(self.settings.kb_path)
        vector_store = None
        if self.settings.vector_backend.lower() == "qdrant":
            from .vector_store import build_vector_store

            vector_store = build_vector_store(self.settings, self.lexical.chunks)
        self.vector_store = vector_store
        self.retriever = HybridRetriever(self.lexical, vector_store)
        # Backwards-compatible alias for the lexical index.
        self.index = self.lexical
        self.orders = OrderStore(self.settings.orders_path)
        self.graph = build_graph(self.settings, self.retriever, self.orders)

    def ask(self, question: str, thread_id: str | None = None) -> dict:
        thread_id = thread_id or uuid.uuid4().hex
        result = self.graph.invoke(
            {"question": question, "trace": []},
            config={"configurable": {"thread_id": thread_id}},
        )
        return self._present(thread_id, result)

    def resume(self, thread_id: str, approved: bool) -> dict:
        result = self.graph.invoke(
            Command(resume={"approved": approved}),
            config={"configurable": {"thread_id": thread_id}},
        )
        return self._present(thread_id, result)

    @staticmethod
    def _present(thread_id: str, result: dict) -> dict:
        interrupts = result.get("__interrupt__") or []
        if interrupts:
            payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            return {
                "thread_id": thread_id,
                "status": "needs_approval",
                "answer": None,
                "approval": payload,
                "intent": result.get("intent"),
                "confidence": result.get("confidence"),
                "citations": [],
                "trace": result.get("trace", []),
            }
        return {
            "thread_id": thread_id,
            "status": result.get("status", "resolved"),
            "answer": result.get("answer"),
            "approval": None,
            "intent": result.get("intent"),
            "urgency": result.get("urgency"),
            "confidence": result.get("confidence"),
            "citations": result.get("citations", []),
            "ticket": result.get("ticket"),
            "trace": result.get("trace", []),
        }
