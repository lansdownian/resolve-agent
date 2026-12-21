"""FastAPI app: chat, human approval, health, and a small web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .service import ResolveService

_STATIC = Path(__file__).parent / "static" / "index.html"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool


def create_app(service: ResolveService | None = None) -> FastAPI:
    svc = service or ResolveService()
    app = FastAPI(title="ResolveAI", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "documents_indexed": len(svc.lexical.chunks),
            "vector_backend": svc.settings.vector_backend,
            "embedding_provider": svc.settings.embedding_provider,
            "qdrant_collection": svc.settings.qdrant_collection,
        }

    @app.post("/chat")
    def chat(request: ChatRequest) -> dict:
        return svc.ask(request.message, thread_id=request.thread_id)

    @app.post("/chat/{thread_id}/approve")
    def approve(thread_id: str, request: ApprovalRequest) -> dict:
        try:
            return svc.resume(thread_id, approved=request.approved)
        except Exception as exc:  # unknown / already-finished thread
            raise HTTPException(status_code=404, detail=f"No pending approval for thread {thread_id}") from exc

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(_STATIC)

    return app


_app = None


def __getattr__(name: str):
    # Lazily build the default app (and its vector index) only when a server
    # actually asks for it, so importing this module stays cheap. Cache it:
    # embedded Qdrant allows only one client per storage folder.
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
