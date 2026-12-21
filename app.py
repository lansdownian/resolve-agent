"""Gradio front end for ResolveAI (Hugging Face Spaces free tier)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
os.environ.setdefault("RESOLVE_QDRANT_PATH", "/tmp/resolve-qdrant")

import gradio as gr

try:
    import spaces
except ImportError:  # local run, outside Hugging Face Spaces
    spaces = None

from resolve_agent.service import ResolveService

service = ResolveService()


def _gpu(fn):
    # ZeroGPU Spaces refuse to start without a @spaces.GPU function.
    return spaces.GPU(fn) if spaces is not None else fn


@_gpu
def _gpu_probe() -> bool:
    """ZeroGPU requires a GPU-decorated function; ResolveAI itself
    runs on CPU (local embeddings + embedded Qdrant).
    """
    return True


def _format(result: dict) -> str:
    lines = []
    if result.get("answer"):
        lines.append(result["answer"])
    if result.get("citations"):
        lines.append("\nSources:")
        for i, citation in enumerate(result["citations"], 1):
            lines.append(f"[{i}] {citation['title']} ({citation['source']})")
    lines.append(
        f"\nStatus: {result['status']} · intent: {result.get('intent')} · "
        f"confidence: {result.get('confidence')}"
    )
    if result.get("trace"):
        lines.append("Trace: " + " -> ".join(result["trace"]))
    return "\n".join(lines)


def ask(question: str):
    if not question.strip():
        return "", gr.update(visible=False), ""
    result = service.ask(question)
    if result["status"] == "needs_approval":
        action = result["approval"]["action"]
        prompt = (
            f"Approval needed: issue a refund of ₹{action['amount_inr']} "
            f"for order {action['order_id']}?"
        )
        return prompt, gr.update(visible=True), result["thread_id"]
    return _format(result), gr.update(visible=False), ""


def decide(thread_id: str, approved: bool):
    result = service.resume(thread_id, approved=approved)
    return _format(result), gr.update(visible=False), ""


with gr.Blocks(title="ResolveAI") as demo:
    gr.Markdown(
        "# ResolveAI\n"
        "Agentic RAG support copilot — LangGraph routing, Qdrant vector "
        "search, tool use, and human-in-the-loop refund approval.\n\n"
        "Try: *When will I get my money back?* · *Where is my order "
        "ORD-1002?* · *Please refund my order ORD-1001*"
    )
    question = gr.Textbox(label="Ask ResolveAI", placeholder="How can I help?")
    ask_button = gr.Button("Ask", variant="primary")
    output = gr.Textbox(label="Response", lines=10)
    thread_state = gr.State("")
    with gr.Row(visible=False) as approval_row:
        approve_button = gr.Button("Approve refund", variant="primary")
        decline_button = gr.Button("Decline")

    ask_button.click(ask, inputs=question, outputs=[output, approval_row, thread_state])
    question.submit(ask, inputs=question, outputs=[output, approval_row, thread_state])
    approve_button.click(
        lambda tid: decide(tid, True),
        inputs=thread_state,
        outputs=[output, approval_row, thread_state],
    )
    decline_button.click(
        lambda tid: decide(tid, False),
        inputs=thread_state,
        outputs=[output, approval_row, thread_state],
    )

if __name__ == "__main__":
    demo.launch()
