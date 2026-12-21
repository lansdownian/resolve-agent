"""The LangGraph agent workflow.

    classify -> retrieve -> use_tools -> assess
                                            |
              +-----------------------------+------------------------------+
              |                             |                              |
        human_review (interrupt)        escalate                      answer
              |                             |                              |
              +-----------------------------+------------------------------+
                                            |
                                           END

Key agentic patterns on display:
- routing by intent, urgency, confidence, and action risk
- retrieval-augmented generation with citations
- tool use against business systems (order lookup, refund policy)
- human-in-the-loop approval via LangGraph ``interrupt`` for write actions
- graceful escalation with a support ticket when confidence is low
- a full execution trace for observability and evaluation
"""

from __future__ import annotations

import re
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .config import Settings
from .llm import compose_answer
from .retrieval import HybridRetriever
from .tools import OrderStore, create_ticket

_ORDER_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)

_INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": ("refund", "charge", "charged", "payment", "invoice", "billing", "upi", "debited"),
    "shipping": ("delivery", "delivered", "shipping", "tracking", "courier", "address", "where is my order"),
    "account": ("password", "login", "sign in", "account", "two-factor", "delete my account"),
    "technical": ("not working", "will not", "won't", "broken", "pairing", "bluetooth", "power on", "reset"),
}
_URGENT_WORDS = ("urgent", "asap", "immediately", "cannot login", "can't login", "locked out")
_NEGATIVE_WORDS = ("angry", "frustrated", "terrible", "worst", "unacceptable", "disappointed")


class AgentState(TypedDict, total=False):
    question: str
    intent: str
    urgency: str
    sentiment: str
    retrieved: list[dict]
    tool_results: dict
    confidence: float
    risk: str
    needs_approval: bool
    approval_action: dict
    approved: bool
    status: str
    answer: str
    citations: list[dict]
    ticket: dict
    trace: list[str]


def _trace(state: AgentState, step: str) -> list[str]:
    return [*state.get("trace", []), step]


def build_graph(settings: Settings, retriever: HybridRetriever, orders: OrderStore):
    def classify(state: AgentState) -> AgentState:
        question = state["question"].lower()
        scores = {
            intent: sum(word in question for word in words)
            for intent, words in _INTENT_KEYWORDS.items()
        }
        intent = max(scores, key=scores.get) if max(scores.values()) > 0 else "general"
        urgency = "high" if any(word in question for word in _URGENT_WORDS) else "normal"
        sentiment = "negative" if any(word in question for word in _NEGATIVE_WORDS) else "neutral"
        return {
            "intent": intent,
            "urgency": urgency,
            "sentiment": sentiment,
            "trace": _trace(state, f"classify:intent={intent},urgency={urgency}"),
        }

    def retrieve(state: AgentState) -> AgentState:
        # Order ids are tool arguments, not retrieval terms; expand them into
        # the policy concepts that surround an order question.
        expansion = (
            "refund return policy"
            if "refund" in state["question"].lower()
            else "order delivery tracking"
        )
        query = _ORDER_RE.sub(expansion, state["question"])
        chunks = retriever.search(query, top_k=settings.top_k)
        return {
            "retrieved": [c.as_dict() for c in chunks],
            "trace": _trace(
                state,
                "retrieve:" + ",".join(c.source for c in chunks) if chunks else "retrieve:none",
            ),
        }

    def use_tools(state: AgentState) -> AgentState:
        question = state["question"]
        results: dict = {}
        steps: list[str] = []
        match = _ORDER_RE.search(question)
        if match:
            order_id = match.group(0).upper()
            order = orders.lookup_order(order_id)
            if order:
                results["order"] = order
                steps.append(f"tool:lookup_order({order_id})")
            if "refund" in question.lower():
                results["refund_eligibility"] = orders.check_refund_eligibility(order_id)
                steps.append(f"tool:check_refund_eligibility({order_id})")
        trace = state.get("trace", [])
        for step in steps:
            trace = [*trace, step]
        return {"tool_results": results, "trace": trace}

    def assess(state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])
        top_score = retrieved[0]["score"] if retrieved else 0.0
        coverage = retrieved[0].get("coverage", 0.0) if retrieved else 0.0
        confidence = (
            min(0.95, 0.1 + 1.2 * top_score + 0.3 * coverage) if retrieved else 0.15
        )
        # A successful tool lookup is strong evidence even if retrieval is thin.
        if state.get("tool_results", {}).get("order"):
            confidence = max(confidence, 0.8)

        question = state["question"].lower()
        eligibility = state.get("tool_results", {}).get("refund_eligibility", {})
        wants_refund_action = (
            "refund" in question
            and bool(_ORDER_RE.search(question))
            and not any(word in question for word in ("how", "policy", "eligible", "can i"))
        )
        needs_approval = bool(wants_refund_action and eligibility.get("eligible"))
        approval_action = (
            {
                "type": "issue_refund",
                "order_id": state["tool_results"]["order"]["order_id"],
                "amount_inr": eligibility.get("amount_inr"),
            }
            if needs_approval
            else {}
        )
        return {
            "confidence": round(confidence, 3),
            "risk": "high" if needs_approval else "low",
            "needs_approval": needs_approval,
            "approval_action": approval_action,
            "trace": _trace(
                state, f"assess:confidence={confidence:.2f},approval={needs_approval}"
            ),
        }

    def route(state: AgentState) -> str:
        if state.get("needs_approval"):
            return "human_review"
        if state.get("confidence", 0) < settings.confidence_threshold:
            return "escalate"
        return "answer"

    def human_review(state: AgentState) -> AgentState:
        # Pauses the graph (checkpointed by thread_id) until a human resumes
        # it with Command(resume={"approved": True | False}).
        decision = interrupt(
            {
                "action": state.get("approval_action", {}),
                "question": state["question"],
                "prompt": "Approve this refund?",
            }
        )
        approved = decision.get("approved", False) if isinstance(decision, dict) else bool(decision)
        tool_results = dict(state.get("tool_results", {}))
        if approved:
            tool_results["refund_issued"] = orders.issue_refund(
                state["approval_action"]["order_id"]
            )
        return {
            "approved": approved,
            "tool_results": tool_results,
            "trace": _trace(state, f"human_review:approved={approved}"),
        }

    def escalate(state: AgentState) -> AgentState:
        ticket = create_ticket(state["question"], state.get("intent", "general"), state.get("urgency", "normal"))
        return {
            "ticket": ticket,
            "status": "escalated",
            "answer": (
                "I don't have a confident answer for that yet, so I've escalated it "
                f"to our human support team as ticket {ticket['ticket_id']}. "
                "They'll follow up with you directly."
            ),
            "citations": [],
            "trace": _trace(state, f"escalate:{ticket['ticket_id']}"),
        }

    def answer(state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])
        text = compose_answer(settings, state["question"], retrieved, state.get("tool_results", {}))
        if state.get("needs_approval") and not state.get("approved"):
            text = (
                "A human reviewer did not approve that refund, so no money has been "
                "moved. " + text
            )
            status = "approval_declined"
        elif state.get("tool_results", {}).get("refund_issued", {}).get("issued"):
            status = "action_completed"
        else:
            status = "resolved"
        citations = [
            {"index": i, "source": c["source"], "title": c["title"], "score": c["score"]}
            for i, c in enumerate(retrieved, start=1)
        ]
        return {
            "answer": text,
            "status": status,
            "citations": citations,
            "trace": _trace(state, f"answer:status={status}"),
        }

    builder = StateGraph(AgentState)
    builder.add_node("classify", classify)
    builder.add_node("retrieve", retrieve)
    builder.add_node("use_tools", use_tools)
    builder.add_node("assess", assess)
    builder.add_node("human_review", human_review)
    builder.add_node("escalate", escalate)
    builder.add_node("answer", answer)

    builder.add_edge(START, "classify")
    builder.add_edge("classify", "retrieve")
    builder.add_edge("retrieve", "use_tools")
    builder.add_edge("use_tools", "assess")
    builder.add_conditional_edges(
        "assess",
        route,
        {"human_review": "human_review", "escalate": "escalate", "answer": "answer"},
    )
    builder.add_edge("human_review", "answer")
    builder.add_edge("escalate", END)
    builder.add_edge("answer", END)

    return builder.compile(checkpointer=InMemorySaver())
