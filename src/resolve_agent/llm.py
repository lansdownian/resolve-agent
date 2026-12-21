"""Answer composition.

By default answers are composed extractively from retrieved chunks, so the
project runs offline with verifiable citations. If ``RESOLVE_USE_LLM=1``
and an OpenAI key is present, a LangChain chat model rewrites the same
grounded context instead, falling back to the extractive answer on error.
"""

from __future__ import annotations

import os
import re

from .config import Settings
from .retrieval import tokenize

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _best_sentences(question: str, chunks: list[dict], limit: int = 3) -> list[tuple[str, int]]:
    query_terms = set(tokenize(question))
    candidates: list[tuple[float, str, int]] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = re.sub(r"^#.*$", "", chunk["text"], flags=re.MULTILINE)
        for sentence in _SENTENCE_RE.split(text.replace("\n", " ")):
            sentence = sentence.strip()
            if len(sentence) < 30:
                continue
            terms = set(tokenize(sentence))
            if not terms:
                continue
            # Rank-weighted: sentences from higher-ranked chunks win ties.
            score = len(query_terms & terms) / max(len(query_terms), 1) + 0.03 / idx
            candidates.append((score, sentence, idx))
    candidates.sort(key=lambda item: item[0], reverse=True)

    picked: list[tuple[str, int]] = []
    seen: set[str] = set()
    best = candidates[0][0] if candidates else 0.0
    threshold = max(0.3, best * 0.6)
    for score, sentence, idx in candidates:
        if score < threshold or sentence in seen:
            continue
        picked.append((sentence, idx))
        seen.add(sentence)
        if len(picked) >= limit:
            break
    return picked


def compose_extractive(question: str, chunks: list[dict], tool_results: dict) -> str:
    parts: list[str] = []

    order = tool_results.get("order")
    if order:
        parts.append(
            f"Your order {order['order_id']} ({order['item']}) is currently "
            f"{order['status']}, with delivery estimated for {order['estimated_delivery']}."
        )
        # A pure order-status question is fully answered by the tool result.
        if any(word in question.lower() for word in ("where", "status", "track")):
            return " ".join(parts)

    refund = tool_results.get("refund_issued")
    if refund and refund.get("issued"):
        parts.append(
            f"Your refund of ₹{refund['amount_inr']} for {refund['order_id']} has been "
            f"issued and should reach your original payment method in "
            f"{refund['eta_business_days']} business days."
        )
        return " ".join(parts)
    else:
        eligibility = tool_results.get("refund_eligibility")
        if eligibility and not eligibility["eligible"]:
            parts.append(f"I checked refund eligibility: {eligibility['reason']}")

    for sentence, citation in _best_sentences(question, chunks):
        if sentence not in " ".join(parts):
            parts.append(f"{sentence} [{citation}]")

    if not parts:
        return "I could not find a reliable answer in the knowledge base."
    return " ".join(parts)


def compose_answer(
    settings: Settings, question: str, chunks: list[dict], tool_results: dict
) -> str:
    fallback = compose_extractive(question, chunks, tool_results)
    if not settings.use_llm or not os.getenv("OPENAI_API_KEY"):
        return fallback
    try:
        from langchain_openai import ChatOpenAI

        context = "\n\n".join(
            f"[{i}] ({c['title']}) {c['text']}" for i, c in enumerate(chunks, start=1)
        )
        prompt = (
            "You are a customer support agent. Answer using ONLY the context and "
            "tool results below. Cite sources like [1]. Be concise and helpful. "
            "If the context does not answer the question, say so.\n\n"
            f"Context:\n{context}\n\nTool results: {tool_results}\n\nQuestion: {question}"
        )
        response = ChatOpenAI(model=settings.llm_model, temperature=0).invoke(prompt)
        return str(response.content).strip() or fallback
    except Exception:
        return fallback
