"""Business tools the agent can call.

These are deliberately small, typed, and side-effect-aware: read tools are
safe to run autonomously, while ``issue_refund`` is a write that the graph
only executes after a human approves it (see ``graph.human_review``).
Swap the JSON order store for a real CRM / commerce API in production.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class OrderStore:
    def __init__(self, orders_path: Path):
        self._orders: dict[str, dict] = json.loads(
            orders_path.read_text(encoding="utf-8")
        )

    def lookup_order(self, order_id: str) -> dict | None:
        """Read tool: fetch an order by id (e.g. ORD-1001)."""
        order = self._orders.get(order_id.upper())
        return dict(order) if order else None

    def check_refund_eligibility(self, order_id: str) -> dict:
        """Read tool: apply the 30-day / final-sale refund policy."""
        order = self.lookup_order(order_id)
        if order is None:
            return {"eligible": False, "reason": f"Order {order_id} was not found."}
        if order["status"] != "delivered":
            return {
                "eligible": False,
                "reason": f"Order {order_id} is {order['status']}, not delivered yet.",
            }
        if order.get("final_sale"):
            return {
                "eligible": False,
                "reason": "Final-sale items are not eligible for a refund unless damaged.",
            }
        days = order.get("days_since_delivery") or 0
        if days > 30:
            return {
                "eligible": False,
                "reason": f"Delivered {days} days ago, outside the 30-day refund window.",
            }
        return {
            "eligible": True,
            "reason": f"Delivered {days} days ago, inside the 30-day refund window.",
            "amount_inr": order["amount_inr"],
        }

    def issue_refund(self, order_id: str) -> dict:
        """Write tool: issue a refund. Human approval required by the graph."""
        order = self.lookup_order(order_id)
        if order is None:
            return {"issued": False, "reason": f"Order {order_id} was not found."}
        return {
            "issued": True,
            "order_id": order_id.upper(),
            "amount_inr": order["amount_inr"],
            "eta_business_days": "5-7",
        }


def create_ticket(question: str, intent: str, urgency: str) -> dict:
    """Write tool: escalate to a human support queue with a stable id."""
    digest = hashlib.sha1(question.strip().lower().encode()).hexdigest()[:8]
    return {
        "ticket_id": f"TKT-{digest.upper()}",
        "intent": intent,
        "urgency": urgency,
        "queue": "human-support",
    }
