from resolve_agent.service import ResolveService


def test_policy_question_resolves_with_citations():
    result = ResolveService().ask("How long do refunds take after approval?")
    assert result["status"] == "resolved"
    assert result["citations"]
    assert "5 to 7 business days" in result["answer"]


def test_order_lookup_uses_tool():
    result = ResolveService().ask("Where is my order ORD-1002?")
    assert result["status"] == "resolved"
    assert "shipped" in result["answer"]
    assert any("lookup_order" in step for step in result["trace"])


def test_refund_requires_human_approval_then_completes():
    service = ResolveService()
    pending = service.ask("Please refund my order ORD-1001")
    assert pending["status"] == "needs_approval"
    assert pending["approval"]["action"]["type"] == "issue_refund"

    done = service.resume(pending["thread_id"], approved=True)
    assert done["status"] == "action_completed"
    assert "refund of ₹4999" in done["answer"]


def test_declined_refund_moves_no_money():
    service = ResolveService()
    pending = service.ask("Please refund my order ORD-1001")
    done = service.resume(pending["thread_id"], approved=False)
    assert done["status"] == "approval_declined"


def test_unknown_question_escalates_with_ticket():
    result = ResolveService().ask("Do you offer gift wrapping for weddings in Paris?")
    assert result["status"] == "escalated"
    assert result["ticket"]["ticket_id"].startswith("TKT-")
