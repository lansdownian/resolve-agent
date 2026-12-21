from resolve_agent.config import Settings
from resolve_agent.retrieval import HybridIndex


def test_refund_question_retrieves_refund_policy_first():
    index = HybridIndex.from_path(Settings.from_env().kb_path)
    results = index.search("How long do refunds take after approval?")
    assert results
    assert results[0].source == "refunds.md"


def test_unrelated_question_retrieves_nothing_confident():
    index = HybridIndex.from_path(Settings.from_env().kb_path)
    results = index.search("Do you offer gift wrapping for weddings in Paris?")
    assert not results or results[0].score < 0.2
