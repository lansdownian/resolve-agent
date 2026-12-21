from fastapi.testclient import TestClient

from resolve_agent.api import create_app


def test_health_and_chat():
    client = TestClient(create_app())
    assert client.get("/health").json()["status"] == "ok"

    response = client.post("/chat", json={"message": "How do I reset my password?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "resolved"
    assert body["citations"]


def test_approval_flow_over_http():
    client = TestClient(create_app())
    pending = client.post("/chat", json={"message": "Please refund my order ORD-1001"}).json()
    assert pending["status"] == "needs_approval"

    done = client.post(
        f"/chat/{pending['thread_id']}/approve", json={"approved": True}
    ).json()
    assert done["status"] == "action_completed"
