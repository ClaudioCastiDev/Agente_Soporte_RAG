from fastapi.testclient import TestClient

from src.main import app, get_agent


class StubAgent:
    def ask(self, question, session_id="default"):
        if question == "falla":
            raise RuntimeError("boom")
        return {"answer": f"eco: {question}", "trace_id": "t1", "tools_used": [], "latency_ms": 1.0}


client = TestClient(app)


def setup_function():
    app.dependency_overrides[get_agent] = lambda: StubAgent()


def teardown_function():
    app.dependency_overrides.clear()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_ok():
    r = client.post("/chat", json={"question": "hola", "session_id": "s1"})
    assert r.status_code == 200 and r.json()["answer"] == "eco: hola"


def test_chat_validation():
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_chat_error_returns_502():
    assert client.post("/chat", json={"question": "falla"}).status_code == 502


def test_metrics_shape():
    data = client.get("/metrics").json()
    assert {"requests", "errors", "avg_latency_ms", "tool_calls", "tokens"} <= data.keys()
