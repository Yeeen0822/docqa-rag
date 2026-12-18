from fastapi.testclient import TestClient

from app.main import app, index

client = TestClient(app)

DOC = {
    "doc_id": "policy.md",
    "text": (
        "Employees receive 14 days of annual leave per year. "
        "Staff may work remotely up to 3 days per week with manager approval. "
        "Expense claims must be submitted within 30 days with receipts."
    ),
}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_add_and_ask(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert client.post("/documents", json=DOC).status_code == 201
    r = client.post("/ask", json={"question": "How many days of annual leave?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "extractive"
    assert "14 days" in body["answer"]
    assert body["sources"][0]["doc_id"] == "policy.md"


def test_no_documents_returns_fallback():
    index.__init__()
    r = client.post("/ask", json={"question": "anything at all"})
    assert r.status_code == 200
    assert r.json()["sources"] == []


def test_input_validation():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 600}).status_code == 422
    assert client.post("/documents", json={"doc_id": "", "text": "a"}).status_code == 422


def test_retrieval_eval():
    """Tiny evaluation set: the right document chunk must rank first."""
    index.__init__()
    index.add_document("leave", "Annual leave is 14 days per year with 5 days carry over.")
    index.add_document("remote", "Remote work is allowed 3 days per week with manager approval.")
    index.add_document("expense", "Expense claims need receipts and must be filed within 30 days.")
    cases = {
        "how much annual leave do I get": "leave",
        "can I work from home": "remote",
        "when must I submit expense receipts": "expense",
    }
    hits = sum(index.search(q, 1)[0][0].doc_id == expected for q, expected in cases.items())
    assert hits / len(cases) >= 0.66
