import json

import pytest
from fastapi.testclient import TestClient

import app.main as main


@pytest.fixture
def client(monkeypatch):
    calls = {"chat": 0}

    def fake_chat(model, messages, **kw):
        calls["chat"] += 1
        prompt = messages[-1]["content"]
        if "refund" in prompt.lower():
            return "The refund window is 30 days [1]."
        return "NOT_FOUND"

    def fake_stream(model, messages, **kw):
        text = fake_chat(model, messages)
        for i in range(0, len(text), 4):
            yield text[i : i + 4]

    monkeypatch.setattr(main.ollama, "resolve", lambda requested=None, fallback=None: "fake-model")
    monkeypatch.setattr(main.ollama, "chat", fake_chat)
    monkeypatch.setattr(main.ollama, "stream_chat", fake_stream)
    monkeypatch.setattr(main, "make_title", lambda q, m=None: "Test chat")
    monkeypatch.setattr(main, "condense_question", lambda q, h, m=None: q)
    with TestClient(main.app) as c:
        c.calls = calls
        yield c


def _upload(client, path):
    with open(path, "rb") as f:
        return client.post("/api/documents/upload", files=[("files", (path.name, f))])


def test_full_flow(client, tmp_docs):
    r = _upload(client, tmp_docs["pdf"])
    assert r.status_code == 200, r.text
    res = r.json()["results"][0]
    assert res["ok"] and res["chunks_indexed"] == 2
    doc_id = res["document_id"]

    docs = client.get("/api/documents").json()["documents"]
    assert any(d["id"] == doc_id and d["status"] == "ready" for d in docs)

    q = client.post("/api/query", json={"question": "What is the refund window?", "selected_document_ids": [doc_id]})
    assert q.status_code == 200, q.text
    body = q.json()
    assert "30 days" in body["answer"]
    assert body["citations"][0]["location"] == "Page 2"
    assert "refund window is 30 days" in body["citations"][0]["quote"]

    # follow-up in the same session is stored
    msgs = client.get(f"/api/sessions/{body['session_id']}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["citations"][0]["location"] == "Page 2"

    # unselected -> no answer, no LLM call
    before = client.calls["chat"]
    q2 = client.post("/api/query", json={"question": "What is the refund window?", "selected_document_ids": []})
    assert q2.json()["not_found"] and client.calls["chat"] == before

    assert client.delete(f"/api/documents/{doc_id}").json()["deleted"]


def test_off_topic_question_skips_llm(client, tmp_docs):
    doc_id = _upload(client, tmp_docs["docx"]).json()["results"][0]["document_id"]
    before = client.calls["chat"]
    r = client.post("/api/query", json={"question": "Who won the 1998 football world cup?", "selected_document_ids": [doc_id]})
    assert r.json()["not_found"]
    assert client.calls["chat"] == before
    client.delete(f"/api/documents/{doc_id}")


def test_streaming_endpoint(client, tmp_docs):
    doc_id = _upload(client, tmp_docs["pdf"]).json()["results"][0]["document_id"]
    with client.stream("POST", "/api/chat", json={"question": "What is the refund window?", "selected_document_ids": [doc_id]}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    types = [e["type"] for e in events]
    assert types[0] == "start" and types[-1] == "done" and "token" in types
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert streamed == "The refund window is 30 days [1]."
    assert events[-1]["citations"][0]["location"] == "Page 2"
    client.delete(f"/api/documents/{doc_id}")


def test_streaming_hides_not_found_token(client, tmp_docs):
    doc_id = _upload(client, tmp_docs["xlsx"]).json()["results"][0]["document_id"]
    # passes the retrieval gate (keyword match) but the fake LLM says NOT_FOUND
    with client.stream("POST", "/api/chat", json={"question": "Widget Pro price", "selected_document_ids": [doc_id]}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert not any(e["type"] == "token" for e in events)
    assert events[-1]["not_found"] is True
    client.delete(f"/api/documents/{doc_id}")


def test_rejects_bad_uploads(client, tmp_path):
    bad = tmp_path / "virus.exe"
    bad.write_bytes(b"MZ")
    r = _upload(client, bad)
    assert r.status_code == 400 and "Unsupported" in r.json()["detail"]

    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not really a pdf")
    r = _upload(client, broken)
    assert r.status_code == 400
    # a failed document is kept with an error status so the user can see why
    docs = client.get("/api/documents").json()["documents"]
    failed = [d for d in docs if d["name"] == "broken.pdf"]
    assert failed and failed[0]["status"] == "error"
    client.delete(f"/api/documents/{failed[0]['id']}")


def test_document_limit(client, tmp_docs, monkeypatch):
    monkeypatch.setattr(main.config, "MAX_DOCUMENTS", 0)
    r = _upload(client, tmp_docs["pdf"])
    assert r.status_code == 400 and "limit" in r.json()["detail"].lower()


def test_overview_question_is_answered_not_refused(client, tmp_docs, monkeypatch):
    doc_id = _upload(client, tmp_docs["pdf"]).json()["results"][0]["document_id"]
    seen = {}

    def fake_chat(model, messages, **kw):
        seen["system"] = messages[0]["content"]
        return "An onboarding handbook [1] that also covers refunds [2]."

    monkeypatch.setattr(main.ollama, "chat", fake_chat)
    r = client.post("/api/query", json={"question": "hi tell me about this document", "selected_document_ids": [doc_id]})
    body = r.json()
    assert not body["not_found"] and "handbook" in body["answer"]
    assert "what the selected document(s) are about" in seen["system"]
    assert {c["location"] for c in body["citations"]} == {"Page 1", "Page 2"}
    client.delete(f"/api/documents/{doc_id}")


def test_summary_request_without_topic_uses_whole_document(client, tmp_docs, monkeypatch):
    doc_id = _upload(client, tmp_docs["pdf"]).json()["results"][0]["document_id"]
    seen = {}

    def fake_chat(model, messages, **kw):
        seen["system"], seen["user"] = messages[0]["content"], messages[-1]["content"]
        return "- Onboarding [1]\n- Refunds within 30 days [2]"

    monkeypatch.setattr(main.ollama, "chat", fake_chat)
    body = client.post("/api/query", json={"question": "summarize this pdf", "selected_document_ids": [doc_id]}).json()
    assert body["intent"] == "summary" and not body["not_found"]
    assert "study summary" in seen["system"]
    assert "Page 1" in seen["user"] and "Page 2" in seen["user"]  # both pages were given to the model
    client.delete(f"/api/documents/{doc_id}")


def test_health(client):
    h = client.get("/api/health").json()
    assert "ollama" in h and "embeddings" in h
