import json

import pytest
from fastapi.testclient import TestClient

from api.main import DISCLAIMER, MAX_QUESTION_CHARS, create_app
from thairag.llm import FakeLLM
from thairag.prompts import NOT_FOUND

SECTIONS = [("law-1", "กฎหมาย ก มาตรา 1\nข้อความหนึ่ง"), ("law-2", "กฎหมาย ก มาตรา 2\nข้อความสอง"),
            ("law-3", "กฎหมาย ข มาตรา 3\nข้อความสาม")]


class FakeRetriever:
    def search(self, question, k=3):
        return SECTIONS[:k]


class BrokenLLM:
    name = "broken"

    def complete(self, prompt, json=True):
        raise TimeoutError


@pytest.fixture(autouse=True)
def trace_file(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    monkeypatch.setenv("TRACE_PATH", str(path))  # never write to the real logs/ in tests
    return path


def read_traces(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def client(*replies, llm=None):
    return TestClient(create_app(FakeRetriever(), llm or FakeLLM(list(replies))))


def reply(**kw):
    return json.dumps({"quote": "ข้อความสอง", "answer": "คำตอบ", "citations": [2], "found": True} | kw,
                      ensure_ascii=False)


def test_health():
    r = client().get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model": "fake"}


def test_normal_answer_has_checked_citation_and_disclaimer():
    r = client(reply()).post("/ask", json={"question": "  คำถาม  "})
    body = r.json()
    assert r.status_code == 200 and body["found"] and body["answer"] == "คำตอบ"
    assert body["question"] == "คำถาม"  # stripped
    assert body["citations"] == [{"section_id": "law-2", "label": "กฎหมาย ก มาตรา 2", "snippet": "ข้อความสอง"}]
    assert body["disclaimer"] == DISCLAIMER and body["latency_s"] >= 0


def test_not_found_path():
    body = client(reply(answer=NOT_FOUND, citations=[], found=False)).post("/ask", json={"question": "q"}).json()
    assert not body["found"] and body["answer"] == NOT_FOUND and body["citations"] == []


@pytest.mark.parametrize("bad", [reply(citations=[]), reply(citations=[7]), "not json", reply(answer="")])
def test_no_answer_without_a_valid_citation(bad):
    body = client(bad).post("/ask", json={"question": "q"}).json()
    assert not body["found"] and body["answer"] == NOT_FOUND and body["citations"] == []


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   \n "}, {"question": "ก" * (MAX_QUESTION_CHARS + 1)},
                                     {}, {"question": 5}])
def test_invalid_input_is_422(payload):
    assert client().post("/ask", json=payload).status_code == 422


def test_llm_failure_is_503():
    r = client(llm=BrokenLLM()).post("/ask", json={"question": "q"})
    assert r.status_code == 503 and "TimeoutError" in r.json()["detail"]


def test_each_request_is_traced_without_the_question_text(trace_file):
    c = client(reply(), reply(answer=NOT_FOUND, citations=[], found=False))
    c.post("/ask", json={"question": "คำถามส่วนตัว"})
    c.post("/ask", json={"question": "คำถามส่วนตัว"})
    c.post("/ask", json={"question": ""})  # 422: rejected before the pipeline, not traced
    raw = trace_file.read_text(encoding="utf-8")
    assert "คำถามส่วนตัว" not in raw
    first, second = read_traces(trace_file)
    assert first["question_hash"] == second["question_hash"] and first["question_chars"] == 12
    assert first["retrieved_ids"] == ["law-1", "law-2", "law-3"] and first["cited_ids"] == ["law-2"]
    assert first["status"] == 200 and first["found"] and first["prompt_version"] == "v6" and first["model"] == "fake"
    assert {"ts", "latency_s", "llm_s", "tokens_in", "tokens_out"} <= first.keys()
    assert not second["found"] and second["cited_ids"] == []


def test_llm_failure_is_traced(trace_file):
    client(llm=BrokenLLM()).post("/ask", json={"question": "q"})
    (rec,) = read_traces(trace_file)
    assert rec["status"] == 503 and rec["error"] == "TimeoutError" and rec["retrieved_ids"]
