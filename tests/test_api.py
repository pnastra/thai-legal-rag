import json

import pytest
from fastapi.testclient import TestClient

from api.limits import DailyCap, RateLimiter, client_key
from api.main import (
    DISCLAIMER,
    GEMINI_NOTE,
    MAX_QUESTION_CHARS,
    RETRIEVAL_ONLY,
    create_app,
)
from thairag.llm import FakeLLM
from thairag.prompts import NOT_FOUND

SECTIONS = [("law-1", "กฎหมาย ก มาตรา 1\nข้อความหนึ่ง"), ("law-2", "กฎหมาย ก มาตรา 2\nข้อความสอง"),
            ("law-3", "กฎหมาย ข มาตรา 3\nข้อความสาม")]


class FakeRetriever:
    def __init__(self, pipeline="dense+rerank20"):
        self.pipeline, self.calls = pipeline, []

    def search(self, question, k=3, rerank=True):
        self.calls.append(rerank)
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


def client(*replies, llm=None, **kw):
    return TestClient(create_app(FakeRetriever(), llm or FakeLLM(list(replies)), **kw))


def reply(**kw):
    return json.dumps({"quote": "ข้อความสอง", "answer": "คำตอบ", "citations": [2], "found": True} | kw,
                      ensure_ascii=False)


def test_health():
    r = client().get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model": "fake", "retrieval": "dense+rerank20", "llm_calls_left_today": None}


def test_normal_answer_has_checked_citation_and_disclaimer():
    r = client(reply()).post("/ask", json={"question": "  คำถาม  "})
    body = r.json()
    assert r.status_code == 200 and body["found"] and body["answer"] == "คำตอบ"
    assert body["question"] == "คำถาม"  # stripped
    assert body["citations"] == [{"section_id": "law-2", "label": "กฎหมาย ก มาตรา 2", "snippet": "ข้อความสอง"}]
    assert body["disclaimer"] == DISCLAIMER and body["latency_s"] >= 0 and body["mode"] == "answer"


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


def test_llm_failure_falls_back_to_retrieval_only():
    body = client(llm=BrokenLLM()).post("/ask", json={"question": "q"}).json()
    assert body["mode"] == "retrieval_only" and body["fallback_reason"] == "llm_error" and not body["found"]
    assert body["answer"] == RETRIEVAL_ONLY and [c["section_id"] for c in body["citations"]] == ["law-1", "law-2", "law-3"]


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
    assert rec["mode"] == "retrieval_only" and rec["error"] == "TimeoutError" and rec["retrieved_ids"]


def test_daily_cap_then_retrieval_only():
    c = client(reply(), reply(), daily_cap=DailyCap(2))
    modes = [c.post("/ask", json={"question": "q"}).json()["mode"] for _ in range(3)]
    assert modes == ["answer", "answer", "retrieval_only"]
    assert c.get("/health").json()["llm_calls_left_today"] == 0


def test_daily_cap_resets_on_a_new_day():
    day = [1]
    cap = DailyCap(1, today=lambda: day[0])
    assert cap.take() and not cap.take()
    day[0] = 2
    assert cap.remaining() == 1 and cap.take()


def test_rate_limit_is_429_with_retry_after():
    c = client(reply(), reply(), rate_limiter=RateLimiter(2))
    codes = [c.post("/ask", json={"question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    other = c.post("/ask", json={"question": "q"}, headers={"x-forwarded-for": "1.2.3.4"})
    assert other.status_code != 429  # another client is not blocked (it runs out of fake replies: fallback)


def test_rate_limit_window_slides():
    now = [0.0]
    rl = RateLimiter(1, clock=lambda: now[0])
    assert rl.check("a") == 0 and rl.check("a") > 0
    now[0] = 60.0
    assert rl.check("a") == 0


def test_client_key_uses_the_last_forwarded_address():
    assert client_key("6.6.6.6, 1.2.3.4", "10.0.0.1") == "1.2.3.4"
    assert client_key(None, "10.0.0.1") == "10.0.0.1"


def test_docs_warn_about_gemini_free_tier():
    assert GEMINI_NOTE in client(llm=FakeLLM([], name="gemini-3.5-flash")).get("/openapi.json").json()["info"]["description"]
    assert GEMINI_NOTE not in client().get("/openapi.json").json()["info"]["description"]


@pytest.mark.parametrize("text, label, snippet", [
    ("ประมวลกฎหมายแพ่งและพาณิชย์ มาตรา 1040\nห้ามมิให้", "ประมวลกฎหมายแพ่งและพาณิชย์ มาตรา 1040", "ห้ามมิให้"),
    ("พระราชบัญญัติบริษัทมหาชนจำกัด พ.ศ. 2535 มาตรา 16 บุคคลธรรมดา", "พระราชบัญญัติบริษัทมหาชนจำกัด พ.ศ. 2535 มาตรา 16",
     "บุคคลธรรมดา"),
    ("ประมวลรัษฎากร มาตรา 35 ทวิ ผู้ใดฝ่าฝืน", "ประมวลรัษฎากร มาตรา 35 ทวิ", "ผู้ใดฝ่าฝืน"),
    ("ประมวลรัษฎากร บัญชีอัตราอากรแสตมป์\nลักษณะแห่งตราสาร: 2.", "ประมวลรัษฎากร บัญชีอัตราอากรแสตมป์",
     "ลักษณะแห่งตราสาร: 2."),
])
def test_citation_label_stops_at_the_section_number(text, label, snippet):
    from api.main import make_citation
    c = make_citation("id", text)
    assert (c.label, c.snippet) == (label, snippet)


def test_rerank_is_off_by_default_and_opt_in():
    retriever = FakeRetriever()
    c = TestClient(create_app(retriever, FakeLLM([reply(), reply()])))
    assert c.post("/ask", json={"question": "q"}).json()["retrieval"] == "dense"
    assert c.post("/ask", json={"question": "q", "rerank": True}).json()["retrieval"] == "dense+rerank20"
    assert retriever.calls == [False, True]


def test_rerank_request_without_a_loaded_reranker_is_400():
    c = TestClient(create_app(FakeRetriever("dense"), FakeLLM([reply()])))
    assert c.post("/ask", json={"question": "q", "rerank": True}).status_code == 400
