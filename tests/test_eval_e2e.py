import json

import httpx
import numpy as np

from thairag.eval_e2e import Cache, Judge, citation_scores, parse_judge, weighted_kappa
from thairag.generate import parse


def test_parse_judge_reads_json_inside_text():
    d = parse_judge('Sure.\n{"coverage": 50, "contradiction": 0, "reason": "partly"}')
    assert d["coverage"] == 50 and d["contradiction"] == 0 and d["judge_problem"] == ""


def test_parse_judge_rejects_scores_off_the_scale():
    assert parse_judge('{"coverage": 70, "contradiction": 0}')["coverage"] is None
    assert parse_judge("no json here")["judge_problem"]


def test_citation_scores():
    assert citation_scores(["a", "b"], "a") == (0.5, 1.0)
    p, r = citation_scores([], "a")
    assert np.isnan(p) and r == 0.0


def test_cache_last_write_wins_and_survives_reload(tmp_path):
    c = Cache(tmp_path / "x.jsonl")
    c.put("k", {"v": 1})
    c.put("k", {"v": 2})
    assert Cache(tmp_path / "x.jsonl").get("k")["v"] == 2


def test_judge_retries_then_scores_without_a_real_api(monkeypatch):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(529, json={"error": "overloaded"})
        text = '{"coverage": 100, "contradiction": 0, "reason": "ok"}'
        content = [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": text}]  # thinking comes first
        return httpx.Response(200, json={"content": content, "usage": {"input_tokens": 10, "output_tokens": 5}})

    j = Judge(client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr("thairag.eval_e2e.time.sleep", lambda s: None)  # no real waiting; restored after the test
    out = j.score("q", "ref", "ans")
    assert out["coverage"] == 100 and len(calls) == 2
    assert "temperature" not in calls[0]  # this judge model rejects a temperature


def test_weighted_kappa_counts_far_misses_more():
    a = [0, 50, 100, 100]
    near = weighted_kappa(a, [0, 50, 100, 50], (0, 50, 100))
    far = weighted_kappa(a, [0, 50, 100, 0], (0, 50, 100))
    assert near > far


def test_no_retrieval_answers_have_no_citation_checks():
    p = parse('{"answer": "ตามมาตรา 20", "found": true}', [])
    assert p["problems"] == [] and p["cited_ids"] == []


def test_j2_judge_prompt_adds_only_the_citation_rule():
    from thairag.eval_e2e import JUDGE_PROMPTS, judged_path

    j1, j2 = JUDGE_PROMPTS["j1"], JUDGE_PROMPTS["j2"]
    assert j2.startswith(j1.split("Length and style")[0]) and "citations are checked separately" in j2
    assert "citations are checked separately" not in j1
    assert judged_path("dev", "j1").name == "dev_judged.jsonl"  # old judgements stay where they were
    assert judged_path("dev", "j2").name == "dev_judged_j2.jsonl"


def test_exact_cause_follows_section_ids():
    from thairag.eval_e2e import exact_cause

    base = {"correct_retrieved": True, "found": True, "citation_recall": 1.0}
    assert exact_cause(base) == "correct section cited"
    assert exact_cause(base | {"correct_retrieved": False}) == "retrieval miss"
    assert exact_cause(base | {"found": False}) == "said not found"
    assert exact_cause(base | {"citation_recall": 0.0}) == "wrong section cited"
