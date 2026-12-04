import json

import pytest

from thairag.generate import answer_question, parse
from thairag.llm import FakeLLM
from thairag.prompts import NOT_FOUND, TEMPLATES, render

IDS = ["law-1", "law-2", "law-3"]
SECTIONS = [(i, f"ข้อความมาตรา {i}") for i in IDS]


def reply(**kw):
    return json.dumps({"answer": "คำตอบ [2]", "citations": [2], "found": True} | kw, ensure_ascii=False)


@pytest.mark.parametrize("version", sorted(v for v in TEMPLATES if v != "nr1"))
def test_render_fills_every_placeholder(version):
    p = render(version, " คำถาม ", ["ก", "ข"])
    assert "[1] ก" in p and "[2] ข" in p and "คำถาม: คำถาม" in p and NOT_FOUND in p
    assert "<" not in p  # no <SECTIONS>, <QUESTION>, <K> or <NOT_FOUND> left over


def test_clean_answer_maps_numbers_to_section_ids():
    ans = answer_question("q", SECTIONS, FakeLLM([reply()]))
    assert ans.cited_ids == ["law-2"] and ans.found and ans.problems == []


def test_every_cited_id_is_in_the_retrieved_set():
    raw = reply(answer="ก [1] ข [3] ค [7]", citations=[1, 3, 7, 0, "2", True])
    p = parse(raw, IDS)
    assert set(p["cited_ids"]) <= set(IDS)
    assert p["cited_ids"] == ["law-1", "law-3"]
    assert len([x for x in p["problems"] if x.startswith("citation")]) == 4  # 7, 0, "2", True all rejected


def test_not_found_is_clean():
    p = parse(reply(answer=NOT_FOUND, citations=[], found=False), IDS)
    assert not p["found"] and p["cited_ids"] == [] and p["problems"] == []


@pytest.mark.parametrize(
    "raw, problem",
    [
        ("not json", "invalid JSON"),
        ('["a list"]', "invalid JSON"),
        (reply(answer="คำตอบ", citations=[]), "no valid citation"),
        (reply(answer="อะไรก็ได้", citations=[], found=False), "not the not-found sentence"),
    ],
)
def test_problems_are_flagged(raw, problem):
    assert any(problem in x for x in parse(raw, IDS)["problems"])


def test_prompt_contains_the_retrieved_sections_in_order():
    llm = FakeLLM([reply()])
    answer_question("q", SECTIONS, llm, "v3")
    assert llm.prompts[0].index("[1] ข้อความมาตรา law-1") < llm.prompts[0].index("[3] ข้อความมาตรา law-3")


def test_not_found_answer_cites_nothing():
    p = parse(reply(answer=NOT_FOUND, citations=[1], found=False), IDS)
    assert p["cited_ids"] == [] and any("citations given" in x for x in p["problems"])


def test_new_versions_label_documents_not_sections():
    p = render("v5", "q", ["ก", "ข", "ค"])
    assert "เอกสาร [1] ก" in p and "1 ถึง 3" in p and "หมายเลขมาตรา" not in p


def test_no_retrieval_prompt_has_question_and_no_sections():
    p = render("nr1", "คำถาม", [])
    assert "คำถาม: คำถาม" in p and "[1]" not in p and "<" not in p
