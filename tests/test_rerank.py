import numpy as np
import pytest

from thairag.rerank import Reranker, reorder


def test_reorder_sorts_only_the_top_n():
    cands = ["a", "b", "c", "d", "e"]
    # c is best among the top 3; d and e are beyond n and keep their places
    assert reorder(cands, np.array([0.1, 0.5, 0.9]), n=3) == ["c", "b", "a", "d", "e"]


def test_reorder_ties_keep_retriever_order():
    assert reorder(["a", "b", "c"], np.array([0.5, 0.5, 0.5]), n=3) == ["a", "b", "c"]


def test_reorder_needs_enough_scores():
    with pytest.raises(ValueError):
        reorder(["a", "b", "c"], np.array([0.5]), n=3)


def test_reranker_reads_question_and_section_together():
    texts = {"s1": "ดอกเบี้ย", "s2": "ภาษีมูลค่าเพิ่ม", "s3": "หุ้น"}
    seen = []

    def fake_score(pairs):  # pretend relevance = word overlap between question and section
        seen.extend(pairs)
        return [float(t in q) for q, t in pairs]

    r = Reranker(fake_score, texts)
    assert r.rerank("อัตราภาษีมูลค่าเพิ่มเท่าไร", ["s1", "s2", "s3"], n=2) == ["s2", "s1", "s3"]
    assert seen == [("อัตราภาษีมูลค่าเพิ่มเท่าไร", "ดอกเบี้ย"), ("อัตราภาษีมูลค่าเพิ่มเท่าไร", "ภาษีมูลค่าเพิ่ม")]  # only the top 2
