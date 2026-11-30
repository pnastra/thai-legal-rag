"""Cross-encoder reranking: reorder the top N candidates of a first-stage retriever.

A cross-encoder reads (question, section) together and returns one relevance score per pair.
It is too slow to score the whole corpus, so it only reorders the retriever's top N.
"""

from collections.abc import Callable, Mapping

import numpy as np

from thairag.tokenize_th import clean

RERANKER = "BAAI/bge-reranker-v2-m3"
RERANKER_SHA = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
MAX_LENGTH = 1024  # tokens per (question + section) pair; longer sections are cut (only a few are)

ScorePairs = Callable[[list[tuple[str, str]]], np.ndarray]


def load_reranker(max_length: int = MAX_LENGTH):
    from sentence_transformers import CrossEncoder  # slow import, only when needed

    return CrossEncoder(RERANKER, revision=RERANKER_SHA, max_length=max_length)


def reorder(candidates: list[str], scores: np.ndarray, n: int) -> list[str]:
    """Sort the first n candidates by score (best first, ties keep the retriever's order); keep the rest as they were."""
    if len(scores) < min(n, len(candidates)):
        raise ValueError(f"need scores for the first {n} candidates, got {len(scores)}")
    top = candidates[:n]
    order = sorted(range(len(top)), key=lambda i: -scores[i])  # sorted() is stable
    return [top[i] for i in order] + candidates[n:]


class Reranker:
    """Score (question, section text) pairs with a cross-encoder and reorder the top N."""

    def __init__(self, score_pairs: ScorePairs, texts: Mapping[str, str]):
        self.score_pairs = score_pairs  # list of (question, text) -> one score per pair
        self.texts = texts  # section_id -> full section text

    def scores(self, question: str, section_ids: list[str]) -> np.ndarray:
        q = clean(question)
        return np.asarray(self.score_pairs([(q, self.texts[s]) for s in section_ids]), dtype=float)

    def rerank(self, question: str, candidates: list[str], n: int) -> list[str]:
        return reorder(candidates, self.scores(question, candidates[:n]), n)
