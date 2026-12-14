"""RAG: retrieve (dense -> rerank) -> prompt -> LLM -> parse and check the citations.

Usage: uv run python -m thairag.generate "คำถาม" [--llm typhoon|gemini] [--prompt v1|v2|v3]
"""

import argparse
import json
from dataclasses import dataclass, field

from thairag.llm import LLM, get_llm
from thairag.prompts import NOT_FOUND, TEMPLATES, render

K = 3  # sections given to the LLM (decided in M6, §12)
RERANK_N = 20  # candidates the cross-encoder reorders (decided in M5, §12)
DEFAULT_PROMPT = "v6"  # chosen in M6 (§12): rules + quote first


@dataclass
class Answer:
    question: str
    answer: str
    found: bool
    cited_ids: list[str]  # section IDs, always a subset of retrieved_ids
    retrieved_ids: list[str]  # the k sections in the prompt, in order [1]..[k]
    quote: str = ""
    problems: list[str] = field(default_factory=list)  # anything the checks flagged; empty = clean
    model: str = ""
    prompt_version: str = ""
    seconds: float = 0.0
    raw: str = ""
    tokens_in: int | None = None
    tokens_out: int | None = None


def parse(raw: str, retrieved_ids: list[str]) -> dict:
    """Parse the model's JSON and check it. Invalid citations are dropped and reported, never passed on."""
    problems = []
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):  # not JSON at all, or JSON but not an object
        return {"answer": "", "found": False, "cited_ids": [], "quote": "", "problems": ["invalid JSON"]}

    answer = str(data.get("answer", "")).strip()
    found = data.get("found") is True
    if not retrieved_ids:  # no-retrieval baseline: nothing to cite, so no citation checks
        return {"answer": answer, "found": found, "cited_ids": [], "quote": "", "problems": []}
    numbers = data.get("citations") or []
    if not isinstance(numbers, list):
        numbers, problems = [], problems + ["citations is not a list"]
    valid = []
    for n in numbers:
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(retrieved_ids):
            valid.append(n)
        else:
            problems.append(f"citation {n!r} is not one of 1..{len(retrieved_ids)}")
    if found and not valid:
        problems.append("found=true but no valid citation")
    if not found and answer != NOT_FOUND:
        problems.append("found=false but answer is not the not-found sentence")
    if not found and numbers:
        problems.append("found=false but citations given")
        valid = []  # a not-found answer cites nothing
    if found and answer == NOT_FOUND:
        problems.append("found=true with the not-found sentence")
    cited = [retrieved_ids[n - 1] for n in dict.fromkeys(valid)]  # keep order, drop repeats
    return {"answer": answer, "found": found, "cited_ids": cited, "quote": str(data.get("quote", "")), "problems": problems}


def answer_question(question: str, sections: list[tuple[str, str]], llm: LLM, version: str = DEFAULT_PROMPT) -> Answer:
    """sections: the k retrieved (section_id, text) pairs, best first."""
    ids = [s for s, _ in sections]
    reply = llm.complete(render(version, question, [t for _, t in sections]))
    p = parse(reply.text, ids)
    return Answer(question=question, retrieved_ids=ids, model=reply.model, prompt_version=version,
                  seconds=reply.seconds, raw=reply.text,
                  tokens_in=reply.tokens_in, tokens_out=reply.tokens_out, **p)


def drop_model_files() -> None:
    """On Cloud Run the disk lives in memory: once a model is loaded, delete its downloaded files so the
    instance does not hold each model twice. Only when DELETE_MODEL_FILES=1 (set in the Docker image)."""
    import os

    if os.environ.get("DELETE_MODEL_FILES") != "1":
        return
    import shutil

    from huggingface_hub.constants import HF_HUB_CACHE

    shutil.rmtree(HF_HUB_CACHE, ignore_errors=True)


class Retriever:
    """The chosen pipeline: dense BGE-M3 top 100 -> cross-encoder reorders the top 20 -> top k.

    rerank=False loads no reranker (dense only). With it loaded, search() can still skip it per question:
    the Cloud Run demo reranks only on request, since it takes 28-124 s on 2 vCPU (§12).
    """

    def __init__(self, rerank: bool = True):
        from functools import partial

        from thairag.index import load_index, load_model
        from thairag.rerank import Reranker, load_reranker
        from thairag.retrieve import Dense

        chunks, vectors = load_index("section")
        self.texts = dict(zip(chunks["section_id"], chunks["text"]))
        model = load_model()
        drop_model_files()
        self.dense = Dense(chunks, vectors, partial(model.encode, normalize_embeddings=True))
        self.reranker = None
        if rerank:
            ce = load_reranker()
            drop_model_files()
            self.reranker = Reranker(ce.predict, self.texts)
        self.pipeline = f"dense+rerank{RERANK_N}" if rerank else "dense"  # what this retriever can do

    def search(self, question: str, k: int = K, rerank: bool = True) -> list[tuple[str, str]]:
        candidates = self.dense.search_many([question])[0]
        ranked = self.reranker.rerank(question, candidates, RERANK_N) if rerank and self.reranker else candidates
        return [(s, self.texts[s]) for s in ranked[:k]]


def citation_label(section_id: str, texts: dict[str, str]) -> str:
    """'[law name มาตรา n]' from the first line of the section text (which starts with law name + มาตรา)."""
    return "[" + texts[section_id].splitlines()[0].strip() + "]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--llm", default="typhoon", choices=["typhoon", "gemini"])
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(TEMPLATES))
    a = ap.parse_args()
    retriever = Retriever()
    ans = answer_question(a.question, retriever.search(a.question), get_llm(a.llm), a.prompt)
    print(ans.answer)
    for s in ans.cited_ids:
        print("  ", citation_label(s, retriever.texts), s)
    if ans.problems:
        print("checks:", "; ".join(ans.problems))
    print(f"({ans.model}, prompt {ans.prompt_version}, {ans.seconds:.1f} s for the LLM)")
    print("ข้อมูลทางกฎหมายเพื่อการศึกษา ไม่ใช่คำแนะนำทางกฎหมาย (Legal information, not legal advice.)")


if __name__ == "__main__":
    main()
