"""Run prompt versions v1/v2/v3 on the first 20 questions of the dev LLM subset and summarise the checks.

Retrieval comes from the M5 rerank cache (same ranking as the live pipeline), so only the LLM runs here.
Usage: uv run python -m thairag.compare_prompts --llm typhoon --prompts v4 v5 v6
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from thairag.eval_rerank import CACHE
from thairag.eval_retrieval import REPORTS, load_dev
from thairag.generate import RERANK_N, K, answer_question
from thairag.llm import get_llm
from thairag.prompts import TEMPLATES
from thairag.rerank import reorder

N_QUESTIONS = 20


def questions() -> pd.DataFrame:
    dev = load_dev()
    sub = dev[dev["llm_subset"].astype(str).str.lower().isin(["true", "1"])]
    return sub.head(N_QUESTIONS).reset_index(drop=True)


def run(llm_name: str, versions: list[str]) -> None:
    import mlflow

    from thairag.index import load_index

    chunks, _ = load_index("section")
    texts = dict(zip(chunks["section_id"], chunks["text"]))
    cache = json.loads(CACHE.read_text())
    qs = questions()
    llm = get_llm(llm_name)
    rows = []
    for version in versions:
        for q in qs.itertuples():
            c = cache[q.question_id]
            top = reorder(c["ids"], np.array(c["scores"]), RERANK_N)[:K]
            try:
                a = answer_question(q.question, [(s, texts[s]) for s in top], llm, version)
                rec = {"answer": a.answer, "quote": a.quote, "found": a.found, "cited": " ".join(a.cited_ids),
                       "problems": "; ".join(a.problems), "seconds": a.seconds, "raw": a.raw}
                cited_correct = q.section_id in a.cited_ids
            except Exception as e:  # noqa: BLE001 -- any provider error is recorded as a failed call; keep going
                rec = {"answer": "", "found": False, "cited": "", "problems": f"call failed: {type(e).__name__}",
                       "seconds": np.nan, "raw": ""}
                cited_correct = False
            rows.append({"prompt": version, "question_id": q.question_id, "question": q.question,
                         "correct": q.section_id, "in_top_k": q.section_id in top,
                         "cited_correct": cited_correct, **rec})
            print(f"{version} {q.question_id} {'✓' if cited_correct else '✗'} {rec['problems'][:60]}", flush=True)

    df = pd.DataFrame(rows)
    tag = "-".join(versions)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / f"m6_prompts_{llm_name}_{tag}.csv", index=False)  # gitignored: question and answer text
    summary = df.groupby("prompt").agg(
        n=("question_id", "size"),
        clean=("problems", lambda p: (p == "").mean()),
        found=("found", "mean"),
        cited_correct=("cited_correct", "mean"),
        correct_in_top_k=("in_top_k", "mean"),
        answer_chars=("answer", lambda a: a.str.len().median()),
        seconds=("seconds", "median"),
    )
    summary.to_csv(REPORTS / f"m6_prompts_{llm_name}_{tag}_summary.csv", float_format="%.3f")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("m6-prompts-dev")
    for version, s in summary.iterrows():
        with mlflow.start_run(run_name=f"{llm_name}-{version}"):
            mlflow.log_params({"llm": llm.name, "prompt": version, "k": K, "rerank_n": RERANK_N, "n_questions": len(qs)})
            mlflow.log_metrics({k: float(v) for k, v in s.items() if k != "n"})
    print(summary.round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="typhoon", choices=["typhoon", "gemini"])
    ap.add_argument("--prompts", nargs="+", default=["v4", "v5", "v6"], choices=sorted(TEMPLATES))
    a = ap.parse_args()
    run(a.llm, a.prompts)
