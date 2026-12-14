"""Evaluate dense retrieval + cross-encoder reranking (top 10, 20 and 50) on the dev split.

Top 10 was added in M9 (14 Dec) for the Cloud Run demo, where reranking is slow on CPU; it reuses the cached scores.

The cross-encoder scores each question's dense top 50 once; N=20 reorders only the first 20 of
those scores (each pair's score does not depend on the others, so this equals a separate N=20 run).
Scores are cached in data/cache/ so a rerun only recomputes metrics.
"""

import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from thairag.eval_retrieval import (
    REPORTS,
    bootstrap,
    load_dev,
    metrics,
    paired,
    per_question,
    rank_of,
)

NS = (10, 20, 50)
CACHE = Path("data/cache/rerank_dev_top50.json")
BATCH = 32


def score_dev(dev: pd.DataFrame, dense: list[list[str]], texts: dict[str, str]) -> dict:
    """Cross-encoder scores for each question's dense top 50, with timing for the first 20 and the next 30."""
    from thairag.rerank import Reranker, load_reranker

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [i for i, q in enumerate(dev["question_id"]) if q not in cache]
    if not todo:
        return cache
    model = load_reranker()
    reranker = Reranker(lambda pairs: model.predict(pairs, batch_size=BATCH), texts)
    reranker.scores(dev["question"].iloc[0], dense[0][:2])  # warm-up: first call includes one-time setup
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for done, i in enumerate(todo, start=1):
        q, ids = dev["question"].iloc[i], dense[i][: max(NS)]
        t0 = time.perf_counter()
        s20 = reranker.scores(q, ids[:20])
        t1 = time.perf_counter()
        s30 = reranker.scores(q, ids[20:])
        t2 = time.perf_counter()
        cache[dev["question_id"].iloc[i]] = {
            "ids": ids,
            "scores": [float(x) for x in np.concatenate([s20, s30])],
            "ms_first20": 1000 * (t1 - t0),
            "ms_next30": 1000 * (t2 - t1),
        }
        if done % 25 == 0 or done == len(todo):
            CACHE.write_text(json.dumps(cache))
            eta = (time.perf_counter() - start) / done * (len(todo) - done) / 60
            print(f"{done}/{len(todo)} questions scored, about {eta:.0f} min left", flush=True)
    return cache


def run() -> None:
    import mlflow

    from thairag.index import load_index, load_model
    from thairag.rerank import MAX_LENGTH, RERANKER, RERANKER_SHA, reorder
    from thairag.retrieve import Dense

    dev = load_dev()
    chunks, vectors = load_index("section")
    texts = dict(zip(chunks["section_id"], chunks["text"]))

    model = load_model()
    model.encode(["warm-up"], normalize_embeddings=True)
    t = time.perf_counter()
    encode = partial(model.encode, normalize_embeddings=True, batch_size=32)
    dense_rankings = Dense(chunks, vectors, encode).search_many(dev["question"].tolist())
    dense_ms = 1000 * (time.perf_counter() - t) / len(dev)
    del model, encode  # free BGE-M3 before loading the cross-encoder

    cache = score_dev(dev, dense_rankings, texts)
    rankings = {"dense_section": dense_rankings}
    ms = {"dense_section": dense_ms}
    for n in NS:
        rankings[f"rerank_n{n}"] = [
            reorder(cache[q]["ids"], np.array(cache[q]["scores"]), n) + d[max(NS):]
            for q, d in zip(dev["question_id"], dense_rankings)
        ]
        if n == 10:  # timings were only recorded for the first 20 and the next 30 candidates
            ms[f"rerank_n{n}"] = ms[f"rerank_n{n}_p90"] = float("nan")
            continue
        extra = [c["ms_first20"] + (c["ms_next30"] if n == 50 else 0) for c in (cache[q] for q in dev["question_id"])]
        ms[f"rerank_n{n}"] = dense_ms + float(np.mean(extra))
        ms[f"rerank_n{n}_p90"] = dense_ms + float(np.percentile(extra, 90))

    ranks = {n: np.array([rank_of(c, r) for c, r in zip(dev["section_id"], rk)]) for n, rk in rankings.items()}
    groups_of = {
        f"{col}={g}": (dev[col] == g).to_numpy()
        for col in ("group_law", "group_rows")
        for g in sorted(dev[col].unique())
    }

    REPORTS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("m5-rerank-dev")
    rows = []
    for name, r in ranks.items():
        m = metrics(r)
        ci = {}
        for k, v in per_question(r).items():
            ci[f"{k}_lo"], ci[f"{k}_hi"] = bootstrap(v)
        row = {"retriever": name, **m, **ci, "ms_per_question": ms[name]}
        if name != "dense_section":
            row["ms_p90"] = ms[f"{name}_p90"]
        rows.append(row)
        with mlflow.start_run(run_name=name):
            params = {"first_stage": "dense_section", "split": "dev", "n_questions": len(dev)}
            if name != "dense_section":
                n = int(name.split("_n")[1])
                params |= {"reranker": RERANKER, "revision": RERANKER_SHA, "rerank_top_n": n, "max_length": MAX_LENGTH}
            mlflow.log_params(params)
            mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in m.items()})
            mlflow.log_metric("ms_per_question", row["ms_per_question"])
            if "ms_p90" in row:
                mlflow.log_metric("ms_p90", row["ms_p90"])
            for g, mask in groups_of.items():
                gname = g.replace("=", "_").replace(" ", "_").replace("-", "_")
                mlflow.log_metrics({f"{gname}__{k.replace('@', '_at_')}": v for k, v in metrics(r[mask]).items()})

    table = pd.DataFrame(rows).set_index("retriever")
    table.to_csv(REPORTS / "dev_rerank.csv", float_format="%.4f")
    groups = pd.DataFrame(
        {(n, g): {"n": int(mask.sum()), **metrics(r[mask])} for n, r in ranks.items() for g, mask in groups_of.items()}
    ).T
    groups.to_csv(REPORTS / "dev_rerank_groups.csv", float_format="%.4f")
    pairs = [("rerank_n20", "dense_section"), ("rerank_n50", "dense_section"), ("rerank_n50", "rerank_n20"),
             ("rerank_n10", "dense_section"), ("rerank_n10", "rerank_n20")]
    comp = pd.DataFrame(
        [{"a": a, "b": b, "metric": k, "diff": d, "lo": lo, "hi": hi}
         for a, b in pairs for k, (d, lo, hi) in paired(ranks[a], ranks[b]).items()]
    )
    comp.to_csv(REPORTS / "dev_rerank_paired.csv", index=False, float_format="%.4f")
    per_q = dev[["question_id", "section_id", "question"]].copy()
    for n, r in ranks.items():
        per_q[n] = r
        per_q[f"{n}_top10"] = [" | ".join(x[:10]) for x in rankings[n]]
    per_q.to_csv(REPORTS / "dev_rerank_ranks.csv", index=False)  # gitignored: holds question text
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3), "\n", groups.round(3), "\n", comp.round(3))


if __name__ == "__main__":
    run()
