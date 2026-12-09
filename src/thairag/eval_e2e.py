"""End-to-end evaluation: answer with each setup, judge each answer against the expert reference, score citations exactly.

Setups (PLAN M7): none = no retrieval (prompt nr1); bm25 = BM25 top 3; best = dense -> rerank top 20 -> top 3;
golden = only the correct section. All retrieval setups use prompt v6. Answers and judgements are cached
in data/cache/e2e/, so a run can stop (e.g. at Gemini's daily limit) and resume without repeating calls.

Usage:
  uv run python -m thairag.eval_e2e run --split dev --setups none best --llm typhoon
  uv run python -m thairag.eval_e2e repeat --split dev --n 30      # judge 30 answers again (repeatability)
  uv run python -m thairag.eval_e2e handcheck                       # write the blind hand-check file
  uv run python -m thairag.eval_e2e agreement --judge j2            # after you fill it in
  uv run python -m thairag.eval_e2e rejudge --split test --judge j2  # judge saved answers with a judge version
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from thairag.config import load_env
from thairag.eval_retrieval import REPORTS, bootstrap
from thairag.generate import DEFAULT_PROMPT, K, answer_question

JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_MAX_TOKENS = 2000  # room for the model's hidden thinking before the JSON (300 was cut off)
CACHE = Path("data/cache/e2e")
SEED = 42
GEMINI_N = 60  # Gemini free tier allows 20 requests/day (§12): (d) runs on a fixed 60-question test subset
HANDCHECK = REPORTS / "m7_handcheck_dev.csv"
HANDCHECK_KEY = CACHE / "handcheck_key.csv"
COVERAGE = (0, 50, 100)

_JUDGE_HEAD = """You are grading an answer to a Thai legal question against an expert reference answer.
Question: {question}
Reference answer (expert, treat as correct): {reference}
Model answer: {answer}

Score:
- coverage: 100 if the model answer contains all key legal points of the reference, 50 if some, 0 if none.
- contradiction: 1 if any statement in the model answer contradicts the reference, else 0.
If the model answer says it could not find the answer, coverage is 0 and contradiction is 0.
"""
_JUDGE_TAIL = """Length and style do not matter. Reply with JSON only: \
{{"coverage": 0|50|100, "contradiction": 0|1, "reason": "<one sentence>"}}"""
# j2 (M7, 9 Dec): the hand check showed j1 lowering coverage when the answer text names no statute section,
# although our answers give citations in a separate field that is scored exactly. j2 adds the rule the human used.
_J2_RULE = """The statute citation (law name, section number) is not a key legal point: do not lower coverage \
because the model answer does not cite a section; citations are checked separately. But a section number written \
in the model answer that conflicts with the reference counts as a contradiction.
"""
JUDGE_PROMPTS = {"j1": _JUDGE_HEAD + _JUDGE_TAIL, "j2": _JUDGE_HEAD + _J2_RULE + _JUDGE_TAIL}
JUDGE_VERSION = "j2"  # current judge; j1 kept to report the before/after agreement


def judged_path(split: str, version: str = JUDGE_VERSION) -> Path:
    return CACHE / (f"{split}_judged.jsonl" if version == "j1" else f"{split}_judged_{version}.jsonl")


# ---------- judge ----------

def parse_judge(text: str) -> dict:
    """Pull the first JSON object out of the judge's reply and validate it."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else None
    except ValueError:
        d = None
    if not isinstance(d, dict) or d.get("coverage") not in COVERAGE or d.get("contradiction") not in (0, 1):
        return {"coverage": None, "contradiction": None, "reason": "", "judge_problem": "unparseable judge reply"}
    return {"coverage": d["coverage"], "contradiction": d["contradiction"], "reason": str(d.get("reason", "")),
            "judge_problem": ""}


class Judge:
    """Claude Haiku over plain HTTPS (httpx). No temperature: this model does not accept one."""

    def __init__(self, client=None, retries: int = 4, version: str = JUDGE_VERSION):
        import httpx

        load_env()
        self.client = client or httpx.Client(timeout=60)
        self.retries = retries
        self.prompt = JUDGE_PROMPTS[version]
        self.key = os.environ.get("ANTHROPIC_API_KEY", "")

    def score(self, question: str, reference: str, answer: str) -> dict:
        body = {"model": JUDGE_MODEL, "max_tokens": JUDGE_MAX_TOKENS, "messages": [
            {"role": "user", "content": self.prompt.format(question=question, reference=reference, answer=answer)}]}
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        for attempt in range(self.retries):
            r = self.client.post("https://api.anthropic.com/v1/messages", json=body, headers=headers)
            if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < self.retries - 1:
                time.sleep(5 * 2**attempt)  # rate limit or server busy: wait 5, 10, 20 s
                continue
            r.raise_for_status()
            out = r.json()
            # the model may "think" first: its reply can start with a thinking block, so find the text block
            text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
            scores = parse_judge(text)
            if out.get("stop_reason") == "max_tokens" and scores["coverage"] is None:
                scores["judge_problem"] = "reply cut off at max_tokens"
            return scores | {"judge_in": out["usage"]["input_tokens"], "judge_out": out["usage"]["output_tokens"]}
        raise RuntimeError("judge retries exhausted")


# ---------- cache ----------

class Cache:
    """Append-only JSON-lines store: one record per key; the last write wins."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                self.data[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, key: str, rec: dict) -> None:
        rec = {"key": key, **rec}
        self.data[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------- scoring ----------

def citation_scores(cited: list[str], correct: str) -> tuple[float, float]:
    """Precision: share of cited sections that are correct (NaN if nothing cited). Recall: was the correct one cited."""
    precision = (correct in cited) / len(cited) if cited else np.nan
    return precision, float(correct in cited)


def load_llm_questions(split: str) -> pd.DataFrame:
    from thairag.data import load_questions
    from thairag.splits import load_split

    q = load_questions("train" if split == "dev" else "test")[["question_id", "question", "answer"]]
    df = load_split(split).merge(q, on="question_id").rename(columns={"answer": "reference"})
    return df[df["llm_subset"].astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)


def gemini_subset(df: pd.DataFrame) -> pd.DataFrame:
    return df.sample(n=min(GEMINI_N, len(df)), random_state=SEED).sort_index()


# ---------- run ----------

def run(split: str, setups: list[str], llm_name: str) -> None:
    from thairag.llm import get_llm

    qs = load_llm_questions(split)
    if llm_name == "gemini":
        qs = gemini_subset(qs)
    answers, judged = Cache(CACHE / f"{split}_answers.jsonl"), Cache(judged_path(split))
    llm, judge = get_llm(llm_name), Judge()

    retriever = bm25 = texts = None
    if "best" in setups or "golden" in setups or "bm25" in setups:
        from thairag.index import load_index

        chunks, _ = load_index("section")
        texts = dict(zip(chunks["section_id"], chunks["text"]))
    if "best" in setups:
        from thairag.generate import Retriever

        retriever = Retriever()
    if "bm25" in setups:
        from thairag.retrieve import BM25

        bm25 = BM25(chunks)

    stop = False
    for setup in setups:
        for i, q in enumerate(qs.itertuples(), start=1):
            key = f"{split}|{setup}|{llm_name}|{q.question_id}"
            if answers.get(key) is None:
                if setup == "none":
                    ids = []
                elif setup == "bm25":
                    ids = bm25.search(q.question)[:K]
                elif setup == "best":
                    ids = [s for s, _ in retriever.search(q.question)]
                else:  # golden: only the correct section
                    ids = [q.section_id]
                version = "nr1" if setup == "none" else DEFAULT_PROMPT
                try:
                    a = answer_question(q.question, [(s, texts[s]) for s in ids], llm, version)
                except Exception as e:  # noqa: BLE001 -- record nothing; a rerun retries this question
                    print(f"{key}: answer failed ({type(e).__name__}: {str(e)[:80]})", flush=True)
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        print("daily quota reached: stopping; rerun tomorrow to continue", flush=True)
                        stop = True
                        break
                    continue
                answers.put(key, {"answer": a.answer, "quote": a.quote, "found": a.found, "cited": a.cited_ids,
                                  "retrieved": a.retrieved_ids, "problems": a.problems, "model": a.model,
                                  "prompt": a.prompt_version, "seconds": a.seconds})
            rec = answers.get(key)
            if judged.get(key) is None:
                try:
                    judged.put(key, judge.score(q.question, q.reference, rec["answer"]))
                except Exception as e:  # noqa: BLE001 -- a rerun retries the judgement
                    print(f"{key}: judge failed ({type(e).__name__})", flush=True)
            if i % 10 == 0:
                print(f"{split} {setup} {llm_name}: {i}/{len(qs)}", flush=True)
        if stop:
            break
    summarise(split)


def collect(split: str, version: str = JUDGE_VERSION) -> pd.DataFrame:
    answers, judged = Cache(CACHE / f"{split}_answers.jsonl"), Cache(judged_path(split, version))
    qs = load_llm_questions(split).set_index("question_id")
    rows = []
    for key, a in answers.data.items():
        _, setup, llm_name, qid = key.split("|")
        j = judged.get(key) or {}
        p, r = citation_scores(a["cited"], qs.loc[qid, "section_id"])
        rows.append({"key": key, "setup": setup, "llm": llm_name, "question_id": qid,
                     "question": qs.loc[qid, "question"], "reference": qs.loc[qid, "reference"],
                     "correct": qs.loc[qid, "section_id"], "answer": a["answer"], "found": a["found"],
                     "cited": " ".join(a["cited"]), "retrieved": " ".join(a["retrieved"]),
                     "correct_retrieved": qs.loc[qid, "section_id"] in a["retrieved"],
                     "citation_precision": p, "citation_recall": r, "problems": "; ".join(a["problems"]),
                     "coverage": j.get("coverage"), "contradiction": j.get("contradiction"),
                     "judge_reason": j.get("reason", ""), "seconds": a["seconds"]})
    return pd.DataFrame(rows)


def summarise(split: str, version: str = JUDGE_VERSION) -> pd.DataFrame:
    import mlflow

    df = collect(split, version)
    REPORTS.mkdir(exist_ok=True)
    if version == JUDGE_VERSION:
        df.to_csv(REPORTS / f"m7_{split}_answers.csv", index=False)  # gitignored: question and answer text
    out = []
    for (setup, llm_name), g in df.groupby(["setup", "llm"]):
        cov = g["coverage"].dropna().astype(float)
        row = {"setup": setup, "llm": llm_name, "n": len(g), "judged": len(cov),
               "coverage": cov.mean(), "coverage_lo": np.nan, "coverage_hi": np.nan,
               "contradiction": g["contradiction"].dropna().astype(float).mean(),
               "full_coverage": (cov == 100).mean(), "not_found": 1 - g["found"].mean(),
               "citation_precision": g["citation_precision"].mean(), "citation_recall": g["citation_recall"].mean(),
               "correct_retrieved": g["correct_retrieved"].mean() if setup != "none" else np.nan,
               "clean": (g["problems"] == "").mean(), "median_s": g["seconds"].median()}
        if len(cov) > 1:
            row["coverage_lo"], row["coverage_hi"] = bootstrap(cov.to_numpy())
        out.append(row)
    table = pd.DataFrame(out)
    table.to_csv(REPORTS / f"m7_{split}_summary_{version}.csv", index=False, float_format="%.3f")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(f"m7-e2e-{split}")
    for r in out:
        with mlflow.start_run(run_name=f"{r['setup']}-{r['llm']}-{version}"):
            mlflow.log_params({"setup": r["setup"], "llm": r["llm"], "judge": JUDGE_MODEL, "judge_prompt": version, "k": K,
                               "prompt": "nr1" if r["setup"] == "none" else DEFAULT_PROMPT, "n": r["n"]})
            mlflow.log_metrics({k: float(v) for k, v in r.items()
                                if k not in ("setup", "llm", "n") and pd.notna(v)})
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table.round(3))
    return table


# ---------- judge checks ----------

def repeat(split: str, n: int) -> None:
    """Judge n already-judged answers a second time, to measure how repeatable the judge is."""
    answers, judged = Cache(CACHE / f"{split}_answers.jsonl"), Cache(judged_path(split, "j1"))  # measured on j1
    again = Cache(CACHE / f"{split}_judged_repeat.jsonl")
    qs = load_llm_questions(split).set_index("question_id")
    keys = pd.Series(sorted(k for k in judged.data if judged.data[k].get("coverage") is not None))
    judge = Judge()
    for key in keys.sample(n=min(n, len(keys)), random_state=SEED):
        if again.get(key) is None:
            qid = key.split("|")[3]
            again.put(key, judge.score(qs.loc[qid, "question"], qs.loc[qid, "reference"], answers.get(key)["answer"]))
    a = pd.DataFrame([{"first": judged.get(k)["coverage"], "second": v["coverage"],
                       "c1": judged.get(k)["contradiction"], "c2": v["contradiction"]} for k, v in again.data.items()])
    print(f"judge repeatability on {len(a)} answers: coverage same {np.mean(a['first'] == a['second']):.2f}, "
          f"contradiction same {np.mean(a['c1'] == a['c2']):.2f}")


def make_handcheck(n: int = 30) -> None:
    """Blind file for the human check: dev answers from both setups, shuffled, without judge scores."""
    df = collect("dev", "j1").dropna(subset=["coverage"])  # the hidden key holds j1 scores
    picked = pd.concat([g.sample(n=min(n // 2, len(g)), random_state=SEED) for _, g in df.groupby("setup")])
    picked = picked.sample(frac=1, random_state=SEED).reset_index(drop=True)
    picked.insert(0, "id", range(1, len(picked) + 1))
    from thairag.index import load_index

    chunks, _ = load_index("section")
    chunks_text = dict(zip(chunks["section_id"], chunks["text"]))
    picked["cited_sections"] = picked["cited"].map(
        lambda c: " | ".join(chunks_text[s].splitlines()[0] for s in c.split()) if c else "")
    rubric = pd.DataFrame([{"id": "RUBRIC", "question": "Score the ANSWER against the REFERENCE (the expert answer).",
                            "reference": "", "answer": "", "cited_sections": "",
                            "coverage": "100 = all key legal points of the reference; 50 = some; 0 = none "
                                        "(also 0 if the answer says it found nothing). Length and style do not matter.",
                            "contradiction": "1 = something in the answer contradicts the reference; else 0",
                            "note": "optional"}])
    blind = picked[["id", "question", "reference", "answer", "cited_sections"]].assign(
        coverage="", contradiction="", note="")
    REPORTS.mkdir(exist_ok=True)
    if HANDCHECK.exists():
        raise SystemExit(f"{HANDCHECK} already exists; not overwriting your scores")
    pd.concat([rubric, blind]).to_csv(HANDCHECK, index=False, encoding="utf-8-sig")  # BOM: Excel shows Thai
    HANDCHECK_KEY.parent.mkdir(parents=True, exist_ok=True)
    picked[["id", "key", "setup", "coverage", "contradiction"]].to_csv(HANDCHECK_KEY, index=False)
    print(f"wrote {HANDCHECK} ({len(picked)} answers) and the hidden key {HANDCHECK_KEY}")


def weighted_kappa(a, b, labels) -> float:
    from sklearn.metrics import cohen_kappa_score

    if len(set(a) | set(b)) < 2:
        return np.nan
    return float(cohen_kappa_score(a, b, labels=list(labels), weights="linear"))


def rejudge(split: str, version: str = JUDGE_VERSION) -> None:
    """Judge every saved answer of a split with judge prompt `version`; never generates new answers."""
    answers, judged = Cache(CACHE / f"{split}_answers.jsonl"), Cache(judged_path(split, version))
    qs = load_llm_questions(split).set_index("question_id")
    judge, todo = Judge(version=version), [k for k in answers.data if judged.get(k) is None]
    print(f"{split}: {len(todo)} answers to judge with {version}", flush=True)
    for i, key in enumerate(todo, start=1):
        qid = key.split("|")[3]
        try:
            judged.put(key, judge.score(qs.loc[qid, "question"], qs.loc[qid, "reference"], answers.get(key)["answer"]))
        except Exception as e:  # noqa: BLE001 -- a rerun retries this one
            print(f"{key}: judge failed ({type(e).__name__})", flush=True)
        if i % 50 == 0:
            print(f"{i}/{len(todo)}", flush=True)
    summarise(split, version)


def agreement(version: str = JUDGE_VERSION) -> None:
    human = pd.read_csv(HANDCHECK, encoding="utf-8-sig", dtype=str)
    human = human[human["id"] != "RUBRIC"].astype({"id": int})
    key = pd.read_csv(HANDCHECK_KEY)  # holds the j1 scores; other versions are read from their cache
    if version != "j1":
        judged = Cache(judged_path("dev", version))
        key["coverage"] = key["key"].map(lambda k: (judged.get(k) or {}).get("coverage"))
        key["contradiction"] = key["key"].map(lambda k: (judged.get(k) or {}).get("contradiction"))
    m = human.merge(key, on="id", suffixes=("_human", "_judge"))
    m = m[m["coverage_human"].notna() & (m["coverage_human"].str.strip() != "")]
    hc, jc = m["coverage_human"].astype(float).astype(int), m["coverage_judge"].astype(int)
    hx, jx = m["contradiction_human"].astype(float).astype(int), m["contradiction_judge"].astype(int)
    rng = np.random.default_rng(SEED)
    boots = [weighted_kappa(hc.to_numpy()[i], jc.to_numpy()[i], COVERAGE)
             for i in rng.integers(0, len(m), (2000, len(m)))]
    print(f"judge {version}: {len(m)} answers scored by you")
    print(f"coverage: exact agreement {np.mean(hc == jc):.2f}, weighted kappa {weighted_kappa(hc, jc, COVERAGE):.2f} "
          f"(95% CI {np.nanpercentile(boots, 2.5):.2f} to {np.nanpercentile(boots, 97.5):.2f}); "
          f"mean you {hc.mean():.0f} vs judge {jc.mean():.0f}")
    print(f"contradiction: exact agreement {np.mean(hx == jx):.2f}, kappa {weighted_kappa(hx, jx, (0, 1)):.2f}")
    diff = m[hc != jc][["id", "setup", "coverage_human", "coverage_judge", "note"]]
    print("disagreements on coverage:\n", diff.to_string(index=False))


# ---------- failure analysis ----------

def exact_cause(row) -> str:
    """Why an answer could go wrong, from section IDs alone (no judge needed)."""
    if not row["correct_retrieved"]:
        return "retrieval miss"
    if not row["found"]:
        return "said not found"
    if row["citation_recall"] == 0:
        return "wrong section cited"
    return "correct section cited"


def failures(split: str = "test", setup: str = "best", llm_name: str = "typhoon", n: int = 15) -> None:
    """Exact cause for every answer of one setup, crossed with the judge's verdict; n wrong answers to read."""
    df = collect(split)
    df = df[(df["setup"] == setup) & (df["llm"] == llm_name)].copy()
    df["cause_exact"] = df.apply(exact_cause, axis=1)
    df["wrong"] = (df["coverage"] == 0) | (df["contradiction"] == 1)  # judge (current version) says wrong
    table = pd.crosstab(df["cause_exact"], df["wrong"].map({True: "wrong", False: "not wrong"}), margins=True)
    table.to_csv(REPORTS / f"m7_{split}_failure_causes.csv")
    print(f"{split} {setup} {llm_name}: {len(df)} answers, {int(df['coverage'].notna().sum())} judged")
    print(table)
    picked = df[df["wrong"]].sample(n=min(n, int(df["wrong"].sum())), random_state=SEED)
    cols = ["question_id", "cause_exact", "question", "reference", "answer", "correct", "cited", "retrieved",
            "coverage", "contradiction", "judge_reason"]
    picked[cols].assign(cause_human="", note="").to_csv(
        REPORTS / f"m7_{split}_failures_to_read.csv", index=False, encoding="utf-8-sig")  # gitignored: text
    print(f"wrote {len(picked)} wrong answers to read: reports/m7_{split}_failures_to_read.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", choices=["dev", "test"], required=True)
    r.add_argument("--setups", nargs="+", choices=["none", "bm25", "best", "golden"], required=True)
    r.add_argument("--llm", choices=["typhoon", "gemini"], default="typhoon")
    rp = sub.add_parser("repeat")
    rp.add_argument("--split", default="dev")
    rp.add_argument("--n", type=int, default=30)
    sub.add_parser("handcheck")
    f = sub.add_parser("failures")
    f.add_argument("--split", default="test")
    f.add_argument("--n", type=int, default=15)
    ag = sub.add_parser("agreement")
    ag.add_argument("--judge", choices=sorted(JUDGE_PROMPTS), default=JUDGE_VERSION)
    rj = sub.add_parser("rejudge")
    rj.add_argument("--split", choices=["dev", "test"], required=True)
    rj.add_argument("--judge", choices=sorted(JUDGE_PROMPTS), default=JUDGE_VERSION)
    s = sub.add_parser("summary")
    s.add_argument("--split", default="dev")
    s.add_argument("--judge", choices=sorted(JUDGE_PROMPTS), default=JUDGE_VERSION)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.split, a.setups, a.llm)
    elif a.cmd == "repeat":
        repeat(a.split, a.n)
    elif a.cmd == "handcheck":
        make_handcheck()
    elif a.cmd == "agreement":
        agreement(a.judge)
    elif a.cmd == "failures":
        failures(a.split, n=a.n)
    elif a.cmd == "rejudge":
        rejudge(a.split, a.judge)
    else:
        summarise(a.split, a.judge)


if __name__ == "__main__":
    main()
