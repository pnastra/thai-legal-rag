# PLAN — thai-legal-rag

A 2.5-week portfolio project for a **GenAI beginner**: build a **retrieval-augmented generation (RAG)** system that answers Thai financial/commercial law questions with **citations to the exact law sections**, and **measure** how each design choice (retriever, chunking, reranker, LLM, prompt) changes the results, using the expert-labelled **NitiBench / WangchanX-Legal-ThaiCCL-RAG** benchmark.

**Audience:** hiring managers for GenAI / LLM / data scientist IC roles in Thailand (banks, insurers, enterprises, consultancies).
**What it should prove:** I can build a Thai-language RAG pipeline end to end **and evaluate it like a data scientist**: baselines, ablations, retrieval metrics, LLM-as-judge with a human check, honest failure analysis. Plus the production basics from my earlier projects: API, Docker, Cloud Run, CI.
**Builds on projects 1–3:** same conventions (`uv`, `src/`, Makefile, MLflow, tests, teaching mode, 🧠 brainstorms). New here: LLMs, prompts, embeddings, vector search, BM25, rerankers, LLM-as-judge, Thai NLP.

**I am new to GenAI.** This plan goes slower at the start, builds concepts by hand before using frameworks, and explains every new idea before using it (see "Learning mode").

**Timebox (revised 9 Dec 2026):** M0–M7 done; ~15.5 h left as of 9 Dec at **max 2 h/day, weekends included**, days off Thu 10 and Sat 12 Dec → **ship Mon 21 Dec 2026**, buffer Sun 20. Full scope, nothing cut. No new scope after M8. (Earlier: 2 h/day, ship 13 Dec; 4 h/day, ship 4 Dec; original: 46 h, 17 Oct–5 Nov.)

| Day | Milestone | Checkpoint |
|---|---|---|
| Wed 9 Dec | M7: re-judge (j2) → Typhoon test table; prepare failure analysis | |
| Thu 10 | — day off — | |
| Fri 11 | M7: Gemini day 3, failure analysis (15 answers), check questions | M7 done |
| Sat 12 | — day off — | |
| Sun 13 | M8 | |
| Mon 14 | M8 | **CP3:** M8 done, else apply the §11 trims (M10 CI only, lean README, dense-only demo) |
| Tue 15 | M9 🧠 + Dockerfile | |
| Wed 16 | M9 deploy (ask before each cloud step) | |
| Thu 17 | M10 | |
| Fri 18 | M11 | |
| Sat 19 | M11 | |
| Sun 20 | Buffer | |
| Mon 21 | **Ship** | Never cut: the M7 test run |

---

## 1. Working rules for Claude Code

**General working rules** (session workflow, the 🧠 brainstorm protocol, teaching mode, "always ask before", code conventions, evaluation honesty, cloud defaults) **are in `~/Projects/CLAUDE.md`**, which Claude Code loads automatically. This section holds only the rules specific to this project; where the two differ, this file wins.

### Project-specific rules
- Decisions from 🧠 brainstorms go in **§12 Decisions log**; session notes go in **§13 Progress log**.
- **🧠 topics** are listed under each marked milestone. If a decision comes up that isn't listed, stop and brainstorm it too. Because I'm new to GenAI, add one line per option explaining *what it is*.
- **Evaluation discipline:** tune on the **dev split** (§4); report final numbers on the **held-out test split** once, at M7. Never tune prompts or thresholds on test questions.
- **No frameworks before fundamentals.** Build retrieval and the RAG loop in plain Python first (M2–M6). LangChain / LlamaIndex only with my OK, and only after M6.
- **Cost guard:** prefer local models (Ollama) and free tiers. Before any run that calls a hosted API more than ~100 times, tell me the estimated number of calls and wait for my OK.
- Never commit vector indexes, model weights (`.gguf`, `.safetensors`) or downloaded datasets.
- Ask before downloading any model over 5 GB.

### Learning mode (I'm new to GenAI)
- **Before a new concept is used for the first time** (token, embedding, cosine similarity, vector index, BM25, chunk, reranker, context window, temperature, prompt template, hallucination, LLM-as-judge…): explain it in 3–5 plain sentences, with an analogy to something I know (statistics, SQL, search engines, classification), then show the smallest possible code example.
- **Hands-on before abstraction:** the first time we do something (embed, search, prompt), do it in ~20 lines of plain Python I can read, *then* refactor into `src/`.
- **Check my understanding:** at the end of each milestone, ask me 2 short questions about the new concepts. If I get one wrong, re-explain it differently.
- Keep a **glossary** in `docs/glossary.md`: add each new term with a one-line definition when it first appears.

### Go deeper on (this project)
Embeddings and vector search, BM25 and Thai tokenisation, rerankers, prompting for grounded answers and citations, LLM-as-judge and its biases, Ollama, Docker for model serving. Keep it brief for FastAPI, Docker basics, Cloud Run and GitHub Actions (learned in earlier projects).

---

## 2. Environment

| Item | Status |
|---|---|
| Mac (Apple silicon), Git, VS Code, Claude Code, `uv`, Docker Desktop | ✅ (from earlier projects) |
| GitHub account (github.com/pnastra) | ✅ |
| Mac RAM (decides which local LLM size fits) | ✅ M1 Pro, 16 GB → 7–9B at 4-bit |
| **Ollama** for local LLMs | ✅ 0.40.5 via `/opt/homebrew` (native arm64), runs as a brew service; Typhoon2-8B 100 % GPU |
| Hosted LLM API key for the deployed demo (Gemini, free tier) | ✅ in `.env`; key is on the **free tier** (user confirmed 24 Nov) |
| Hosted LLM API key for the judge (Anthropic, Claude Haiku 5.5, budget $3–5) | ✅ in `.env` (30 Nov); prepaid credit + $5 monthly limit; test call OK |
| Google Cloud project with **$1 budget alert** | ✅ from fruit project (reuse) |
| Kaggle/Colab GPU | Only if embedding the corpus on CPU/MPS is too slow (M3) |

**Python:** 3.12. Use `uv python pin 3.12`.

---

## 3. Dependencies (managed by `uv`)

- **Core:** numpy, pandas, pyarrow, datasets (Hugging Face), scikit-learn, mlflow, matplotlib
- **Thai text and retrieval:** pythainlp (Thai word tokenisation for BM25), rank-bm25, sentence-transformers (or FlagEmbedding) for BGE-M3 and a reranker
- **LLM access:** ollama (Python client), httpx; one hosted-provider SDK chosen in M0
- **Vector store:** start with NumPy (M2–M4); add chromadb or qdrant-client only after the 🧠 brainstorm in M3
- **Serving:** fastapi, uvicorn, pydantic
- **Dev:** pytest, ruff, jupyter / ipykernel
- **Ask first:** langchain, llama-index, ragas, any GPU-only package, any fine-tuning library

---

## 4. Data

### 4.1 Benchmark
- **WangchanX-Legal-ThaiCCL-RAG** (Hugging Face: `airesearch/WangchanX-Legal-ThaiCCL-RAG`), VISTEC-depa AI Research Institute. **License: MIT.**
  - ~12k rows: **train ~8.2k, test ~3.7k**.
  - Fields: `question`, `positive_contexts` (relevant law sections), `hard_negative_contexts`, `positive_answer` (expert-reviewed), `hard_negative_answer`.
  - Covers 35 Thai financial/commercial laws (e.g. Civil and Commercial Code, Securities and Exchange Act, Revenue Code). Test questions were written by legal experts and have **one correct section each**.
- **NitiBench** (Hugging Face: `VISAI-AI/nitibench`; code: github.com/vistec-ai/nitibench), paper: *NitiBench: A Comprehensive Study of LLM Framework Capabilities for Thai Legal Question Answering* (arXiv 2502.10868).
  - **NitiBench-CCL:** 3,730 test questions (the WangchanX test set).
  - **NitiBench-Tax:** 50 real Revenue Department tax cases, multi-section, much harder. Stretch only.
  - **License (checked M1):** Hugging Face dataset is MIT; the GitHub repo (source of the law files) has no license, so its files are downloaded, never redistributed.
  - Paper reference points to compare against: the best retriever (human-fine-tuned BGE-M3) reached **MRR@5 ≈ 0.80** on CCL; section-based chunking beat naive line chunking; RAG beat putting all laws into a long-context LLM. **Use these as context for my results, not as a target to chase.**

### 4.2 Corpus
- **Confirmed in M1:** the NitiBench GitHub repo ships whole laws: 36 files (the dataset card says 35 laws), **5,127 sections**, one row per section. Every benchmark label joins to it by section ID. Not checked against the official gazette.

### 4.3 Splits (decided in M1 🧠)
- **dev (500; 50 for LLM answers):** from WangchanX **train**, filtered to look like test: exactly one label, no duplicates, no near-copy of a test question, no section used by our test sample; law mix matched to test.
- **test (1,000; 300 for LLM answers):** from the official **test** split, law mix in proportion, used **once** for final numbers in M7.
- Seed 42; built by `make splits`; saved in `data/splits/{dev,test}.csv` (committed). Details in §12.

### 4.4 Disclaimer
- This is legal *information retrieval*, not legal advice. The README and API responses must say so.

---

## 5. Repo structure

```
thai-legal-rag/
├── PLAN.md
├── CLAUDE.md               # one line: @PLAN.md
├── README.md               # demo link, results tables, architecture, model card, credits
├── LICENSE                 # MIT (code)
├── .gitignore
├── .env.example            # names of env vars, never values
├── pyproject.toml / uv.lock
├── Makefile                # data, index, eval-retrieval, eval-e2e, serve, docker-build, docker-run, deploy
├── Dockerfile
├── .github/workflows/
│   ├── ci.yml              # ruff + pytest on every push/PR
│   └── deploy.yml          # build → Artifact Registry → Cloud Run on push to main (reuse fruit project setup)
├── docs/
│   ├── glossary.md         # GenAI terms, added as we go
│   └── learning-notes.md   # my notes / answers to the end-of-milestone questions (gitignored, kept locally)
├── data/raw/               # gitignored
├── data/splits/            # committed: dev/test question IDs
├── notebooks/
│   ├── 00_hello_llm.ipynb
│   ├── 01_explore.ipynb
│   └── 02_embeddings_by_hand.ipynb
├── src/thairag/
│   ├── data.py             # load benchmark + build corpus
│   ├── splits.py           # choose the fixed dev/test questions
│   ├── chunk.py            # chunking strategies
│   ├── tokenize_th.py      # Thai word tokenisation for BM25
│   ├── index.py            # embed the corpus once, save/load vectors
│   ├── retrieve.py         # BM25, dense (BGE-M3), hybrid
│   ├── rerank.py           # cross-encoder reranker
│   ├── llm.py              # one interface for Ollama + hosted provider
│   ├── prompts.py          # prompt templates (versioned)
│   ├── generate.py         # RAG: retrieve → prompt → answer with citations
│   ├── eval_retrieval.py   # hit@k, recall@k, MRR
│   ├── eval_e2e.py         # LLM-as-judge: coverage, contradiction, citation P/R
│   └── tracing.py          # log each query (retrieved IDs, prompt version, latency, tokens) to MLflow
├── api/main.py             # FastAPI: /health, /ask
└── tests/
```

---

## 6. Milestones

Twelve milestones (M0–M11): about 18 h in week 1, 18 h in week 2, 10 h in the last half-week. Hours include learning and brainstorm time; if one runs 50% over, stop and note it in §13.

### Week 1 — Learn the basics, build retrieval

#### M0 — Setup and "hello LLM" (≈3 h) 🧠
- [x] Create the public GitHub repo `thai-legal-rag` (MIT); `uv init`, `uv python pin 3.12`, core deps, `.gitignore` (§9), `CLAUDE.md`, `.env.example`, `docs/glossary.md`, one trivial passing test
- [x] **🧠 Brainstorm — LLMs:** which local model fits my Mac's RAM (e.g. a Thai-tuned model such as Typhoon vs a strong multilingual open model, at 7–9B and 4-bit); which hosted provider for the deployed demo and the judge (free-tier limits, Thai quality, data-use terms); confirm the start/ship dates
- [x] Install Ollama, pull the chosen model; `notebooks/00_hello_llm.ipynb`: send one Thai and one English prompt to the local model and the hosted API
- [x] **Learn:** tokens and context window, temperature, system vs user prompt, why LLMs hallucinate. Try the same question at temperature 0 and 1.

**Done when:** both LLMs answer from the notebook, the API key lives only in `.env`, the first commit is pushed, and the glossary has its first 6–8 terms.

#### M1 — Data and evaluation splits (≈2.5 h) 🧠
- [x] `data.py`: load the WangchanX dataset; check the NitiBench repo/dataset for the full corpus and license; record both in §13
- [x] `notebooks/01_explore.ipynb`: questions per law, question and section lengths (in characters and tokens), 5 example rows read together with me
- [x] **🧠 Brainstorm — evaluation design:** dev/test sizes (cost vs statistical precision), whether to stratify by law, what to do if the corpus is incomplete, which metrics will be the headline numbers
- [x] Save fixed dev/test question IDs to `data/splits/`

**Done when:** the corpus size, license status and splits are recorded, and a test checks that no question ID is in both dev and test.

#### M2 — Embeddings and search by hand (≈3 h)
- [x] **Learn:** what an embedding is (a vector where similar meanings are close), cosine similarity, why "nearest neighbour" = search
- [x] `notebooks/02_embeddings_by_hand.ipynb`: embed ~200 law sections and 10 dev questions with BGE-M3; compute cosine similarity with NumPy; show the top-3 sections per question; check whether the correct section appears
- [x] Compare with keyword search on the same 10 questions using a naive split-on-spaces approach, and see why it fails for Thai (no spaces between words)

**Done when:** I can explain in my own words (in `docs/learning-notes.md`) what the notebook did and why Thai needs a word tokeniser.

#### M3 — Chunking and indexing the corpus (≈3.5 h) 🧠
- [x] **🧠 Brainstorm — chunking:** one chunk per law section (structure-aware) vs fixed-size chunks with overlap vs splitting long sections; how to keep metadata (law name, section number) for citations
- [x] **🧠 Brainstorm — vector store:** NumPy matrix + brute force (fine at this size?) vs Chroma vs Qdrant; what each teaches and when you'd need a real vector DB
- [x] `chunk.py`, `tokenize_th.py` (pythainlp), indexing script: embed the full corpus once, save embeddings + metadata to `data/index/` (gitignored)
- [x] Test: every chunk has a law name and section ID; no empty chunks

**Done when:** `make index` builds the index reproducibly and its size/time are recorded in §13.

#### M4 — Retrieval baselines and evaluation (≈4.5 h) 🧠
- [x] **Learn:** BM25 (TF-IDF's smarter cousin), dense vs sparse retrieval, hybrid search, and the metrics hit@k, recall@k, MRR (explained with a small worked example)
- [x] **🧠 Brainstorm — retrievers to compare:** BM25 (with pythainlp tokens) vs dense BGE-M3 vs hybrid (how to combine scores: reciprocal rank fusion vs weighted sum); which k values to report
- [x] `retrieve.py`, `eval_retrieval.py`; run all retrievers on **dev**; log each as an MLflow run
- [x] Error analysis: read 10 dev questions where the correct section is not in the top 10. Why? (paraphrase, cross-references, very short sections…)

**Done when:** a dev results table (retriever × hit@1/5/10, MRR@10) is in MLflow and §13, and the error notes are in `docs/learning-notes.md`.

### Week 2 — Generation and evaluation

#### M5 — Reranking (≈3 h) 🧠
- [x] **Learn:** bi-encoder (embed separately) vs cross-encoder (read question + section together); why rerankers are slower but more accurate
- [x] **🧠 Brainstorm — reranker:** which model (a multilingual BGE reranker vs none), how many candidates to rerank (20? 50?), latency budget per query
- [x] `rerank.py`; evaluate best retriever + reranker on dev; measure latency per query

**Done when:** the dev table has a reranker row with latency, and the retrieval pipeline for the rest of the project is chosen and recorded in §12.

#### M6 — Answer generation with citations (≈4 h) 🧠
- [x] **Learn:** prompt templates, grounding ("answer only from these sections"), asking for citations in a fixed format, and what happens when the answer isn't in the context
- [x] **🧠 Brainstorm — prompting:** answer language (Thai), citation format (e.g. `[ประมวลกฎหมายแพ่งและพาณิชย์ มาตรา 456]`), how many sections to include, when to say "not found in the provided sections", output as plain text vs JSON
- [x] `llm.py` (one interface for Ollama + hosted), `prompts.py` (versioned templates), `generate.py`
- [x] Try 3 prompt versions on 20 dev questions; read the answers together with me; pick one

**Done when:** `make ask Q="..."` returns a Thai answer with citations to real section IDs, and a test checks that every cited ID exists in the retrieved set.

#### M7 — End-to-end evaluation (≈5 h) 🧠 — **cost guard applies**
- [x] **Learn:** LLM-as-judge — how it works, its biases (prefers long answers, its own style), and why we validate it against human judgement
- [x] **🧠 Brainstorm — judging:** which judge model (must differ from the answering model if possible), scoring rubric (coverage 0/50/100 and contradiction 0/1 as in NitiBench, plus citation precision/recall computed exactly from section IDs), how many answers I check by hand (target 30)
- [x] `eval_e2e.py`; run on dev; **I hand-score 30 answers**; compute judge–human agreement and record it
- [x] Run the **final comparison once on test**: (a) LLM with no retrieval, (b) BM25 RAG, (c) best RAG, (d) best RAG with the local vs hosted LLM, (e) golden context (correct section given) as the upper bound
- [x] Failure analysis: 15 wrong answers, grouped by cause (retrieval miss, wrong section cited, misread law, Thai language issue)

**Done when:** the final test table, judge–human agreement and the failure-analysis notes are saved for the README.

#### M8 — API, guardrails and tracing (≈3.5 h)
- [x] `api/main.py`: `GET /health`, `POST /ask` → answer, cited sections (law, section number, text snippet), latency, disclaimer
- [x] Guardrails: empty/too-long questions → 422; "not found in the provided sections" path; no answer without at least one citation
- [x] `tracing.py`: each request logged as one JSON line (timestamp, question hash, retrieved IDs, prompt version, model, latency, token counts); no raw personal data
- [x] `TestClient` tests for normal, not-found and invalid-input cases

**Done when:** `make serve` works locally and the API tests pass.

### Last half-week — Ship

#### M9 — Docker and Cloud Run (≈4 h) 🧠 — **ask me before each cloud step**
- [x] **🧠 Brainstorm — deployment:** where the LLM runs in the cloud (hosted API from the container vs a small local model inside Cloud Run — memory/cold-start/cost trade-offs); where the index lives (baked into the image vs Cloud Storage); request limits to protect the free tier
- [x] `Dockerfile` (python:3.12-slim, serving deps only, `--platform linux/amd64`); API key passed as a Cloud Run secret, never in the image
- [ ] Deploy (min 0, max 1 instance, unauthenticated, simple rate limit); check `/health` and `/docs` from a cold start

**Done when:** the public `/docs` URL answers a Thai question with citations, and the URL is in §13.

#### M10 — CI/CD (≈2 h)
- [x] `ci.yml` (ruff + pytest; tests must not call real LLMs — use a fake LLM in tests) and `deploy.yml` (reuse Workload Identity Federation from the fruit project)
- [x] CI badge in the README; a small visible change redeploys automatically

**Done when:** a push to `main` runs CI and updates the live service with no manual steps.

#### M11 — README, results and model card (≈4 h)
- [ ] Top: live `/docs` link, one example Q&A (Thai + English gloss), one-sentence summary, CI badge
- [ ] Results: retrieval table (dev), final test table (no-RAG vs RAG variants vs golden context), judge–human agreement, cost/latency per query
- [ ] Architecture diagram: question → Thai tokenise / embed → hybrid retrieve → rerank → prompt → LLM → answer + citations → trace log
- [ ] Model card: intended use, limits (financial/commercial law only, 35 laws, laws change over time, LLM-judge bias, not legal advice), data sources and licenses
- [ ] "What I learned" section (short, honest; good for interviews)

**Done when:** a stranger could understand and rerun the project from the README alone.

### Stretch (only after M11, or as version 2)
- [ ] NitiBench-Tax (50 hard multi-section cases) as a stress test
- [ ] Query rewriting / multi-query retrieval
- [ ] Agentic version: the LLM decides when to search again, or follows cross-references between sections (tool calling)
- [ ] Simple chat UI (Streamlit) calling the Cloud Run API
- [ ] Fine-tune the embedding model on the train split (compare with the published fine-tuned retriever)

---

## 7. Out of scope

- Fine-tuning any LLM or embedding model (stretch only)
- LangChain / LlamaIndex before M6, and only with my OK after that
- Multi-turn chat memory, user accounts, a front-end UI (FastAPI `/docs` is the demo)
- Paid GPU hosting, Kubernetes, Terraform, any paid service beyond free tiers and the $1-alert GCP project
- NitiBench-Tax in the main results (stretch)
- Giving legal advice; the system retrieves and summarises law text only

---

## 8. Definition of done

- [ ] Public GitHub repo with README, MIT license (code), passing CI badge
- [ ] A live Cloud Run URL that answers Thai legal questions with citations
- [ ] Retrieval ablation (BM25 / dense / hybrid / reranker) on dev, final comparison on test run **once**
- [x] LLM-as-judge validated against my 30 hand-scored answers, agreement reported
- [ ] Every 🧠 decision recorded in §12; glossary in `docs/`; learning notes kept locally (`docs/learning-notes.md`, gitignored)
- [ ] No API keys, datasets, indexes or model weights in the git history
- [ ] The legal-information disclaimer appears in the README and in API responses

---

## 9. `.gitignore`

```
# Python / uv
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/

# Data, indexes, models
data/raw/
data/index/
*.parquet
*.npy
*.faiss
chroma/
qdrant_storage/
*.gguf
*.safetensors
*.bin

# MLflow
mlruns/
mlflow.db
mlartifacts/

# Secrets
.env
*.json.key
gcp-*.json
*.token

# macOS / editors
.DS_Store
.vscode/
```

(`data/splits/*.csv` stays committed — keep split files as CSV, not parquet.)

---

## 10. RAG in one page (for me, a beginner)

1. **Index (once):** split the law text into chunks → turn each chunk into a vector (embedding) → store vectors + metadata.
2. **Retrieve (per question):** embed the question → find the closest chunks (dense), and/or match words (BM25) → optionally rerank the top candidates with a slower, more accurate model.
3. **Generate:** put the question + top chunks into a prompt that says "answer only from these sections and cite them" → the LLM writes the answer.
4. **Evaluate:** retrieval metrics check step 2 against the known correct section; the judge (plus my hand check) scores step 3's answer.
5. **Why it beats a plain LLM:** the model reads the actual law at answer time, so it can cite sources and is less likely to invent rules. **Why it still fails:** if retrieval misses the right section, the answer will be wrong no matter how good the LLM is. That's why most of the work is in retrieval and evaluation.

---

## 11. Risks

| Risk | Fallback |
|---|---|
| The full law corpus isn't published | Use the union of all contexts in the dataset as the corpus; state the limitation clearly |
| Local LLM too slow or too weak in Thai on my Mac | Use a smaller model for development and the hosted API for final runs (cost guard) |
| Hosted free tier limits block the M7 test run | Reduce the test sample (e.g. 300); run over two days; or use the local model as the answering model |
| Embedding the corpus is slow on CPU/MPS | Embed once in Colab/Kaggle, download the vectors |
| LLM-as-judge disagrees with my hand scores | Report it honestly; lean on the exact citation metrics, which need no judge |
| I fall behind because the concepts are new | Cut M5 (reranker) to one config and M10 (CD) to CI-only; don't cut M7 (evaluation is the point) |
| Cloud Run + hosted LLM costs | Min 0 / max 1 instance, rate limit, budget alert, API spending cap |

---

## 12. Decisions log (from 🧠 brainstorms)

| Date | Milestone | Decision | Options considered | Reason |
|---|---|---|---|---|
| 2026-10-16 | M0 | Local LLM: Typhoon (Thai-tuned, ~8B, 4-bit) via Ollama; fallback Qwen ~8B if no ≤5 GB Typhoon build | Typhoon, Qwen, Gemma 4B/12B, small 3–4B | Fits 16 GB; Thai-tuned is a good story for Thai employers; Qwen is an easy fallback |
| 2026-10-16 | M0 | Hosted answering LLM (demo): Gemini, free tier | Gemini, Typhoon API, Claude Haiku | Free, good Thai, same Google ecosystem as Cloud Run; law text is public, so free-tier data use is acceptable |
| 2026-10-16 | M0 | Judge LLM: Claude Haiku 5.5 (`claude-haiku-5-5`), budget $3–5 | Gemini (other size), Typhoon API, Claude Haiku | A different provider from both answering models avoids self/same-family bias; est. ~$1–3 for the whole project |
| 2026-10-16 | M0 | Dates: start 17 Oct 2026, ship 5 Nov 2026 | Start 19 Oct vs 17 Oct | Starting earlier with the same ship date = 2 days of buffer |
| 2026-10-16 | M0 | Install Ollama via Homebrew | Official app vs brew | User preference |
| 2026-11-03 | M0 | Local model: `scb10x/llama3.1-typhoon2-8b-instruct` (official SCB 10X Ollama build, 4.9 GB) | Typhoon2.1-Gemma3-4B/12B, Typhoon2.5-Qwen3-4B, Qwen fallback | Matches the ~8B / ≤5 GB decision; no fallback needed |
| 2026-11-03 | M0 | Gemini model: `gemini-3.5-flash` (set via `GEMINI_MODEL`) | gemini-3.8-flash, gemini-2.5-flash | 3.8-flash is listed as free tier but timed out (>60 s) on generate; 3.5-flash answers in ~2.5 s |
| 2026-11-03 | M0 | Gemini key lives in its own Google project without billing, not in `fruit-ripeness-hsi` | Key in the billed fruit project | Billing-enabled project = paid tier; separate project keeps it free |
| 2026-11-23 | M1 | New dates: work 23 Nov–2 Dec at max 4 h/day, ship 4 Dec; cuts pre-agreed at CP1 (26 Nov) and CP2 (29 Nov) | Full plan by 30 Nov at ~5.5 h/day; lean v1 by 30 Nov + v2 in Dec; thin end-to-end | Hours capped at 4/day; keep full scope incl. evaluation, accept a later date; pre-agreed cuts protect the M7 test run |
| 2026-11-24 | M1 | Dev source: WangchanX train, filtered to look like test and law-matched | Random train; filtered train; first 837 train rows; carve dev out of test | User's choice: the official test split is never touched during tuning. Known limit: most train labels were picked from BGE-M3's own search results, which may favour BGE-M3 over BM25 on dev; report dev results for the 112 test-like rows (first 837 of train) separately |
| 2026-11-24 | M1 | Sizes: 500 dev / 1,000 test for retrieval; nested 50 dev / 300 test for LLM answers | 300/500 as first planned; all 3,726 eligible test rows | Retrieval is free to run; LLM calls are not. 95% margin near 80%: ±3.5 pts (500), ±2.5 (1,000), ±4.5 (300) |
| 2026-11-24 | M1 | Stratify by law in test proportions; report Civil and Commercial Code (43%) vs the rest | No strata; equal per law | Dev should predict test; the smallest laws have too few questions to report alone |
| 2026-11-24 | M1 | Search the full corpus (36 laws, 5,127 sections) | Only the 21 laws with test questions | Leaving laws out would make retrieval artificially easy |
| 2026-11-24 | M1 | Headline metrics: hit@5 and MRR@10 (plus MRR@5 to compare with the paper); citation precision/recall and coverage for answers | More k values, judge-only scoring | One correct section per question; citations are exact and need no judge |
| 2026-11-24 | M1 | Test exclusions: 11 rows not in NitiBench-CCL, 4 more copies of repeated questions, and row 0 (seen while exploring) → 3,726 eligible; dev and test share no section | Keep one copy of each repeat | Some repeats have different correct sections, so their label is ambiguous |
| 2026-11-25 | M3 | Chunking: one chunk per section (main index), plus "split sections over 512 tokens" as an M4 experiment; skip it if behind at CP1 | Section only; split long only; both; fixed size with overlap | Sections give exact citations; splitting affects only 56 sections (14 of 500 dev questions, max +2.8 pts hit@5), so measure it and don't assume |
| 2026-11-25 | M3 | Split rule: cut at line breaks, repeat law name + มาตรา, a section's score = its best part, LLM still gets the whole section | — | Citations and context stay intact |
| 2026-11-25 | M3 | Vector store: NumPy files, brute-force search | Chroma, Qdrant | ~5,200 vectors (21 MB) is one small matrix product |
| 2026-11-26 | M4 | Retrievers: BM25 (rank-bm25, k1=1.5, b=0.75, pythainlp words), dense BGE-M3 on `section` and `split512`, hybrid RRF (k=60); hit@1/5/10, MRR@5/10 with 95% bootstrap intervals and paired comparisons; nothing tuned on dev | A minimal; B (+ split512 + statistics); C (+ weighted sum tuned by CV); D (+ tuned BM25) | User chose B; add C only if RRF loses clearly to both of its parts |
| 2026-11-26 | M4 | Weighted sum (C) not added | — | Rule not triggered: RRF lost to dense (−3.2 pts hit@5, 95% CI −6.0 to −0.4) but beat BM25 (+12.2) |
| 2026-11-30 | M5 | Reranker: `BAAI/bge-reranker-v2-m3` (rev `953dc6f`, Apache-2.0, 2.27 GB) on dense `section` top N = 20 and 50, max 1,024 tokens; budget ≤ 1 s/question on the Mac. Rules fixed before results: adopt only if the paired 95% CI of the hit@5 gain over dense is above 0; N=50 only if its gain over N=20 also excludes 0 | A none; B N=20 only; C N=20 and 50; D LLM (Typhoon) as reranker | User chose C: shows the accuracy–latency trade-off for ~15 min more compute; pre-registered rules avoid picking a winner on dev noise |
| 2026-11-30 | M5 | **Retrieval pipeline for the rest of the project: dense BGE-M3 (`section`) top 100 → rerank top 20 with bge-reranker-v2-m3.** Dev: hit@5 0.806 → 0.844 (+3.8, 95% CI +1.6 to +6.2), hit@1 0.596 → 0.690; N=50 vs 20 +0.6 (CI −0.6 to +2.0) → N=20. Latency budget raised from 1 s to ~3 s on the Mac (measured 2.8 s mean, 6.0 s p90) | Raise budget to ~3 s; keep 1 s → dense only; rerank top 10 (~1.5 s, chosen after results) | Both pre-registered rules passed; the LLM answer takes seconds anyway; the cloud setup (CPU only, ~5 GB of models) is left to M9, which may serve dense only and say so |
| 2026-12-02 | M6 | Prompting: sections numbered [1]..[k] in the prompt, model cites numbers, code maps them to section IDs; output JSON `{"answer", "citations", "found"}`; **k = 3** reranked sections (dev coverage 81.6%); fixed not-found sentence `ไม่พบคำตอบในมาตราที่ให้มา`; Thai, 2–3 sentences, temperature 0. Compare v1 minimal / v2 strict rules / v3 quote first on the first 20 questions of the dev LLM subset, with Typhoon (local) and Gemini (60 free-tier calls) | Citations: numbers vs full legal names; output: plain text vs JSON; k = 3 / 5 / 10 | User's choice: exact, checkable citations; structured output; fewer sections = less distraction for +2.8 pts coverage given up |
| 2026-12-04 | M6 | Gemini free tier is **20 requests/day** (the API now serves `gemini-3.6-flash` for our model name); the M6 Gemini comparison got v5 through (cited correct 0.60, like Typhoon) but not v6 (19 of 20 refused) | — | Found while comparing prompts; affects M7 (d) and the M9 demo |
| 2026-12-04 | M6 | **Prompt: v6** (rules + document labels `เอกสาร [n]` + quote first, JSON `{quote, answer, citations, found}`), k = 3. Typhoon on 20 dev questions: cited correct 0.60 (ceiling 0.90), clean 0.95, 9.0 s/answer. v1–v3 used "หมายเลขมาตรา", which the model read as the law's own section number → fixed in v4–v6; inline [n] markers dropped (JSON citations only) | v5 (same correctness, 0.90 clean, 6.1 s, the only version also checked on Gemini); v4; v1–v3 | User's choice: cleanest output and a visible quote as evidence for readers and the judge. Risk: v6 not yet checked on Gemini (daily limit); first seen in the M7 (d) sample |
| 2026-12-04 | M7 | Judge: Claude Haiku 5.5; rubric: NitiBench coverage 0/50/100 + contradiction 0/1 against the expert reference answer, plus exact citation precision/recall from section IDs. Test setups (a) no retrieval, (b) BM25 RAG, (c) best RAG, (e) golden context with **Typhoon** on the 300 test LLM questions; (d) best RAG with **Gemini on a fixed 60-question subset** (seed 42, 20/day over 3 days), compared with Typhoon on the same 60. Hand check: 30 **dev** answers scored blind by me; exact agreement + weighted kappa with bootstrap CI. Call counts and Haiku price confirmed before the run (cost guard) | Judge: Haiku / larger Claude / Gemini / none; rubric: NitiBench / binary / 1–5; Gemini: 60-question sample / paid tier / drop (d) / other provider | User's choice: no self-preference, comparable with the paper, free, fits the schedule; (d) reported with its wider interval (±~12 pts) |
| 2026-12-09 | M7 | **Judge prompt j2** = j1 + one rule: a missing statute citation does not lower coverage (citations are scored exactly elsewhere); a section number in the answer that conflicts with the reference is a contradiction (the rule used in the hand check). Re-judge all saved dev + test answers (~1,320 Haiku calls ≈ $0.40, approved); j1 kept for before/after. Dev agreement (30): coverage kappa 0.49 → **0.61** (95% CI 0.36–0.81), exact 0.60 → 0.70; contradiction kappa 0.51 → 0.63. Below the 0.8 'over-fitted' flag → no fresh hand check (C) | A keep j1 and report bias; B j2 + re-judge; C B + 15 fresh hand scores | User chose B: j1 docked 6 of 7 disagreeing answers for a missing citation it never saw (v6 puts citations in JSON), understating the RAG gain; caveat: j2 checked on the same 30 rows |
| 2026-12-09 | — | Ship moved to **Mon 21 Dec**, full scope, 2 h/day incl. weekends, days off Thu 10 and Sat 12; new **CP3 Mon 14 Dec** (M8 done, else §11 trims) | A full scope, ship 20 Dec; B §11 trims, ~17 Dec; C results first by 13 Dec, demo as v1.1; D ~4 h/day to keep 13 Dec | User chose A: no hard external date; live demo + auto-deploy matter for the target roles; M7 took longer than estimated (judge fix, Gemini 20/day) |
| 2026-12-13 | M9 | **Deployment:** Gemini free tier from the container, **capped at 15 questions/day** for the public demo (5 left for the owner); past the cap, or if Gemini fails, return the cited sections without a written answer (retrieval only). **Full pipeline** (dense BGE-M3 → rerank top 20) on Cloud Run CPU, ~8 GiB / 2 vCPU, min 0 / max 1, concurrency 1, ~5 questions/min per IP. **Rule fixed before measuring:** if the warm `/ask` median is over 20 s or 8 GiB is not enough → serve dense only and say so in the README. **Models downloaded from Hugging Face at startup** (pinned revisions), index (21 MB) baked into a private image. Cloud Run disk is in memory, so load one model at a time and delete its files after loading; measure peak memory in Docker before deploying; if it does not fit, ask again (16 GiB vs models in the image). Gemini key as a Cloud Run secret (ask before creating); `/docs` warns that free-tier prompts may be used by Google | LLM: A Gemini free / B Typhoon on CPU / C Gemini paid / D A + retrieval-only fallback. Retrieval: full / dense only. Models: in the image / Hugging Face at startup | User chose D, full, Hugging Face: shows the evaluated system with the better LLM, never fully down, $0 storage; cost of the choice: slower cold start and a dependency on Hugging Face at startup |
| 2026-12-14 | M9 | **Pre-registered rule triggered → live demo serves dense only** (`RERANK=0` in the image; `RERANK=1` restores the full pipeline). On Cloud Run (2 vCPU) dense + rerank took 31–127 s per question (search + rerank 28–124 s, Gemini 3–18 s), warm median ~60 s ≫ 20 s. Dense only: 3.3–6.3 s warm (search ~0.7 s). The README says so; all evaluation results are for the full pipeline (dev hit@5 0.844 vs 0.806 dense only) | Apply the rule (dense only); 4 vCPU (would roughly halve, still > 20 s, half the free hours); keep full and accept ~60 s | Rule fixed before measuring; a demo that answers in seconds matters more than +3.8 pts hit@5 |
| 2026-12-14 | M9 | **Reranking opt-in per question** (`{"rerank": true}` in `/ask`; default dense, ~5 s + Gemini; reranked ~45 s on 2 vCPU). Reranker loaded at startup (`RERANK=1`, peak 7.5 GB of 8 GiB). **Rerank top 10 checked on dev from the M5 cache**, rule fixed before looking: use 10 if hit@5 within 1 pt of 20 → hit@5 0.820 vs 0.844 (−2.4, 95% CI −4.2 to −0.8; hit@1 0.680 vs 0.690) → **keep top 20** | A reranker always on; B 4 vCPU; C top 10; D ONNX/int8 reranker; E opt-in per question | User chose E + C: fast default, the evaluated pipeline one switch away in `/docs`; C failed its rule |
| 2026-12-14 | M10 | **CD downloads the evaluated index from a private Cloud Storage bucket** (`gs://fruit-ripeness-hsi-thai-rag-index/section/`, the Mac/MPS-built `section` index, uploaded once by hand with `make upload-index`, after OK); the image is then built exactly as locally. Dedicated deploy SA `thai-rag-deployer` (bucket read, repo write, service deploy) and runtime SA `thai-rag-run` (secret accessor only; replaces the default compute SA); WIF provider widened to this repo; Artifact Registry keeps the 2 newest images; every push to `main` redeploys (docs too); smoke test calls only `/health` and `/openapi.json` (no Gemini calls). `eval_retrieval --gate` kept as a local check | A private bucket; B base image holding the index; C rebuild the index in CI on CPU (first chosen, with a dev hit@5 ≥ 0.80 gate); D CI only + manual deploy | User switched C → A: the live service uses the exact index all results were measured on (a CPU rebuild differs slightly); deploys ~5–10 min; ~$0.001/month storage. Law text stays private (bucket and image) |
| 2026-11-30 | — | Cap 2 h/day; ship moved to Sun 13 Dec; nothing cut; CP2 moved to Sat 5 Dec | Apply the pre-agreed CP2 cuts and keep 4 Dec | User's choice: keep full scope, extend the date |
| 2026-11-30 | — | `docs/learning-notes.md` kept local (gitignored); earlier versions stay in git history | Keep it public | User's choice |

---

## 13. Progress log

Claude Code adds 2–4 lines at the end of every session: date, milestone, what was done, decisions, what's next.

| Date | Milestone | Notes |
|---|---|---|
| 2026-11-03 | M0 | Scaffolded repo (uv, Py 3.12, src/thairag, Makefile, tests, .env loader); installed Ollama natively (Intel Homebrew in /usr/local compiled from source → switched to /opt/homebrew); pulled Typhoon2-8B; Gemini key in .env (first key was pasted in chat → rotated). `00_hello_llm.ipynb` runs both LLMs: Thai 14 vs English 12 tokens for one sentence (corrected 24 Nov, first logged as ~1.5×), both models hallucinate a non-existent CCC section. Glossary: 10 terms. |
| 2026-11-03 | M0 | Note: M0 spanned sessions 16 Oct → 3 Nov; ship date 5 Nov is no longer realistic — new dates to be agreed before M1. Next: M1 (data + evaluation splits, 🧠). |
| 2026-11-23 | — | Re-planned: max 4 h/day, ship Fri 4 Dec (schedule under Timebox, decision in §12). M1 start moved to Tue 24 Nov → every slot shifts +1 day (CP1 Fri 27, CP2 Mon 30), 1 buffer day left (Fri 4 Dec). Next: M1 — load WangchanX, check NitiBench corpus + license, 🧠 evaluation design. |
| 2026-11-24 | M1 | `data.py` (pinned versions), `01_explore.ipynb`, `splits.py`. **Corpus:** 36 laws, 5,127 sections, all 39,334 labels join by ID (the dataset's own `unique_key` would have missed 4% of test labels). **License:** both HF datasets MIT; NitiBench GitHub repo unlicensed → not redistributed. **Splits:** dev 500 (50 LLM), test 1,000 (300 LLM), 21 laws, no shared question or section (tested). |
| 2026-11-24 | M1 | Findings: median section 90 tokens, max 1,685; train has 72 rows without labels and 29% with several. Banking, Energy, Petroleum and Energy Conservation dev questions exist only in train's first 837 rows. Corrected three M0 claims (Thai token ratio, where 8,192 comes from, default system prompt). User confirmed: exposed Gemini key deleted, current key on the free tier. Next: M2 (embeddings by hand). |
| 2026-11-25 | M2 | `02_embeddings_by_hand.ipynb`: 10 dev questions × 200 sections; correct section first in 1/10 (split on spaces), 5/10 (pythainlp words), 10/10 (BGE-M3); a toy, not a result. Keyword misses come from longer sections, common words and different wording. For M3: section texts already start with the law name; 2 dev questions contain zero-width spaces. Added pythainlp; email removed from `pyproject.toml`. Next: M3 (chunking + index, 🧠). |
| 2026-11-25 | M3 | `chunk.py`, `tokenize_th.py`, `index.py`, `make index`. **Index:** `section` 5,127 chunks (27 MB on disk, 21.0 MB vectors), `split512` 5,203 chunks (28 MB); 56 sections → 132 parts. **Time:** 210 s to embed 5,259 distinct texts on MPS; two builds bit-identical. `make data` no longer needs GitHub's API once downloaded (it returned 504). 22 tests pass. Check questions answered; M3 closed. Next: M4 (retrievers + dev evaluation, 🧠; CP1 Fri 27). |
| 2026-11-26 | M4 | `retrieve.py`, `eval_retrieval.py`, `make eval-retrieval` (≈30 s once the index exists); 4 MLflow runs; tables in `reports/`. **Dev (500):** hit@5 / MRR@10: BM25 0.652 / 0.534, dense 0.806 / 0.684, dense split512 0.804 / 0.682, hybrid RRF 0.774 / 0.668. Dense beats BM25 in every subgroup (by 10–19 pts hit@5), including the 112 test-like questions (0.830 vs 0.732). Splitting long sections changes nothing (−0.2 pts, CI includes 0). |
| 2026-11-26 | M4 | Error analysis (10 dense misses): 3 confirmed label errors (answers quote today's content under old CCC section numbers, likely pre-1992 numbering), 1 doubtful, 2 cross-references, 3 similar/unnamed law, 1 vague → dev scores slightly pessimistic; labels not edited. Glossary +5 terms. **CP1 met a day early.** Pipeline candidate for M5: dense `section`. Next: M5 (reranker, 🧠). |
| 2026-11-30 | — | Re-planned for max 2 h/day: work 30 Nov–12 Dec, buffer and ship Sun 13 Dec, full scope (no cuts); CP2 moved to Sat 5 Dec. Learning notes now gitignored. Still needed by M7: Anthropic key for the judge. Next: M5 (reranker, 🧠). |
| 2026-11-30 | M5 | `rerank.py`, `eval_rerank.py`, `make eval-rerank` (≈70 min first run on MPS; scores cached in `data/cache/`); 3 MLflow runs (`m5-rerank-dev`). **Dev:** hit@5 / MRR@10: dense 0.806 / 0.684, rerank top 20 0.844 / 0.759, top 50 0.850 / 0.761; larger gain on the 112 test-like questions (+4.5 hit@5). Pipeline chosen: dense → rerank top 20 (§12); latency 2.8 s/question on the Mac. Judge key ready. 34 tests pass. Next: M6 (answers with citations, 🧠). |
| 2026-12-04 | M6 | `llm.py` (Typhoon + Gemini, 60 s timeout, fake for tests), `prompts.py` (v1–v6), `generate.py` (retrieve → rerank → top 3 → prompt → JSON → checked citations), `compare_prompts.py`, `make ask` (≈40 s incl. model loading). Prompt v6 chosen (§12). Found: Gemini free tier = 20 requests/day; 503/504s on 2–3 Dec. M7 brainstorm done early (§12). 50 tests pass. Next: M7 (judge on dev, hand check, test run; CP2 Sat 5 Dec). |
| 2026-12-04 | M7 | Judge works (Claude Haiku 5.5 via httpx; no temperature allowed, so repeatability will be measured; ~$0.0003 per answer, $0.10/$0.50 per M tokens). `eval_e2e.py`: setups none/bm25/best/golden, resumable cache, exact citation P/R, blind hand-check file, weighted kappa; prompt `nr1` for no retrieval. 58 tests pass. Dev run (50 × none/best, Typhoon) started. Next: dev table, repeatability (30), hand check (30), then the test run after OK; CP2 Sat 5 Dec. |
| 2026-12-08 | M7 | Test run started after OK. **Gemini (d), day 1:** 20/60 of the fixed subset answered + judged (stopped at the daily 429; 2 Gemini 504s retried later); early coverage 62.5 (95% CI 45–80), citation recall 0.70: too few to read. **Typhoon (a/b/c/e) on 300 test questions** running in the background under `caffeinate` (≈1,200 Haiku calls ≈ $0.36), resumable from cache; run in parallel with the hand check (if the judge needs a fix, test answers are re-judged, not regenerated). Hand check: 30 dev answers scored blind; rules: score the answer text only (citations measured exactly elsewhere), a wrong section number in the text counts as a contradiction; rows 7 and 8 still lack contradiction. Next: fill rows 7–8 → agreement; Gemini day 2 (Wed 9) and 3 (Thu 10); test table; failure analysis. |
| 2026-12-08 | M7 | **Judge–human agreement (30 dev):** coverage exact 0.60, weighted kappa 0.49 (95% CI 0.25–0.69), mean you 65 vs judge 52; contradiction exact 0.83, kappa 0.51. RAG gain you +30 vs judge +23. Cause: in 6 of 7 "you 100 / judge 50" rows the judge docks the answer for omitting the statute citation, which v6 puts in JSON (scored exactly elsewhere) and the judge never sees. Typhoon test run at 818/~1,200 (best 190/300, ~40 s/question), still running. **OPEN — ask the user at the start of next session:** (1) judge fix A keep / **B add "ignore citations" rule + re-judge saved dev+test answers (recommended)** / C = B + ~15 fresh hand-scored dev answers; (2) OK for ~1,300 Haiku re-judge calls ≈ $0.40? Then: check Typhoon run finished (resume with the same command if not), Gemini day 2. |
| 2026-12-09 | M7 | Judge j2 (§12): dev kappa 0.49 → 0.61. **Final test table (300, Typhoon, j2):** coverage none 27.2 (95% CI 23.7–30.5), BM25 50.8 (46.3–55.3), best 60.2 (56.0–64.2), golden 66.7 (63.2–70.2); contradiction 0.39 / 0.15 / 0.12 / 0.07; citation recall – / 0.63 / 0.76 / 0.96. Gemini day 2 → 43/60: on the same 43, Gemini 73.3 vs Typhoon 61.6 (+11.6, CI +1.2 to +22.1). Failure causes (best, 58 wrong of 300): 25 correct section cited, 16 retrieval miss, 13 wrong section cited, 4 said not found; 15 picked to read (`reports/m7_test_failures_to_read.csv`, gitignored). `failures` + `rejudge` commands; 60 tests pass. Re-planned: ship Mon 21 Dec (§12). Next (Fri 11): Gemini day 3, read the 15 failures together, M7 check questions → M7 done. |
| 2026-12-10 | M7 | **Gemini (d) complete, 60/60** (one 503 retried). Best RAG on the same 60 test questions, j2: coverage Gemini 77.5 vs Typhoon 62.5 (**+15.0**, paired 95% CI +5.8 to +23.3; better/tie/worse 21/35/4); contradiction 0.05 vs 0.12 (CI of the difference includes 0); citation recall 0.83 vs 0.77 (CI +0.00 to +0.15); says "not found" more often (0.08 vs 0.02). Same retrieved sections for both, so the gap comes from the LLM. The test run is finished. Next: read the 15 failures together, M7 check questions → M7 done. |
| 2026-12-11 | M7 | **M7 done.** Read 15 random wrong answers (of 58; best RAG, Typhoon): retrieval miss 5, misread law 4, wrong section used 3, doubtful reference 2, Thai language issue 1. In 10 of 15 the correct section had been retrieved. Patterns: rules with exceptions, long lists of bans, similar wording, vague questions, benchmark errors. Notes in `reports/m7_failure_analysis.md`, labels in `reports/m7_test_failure_labels.csv` (the user saw a suggested cause first, so labels are not independent). No scores changed. Gemini subset kept at 60 (no optional stopping). 60 tests pass. Next: Sat 12 off; Sun 13 M8 (API, guardrails, tracing). |
| 2026-12-13 | M8 | Part 1 (30 min). Added fastapi + uvicorn (listed in §3). `api/main.py`: `create_app(retriever, llm)` (fakes in tests, real pipeline loaded once at startup), `GET /health`, `POST /ask` → answer, found, citations (section ID, law + มาตรา label, 200-char snippet), model, prompt version, latency, disclaimer. Guardrails: blank or > 1,000-character question → 422; no valid citation → the not-found sentence; LLM failure → 503. `make serve` checked live with Typhoon (CCC s.1040 cited, 24 s incl. first call). 73 tests pass.  |
| 2026-12-13 | M8 | **M8 done (CP3 met a day early).** `tracing.py`: one JSON line per `/ask` request in `logs/traces.jsonl` (gitignored, `TRACE_PATH` to move it): timestamp, SHA-256 question hash (16 hex) + length, never the text; retrieved and cited IDs, found, checks, model, prompt version, latency, LLM time, token counts; 503s logged with the error type. Token counts now passed through `Answer`. 75 tests pass. Not yet checked live with tracing. Next: Tue 15 M9 🧠 (deployment brainstorm) + Dockerfile. |
| 2026-12-13 | M9 | Local part done, no cloud steps yet. Runtime deps split from an `eval` group (installed locally by default); torch listed directly so Linux uses the CPU build (no CUDA). `Dockerfile` (python:3.12-slim + uv, non-root, index baked in, 882 MB compressed, whitelist `.dockerignore`: no `.env`), `make docker-build` / `docker-run`. API: daily LLM cap (`DAILY_LLM_CAP`=15, Pacific-time day, resets on restart) and LLM failure → **retrieval only** (top 3 sections, `mode`/`fallback_reason`); per-client limit 5/min → 429; `/docs` warns about Gemini free-tier data use; traces to stdout in the image; citation labels cut at the มาตรา number. Models downloaded from HF at startup and their files deleted after each load. **Docker test (8 GiB, /tmp in RAM, no LLM calls):** peak memory 7.47 GB amd64 / 7.26 GB arm64, steady 6.0 GB; ready in ~90–100 s incl. download; retrieval + rerank on native arm64 CPU (8 cores) 11–17 s warm, 60 s first request → with Gemini likely above the 20 s rule on 2 vCPU: measure on Cloud Run, then apply the rule (dense only) or ask about 4 vCPU. 85 tests pass. Deploy notes: raise the startup probe timeout; check which X-Forwarded-For entry is the client. Next: deploy steps, each after OK (Artifact Registry repo, Gemini secret, Cloud Run service). |
| 2026-12-14 | M9 | **Deployed** (after OK): https://thai-legal-rag-581425276724.asia-southeast1.run.app/docs — Artifact Registry repo `thai-legal-rag` (private, only the live image kept, ~0.9 GB), Secret Manager enabled + secret `gemini-api-key` (read only by the Cloud Run service account), Cloud Run `thai-legal-rag` (8 GiB, 2 vCPU, min 0 / max 1, concurrency 1, public, startup probe up to 400 s). Startup ~1 min 45 s in the container. Full pipeline 31–127 s → §12 rule → default dense, rerank opt-in (§12); dev check of rerank top 10 (kept 20). Live: dense 3–6 s + Gemini, which varied 3–50 s today; 9 of 20 Gemini calls used in tests. Paid resources listed in `~/Projects/CLAUDE.md`. 87 tests pass. **Open:** true cold-start check (today’s deploys kept the instance warm), X-Forwarded-For entry for the rate limit. Next: M10 (start Claude with `--add-dir` for the fruit repo; IAM changes need OK). |
| 2026-12-14 | M10 | CI/CD set up (after OK, step by step): private bucket `gs://fruit-ripeness-hsi-thai-rag-index` holding the evaluated Mac index (`make upload-index`); SAs `thai-rag-run` (secret accessor on `gemini-api-key` only) and `thai-rag-deployer` (bucket objectViewer, AR writer on `thai-legal-rag`, `run.developer` on the service, serviceAccountUser on `thai-rag-run`, workloadIdentityUser for this repo only); WIF provider condition widened to both repos; AR cleanup policy keeps the 2 newest; GitHub variables `WIF_PROVIDER`, `DEPLOY_SA`, `RUN_SA`. Index option first chosen as C (rebuild in CI + dev gate), switched to A (§12); `eval_retrieval --gate` kept (Mac index 0.806). First push (922d963): CI 35 s, Deploy 6 min 13 s (index download 4 s, build + push ~2.5 min, deploy + startup ~3 min); revision 00004 runs as `thai-rag-run`. 88 tests pass. **Open (ask first):** remove the default compute SA's access to `gemini-api-key`. Next: exit test with the 0.1.1 push, then M11. |
