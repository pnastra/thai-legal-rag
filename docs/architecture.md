# Architecture

Status on 2 Dec 2026 (during M6). ✅ built, ⬜ planned. GitHub renders the diagrams below; in VS Code use a Mermaid preview extension.

## 1. Pipeline and models

```mermaid
flowchart TD
    subgraph ONCE["One time: make data / splits / index"]
        GH["NitiBench GitHub<br/>36 laws"] --> DATA["data.py ✅<br/>5,127 sections"]
        HF["WangchanX on Hugging Face<br/>questions + labels"] --> DATA
        DATA --> SPLITS["splits.py ✅<br/>dev 500 / test 1,000"]
        DATA --> CHUNK["chunk.py ✅<br/>one chunk per section"]
        CHUNK --> EMB["BGE-M3 bi-encoder<br/>(index.py ✅)"]
        EMB --> IDX[("data/index/section<br/>5,127 × 1,024 vectors")]
    end

    USER["Live use: a person types a question<br/>make ask Q=... ✅ · POST /ask ⬜ M8"] --> Q
    SPLITS -->|"evaluation: dev/test question text"| Q

    subgraph RETR["Per question: retrieval"]
        Q["Question (Thai)"] --> CLEAN["clean()<br/>tokenize_th.py ✅"]
        CLEAN --> QEMB["BGE-M3: question → 1,024 numbers"]
        QEMB --> SEARCH["NumPy brute-force cosine<br/>top 100 · ~0.01 s<br/>retrieve.py ✅"]
        IDX --> SEARCH
        SEARCH --> RR["bge-reranker-v2-m3 cross-encoder<br/>reorders top 20 · ~2.8 s<br/>rerank.py ✅"]
    end

    subgraph GEN["Per question: generation (M6 ⬜)"]
        RR -->|top 3 sections| PROMPT["prompts.py<br/>[1] [2] [3] + question<br/>templates v1 / v2 / v3"]
        PROMPT --> LLM["llm.py: one interface"]
        LLM --> TY["Typhoon2-8B<br/>Ollama, local, free"]
        LLM --> GE["Gemini 3.5 Flash<br/>hosted, free tier"]
        TY --> PARSE["generate.py<br/>JSON {answer, citations, found}<br/>[2] → section ID → law + มาตรา"]
        GE --> PARSE
    end

    PARSE --> E2E["eval_e2e.py ⬜ M7<br/>judge: Claude Haiku 5.5<br/>+ exact citation precision/recall"]
    PARSE --> API["api/main.py + tracing.py ⬜ M8<br/>FastAPI /ask"]
    API --> DEPLOY["Docker → Cloud Run ⬜ M9<br/>GitHub Actions ⬜ M10"]

    subgraph BASE["Baselines (M4 ✅): kept for comparison, not in the live pipeline"]
        BM25["BM25: pythainlp words + rank-bm25"]
        HYB["Hybrid RRF: BM25 + dense"]
    end
    BM25 -.->|"M7 test row (b): BM25 RAG"| E2E
    BASE -.->|"dev retrieval table"| README["README ⬜ M11"]
```

**Where questions come from:** in live use a person types them (`make ask` now, the API from M8); in evaluation they are the fixed dev/test questions, whose text `data.py` loads from WangchanX for the IDs in `data/splits/`.

**Baselines:** BM25 and hybrid were measured in M4 and lost to dense, so they are not in the live pipeline. They are kept (code, MLflow runs, `reports/`) because the comparison is the point: BM25 RAG is row (b) of the M7 test table, and the dev retrieval table goes in the README.

### Stack

| Layer | Tool | Status |
|---|---|---|
| Language and environment | Python 3.12, `uv`, ruff, pytest, Makefile | ✅ |
| Data | pandas, NumPy, Hugging Face `datasets` | ✅ |
| Thai text | pythainlp (`newmm` word tokeniser) | ✅ |
| Sparse retrieval | rank-bm25 | ✅ baseline only |
| Dense retrieval and reranking | sentence-transformers on PyTorch (MPS): BGE-M3, bge-reranker-v2-m3 | ✅ |
| Vector store | NumPy `.npy` file, brute-force search | ✅ |
| Experiment tracking | MLflow (`sqlite:///mlflow.db`) | ✅ |
| LLMs | Ollama with Typhoon2-8B (local); Gemini API (hosted demo) | ✅ set up, ⬜ wired in M6 |
| Judge | Anthropic API, Claude Haiku 5.5 | ✅ key, ⬜ M7 |
| Serving and deployment | FastAPI, Docker, Cloud Run, GitHub Actions | ⬜ M8–M10 |

## 2. Map of the Python files

An arrow A → B means B imports A.

```mermaid
flowchart LR
    config["config.py ✅<br/>loads .env"]
    data["data.py ✅<br/>benchmark + corpus"]
    splits["splits.py ✅<br/>dev/test IDs"]
    chunk["chunk.py ✅<br/>chunking"]
    index["index.py ✅<br/>embed, save/load vectors"]
    tok["tokenize_th.py ✅<br/>clean, words"]
    retrieve["retrieve.py ✅<br/>BM25, Dense, rrf"]
    rerank["rerank.py ✅<br/>Reranker, reorder"]
    evr["eval_retrieval.py ✅<br/>hit@k, MRR, bootstrap"]
    evrr["eval_rerank.py ✅<br/>top 20 vs top 50"]

    llm["llm.py ⬜ M6"]
    prompts["prompts.py ⬜ M6"]
    generate["generate.py ⬜ M6"]
    e2e["eval_e2e.py ⬜ M7"]
    api["api/main.py + tracing.py ⬜ M8"]

    data --> splits
    data --> index
    chunk --> index
    tok --> retrieve
    tok --> rerank
    data --> evr
    splits --> evr
    index --> evr
    retrieve --> evr
    evr --> evrr
    index --> evrr
    retrieve --> evrr
    rerank --> evrr

    config --> llm
    llm --> generate
    prompts --> generate
    retrieve --> generate
    rerank --> generate
    generate --> e2e
    llm --> e2e
    generate --> api

    classDef planned stroke-dasharray: 5 5
    class llm,prompts,generate,e2e,api planned
```

`tests/` holds one test file per module; tests use fakes, never real models or APIs (34 tests).
