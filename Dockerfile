# Thai legal RAG API for Cloud Run (CPU). Build on Apple silicon with: make docker-build
# Models are NOT in the image: BGE-M3 and the reranker are downloaded from Hugging Face at startup
# (pinned revisions), one at a time, and their files deleted once loaded (Cloud Run's disk is in memory).
# Reranker loaded but off by default: on Cloud Run's 2 vCPU it took 28-124 s per question, over the 20 s rule
# fixed before measuring (PLAN.md §12). Callers opt in per question with {"rerank": true}. RERANK=0 skips loading it.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# 1) dependencies only (cached layer): runtime group, CPU-only torch on Linux (see pyproject.toml)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project

# 2) the code and the 21 MB index (law text from NitiBench: keep the image registry private)
COPY LICENSE ./
COPY src ./src
COPY api ./api
COPY data/index/section ./data/index/section
RUN uv sync --frozen --no-default-groups

RUN useradd --create-home --uid 1000 app
USER app

ENV PATH=/app/.venv/bin:$PATH \
    HF_HOME=/tmp/hf \
    DELETE_MODEL_FILES=1 \
    LLM=gemini \
    RERANK=1 \
    DAILY_LLM_CAP=15 \
    RATE_LIMIT_PER_MIN=5 \
    TRACE_PATH=/dev/stdout \
    PORT=8080
# GEMINI_API_KEY comes from a Cloud Run secret at run time, never from the image.

CMD ["sh", "-c", "exec uvicorn api.main:create_app --factory --host 0.0.0.0 --port ${PORT}"]
