.PHONY: upload-index data splits index eval-retrieval eval-rerank ask eval-e2e-dev serve docker-build docker-run lint test check

data:
	uv run python -m thairag.data

splits: data
	uv run python -m thairag.splits

index: data
	uv run python -m thairag.index

data/index/section/embeddings.npy:
	$(MAKE) index

eval-retrieval: data/index/section/embeddings.npy
	uv run python -m thairag.eval_retrieval

eval-rerank: data/index/section/embeddings.npy
	uv run python -m thairag.eval_rerank

LLM ?= typhoon
PROMPT ?= v6
ask: data/index/section/embeddings.npy
	uv run python -m thairag.generate "$(Q)" --llm $(LLM) --prompt $(PROMPT)

eval-e2e-dev: data/index/section/embeddings.npy
	uv run python -m thairag.eval_e2e run --split dev --setups none best --llm typhoon

serve: data/index/section/embeddings.npy
	LLM=$(LLM) uv run uvicorn api.main:create_app --factory --port 8000

IMAGE ?= thai-legal-rag:local
docker-build: data/index/section/embeddings.npy
	docker build --platform linux/amd64 --provenance=false -t $(IMAGE) .

# local test with Cloud Run-like limits: 8 GiB memory, model files in RAM (tmpfs), key read from .env
# one-off, by hand: the index CD deploys (private bucket; see .github/workflows/deploy.yml)
INDEX_URI ?= gs://fruit-ripeness-hsi-thai-rag-index/section
upload-index: data/index/section/embeddings.npy
	gcloud storage rsync data/index/section $(INDEX_URI)

docker-run:
	docker run --rm -p 8080:8080 --memory 8g --tmpfs /tmp:rw,size=6g,uid=1000 \
		-e GEMINI_API_KEY=$$(grep '^GEMINI_API_KEY=' .env | cut -d= -f2-) $(IMAGE)

lint:
	uv run ruff check .

test:
	uv run pytest -q

check: lint test
