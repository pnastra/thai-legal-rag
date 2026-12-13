"""FastAPI service: GET /health, POST /ask -> Thai answer with checked citations.

Run: make serve (loads BGE-M3, the reranker and the LLM once at startup), then open http://127.0.0.1:8000/docs
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from thairag.generate import DEFAULT_PROMPT, answer_question
from thairag.prompts import NOT_FOUND
from thairag.tracing import log_trace, trace_path

MAX_QUESTION_CHARS = 1000  # longest benchmark question is ~870 characters
SNIPPET_CHARS = 200
DISCLAIMER = "ข้อมูลทางกฎหมายเพื่อการศึกษา ไม่ใช่คำแนะนำทางกฎหมาย (Legal information, not legal advice.)"


class AskRequest(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS, examples=["ผู้เยาว์ทำพินัยกรรมได้เมื่ออายุเท่าใด"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question is empty")
        return v


class Citation(BaseModel):
    section_id: str
    label: str  # law name + มาตรา, e.g. "ประมวลกฎหมายแพ่งและพาณิชย์ มาตรา 1040"
    snippet: str  # start of the section text


class AskResponse(BaseModel):
    question: str
    answer: str
    found: bool
    citations: list[Citation]
    model: str
    prompt_version: str
    latency_s: float  # whole request: retrieval + rerank + LLM
    disclaimer: str = DISCLAIMER


def make_citation(section_id: str, text: str) -> Citation:
    first, _, rest = text.strip().partition("\n")
    body = (rest or first).strip()
    snippet = body[:SNIPPET_CHARS] + ("…" if len(body) > SNIPPET_CHARS else "")
    return Citation(section_id=section_id, label=first.strip(), snippet=snippet)


def create_app(retriever=None, llm=None, trace_file: Path | None = None) -> FastAPI:
    """Pass a retriever and an LLM (tests use fakes); leave them out to load the real pipeline at startup."""
    trace_file = trace_file or trace_path()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.retriever is None:
            from thairag.generate import Retriever

            app.state.retriever = Retriever()
        if app.state.llm is None:
            from thairag.llm import get_llm

            app.state.llm = get_llm(os.environ.get("LLM", "typhoon"))
        yield

    app = FastAPI(title="Thai legal RAG", version="0.1.0", lifespan=lifespan,
                  description="Answers Thai financial/commercial law questions with citations. " + DISCLAIMER)
    app.state.retriever, app.state.llm = retriever, llm

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "model": getattr(request.app.state.llm, "name", None)}

    @app.post("/ask")
    def ask(req: AskRequest, request: Request) -> AskResponse:
        t = time.perf_counter()
        state = request.app.state
        sections = state.retriever.search(req.question)
        ids = [s for s, _ in sections]
        try:
            ans = answer_question(req.question, sections, state.llm, DEFAULT_PROMPT)
        except Exception as e:  # LLM down, timeout, quota: say so instead of a bare 500
            log_trace(trace_file, req.question, status=503, error=type(e).__name__, retrieved_ids=ids,
                      model=getattr(state.llm, "name", None), prompt_version=DEFAULT_PROMPT,
                      latency_s=round(time.perf_counter() - t, 3))
            raise HTTPException(status_code=503, detail=f"LLM unavailable: {type(e).__name__}") from e
        texts = dict(sections)
        # guardrail: no answer without at least one checked citation; anything else becomes "not found"
        found = ans.found and bool(ans.cited_ids) and ans.answer not in ("", NOT_FOUND)
        latency = round(time.perf_counter() - t, 3)
        log_trace(trace_file, req.question, status=200, retrieved_ids=ids, cited_ids=ans.cited_ids if found else [],
                  found=found, problems=ans.problems, model=ans.model, prompt_version=ans.prompt_version,
                  latency_s=latency, llm_s=round(ans.seconds, 3), tokens_in=ans.tokens_in, tokens_out=ans.tokens_out)
        return AskResponse(
            question=req.question,
            answer=ans.answer if found else NOT_FOUND,
            found=found,
            citations=[make_citation(s, texts[s]) for s in ans.cited_ids] if found else [],
            model=ans.model,
            prompt_version=ans.prompt_version,
            latency_s=latency,
        )

    return app
