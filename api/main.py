"""FastAPI service: GET /health, POST /ask -> Thai answer with checked citations.

Run: make serve (loads BGE-M3, the reranker and the LLM once at startup), then open http://127.0.0.1:8000/docs

Settings (environment variables): LLM (typhoon | gemini), DAILY_LLM_CAP (LLM calls per day, 0 = no cap),
RATE_LIMIT_PER_MIN (requests per client per minute, 0 = off), RERANK (0 = do not load the reranker), TRACE_PATH.
"""

import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from api.limits import DailyCap, RateLimiter, client_key
from thairag.generate import DEFAULT_PROMPT, answer_question
from thairag.prompts import NOT_FOUND
from thairag.tracing import log_trace, trace_path

MAX_QUESTION_CHARS = 1000  # longest benchmark question is ~870 characters
SNIPPET_CHARS = 200
DISCLAIMER = "ข้อมูลทางกฎหมายเพื่อการศึกษา ไม่ใช่คำแนะนำทางกฎหมาย (Legal information, not legal advice.)"
RETRIEVAL_ONLY = ("ขณะนี้ระบบสร้างคำตอบไม่ได้ ด้านล่างคือมาตราที่เกี่ยวข้องที่สุด "
                  "(No written answer right now; these are the most relevant sections.)")
GEMINI_NOTE = ("Questions are sent to Google Gemini on its free tier, where Google may use them to improve "
               "its products. Do not enter personal data.")


class AskRequest(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS, examples=["ผู้เยาว์ทำพินัยกรรมได้เมื่ออายุเท่าใด"])
    rerank: bool = Field(False, description="Reorder the top 20 with the cross-encoder, as in the evaluation "
                         "(dev hit@5 0.844 vs 0.806). Slow on this CPU-only server: about 30-130 s instead of ~5 s.")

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
    mode: Literal["answer", "retrieval_only"]  # retrieval_only: no LLM answer, citations = top retrieved sections
    fallback_reason: Literal["daily_cap", "llm_error"] | None = None
    retrieval: str  # "dense" or "dense+rerank20"
    citations: list[Citation]
    model: str
    prompt_version: str
    latency_s: float  # whole request: retrieval + rerank + LLM
    disclaimer: str = DISCLAIMER


# "<law name> มาตรา 35 ทวิ" at the start of a section; many sections continue on the same line
LABEL = re.compile(r"^(.*?มาตรา\s*\d+(?:/\d+)?(?:\s+(?:ทวิ|ตรี|จัตวา|เบญจ|ฉ|สัตต|อัฏฐ|นว|ทศ)(?=\s|$))?)")


def make_citation(section_id: str, text: str) -> Citation:
    text = text.strip()
    m = LABEL.match(text)
    if m:  # law name + มาตรา, the rest is the section's content
        label, body = m.group(1), text[m.end():]
    else:  # e.g. stamp duty items: the first line is the label
        label, _, body = text.partition("\n")
    body = " ".join(body.split()) or label
    snippet = body[:SNIPPET_CHARS] + ("…" if len(body) > SNIPPET_CHARS else "")
    return Citation(section_id=section_id, label=label.strip(), snippet=snippet)


def _env_int(name: str) -> int:
    return int(os.environ.get(name) or 0)


def create_app(retriever=None, llm=None, trace_file: Path | None = None, daily_cap: DailyCap | None = None,
               rate_limiter: RateLimiter | None = None) -> FastAPI:
    """Pass a retriever and an LLM (tests use fakes); leave them out to load the real pipeline at startup."""
    trace_file = trace_file or trace_path()
    daily_cap = daily_cap or DailyCap(_env_int("DAILY_LLM_CAP"))
    rate_limiter = rate_limiter or RateLimiter(_env_int("RATE_LIMIT_PER_MIN"))
    llm_name = getattr(llm, "name", None) or os.environ.get("LLM", "typhoon")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.retriever is None:
            from thairag.generate import Retriever

            app.state.retriever = Retriever(rerank=os.environ.get("RERANK", "1") != "0")
        if app.state.llm is None:
            from thairag.llm import get_llm

            app.state.llm = get_llm(os.environ.get("LLM", "typhoon"))
        yield

    description = "Answers Thai financial/commercial law questions with citations. " + DISCLAIMER
    if "gemini" in llm_name:
        description += " " + GEMINI_NOTE
    app = FastAPI(title="Thai legal RAG", version="0.1.0", lifespan=lifespan, description=description)
    app.state.retriever, app.state.llm = retriever, llm

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "model": getattr(request.app.state.llm, "name", None),
                "retrieval": getattr(request.app.state.retriever, "pipeline", None),
                "llm_calls_left_today": daily_cap.remaining()}

    @app.post("/ask")
    def ask(req: AskRequest, request: Request) -> AskResponse:
        wait = rate_limiter.check(client_key(request.headers.get("x-forwarded-for"),
                                             request.client.host if request.client else None))
        if wait:
            raise HTTPException(status_code=429, detail="Too many questions; try again in a minute.",
                                headers={"Retry-After": str(int(wait) + 1)})
        t = time.perf_counter()
        state = request.app.state
        can_rerank = "rerank" in (getattr(state.retriever, "pipeline", "") or "")
        if req.rerank and not can_rerank:
            raise HTTPException(status_code=400, detail="This server runs without the reranker; send rerank=false.")
        sections = state.retriever.search(req.question, rerank=req.rerank)
        used = state.retriever.pipeline if req.rerank else "dense"
        ids, texts = [s for s, _ in sections], dict(sections)
        model = getattr(state.llm, "name", "")
        trace = {"retrieved_ids": ids, "prompt_version": DEFAULT_PROMPT, "model": model, "retrieval": used}

        def retrieval_only(reason: str, error: str | None = None) -> AskResponse:
            latency = round(time.perf_counter() - t, 3)
            log_trace(trace_file, req.question, status=200, mode="retrieval_only", fallback_reason=reason,
                      error=error, cited_ids=[], found=False, latency_s=latency, **trace)
            return AskResponse(question=req.question, answer=RETRIEVAL_ONLY, found=False, mode="retrieval_only",
                               fallback_reason=reason, retrieval=used,
                               citations=[make_citation(s, texts[s]) for s in ids],
                               model=model, prompt_version=DEFAULT_PROMPT, latency_s=latency)

        if not daily_cap.take():
            return retrieval_only("daily_cap")
        try:
            ans = answer_question(req.question, sections, state.llm, DEFAULT_PROMPT)
        except Exception as e:  # noqa: BLE001 -- any LLM failure (down, timeout, quota) falls back to the sections
            return retrieval_only("llm_error", type(e).__name__)
        # guardrail: no answer without at least one checked citation; anything else becomes "not found"
        found = ans.found and bool(ans.cited_ids) and ans.answer not in ("", NOT_FOUND)
        latency = round(time.perf_counter() - t, 3)
        log_trace(trace_file, req.question, status=200, mode="answer", cited_ids=ans.cited_ids if found else [],
                  found=found, problems=ans.problems, latency_s=latency, llm_s=round(ans.seconds, 3),
                  tokens_in=ans.tokens_in, tokens_out=ans.tokens_out, **trace | {"model": ans.model})
        return AskResponse(
            question=req.question,
            answer=ans.answer if found else NOT_FOUND,
            found=found,
            mode="answer",
            retrieval=used,
            citations=[make_citation(s, texts[s]) for s in ans.cited_ids] if found else [],
            model=ans.model,
            prompt_version=ans.prompt_version,
            latency_s=latency,
        )

    return app
