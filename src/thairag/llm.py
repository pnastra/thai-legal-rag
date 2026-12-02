"""One interface for the answering LLMs: Typhoon (local, Ollama) and Gemini (hosted).

Every model takes a prompt and returns a Reply; callers never touch the provider SDKs.
Temperature 0 everywhere, so the same prompt gives a repeatable answer (not necessarily a right one).
"""

import os
import time
from dataclasses import dataclass
from typing import Protocol

from thairag.config import load_env

OLLAMA_MODEL = "scb10x/llama3.1-typhoon2-8b-instruct"
GEMINI_MODEL = "gemini-3.5-flash"
NUM_CTX = 8192  # Typhoon's context window in Ollama; set explicitly so long prompts are never cut silently
TIMEOUT_S = 60  # a hosted call that takes longer is treated as failed


@dataclass
class Reply:
    text: str
    model: str
    seconds: float
    tokens_in: int | None = None
    tokens_out: int | None = None


class LLM(Protocol):
    name: str

    def complete(self, prompt: str, json: bool = True) -> Reply: ...


class Ollama:
    def __init__(self, model: str | None = None):
        load_env()
        self.name = model or os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL)

    def complete(self, prompt: str, json: bool = True) -> Reply:
        import ollama

        t = time.perf_counter()
        r = ollama.chat(
            model=self.name,
            messages=[{"role": "user", "content": prompt}],
            format="json" if json else None,
            options={"temperature": 0, "num_ctx": NUM_CTX},
        )
        if r.prompt_eval_count and r.prompt_eval_count >= NUM_CTX:
            raise ValueError(f"prompt filled the {NUM_CTX}-token window; it may have been cut")
        return Reply(r.message.content, self.name, time.perf_counter() - t, r.prompt_eval_count, r.eval_count)


class Gemini:
    def __init__(self, model: str | None = None, timeout_s: int = TIMEOUT_S):
        from google import genai
        from google.genai import types

        load_env()
        self.name = model or os.environ.get("GEMINI_MODEL", GEMINI_MODEL)
        self.types = types
        # keep the client on self: a client with no reference is closed by Python before the request is sent
        self.client = genai.Client(http_options=types.HttpOptions(timeout=timeout_s * 1000))

    def complete(self, prompt: str, json: bool = True) -> Reply:
        t = time.perf_counter()
        config = self.types.GenerateContentConfig(
            temperature=0, response_mime_type="application/json" if json else "text/plain"
        )
        r = self.client.models.generate_content(model=self.name, contents=prompt, config=config)
        u = r.usage_metadata
        return Reply(
            r.text or "",
            self.name,
            time.perf_counter() - t,
            getattr(u, "prompt_token_count", None),
            getattr(u, "candidates_token_count", None),
        )


class FakeLLM:
    """For tests: returns canned replies in order and records the prompts it was sent."""

    def __init__(self, replies: list[str], name: str = "fake"):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.name = name

    def complete(self, prompt: str, json: bool = True) -> Reply:
        self.prompts.append(prompt)
        return Reply(self.replies.pop(0), self.name, 0.0)


def get_llm(name: str) -> LLM:
    return {"typhoon": Ollama, "gemini": Gemini}[name]()
