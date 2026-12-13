"""One JSON line per API request: what was retrieved, which model and prompt, how long, how many tokens.

Privacy: the question text is never written, only a SHA-256 hash (to spot repeats) and its length.
A plain hash of a short, common question can be guessed by trying candidates, so the log is still kept private.
"""

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_PATH = Path("logs/traces.jsonl")  # gitignored
_lock = threading.Lock()  # FastAPI runs requests in threads; keep lines whole


def question_hash(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def trace_path() -> Path:
    return Path(os.environ.get("TRACE_PATH", DEFAULT_PATH))


def log_trace(path: Path, question: str, **fields) -> dict:
    record = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
              "question_hash": question_hash(question), "question_chars": len(question)} | fields
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
