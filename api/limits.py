"""In-memory limits that protect the free tiers. Fine for one Cloud Run instance (max 1); they reset on restart.

- DailyCap: at most N LLM calls per day, counted in US Pacific time because the Gemini free-tier quota resets
  at midnight Pacific. A restart resets the count, so the cap can be overshot after a cold start; Gemini's own
  limit (20/day) is the hard stop, and the API then falls back to retrieval only.
- RateLimiter: at most N requests per client per minute (sliding window).
"""

import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")


class DailyCap:
    def __init__(self, limit: int, today=lambda: datetime.now(PACIFIC).date()):
        self.limit, self.today = limit, today  # limit 0 = no cap
        self.day, self.used = None, 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Use one call if any are left today."""
        with self._lock:
            if self.day != self.today():
                self.day, self.used = self.today(), 0
            if self.limit and self.used >= self.limit:
                return False
            self.used += 1
            return True

    def remaining(self) -> int | None:
        with self._lock:
            if not self.limit:
                return None
            return self.limit if self.day != self.today() else max(self.limit - self.used, 0)


class RateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock  # 0 = off
        self.hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> float:
        """0 if the request may go ahead (and count it), else seconds to wait."""
        if not self.per_minute:
            return 0.0
        with self._lock:
            now, q = self.clock(), self.hits[key]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return 60 - (now - q[0])
            q.append(now)
            if len(self.hits) > 10_000:  # forget idle clients so memory stays bounded
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] >= 60]:
                    del self.hits[k]
            return 0.0


def client_key(forwarded_for: str | None, host: str | None) -> str:
    """Google's front end appends the caller's IP to X-Forwarded-For, after anything the client sent, so take
    the last entry (to verify on the deployed service). Best effort: the daily cap and max 1 instance are the
    real protection."""
    if forwarded_for:
        return forwarded_for.split(",")[-1].strip()
    return host or "unknown"
