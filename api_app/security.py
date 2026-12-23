"""Access codes and rate limiting for the public demo.

Each prediction costs a call to the Groq API, so the prediction endpoint is
protected by:

* optional access codes (``DENTALVISION_ACCESS_CODES``), sent in the
  ``X-Access-Code`` header;
* a per-client limit per minute and per day;
* a global daily cap across all clients, which bounds Groq usage even if
  someone rotates IP addresses.

Counters live in memory, which is right for a single-instance demo. Run more
than one instance and each keeps its own counters.
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from api_app.config import settings
from fastapi import Header, HTTPException, Request
from starlette import status


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, global_per_day: int):
        self.per_minute = per_minute
        self.per_day = per_day
        self.global_per_day = global_per_day
        self._client_hits: dict[str, deque[float]] = defaultdict(deque)
        self._global_hits: deque[float] = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(hits: deque[float], window: float, now: float) -> None:
        while hits and now - hits[0] >= window:
            hits.popleft()

    def check(self, client_id: str, now: float | None = None) -> None:
        """Record a hit or raise HTTP 429 with a Retry-After header."""
        now = time.time() if now is None else now
        with self._lock:
            hits = self._client_hits[client_id]
            self._trim(hits, 86400, now)
            self._trim(self._global_hits, 86400, now)

            if self.global_per_day > 0 and len(self._global_hits) >= self.global_per_day:
                retry = int(86400 - (now - self._global_hits[0])) + 1
                raise _too_many(
                    "The demo has reached its daily usage limit. Please try again tomorrow.",
                    retry,
                )
            if self.per_day > 0 and len(hits) >= self.per_day:
                retry = int(86400 - (now - hits[0])) + 1
                raise _too_many("Daily upload limit reached. Please try again tomorrow.", retry)
            recent = [t for t in hits if now - t < 60]
            if self.per_minute > 0 and len(recent) >= self.per_minute:
                retry = int(60 - (now - recent[0])) + 1
                raise _too_many(
                    f"Too many requests. Please wait {retry} seconds and try again.", retry
                )

            hits.append(now)
            self._global_hits.append(now)
            if len(self._client_hits) > 10000:  # drop idle clients so memory stays bounded
                for key in [k for k, v in self._client_hits.items() if not v]:
                    del self._client_hits[key]

    def reset(self) -> None:
        with self._lock:
            self._client_hits.clear()
            self._global_hits.clear()


def _too_many(message: str, retry_after: int) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=message,
        headers={"Retry-After": str(max(retry_after, 1))},
    )


rate_limiter = RateLimiter(
    per_minute=settings.rate_limit_per_minute,
    per_day=settings.rate_limit_per_day,
    global_per_day=settings.global_daily_limit,
)


def client_id(request: Request) -> str:
    # With TRUST_PROXY_HEADERS=1 uvicorn sets request.client from X-Forwarded-For.
    return request.client.host if request.client else "unknown"


def is_valid_access_code(code: str | None) -> bool:
    if not code:
        return False
    return any(hmac.compare_digest(code.strip(), valid) for valid in settings.access_codes)


def require_access_code(
    x_access_code: str | None = Header(default=None, description="Demo access code."),
) -> None:
    if settings.auth_required and not is_valid_access_code(x_access_code):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid access code is required. Enter the code you were given.",
        )


def enforce_rate_limit(request: Request) -> None:
    rate_limiter.check(client_id(request))
