"""HTTP client of the AI service, with retries on network errors and 5xx."""
from __future__ import annotations

import os

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.schemas.ai import DraftResponse, ScoreRequest, ScoreResponse

BASE_URL = os.getenv("BACKEND_AI_BASE_URL", "http://localhost:8001")
TIMEOUT = float(os.getenv("BACKEND_AI_TIMEOUT_SECONDS", "10"))


class AIServiceUnavailable(Exception):
    """No answer after retries. The caller keeps the transaction PENDING."""


class _ServerError(Exception):
    pass


async def _post(path: str, req: ScoreRequest) -> dict:
    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.3, max=2), reraise=True,
            retry=retry_if_exception_type((httpx.TransportError, _ServerError)),
        ):
            with attempt:
                async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                    r = await client.post(BASE_URL + path, json=req.model_dump(mode="json"))
                if r.status_code >= 500:
                    raise _ServerError(f"{path}: HTTP {r.status_code}")
                r.raise_for_status()      # a 4xx is our bug: surface it, do not retry
                return r.json()
    except (httpx.TransportError, _ServerError) as exc:
        raise AIServiceUnavailable(str(exc) or type(exc).__name__) from exc


async def score(req: ScoreRequest) -> ScoreResponse:
    return ScoreResponse(**await _post("/score", req))


async def draft(req: ScoreRequest) -> DraftResponse:
    return DraftResponse(**await _post("/draft", req))
