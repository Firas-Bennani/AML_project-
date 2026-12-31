"""AI service: scores transactions, drafts factual notes, investigates alerts."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from detector.draft import build
from detector.model import Detector
from detector.schemas import CaseRequest, DraftResponse, ScoreRequest, ScoreResponse
from investigator import telemetry
from investigator.case import Case
from investigator.graph import investigate
from investigator.llm import Settings, models
from investigator.prompts import VERSION

logging.basicConfig(level=os.getenv("AI_LOG_LEVEL", "INFO"))
MODELS = Path(os.getenv("AI_MODEL_DIR", Path(__file__).parent / "models"))
_state: dict[str, Detector] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    override = os.getenv("AI_RISK_THRESHOLD")
    _state["detector"] = Detector(MODELS, float(override) if override else None)
    logging.info("model v%s ready, threshold %.4f", _state["detector"].version, _state["detector"].threshold)
    if telemetry.setup():
        logging.info("traces are exported with OpenTelemetry")
    yield


app = FastAPI(title="AML AI service", version="2.0.0", lifespan=lifespan)


def _run(req: ScoreRequest):
    try:
        return _state["detector"].score(req)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/healthz")
def healthz() -> dict:
    d = _state["detector"]
    return {"status": "ok", "model_version": d.version, "threshold": d.threshold}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    return _run(req)[0]


@app.post("/draft", response_model=DraftResponse)
def draft(req: ScoreRequest) -> DraftResponse:
    """Facts are recomputed here, never taken from the caller."""
    s, facts = _run(req)
    return build(req, s, facts)


@app.get("/agent")
def agent() -> dict:
    """Which model investigates. llm = false: a fixed script, no model is connected."""
    s = Settings.from_env()
    investigator, verifier = models(s)
    return {"llm": bool(s.model), "model": investigator.name, "verifier_model": verifier.name, "prompt_version": VERSION}


@app.post("/investigate")
def investigate_alert(req: CaseRequest) -> StreamingResponse:
    """One JSON object per line: each step as it happens, then the result or an error."""
    try:
        case = Case(req, _state["detector"])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    settings = Settings.from_env()
    investigator, verifier = models(settings)

    def lines():
        try:
            for event in investigate(case, investigator, verifier, settings):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception:
            logging.exception("investigation failed")
            yield json.dumps({"event": "error", "error": "unexpected error, see the AI service logs"}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")
