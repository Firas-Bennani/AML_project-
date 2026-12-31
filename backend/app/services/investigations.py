"""Runs the AI agent in the background and stores every step as it arrives.

The agent only reads. It never changes an alert: that stays an analyst's act.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator
from datetime import datetime

import httpx
from sqlalchemy.orm import Session

from app.audit import log_action
from app.database import SessionLocal
from app.models.alert import Alert
from app.models.investigation import Investigation, InvestigationStatus
from app.schemas.ai import CaseRequest
from app.services import ai_client
from app.services.casefile import build

logger = logging.getLogger("backend.investigations")
MAX_RUNNING = int(os.getenv("BACKEND_MAX_INVESTIGATIONS", "2"))
# Longest silence between two steps: a local model on a laptop can think for minutes.
STEP_TIMEOUT = float(os.getenv("BACKEND_AGENT_STEP_TIMEOUT_SECONDS", "2400"))
_tasks: set[asyncio.Task] = set()       # keeps a reference, or the tasks could be garbage collected


class Busy(Exception):
    pass


async def _events(req: CaseRequest) -> AsyncIterator[dict]:
    timeout = httpx.Timeout(10, read=STEP_TIMEOUT)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", ai_client.BASE_URL + "/investigate", json=req.model_dump(mode="json")) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.strip():
                    yield json.loads(line)


def start(db: Session, alert: Alert, user_id: str) -> Investigation:
    running = db.query(Investigation).filter(Investigation.status == InvestigationStatus.RUNNING)
    if running.filter(Investigation.alert_id == alert.id).first():
        raise Busy("An investigation of this alert is already running")
    if running.count() >= MAX_RUNNING:
        raise Busy(f"{MAX_RUNNING} investigations are already running: try again when one is finished")
    row = Investigation(id=str(uuid.uuid4()), alert_id=alert.id, started_by=user_id, steps=[])
    db.add(row)
    db.commit()
    log_action(db, "START_INVESTIGATION", user_id, "ALERT", alert.id, f"Investigation {row.id}")
    task = asyncio.get_running_loop().create_task(run(row.id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return row


async def run(investigation_id: str) -> None:
    db = SessionLocal()
    try:
        row = db.get(Investigation, investigation_id)
        alert = db.get(Alert, row.alert_id)
        error = "the AI service stopped before the end"
        try:
            async for event in _events(build(db, alert.transaction)):
                if event["event"] == "step":
                    row.steps = [*row.steps, {k: v for k, v in event.items() if k != "event"}]
                    db.commit()
                elif event["event"] == "result":
                    row.result, row.model, error = {k: v for k, v in event.items() if k != "event"}, event["model"], None
                else:
                    error = event["error"]
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("investigation %s: %s", investigation_id, exc)
            error = "the AI service cannot be reached or gave an unreadable answer"
        except Exception:
            logger.exception("investigation %s failed", investigation_id)
            db.rollback()
            error = "unexpected error, see the backend logs"
        row.status = InvestigationStatus.FAILED if error else InvestigationStatus.DONE
        row.error, row.finished_at = error, datetime.now()
        db.commit()
        details = f"Investigation {row.id}: " + (f"failed, {error}" if error else
                                                 f"{row.result['recommendation']} proposed by {row.model}, "
                                                 f"{len(row.result['claims'])} verified claims, prompt {row.result['prompt_version']}")
        log_action(db, "FAIL_INVESTIGATION" if error else "FINISH_INVESTIGATION", row.started_by, "ALERT", row.alert_id, details)
    finally:
        db.close()


def close_interrupted() -> None:
    """After a restart nothing is running any more."""
    db = SessionLocal()
    try:
        for row in db.query(Investigation).filter(Investigation.status == InvestigationStatus.RUNNING):
            row.status, row.error, row.finished_at = InvestigationStatus.FAILED, "interrupted by a restart", datetime.now()
        db.commit()
    finally:
        db.close()
