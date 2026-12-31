"""Background job: finish what is waiting (transactions to score, notes to draft)."""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta

from apscheduler.schedulers.background import BackgroundScheduler

from app.database import SessionLocal
from app.models.alert import Alert
from app.models.transaction import Transaction, TransactionStatus
from app.services.ai_client import AIServiceUnavailable
from app.services.scoring import build_request, process, write_draft

logger = logging.getLogger("backend.jobs.rescore")
INTERVAL_SECONDS = int(os.getenv("BACKEND_RESCORE_INTERVAL_SECONDS", "30"))
BATCH = 200
_scheduler: BackgroundScheduler | None = None


async def run_once() -> int:
    """Returns how many items were completed."""
    done = 0
    db = SessionLocal()
    try:
        waiting = (db.query(Transaction).filter(Transaction.status == TransactionStatus.PENDING)
                   .order_by(Transaction.created_at).limit(BATCH).all())
        undrafted = db.query(Alert).filter(Alert.sar_en.is_(None)).limit(BATCH).all()
        for item in [*waiting, *undrafted]:
            try:
                if isinstance(item, Transaction):
                    await process(db, item)
                elif item.transaction is not None:
                    await write_draft(db, item, build_request(db, item.transaction))
                done += 1
            except AIServiceUnavailable as exc:
                logger.warning("AI service unavailable, retrying in %ss: %s", INTERVAL_SECONDS, exc)
                break
            except Exception:
                db.rollback()
                logger.exception("could not process %s", item.id)
    finally:
        db.close()
    if done:
        logger.info("%d item(s) completed", done)
    return done


def start_scheduler() -> None:
    global _scheduler
    if _scheduler is None:
        _scheduler = BackgroundScheduler(daemon=True)
        _scheduler.add_job(lambda: asyncio.run(run_once()), "interval", seconds=INTERVAL_SECONDS,
                           id="rescore", max_instances=1, coalesce=True,
                           next_run_time=datetime.now() + timedelta(seconds=2))
        _scheduler.start()


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None
