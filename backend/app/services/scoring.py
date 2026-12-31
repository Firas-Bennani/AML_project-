"""The one path a transaction follows: score -> alert -> draft case note.

Used by POST /transactions and by the background job. If the AI service is
down the transaction stays PENDING and the job retries: the platform never
replaces a missing score with a made-up one.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app.audit import log_action
from app.models.alert import Alert, SARStatus
from app.models.transaction import Transaction, TransactionStatus
from app.schemas.ai import ScoreRequest, Tx
from app.services import ai_client

logger = logging.getLogger("backend.scoring")

# Same limits as ai/detector/features.py (checked by tests/test_contract.py).
WINDOW_DAYS = 90
MAX_HISTORY = 200


def wire(t: Transaction) -> Tx:
    return Tx(id=t.id, timestamp=t.created_at, sender_account=t.sender_account,
              receiver_account=t.receiver_account, amount=t.amount, currency=t.currency,
              received_currency=t.received_currency, payment_method=t.payment_method,
              sender_country=t.sender_country, receiver_country=t.receiver_country, reference=t.reference)


def build_request(db: Session, tx: Transaction) -> ScoreRequest:
    """The transaction plus what both accounts sent and received before it."""
    past = {}
    since = tx.created_at - timedelta(days=WINDOW_DAYS)
    for account in {tx.sender_account, tx.receiver_account}:
        for side in (Transaction.sender_account, Transaction.receiver_account):
            rows = (db.query(Transaction)
                    .filter(side == account, Transaction.created_at >= since,
                            Transaction.created_at <= tx.created_at, Transaction.id != tx.id)
                    .order_by(Transaction.created_at.desc()).limit(MAX_HISTORY))
            past.update({r.id: r for r in rows})
    history = sorted(past.values(), key=lambda r: r.created_at)
    return ScoreRequest(transaction=wire(tx), history=[wire(h) for h in history])


async def process(db: Session, tx: Transaction, user_id: str | None = None) -> Alert | None:
    """Score `tx`. Opens an alert when the model flags it. Raises AIServiceUnavailable."""
    req = build_request(db, tx)
    s = await ai_client.score(req)
    tx.risk_score = s.risk_score
    tx.smurfing_score = s.typologies["smurfing"]
    tx.structuring_score = s.typologies["structuring"]
    tx.layering_score = s.typologies["layering"]
    tx.risk_reasons = [r.model_dump() for r in s.reasons]
    tx.rule_hits = s.rule_hits
    tx.model_version = s.model_version
    tx.status = TransactionStatus.FLAGGED if s.flagged else TransactionStatus.SCORED
    db.commit()
    if not s.flagged:
        return None

    alert = db.query(Alert).filter(Alert.transaction_id == tx.id).first()
    if alert is None:
        kind = max(s.typologies, key=s.typologies.get)
        alert = Alert(id=str(uuid.uuid4()), transaction_id=tx.id, risk_score=s.risk_score,
                      sar_status=SARStatus.DRAFT,
                      reason=f"{tx.amount:,.2f} {tx.currency} from {tx.sender_name} to {tx.receiver_name} "
                             f"- closest pattern: {kind}")
        db.add(alert)
        db.commit()
        log_action(db, "CREATE_ALERT", user_id, "ALERT", alert.id,
                   f"Transaction {tx.id}, risk {s.risk_score:.4f}, model {s.model_version}")
    await write_draft(db, alert, req)
    return alert


async def write_draft(db: Session, alert: Alert, req: ScoreRequest) -> None:
    d = await ai_client.draft(req)
    alert.sar_en, alert.sar_fr = d.draft_en, d.draft_fr
    alert.verdict, alert.rule_hits = d.recommendation, d.indicators
    alert.sar_generated_at = datetime.now()
    db.commit()
