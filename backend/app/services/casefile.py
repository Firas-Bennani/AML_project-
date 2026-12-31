"""What the investigation agent may read about an alert.

90 days before the payment, for both accounts and the accounts around them.
Names never leave the backend; the AI service also hides account numbers
before it calls a model.
"""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy.orm import Session

from app.models.transaction import Transaction
from app.schemas.ai import CaseRequest
from app.services.scoring import MAX_HISTORY, WINDOW_DAYS, wire

# Same limits as ai/investigator/case.py (checked by tests/test_contract.py).
MAX_COUNTERPARTIES = 40
MAX_PER_SIDE = 60


def build(db: Session, tx: Transaction) -> CaseRequest:
    since = tx.created_at - timedelta(days=WINDOW_DAYS)
    found: dict[str, Transaction] = {}
    full: list[str] = []

    def load(account: str, limit: int) -> None:
        complete = True
        for side in (Transaction.sender_account, Transaction.receiver_account):
            rows = (db.query(Transaction)
                    .filter(side == account, Transaction.created_at >= since,
                            Transaction.created_at <= tx.created_at, Transaction.id != tx.id)
                    .order_by(Transaction.created_at.desc()).limit(limit).all())
            found.update({r.id: r for r in rows})
            complete &= len(rows) < limit
        if complete:
            full.append(account)

    both = (tx.sender_account, tx.receiver_account)
    for account in both:
        load(account, MAX_HISTORY)
    latest = sorted(found.values(), key=lambda r: r.created_at, reverse=True)
    near = dict.fromkeys(a for r in latest for a in (r.sender_account, r.receiver_account) if a not in both)
    for account in list(near)[:MAX_COUNTERPARTIES]:
        load(account, MAX_PER_SIDE)
    return CaseRequest(transaction=wire(tx), full_history=full,
                       payments=[wire(r) for r in sorted(found.values(), key=lambda r: (r.created_at, r.id))])
