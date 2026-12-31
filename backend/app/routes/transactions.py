import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.audit import log_action
from app.config import DEFAULT_PAGE_SIZE, DEFAULT_PAGE_START
from app.database import get_db
from app.dependencies import get_current_user, required_role
from app.models.transaction import Transaction, TransactionStatus
from app.models.user import User, UserRole
from app.schemas.transaction import PaginatedTransactions, TransactionCreate, TransactionOut
from app.services.ai_client import AIServiceUnavailable
from app.services.scoring import process

logger = logging.getLogger("backend.routes.transactions")
router = APIRouter(prefix="/transactions", tags=["Transactions"])


@router.post("/", response_model=TransactionOut, status_code=201)
async def create_transaction(
    payload: TransactionCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(required_role([UserRole.ADMIN, UserRole.ANALYST])),
):
    """Record a transaction and score it. If the AI service is down it is
    returned as PENDING (no score) and the background job scores it later."""
    tx = Transaction(id=str(uuid.uuid4()), status=TransactionStatus.PENDING, **payload.model_dump())
    db.add(tx)
    db.commit()
    log_action(db, "CREATE_TRANSACTION", current_user.id, "TRANSACTION", tx.id,
               f"{tx.amount} {tx.currency}")
    try:
        await process(db, tx, current_user.id)
    except AIServiceUnavailable as exc:
        logger.warning("transaction %s left PENDING: %s", tx.id, exc)
    db.refresh(tx)
    return tx


@router.get("/", response_model=PaginatedTransactions)
def get_all_transactions(
    skip: int = DEFAULT_PAGE_START,
    limit: int = DEFAULT_PAGE_SIZE,
    status: Optional[TransactionStatus] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(Transaction)
    if status:
        query = query.filter(Transaction.status == status)
    else:   # imported context rows are only listed on request
        query = query.filter(Transaction.status != TransactionStatus.HISTORY)
    if min_amount:
        query = query.filter(Transaction.amount >= min_amount)
    if max_amount:
        query = query.filter(Transaction.amount <= max_amount)
    total = query.count()
    items = (
        query.order_by(Transaction.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return {"total": total, "items": items}


@router.get("/{transaction_id}", response_model=TransactionOut)
def get_transaction(
    transaction_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    transaction = db.query(Transaction).filter(Transaction.id == transaction_id).first()
    if not transaction:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return transaction
