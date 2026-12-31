"""HTTP contract of the AI service (mirrored in backend/app/schemas/ai.py)."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Tx(BaseModel):
    id: str
    timestamp: datetime
    sender_account: str
    receiver_account: str
    amount: float = Field(gt=0)
    currency: str                              # ISO 4217, e.g. EUR
    received_currency: Optional[str] = None    # defaults to `currency`
    payment_method: Optional[str] = None       # e.g. CASH_DEPOSIT, ACH
    sender_country: Optional[str] = None       # ISO 3166 alpha-2, e.g. FR
    receiver_country: Optional[str] = None
    reference: Optional[str] = None            # text typed by the payer: untrusted, never scored


class ScoreRequest(BaseModel):
    transaction: Tx
    history: List[Tx] = []     # earlier transactions of both accounts


class CaseRequest(BaseModel):
    """What the investigation agent may read: one alert and the payments around it."""
    transaction: Tx
    payments: List[Tx] = []         # 90 days before it, for both accounts and their counterparties
    full_history: List[str] = []    # accounts whose payments are all included


class Reason(BaseModel):
    feature: str
    label: str
    value: Optional[float]
    impact: float              # log-odds added to the score


class ScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float
    flagged: bool
    threshold: float
    typologies: Dict[str, float]   # risk_score split by laundering pattern
    reasons: List[Reason]
    rule_hits: List[str]           # indicators for the analyst; they never raise an alert alone
    model_version: str


class Fact(BaseModel):
    id: str
    en: str
    fr: str


class DraftResponse(BaseModel):
    transaction_id: str
    risk_score: float
    recommendation: str        # always human review: the service never decides
    indicators: List[str]
    facts: List[Fact]
    draft_en: str
    draft_fr: str
    generator: str
