"""Mirror of ai/detector/schemas.py (tests/test_contract.py checks they match)."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel


class Tx(BaseModel):
    id: str
    timestamp: datetime
    sender_account: str
    receiver_account: str
    amount: float
    currency: str
    received_currency: Optional[str] = None
    payment_method: Optional[str] = None
    sender_country: Optional[str] = None
    receiver_country: Optional[str] = None
    reference: Optional[str] = None


class ScoreRequest(BaseModel):
    transaction: Tx
    history: List[Tx] = []


class CaseRequest(BaseModel):
    transaction: Tx
    payments: List[Tx] = []
    full_history: List[str] = []


class Reason(BaseModel):
    feature: str
    label: str
    value: Optional[float]
    impact: float


class ScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float
    flagged: bool
    threshold: float
    typologies: Dict[str, float]
    reasons: List[Reason]
    rule_hits: List[str]
    model_version: str


class Fact(BaseModel):
    id: str
    en: str
    fr: str


class DraftResponse(BaseModel):
    transaction_id: str
    risk_score: float
    recommendation: str
    indicators: List[str]
    facts: List[Fact]
    draft_en: str
    draft_fr: str
    generator: str
