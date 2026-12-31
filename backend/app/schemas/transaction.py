from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import datetime
from typing import List, Literal, Optional
from app.models.transaction import TransactionType, TransactionStatus

# Currencies the AI service can convert (ai/detector/fx.py).
CURRENCIES = {"TND", "EUR", "USD", "GBP", "JPY", "CHF", "AED", "TRY", "MAD", "INR", "PKR", "NGN", "MXN", "ALL"}


class TransactionCreate(BaseModel):

    @model_validator(mode="after")
    def accounts_must_be_different(self):
        if self.sender_account == self.receiver_account:
            raise ValueError("Sender and receiver accounts cannot be the same.")
        return self

    sender_name: str
    sender_account: str
    receiver_name: str
    receiver_account: str
    amount: float
    currency: str = "TND"
    type: TransactionType
    # Optional context. Left empty, the model treats it as unknown.
    received_currency: Optional[str] = None
    payment_method: Optional[Literal["ACH", "CASH_DEPOSIT", "CASH_WITHDRAWAL", "CHEQUE",
                                     "CREDIT_CARD", "CROSS_BORDER", "DEBIT_CARD"]] = None
    sender_country: Optional[str] = Field(None, pattern="^[A-Z]{2}$")
    receiver_country: Optional[str] = Field(None, pattern="^[A-Z]{2}$")
    reference: Optional[str] = Field(None, max_length=140)

    @field_validator("amount")
    def amount_must_be_positive(cls, value):
        if value <= 0:
            raise ValueError("Amount must be greater than zero")
        return value

    @field_validator("currency", "received_currency")
    def currency_must_be_valid(cls, value):
        if value is None:
            return None
        if value.upper() not in CURRENCIES:
            raise ValueError(f"Currency must be one of: {sorted(CURRENCIES)}")
        return value.upper()


class TransactionOut(BaseModel):
    id: str
    sender_name: str
    sender_account: str
    receiver_name: str
    receiver_account: str
    amount: float
    currency: str
    type: TransactionType
    status: TransactionStatus
    risk_score: Optional[float]
    smurfing_score: Optional[float] = None
    structuring_score: Optional[float] = None
    layering_score: Optional[float] = None
    received_currency: Optional[str] = None
    payment_method: Optional[str] = None
    sender_country: Optional[str] = None
    receiver_country: Optional[str] = None
    reference: Optional[str] = None
    risk_reasons: Optional[List[dict]] = None
    rule_hits: Optional[List[str]] = None
    model_version: Optional[str] = None
    reviewed_by: Optional[str]
    created_at: datetime

    model_config = {"from_attributes": True}


class PaginatedTransactions(BaseModel):
    total: int
    items: list[TransactionOut]
