from sqlalchemy import JSON, Column, String, Float, DateTime, Enum, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
import enum
from app.database import Base


class TransactionType(str, enum.Enum):
    DEPOSIT = "DEPOSIT"
    WITHDRAWAL = "WITHDRAWAL"
    TRANSFER = "TRANSFER"


class TransactionStatus(str, enum.Enum):
    PENDING = "PENDING"
    WARMING_UP = "WARMING_UP"   # no longer produced; kept to read old databases
    SCORED = "SCORED"
    FLAGGED = "FLAGGED"
    HISTORY = "HISTORY"         # imported for context, not scored by the platform


class Transaction(Base):
    __tablename__ = "transactions"
    id = Column(String, primary_key=True, index=True)

    sender_name = Column(String, nullable=False)
    sender_account = Column(String, nullable=False, index=True)

    receiver_name = Column(String, nullable=False)
    receiver_account = Column(String, nullable=False, index=True)

    amount = Column(Float, nullable=False)
    currency = Column(String, nullable=False, default="TND")
    type = Column(Enum(TransactionType), nullable=False)
    received_currency = Column(String, nullable=True)
    payment_method = Column(String, nullable=True)
    sender_country = Column(String, nullable=True)
    receiver_country = Column(String, nullable=True)
    reference = Column(String(140), nullable=True)  # free text typed by the payer: untrusted

    status = Column(
        Enum(TransactionStatus), nullable=False, default=TransactionStatus.PENDING
    )

    risk_score = Column(Float, nullable=True)
    smurfing_score = Column(Float, nullable=True)
    structuring_score = Column(Float, nullable=True)
    layering_score = Column(Float, nullable=True)
    risk_reasons = Column(JSON, nullable=True)      # what pushed the score up
    rule_hits = Column(JSON, nullable=True)         # explicit scenarios that matched
    model_version = Column(String, nullable=True)

    created_at = Column(DateTime, default=datetime.now, nullable=False, index=True)

    reviewed_by = Column(String, ForeignKey("users.id"), nullable=True)
    reviewer = relationship("User", backref="reviewed_transactions")
