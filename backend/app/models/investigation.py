import enum
from datetime import datetime

from sqlalchemy import JSON, Column, DateTime, Enum, ForeignKey, String, Text

from app.database import Base


class InvestigationStatus(str, enum.Enum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


class Investigation(Base):
    """One run of the AI agent on an alert. Kept in full: steps, evidence, refused claims."""

    __tablename__ = "investigations"
    id = Column(String, primary_key=True, index=True)
    alert_id = Column(String, ForeignKey("alerts.id"), nullable=False, index=True)
    started_by = Column(String, ForeignKey("users.id"), nullable=True)
    status = Column(Enum(InvestigationStatus), nullable=False, default=InvestigationStatus.RUNNING)
    model = Column(String, nullable=True)
    steps = Column(JSON, nullable=False, default=list)
    result = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    finished_at = Column(DateTime, nullable=True)
