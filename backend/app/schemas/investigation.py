from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel

from app.models.investigation import InvestigationStatus


class InvestigationOut(BaseModel):
    id: str
    alert_id: str
    status: InvestigationStatus
    model: Optional[str]
    steps: List[dict]
    result: Optional[dict]
    error: Optional[str]
    created_at: datetime
    finished_at: Optional[datetime]
    model_config = {"from_attributes": True}
