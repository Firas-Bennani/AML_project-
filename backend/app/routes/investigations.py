import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.audit import log_action
from app.database import get_db
from app.dependencies import get_current_user, required_role
from app.models.alert import Alert
from app.models.investigation import Investigation
from app.models.user import User, UserRole
from app.schemas.ai import CaseRequest
from app.schemas.investigation import InvestigationOut
from app.services import ai_client, casefile
from app.services.investigations import Busy, start

router = APIRouter(tags=["AI investigation"])


def _alert(alert_id: str, db: Session = Depends(get_db)) -> Alert:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(404, "Alert not found")
    return alert


@router.get("/agent")
async def agent_status(current_user: User = Depends(get_current_user)):
    """Which model investigates; `llm` is false when no model is connected (fixed script)."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(ai_client.BASE_URL + "/agent")
            r.raise_for_status()
            return r.json()
    except httpx.HTTPError as exc:
        raise HTTPException(503, "The AI service is unavailable") from exc


@router.post("/alerts/{alert_id}/investigations", response_model=InvestigationOut, status_code=202)
async def start_investigation(
    alert: Alert = Depends(_alert),
    db: Session = Depends(get_db),
    current_user: User = Depends(required_role([UserRole.ADMIN, UserRole.ANALYST])),
):
    """Starts the agent. Follow it with GET .../investigations/latest."""
    try:
        return start(db, alert, current_user.id)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/alerts/{alert_id}/investigations/latest", response_model=InvestigationOut | None)
def latest_investigation(
    alert: Alert = Depends(_alert), db: Session = Depends(get_db), current_user: User = Depends(get_current_user),
):
    return (db.query(Investigation).filter(Investigation.alert_id == alert.id)
            .order_by(Investigation.created_at.desc()).first())


@router.get("/alerts/{alert_id}/case-file", response_model=CaseRequest)
def read_case_file(
    alert: Alert = Depends(_alert), db: Session = Depends(get_db), current_user: User = Depends(get_current_user),
):
    """The data the agent works on, for the MCP server. Each reading is logged."""
    log_action(db, "READ_CASE_FILE", current_user.id, "ALERT", alert.id)
    return casefile.build(db, alert.transaction)
