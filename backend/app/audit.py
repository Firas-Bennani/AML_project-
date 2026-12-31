"""Tamper-evident audit log.

entry_hash = HMAC(secret, content of the entry + hash of the previous entry).
Editing or deleting an entry in the database breaks every later link, and
without the secret key the chain cannot be rebuilt. Known limit: removing the
LAST entries leaves a valid shorter chain; catching that needs the latest hash
to be copied somewhere outside this database.
"""
import hashlib
import hmac
import json
import threading
import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from app.config import SECRET_KEY
from app.models.audit_log import AuditLog

GENESIS = "0" * 64
_lock = threading.Lock()   # one writer at a time: the API runs as one process


def _seal(e: AuditLog) -> str:
    content = json.dumps([e.seq, e.id, e.user_id, e.action, e.entity_type, e.entity_id,
                          e.details, e.timestamp.isoformat(), e.prev_hash], ensure_ascii=False)
    return hmac.new(SECRET_KEY.encode(), content.encode(), hashlib.sha256).hexdigest()


def log_action(db: Session, action: str, user_id: str = None, entity_type: str = None,
               entity_id: str = None, details: str = None) -> None:
    with _lock:
        last = db.query(AuditLog).filter(AuditLog.seq.isnot(None)).order_by(AuditLog.seq.desc()).first()
        entry = AuditLog(id=str(uuid.uuid4()), seq=last.seq + 1 if last else 1, user_id=user_id,
                         action=action, entity_type=entity_type, entity_id=entity_id, details=details,
                         timestamp=datetime.now(), prev_hash=last.entry_hash if last else GENESIS)
        entry.entry_hash = _seal(entry)
        db.add(entry)
        db.commit()


def verify_chain(db: Session) -> dict:
    prev, expected, checked = GENESIS, 1, 0
    for e in db.query(AuditLog).filter(AuditLog.seq.isnot(None)).order_by(AuditLog.seq):
        if e.seq != expected or e.prev_hash != prev or not hmac.compare_digest(e.entry_hash or "", _seal(e)):
            return {"valid": False, "checked": checked, "broken_at": e.seq}
        prev, expected, checked = e.entry_hash, expected + 1, checked + 1
    unsealed = db.query(AuditLog).filter(AuditLog.seq.is_(None)).count()
    return {"valid": True, "checked": checked, "broken_at": None, "unsealed_legacy_entries": unsealed}
