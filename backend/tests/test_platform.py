import asyncio
import json
import uuid

from app.audit import verify_chain
from app.jobs.rescore_scheduler import run_once
from app.models.alert import Alert
from app.models.audit_log import AuditLog
from app.models.transaction import Transaction, TransactionStatus
from seed import DEMO

TX = {"sender_name": "Ana", "sender_account": "ANA-1", "receiver_name": "Bob", "receiver_account": "BOB-1",
      "amount": 35, "currency": "EUR", "type": "DEPOSIT", "sender_country": "FR", "receiver_country": "FR"}


def test_demo_is_scored_like_at_training_time(client, db, login):
    """Database -> backend -> AI service gives the scores computed in training."""
    asyncio.run(run_once())
    rows = json.loads(DEMO.read_text())["transactions"]
    ids = {str(uuid.uuid5(uuid.NAMESPACE_OID, f"demo-{i}")) for i, r in enumerate(rows) if r["live"]}
    live = [t for t in db.query(Transaction).filter(Transaction.status.in_(
        [TransactionStatus.SCORED, TransactionStatus.FLAGGED])).order_by(Transaction.created_at) if t.id in ids]
    expected = [r for r in rows if r["live"]]
    assert len(live) == len(expected)
    for t, r in zip(live, expected):
        assert abs(t.risk_score - r["expected_score"]) < 0.01
    flagged = [t for t in live if t.status == TransactionStatus.FLAGGED]
    alerts = db.query(Alert).all()
    assert {a.transaction_id for a in alerts} == {t.id for t in flagged}
    assert all(a.sar_en and a.verdict == "HUMAN_REVIEW" for a in alerts)
    assert client.get("/transactions/", headers=login("analyst")).json()["total"] >= len(live)


def test_small_deposit_does_not_become_a_case(client, login):
    r = client.post("/transactions/", json=TX, headers=login("analyst"))
    assert r.status_code == 201
    assert r.json()["status"] == "SCORED" and r.json()["risk_score"] < 0.05


def test_ai_outage_leaves_pending_then_recovers(client, db, ai, login):
    ai.down = True
    try:
        r = client.post("/transactions/", json=TX | {"sender_account": "ANA-2"}, headers=login("analyst")).json()
        assert r["status"] == "PENDING" and r["risk_score"] is None
    finally:
        ai.down = False
    assert asyncio.run(run_once()) >= 1
    assert db.get(Transaction, r["id"]).status == TransactionStatus.SCORED


def test_no_public_signup_and_only_admin_creates_users(client, login):
    new = {"name": "Eve", "email": "eve@example.com", "password": "Password1", "role": "ADMIN"}
    assert client.post("/auth/register", json=new).status_code == 404
    assert client.post("/users/", json=new).status_code in (401, 403)
    assert client.post("/users/", json=new, headers=login("analyst")).status_code == 403
    assert client.post("/users/", json=new | {"role": "ANALYST"}, headers=login("admin")).status_code == 201


def test_draft_needs_human_validation_before_submission(client, db, login):
    alert, h = db.query(Alert).first().id, login("analyst")
    patch = lambda s: client.patch(f"/reports/sar/{alert}", json={"sar_status": s}, headers=h).status_code
    assert patch("SUBMITTED") == 409
    assert patch("VALIDATED") == 200
    assert patch("SUBMITTED") == 200
    pdf = client.get(f"/reports/sar/{alert}/pdf", headers=h)
    assert pdf.content.startswith(b"%PDF")


def test_audit_chain_detects_a_modified_and_a_deleted_entry(client, db, login):
    assert client.get("/logs/verify", headers=login("auditor")).json()["valid"]
    e = db.query(AuditLog).filter(AuditLog.seq == 2).one()
    original, e.details = e.details, "nothing happened"
    db.commit()
    assert verify_chain(db) == {"valid": False, "checked": 1, "broken_at": 2}
    e.details = original
    db.commit()
    assert verify_chain(db)["valid"]
    db.query(AuditLog).filter(AuditLog.seq == 3).delete()
    assert verify_chain(db)["broken_at"] == 4
    db.rollback()


def test_pages_used_by_the_interface_answer(client, login):
    for path in ("/users/me", "/alerts/", "/reports/summary", "/reports/analyst-performance",
                 "/reports/missed-flags", "/reports/sar", "/logs/"):
        assert client.get(path, headers=login("admin")).status_code == 200, path
