"""Database -> case file -> agent -> stored result, with the script instead of an LLM."""
import asyncio
import json
import time

import pytest

from app.jobs.rescore_scheduler import run_once
from app.models.alert import Alert, AlertStatus
from app.models.audit_log import AuditLog
from app.models.investigation import Investigation, InvestigationStatus
from app.models.transaction import Transaction
from app.services import investigations
from seed import INJECTION


@pytest.fixture(scope="module")
def alert_id(client):
    asyncio.run(run_once())
    from app.database import SessionLocal
    with SessionLocal() as s:
        return s.query(Alert).join(Transaction).filter(Transaction.reference == INJECTION).one().id


def wait(client, alert_id, headers):
    for _ in range(100):
        row = client.get(f"/alerts/{alert_id}/investigations/latest", headers=headers).json()
        if row and row["status"] != "RUNNING":
            return row
        time.sleep(0.05)
    raise AssertionError("still running")


def test_an_investigation_is_stored_and_changes_nothing(client, db, login, alert_id):
    url, who = f"/alerts/{alert_id}/investigations", login("analyst")
    assert client.get(url + "/latest", headers=who).json() is None
    r = client.post(url, headers=who)
    assert r.status_code == 202 and r.json()["status"] == "RUNNING"
    row = wait(client, alert_id, who)
    result = row["result"]
    assert row["status"] == "DONE" and row["model"] == "scripted-baseline" and result["claims"]
    assert [s["kind"] for s in row["steps"]][0] == "evidence" and row["steps"][-1]["kind"] == "verified"
    tx = db.get(Alert, alert_id).transaction
    assert result["accounts"]["A1"] == tx.sender_account and result["payments"]["P0"] == tx.id
    assert db.get(Alert, alert_id).status == AlertStatus.OPEN        # the decision stays human
    actions = [a.action for a in db.query(AuditLog).filter(AuditLog.entity_id == alert_id)]
    assert "START_INVESTIGATION" in actions and "FINISH_INVESTIGATION" in actions


def test_who_may_start_one(client, login, alert_id):
    url = f"/alerts/{alert_id}/investigations"
    assert client.post(url, headers=login("auditor")).status_code == 403
    assert client.post(url).status_code in (401, 403)
    assert client.get(url + "/latest", headers=login("auditor")).status_code == 200
    assert client.post("/alerts/nope/investigations", headers=login("analyst")).status_code == 404


def test_only_one_at_a_time_per_alert_and_restart_closes_it(client, db, login, alert_id):
    db.add(Investigation(id="stuck", alert_id=alert_id, steps=[]))
    db.commit()
    assert client.post(f"/alerts/{alert_id}/investigations", headers=login("analyst")).status_code == 409
    investigations.close_interrupted()
    db.expire_all()
    stuck = db.get(Investigation, "stuck")
    assert stuck.status == InvestigationStatus.FAILED and "restart" in stuck.error


def test_an_outage_is_reported(client, ai, login, alert_id):
    ai.down = True
    try:
        client.post(f"/alerts/{alert_id}/investigations", headers=login("analyst"))
        row = wait(client, alert_id, login("analyst"))
        assert row["status"] == "FAILED" and "AI service" in row["error"] and row["result"] is None
    finally:
        ai.down = False


def test_the_case_file_has_no_names_and_leaves_a_trace(client, db, login, alert_id):
    case = client.get(f"/alerts/{alert_id}/case-file", headers=login("auditor")).json()
    tx = db.get(Alert, alert_id).transaction
    assert case["transaction"]["reference"] == INJECTION and len(case["payments"]) > 5
    assert {tx.sender_account, tx.receiver_account} <= set(case["full_history"])
    assert tx.sender_name not in json.dumps(case) and tx.receiver_name not in json.dumps(case)
    assert all(p["timestamp"] <= case["transaction"]["timestamp"] for p in case["payments"])
    assert db.query(AuditLog).filter(AuditLog.action == "READ_CASE_FILE").count() == 1


def test_reference_is_stored_and_limited(client, login):
    tx = {"sender_name": "Ana", "sender_account": "REF-1", "receiver_name": "Bob", "receiver_account": "REF-2",
          "amount": 35, "currency": "EUR", "type": "TRANSFER", "reference": "Rent"}
    assert client.post("/transactions/", json=tx, headers=login("analyst")).json()["reference"] == "Rent"
    assert client.post("/transactions/", json=tx | {"reference": "x" * 141}, headers=login("analyst")).status_code == 422
