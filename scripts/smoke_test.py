"""Checks a running platform from the outside, the way a browser would.

    python scripts/smoke_test.py [http://localhost:3000]
"""
import json
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:3000") + "/api"


def call(path, body=None, token=None):
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {}))
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


token = call("/auth/login", {"email": "admin@aml.com", "password": "Admin123"})["access_token"]
for _ in range(40):      # the background job scores the demo transactions
    if call("/transactions/?status=PENDING", token=token)["total"] == 0:
        break
    time.sleep(2)
else:
    sys.exit("FAILED: demo transactions are still waiting for a score")
total, flagged = (call(f"/transactions/{q}", token=token)["total"] for q in ("", "?status=FLAGGED"))
alerts = call("/alerts/?limit=100", token=token)
small = call("/transactions/", {"sender_name": "Smoke", "sender_account": "SMOKE-1", "receiver_name": "Test",
                                "receiver_account": "SMOKE-2", "amount": 35, "currency": "EUR", "type": "DEPOSIT"}, token)
worst = alerts["items"][0]["id"]
call(f"/alerts/{worst}/investigations", {}, token)
for _ in range(300):     # up to 10 minutes: a local model can be slow
    run = call(f"/alerts/{worst}/investigations/latest", token=token)
    if run["status"] != "RUNNING":
        break
    time.sleep(2)
if run["error"]:
    print("       investigation error:", run["error"])
checks = {
    "demo transactions scored": total >= 59,
    "only some are flagged": 10 <= flagged <= 20,
    "every alert has a draft note": alerts["total"] == flagged and all(a["sar_en"] for a in alerts["items"]),
    "a 35 EUR deposit is not flagged": small["status"] == "SCORED",
    f"investigation finished ({run['model']})": run["status"] == "DONE",
    "every claim shown is verified": bool(run["result"]) and all(c["status"] == "verified" for c in run["result"]["claims"]),
    "audit log is intact": call("/logs/verify", token=token)["valid"],
}
for name, ok in checks.items():
    print("ok    " if ok else "FAILED", name)
sys.exit(not all(checks.values()))
