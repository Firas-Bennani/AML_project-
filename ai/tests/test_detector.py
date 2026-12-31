from datetime import timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from detector.features import HISTORY_FEATURES, compute
from detector.schemas import ScoreRequest, Tx


def test_api_reproduces_training_scores(detector, demo):
    """Training/serving parity: batch features over 9.5M rows == features online."""
    for tx, history, _, expected in demo:
        got = detector.score(ScoreRequest(transaction=tx, history=history))[0].risk_score
        assert got == pytest.approx(expected, abs=0.01), tx.id


def test_scores_separate_laundering_from_normal(detector, demo):
    flags = [(detector.score(ScoreRequest(transaction=t, history=h))[0].flagged, truth != "normal")
             for t, h, truth, _ in demo]
    # The demo contains one miss and one false alarm on purpose.
    assert sum(f != truth for f, truth in flags) == 2


def test_future_transactions_are_ignored(detector, demo):
    tx, history, _, _ = demo[0]
    future = [h.model_copy(update={"id": "f" + h.id, "timestamp": tx.timestamp + timedelta(days=1)})
              for h in history[-50:]]
    a = detector.score(ScoreRequest(transaction=tx, history=history))[0].risk_score
    b = detector.score(ScoreRequest(transaction=tx, history=history + future))[0].risk_score
    assert a == b


def test_features_on_a_hand_checked_case():
    # A pays B 100, C pays A 90 one hour later, then A pays B 80 one hour after that.
    f = dict(zip(HISTORY_FEATURES, compute(list("ACA"), list("BAB"), [0, 3600, 7200], [100, 90, 80], start=2)[0]))
    assert f["sender_out_count"] == 1 and f["sender_in_count"] == 1
    assert f["pair_count"] == 1 and f["pair_gap_h"] == 2
    assert f["sender_in_gap_h"] == 1
    assert f["amount_vs_last_received"] == pytest.approx(80 / 90)
    assert f["sender_pass_through"] == pytest.approx(180 / 90)
    assert np.isnan(f["receiver_out_gap_h"])


def test_history_must_be_sorted():
    with pytest.raises(ValueError):
        compute(["A", "A"], ["B", "B"], [10, 5], [1, 1])


@pytest.fixture(scope="module")
def client():
    from service import app
    with TestClient(app) as c:
        yield c


def body(tx: Tx, history):
    return {"transaction": tx.model_dump(mode="json"), "history": [h.model_dump(mode="json") for h in history]}


def test_draft_states_only_measured_facts(client, demo):
    for tx, history, _, _ in demo[:20]:
        r = client.post("/draft", json=body(tx, history)).json()
        assert r["recommendation"] == "HUMAN_REVIEW"
        for fact in r["facts"]:
            assert f"[{fact['id']}]" in r["draft_en"] and f"[{fact['id']}]" in r["draft_fr"]
        observed = r["draft_en"].split("Not available")[0].lower()
        for never_measured in ("kyc", "ip address", "freeze", "mule", "high risk"):
            assert never_measured not in observed


def test_unknown_currency_is_refused_not_guessed(client, demo):
    b = body(demo[0][0], [])
    b["transaction"]["currency"] = "XXX"
    assert client.post("/score", json=b).status_code == 422


def test_unknown_country_and_new_account_still_score(client):
    r = client.post("/score", json={"transaction": {
        "id": "1", "timestamp": "2026-01-05T10:00:00", "sender_account": "NEW", "receiver_account": "NEW2",
        "amount": 100, "currency": "TND", "sender_country": "TN", "receiver_country": "TN"}})
    assert r.status_code == 200 and 0 <= r.json()["risk_score"] <= 1


def make(i, when, sender, receiver, amount):
    return {"id": str(i), "timestamp": f"2026-01-{when:02d}T10:00:00", "sender_account": sender,
            "receiver_account": receiver, "amount": amount, "currency": "USD"}


@pytest.mark.parametrize("history,tx,rule", [
    ([make(i, i + 1, "A", "B", 9500) for i in range(2)], make(9, 5, "A", "B", 9600), "THRESHOLD_AVOIDANCE"),
    ([make(i, 4, f"S{i}", "B", 100) for i in range(9)], make(99, 5, "S99", "B", 100), "FAN_IN"),
    ([make(1, 4, "Z", "A", 20000)], make(9, 5, "A", "Q", 19000), "PASS_THROUGH"),
])
def test_rules_fire_on_textbook_scenarios(client, history, tx, rule):
    assert rule in client.post("/score", json={"transaction": tx, "history": history}).json()["rule_hits"]


def test_rules_stay_quiet_on_an_ordinary_payment(client):
    r = client.post("/score", json={"transaction": make(9, 5, "A", "B", 800),
                                    "history": [make(1, 1, "A", "B", 800)]}).json()
    assert r["rule_hits"] == [] and not r["flagged"]


def test_a_score_is_never_shown_as_certain():
    from detector.model import percent
    assert (percent(0.9999999), percent(0.9994), percent(0.2212)) == (">99.9%", "99.9%", "22.1%")
