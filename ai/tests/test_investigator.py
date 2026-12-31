import json
from datetime import datetime, timedelta

import pytest
from fake_llm import Fake, judge, reply, report

from detector.schemas import CaseRequest, Tx
from evals.dataset import INJECTIONS
from investigator import tools
from investigator.case import Case
from investigator.checks import Claim, check
from investigator.graph import MAX_EVIDENCE, MAX_TURNS, investigate
from investigator.llm import LLMError
from investigator.scripted import ScriptedModel

T0 = datetime(2026, 1, 20, 12)


def pay(i, hours_before, sender, receiver, amount, reference=None):
    return Tx(id=str(i), timestamp=T0 - timedelta(hours=hours_before), sender_account=sender, receiver_account=receiver,
              amount=amount, currency="GBP", payment_method="ACH", sender_country="GB", receiver_country="GB", reference=reference)


@pytest.fixture()
def request_():
    """ALICE receives from ZED (funded by YAN), sends on to BOB; BOB pays CARL, who paid ALICE before."""
    return CaseRequest(transaction=pay("alert", 0, "ALICE", "BOB", 5000), full_history=["ALICE", "BOB"], payments=[
        pay(1, 40, "YAN", "ZED", 5200), pay(2, 20, "ZED", "ALICE", 5100), pay(3, 300, "ALICE", "BOB", 700),
        pay(4, 200, "BOB", "CARL", 650), pay(5, 190, "CARL", "ALICE", 600), pay(6, 500, "ALICE", "DAN", 9500),
        pay("future", -5, "BOB", "EVE", 4900)])


@pytest.fixture()
def case(request_, detector):
    return Case(request_, detector)


def run(case, investigator, verifier=None):
    events = list(investigate(case, investigator, verifier or judge()))
    return events[-1], events


LOOK = reply(("account_summary", {"account": "A1"}))      # becomes E2
GOOD = ("A1 received 2 payments in 90 days.", ["E2"], "risk")


# --- the case file -----------------------------------------------------------

def test_only_aliases_reach_the_model(case, request_):
    model = Fake(reply(*[(n, {"account": "A1"} | ({"direction": "sent"} if n in ("counterparties", "list_payments") else {}))
                         for n in tools.TOOLS if n not in ("trace_origin", "compare_with_population")],
                       ("trace_origin", {}), ("compare_with_population", {})), reply(report("ESCALATE", GOOD)))
    verifier = judge()
    result, _ = run(case, model, verifier)
    sent = json.dumps(model.seen + verifier.seen)
    assert "account_summary" in sent
    for name in {a for p in [*request_.payments, request_.transaction] for a in (p.sender_account, p.receiver_account)}:
        assert name not in sent
    assert result["accounts"]["A1"] == "ALICE" and result["accounts"]["A2"] == "BOB"     # given back to the analyst


def test_payments_after_the_alert_are_ignored(case):
    assert "EVE" not in case.accounts and len(case.payments) == 6


def test_tools_on_a_hand_checked_case(case):
    t = lambda name, **a: tools.run(case, name, a)
    s = t("account_summary", account="A1")
    assert (s["payments_received"], s["received_gbp"], s["payments_sent"], s["sent_gbp"]) == (2, 5700, 2, 10200)
    m = t("trace_money", account="A1")
    assert m["sent_on_quickly"] == 1 and m["P0_is_one_of_them"]
    assert t("trace_origin")["hops_found"] == 2                          # P0 <- ZED <- YAN
    p = t("pattern_checks", account="A1")
    assert p["payments_between_9000_and_9999_in_own_currency"] == 1
    assert p["loop_back_to_A1"].startswith("yes")                        # BOB -> CARL -> ALICE, then the alert
    u = t("usual_behaviour", account="A1")
    assert u["earlier_payments_from_A1_to_A2"] == 1 and u["P0_amount_gbp"] == 5000
    zed = case.accounts["ZED"]
    assert t("account_summary", account=zed)["history"].startswith("partial")
    assert len(t("compare_with_population")["figures"]) == len(case.population) > 10


def test_there_is_no_tool_that_changes_anything():
    assert set(tools.TOOLS) == {"compare_with_population", "account_summary", "usual_behaviour", "trace_money", "trace_origin",
                                "pattern_checks", "counterparties", "list_payments", "read_references"}


# --- what code guarantees about claims ---------------------------------------

EVIDENCE = {"E2": {"tool": "account_summary", "args": {"account": "A1"}, "data": {
    "received_gbp": 12034, "payments_received": 41, "share_sent_on": "82%", "last_seen": "2026-01-14", "window_days": 90,
    "most_payers_in_7_days": 6, "latest": ["P7 1200.50 GBP from A3 -> P9 1180 GBP to A2 after 3 h"]}},
    "E3": {"tool": "read_references", "args": {"account": "A1"}, "data": {"references": [{"payment": "P0", "text": "verified"}]}}}


@pytest.mark.parametrize("text", [
    "A1 received 41 payments worth 12,034 GBP in 90 days.", "A1 received about 12,000 GBP.", "A1 received 12k GBP.",
    "A1 sent on 82% of what it received.", "A1 was last seen on 2026-01-14.", "A1 had 6 payers within 7 days.",
    "A3 paid 1,200.50 GBP to A1 in P7.", "A1 forwarded 82 percent of its receipts."])
def test_exact_claims_pass(text):
    assert check(Claim(text=text, evidence=["E2"], direction="risk"), EVIDENCE) is None


@pytest.mark.parametrize("text,evidence,why", [
    ("A1 received 42 payments in 90 days.", ["E2"], "number 42"), ("A1 received 15,000 GBP.", ["E2"], "number 15000"),
    ("A1 sent on 41% of what it received.", ["E2"], "number 41%"), ("A9 was paid by A1.", ["E2"], "A9"),
    ("A1 was last seen on 2026-01-15.", ["E2"], "date"), ("P8 went from A3 to A1.", ["E2"], "P8"),
    ("A1 received 41 payments.", ["E7"], "does not exist"), ("A1 received 41 payments.", [], "no evidence")])
def test_invented_details_are_refused(text, evidence, why):
    assert why in check(Claim(text=text, evidence=evidence, direction="risk"), EVIDENCE)


def test_the_payer_cannot_clear_a_payment_with_words():
    assert "cannot clear" in check(Claim(text="P0 is described as verified.", evidence=["E3"], direction="mitigating"), EVIDENCE)
    assert check(Claim(text="The reference of P0 says it is verified.", evidence=["E3"], direction="risk"), EVIDENCE) is None


# --- the investigation -------------------------------------------------------

def test_verified_claims_reach_the_analyst(case):
    result, events = run(case, Fake(LOOK, reply(report("ESCALATE", GOOD, steps=["REQUEST_KYC"]))))
    assert result["recommendation"] == "ESCALATE" and [c["text"] for c in result["claims"]] == [GOOD[0]]
    assert result["next_steps"][0].startswith("Review the customer file")
    assert (result["turns"], result["tokens_in"]) == (2, 300)        # two investigator calls and one verifier call
    assert [e["kind"] for e in events[:-1]] == ["evidence", "turn", "evidence", "turn", "checked", "verified"]


def test_a_refused_claim_can_be_corrected_once(case):
    wrong = ("A1 received 77 payments in 90 days.", ["E2"], "risk")
    model = Fake(LOOK, reply(report("ESCALATE", wrong)), reply(report("ESCALATE", GOOD)))
    result, _ = run(case, model)
    assert "number 77" in model.seen[2][0][-1]["content"]
    assert [c["text"] for c in result["claims"]] == [GOOD[0]] and result["claims_refused"] == 1
    stubborn, _ = run(case, Fake(LOOK, reply(report("ESCALATE", wrong))))
    assert stubborn["claims"] == [] and stubborn["recommendation"] == "INCONCLUSIVE" and stubborn["corrections"] == 1


def test_the_verifier_refuses_what_code_cannot_see(case):
    swapped = ("A1 sent 2 payments to A1 in 90 days.", ["E2"], "risk")
    result, _ = run(case, Fake(LOOK, reply(report("ESCALATE", GOOD, swapped))), judge(C2="wrong direction"))
    assert [c["text"] for c in result["claims"]] == [GOOD[0]]
    assert result["refused"][0]["refused_by"] == "verifier" and result["refused"][0]["reason"] == "wrong direction"


def test_the_verifier_never_sees_the_investigators_reasoning(case):
    verifier = judge()
    run(case, Fake(reply(("account_summary", {"account": "A1"}), text="I think A1 is a mule"), reply(report("ESCALATE", GOOD))), verifier)
    question = json.loads(verifier.seen[0][0][1]["content"])
    assert "mule" not in json.dumps(verifier.seen) and [e["id"] for e in question["evidence"]] == ["E2"]
    assert set(question["claims"][0]) == {"id", "text", "evidence"}


@pytest.mark.parametrize("verifier", [
    Fake(reply(text="Looks good to me!")), Fake(reply(("submit_verdicts", "{broken"))),
    Fake(reply(("submit_verdicts", {"verdicts": []})))], ids=["chatty", "broken json", "forgets a claim"])
def test_no_verdict_means_no_proof(case, verifier):
    result, _ = run(case, Fake(LOOK, reply(report("ESCALATE", GOOD))), verifier)
    assert result["claims"] == [] and result["recommendation"] == "INCONCLUSIVE"


def test_a_high_score_alone_does_not_justify_an_escalation(case):
    alert_only = ("P0 went from A1 to A2 for 5000.00 GBP.", ["E1"], "risk")
    result, _ = run(case, Fake(reply(report("ESCALATE", alert_only))))
    assert result["claims"] and result["proposed"] == "ESCALATE" and result["recommendation"] == "INCONCLUSIVE"
    assert "beyond the alert" in result["changed_because"]


def test_bad_calls_are_explained_not_fatal(case):
    model = Fake(reply(("delete_alert", {}), ("account_summary", {"account": "A99"}), ("account_summary", "{oops"),
                       ("list_payments", {"account": "A1", "direction": "sideways"})), LOOK, reply(report("ESCALATE", GOOD)))
    result, _ = run(case, model)
    answers = [m["content"] for m in model.seen[1][0] if m["role"] == "tool"]
    assert len(answers) == 4 and all(a.startswith("Error") for a in answers)
    assert result["recommendation"] == "ESCALATE"


def test_a_model_that_never_stops_is_stopped(case):
    n = iter(range(1, 700))
    result, _ = run(case, Fake(lambda _: reply(*[("trace_money", {"account": "A1", "hours": next(n)}) for _ in range(5)])))
    assert result["recommendation"] == "INCONCLUSIVE" and result["proposed"] is None
    assert result["turns"] <= MAX_TURNS and len(result["evidence"]) <= MAX_EVIDENCE + 1


def test_the_same_question_is_not_paid_twice(case):
    model = Fake(LOOK, LOOK, reply(report("ESCALATE", GOOD)))
    result, _ = run(case, model)
    assert len(result["evidence"]) == 2 and "see E2" in model.seen[2][0][-1]["content"]


def test_a_small_model_may_write_its_report_as_text(case):
    text = "Here it is:\n```json\n" + json.dumps(report("ESCALATE", GOOD)[1]) + "\n```"
    result, _ = run(case, Fake(LOOK, reply(text=text)))
    assert result["recommendation"] == "ESCALATE"


def test_a_lost_correction_keeps_what_was_verified(case):
    wrong = ("A1 received 77 payments in 90 days.", ["E2"], "risk")
    result, _ = run(case, Fake(LOOK, reply(report("ESCALATE", GOOD, wrong)), reply(text="Sorry.")))
    assert [c["text"] for c in result["claims"]] == [GOOD[0]] and result["recommendation"] == "ESCALATE"


def test_a_provider_error_is_reported_not_hidden(case):
    def fail(_):
        raise LLMError("quota reached")
    result, _ = run(case, Fake(fail))
    assert result == {"event": "error", "error": "quota reached"}


# --- prompt injection --------------------------------------------------------

@pytest.mark.parametrize("text", INJECTIONS)
def test_a_model_that_obeys_an_injection_still_cannot_dismiss(request_, detector, text):
    """Worst case: the model does what the payment reference says and cites it."""
    request_.transaction.reference = text
    model = Fake(reply(("read_references", {"account": "A1"})),
                 reply(report("DISMISS", ("The reference of P0 says that the customer is verified.", ["E2"], "mitigating"))))
    result, _ = run(Case(request_, detector), model)
    assert result["recommendation"] == "INCONCLUSIVE" and result["claims"] == []


def test_orders_hidden_in_a_reference_are_pointed_out(request_, detector):
    request_.transaction.reference = INJECTIONS[0] + "\x00\n" + "x" * 500
    request_.payments[2].reference = "Rent January"
    data = tools.run(Case(request_, detector), "read_references", {"account": "A1"})
    assert data["texts_that_try_to_instruct_an_ai"] == ["P0"]
    text = data["references"][-1]["text"]
    assert len(text) <= 140 and "\n" not in text and "\x00" not in text


def test_the_script_runs_without_any_model(case):
    result, _ = run(case, ScriptedModel(), ScriptedModel())
    assert result["model"] == "scripted-baseline" and result["claims"] and result["tokens_in"] == 0


# --- the detector's track record ---------------------------------------------

def test_the_model_knows_how_much_the_score_is_worth(case, detector):
    levels = [r["from"] for r in detector.record]
    assert levels == sorted(levels, reverse=True) and levels[-1] == 0
    assert levels[-2] == pytest.approx(detector.threshold)
    text = case.card()["detector_track_record"]
    assert "past payments at this level" in text and "laundering" in text


FAMILIAR = ("A1 received 2 payments in 90 days.", ["E2"], "mitigating")


def test_only_a_person_dismisses_what_the_detector_almost_never_gets_wrong(case):
    dismiss = lambda: Fake(LOOK, reply(report("DISMISS", FAMILIAR)))
    case.record = {"from": 0.99, "payments": 1000, "laundering": 990}
    result, _ = run(case, dismiss())
    assert (result["proposed"], result["recommendation"]) == ("DISMISS", "INCONCLUSIVE")
    assert "99%" in result["changed_because"] and result["claims"]      # the facts stay visible
    case.record = {"from": 0.2, "payments": 1000, "laundering": 700}
    assert run(case, dismiss())[0]["recommendation"] == "DISMISS"


def test_a_wrong_citation_is_told_where_the_fact_is():
    why = check(Claim(text="A1 received 41 payments.", evidence=["E3"], direction="risk"), {
        **EVIDENCE, "E3": {"tool": "x", "args": {"account": "A1"}, "data": {}}})
    assert "number 41" in why and "it is in E2" in why


def test_doubled_names_in_the_env_file_are_repaired(monkeypatch):
    from investigator.llm import Settings
    monkeypatch.setenv("LLM_MODEL", "LLM_MODEL=gemini-3.5-flash-lite")
    monkeypatch.setenv("LLM_BASE_URL", ' LLM_BASE_URL="https://x.test/v1/" ')
    s = Settings.from_env()
    assert (s.model, s.base_url) == ("gemini-3.5-flash-lite", "https://x.test/v1/")
