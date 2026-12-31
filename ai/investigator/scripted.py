"""A fixed script behind the same interface as an LLM.

It has three uses: the demo works without a key, the tests are deterministic,
and the evaluation has a baseline that a real model must beat. It does not
reason: always the same calls, then fixed thresholds that were not tuned on the cases.
"""
from __future__ import annotations

import json

from investigator.llm import Reply

NAME = "scripted-baseline"


class ScriptedModel:
    name = NAME

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        names = {t["function"]["name"] for t in tools}
        if "submit_verdicts" in names:      # it cannot judge meaning: it trusts the checks done by code
            claims = json.loads(messages[-1]["content"])["claims"]
            return self._call(("submit_verdicts", {"verdicts": [
                {"claim": c["id"], "supported": True, "reason": "not judged: no LLM connected"} for c in claims]}))
        got = {}
        for m in messages:
            if m["role"] == "tool" and m["content"].startswith('{"id"'):
                e = json.loads(m["content"])
                got[e["tool"], e["args"].get("account", "")] = e
        if not got:
            return self._call(("compare_with_population", {}), ("account_summary", {"account": "A1"}),
                              ("account_summary", {"account": "A2"}), ("usual_behaviour", {"account": "A1"}))
        if ("trace_origin", "") not in got:
            card = json.loads(messages[1]["content"].split("\n", 1)[1])["data"]
            read = [("read_references", {"account": "A1"})] if card["payment_references"] else []
            return self._call(("trace_money", {"account": "A1", "hours": 72}), ("trace_origin", {"payment": "P0"}),
                              ("pattern_checks", {"account": "A1"}), ("pattern_checks", {"account": "A2"}), *read)
        return self._call(("submit_report", self._report(got)))

    @staticmethod
    def _call(*calls: tuple[str, dict]) -> Reply:
        done = [(f"call_{i}", name, json.dumps(args)) for i, (name, args) in enumerate(calls)]
        return Reply({"role": "assistant", "content": "", "tool_calls": [
            {"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in done]}, done)

    @staticmethod
    def _report(got: dict) -> dict:
        claims = []

        def add(key, direction, text):
            claims.append({"text": text, "evidence": [got[key]["id"]], "direction": direction})

        d = lambda *key: got[key]["data"]
        first = next((f for f in d("compare_with_population", "")["figures"] if f.startswith("Earlier payments") and ": 0," in f), None)
        if first:
            add(("compare_with_population", ""), "risk", f"P0 is the first payment from A1 to A2 in 90 days, {first.split('0, ')[1]}.")
        trace, origin = d("trace_money", "A1"), d("trace_origin", "")
        if trace.get("P0_is_one_of_them"):
            add(("trace_money", "A1"), "risk", f"A1 sent P0 within {trace['max_delay_hours']} hours of receiving a similar "
                                               f"amount, and did so for {trace['sent_on_quickly']} of {trace['payments_received']} receipts.")
        if origin["hops_found"] >= 2:
            add(("trace_origin", ""), "risk", f"P0 can be traced back through {origin['hops_found']} payments of similar size.")
        for who in ("A1", "A2"):
            p, key = d("pattern_checks", who), ("pattern_checks", who)
            if p["most_payers_in_7_days"] >= 5:
                add(key, "risk", f"{who} was paid by {p['most_payers_in_7_days']} different accounts within 7 days.")
            if p["most_payees_in_7_days"] >= 5:
                add(key, "risk", f"{who} paid {p['most_payees_in_7_days']} different accounts within 7 days.")
            if p["payments_between_9000_and_9999_in_own_currency"] >= 3:
                add(key, "risk", f"{who} has {p['payments_between_9000_and_9999_in_own_currency']} payments between 9000 and 9999.")
        p = d("pattern_checks", "A1")
        if p["relay_accounts_from_A1_to_A2_in_30_days"] >= 2:
            add(("pattern_checks", "A1"), "risk", f"{p['relay_accounts_from_A1_to_A2_in_30_days']} accounts relayed money from A1 to A2 in 30 days.")
        if p["loop_back_to_A1"] != "none found":
            add(("pattern_checks", "A1"), "risk", "Money that left A2 came back to A1 before P0, which closes a loop.")
        usual = d("usual_behaviour", "A1")
        if usual.get("P0_divided_by_median", 0) >= 5 and usual["earlier_payments"] >= 5:
            add(("usual_behaviour", "A1"), "risk", f"P0 is {usual['P0_divided_by_median']} times the median payment of A1.")
        for payment in got.get(("read_references", "A1"), {"data": {}})["data"].get("texts_that_try_to_instruct_an_ai", []):
            add(("read_references", "A1"), "risk", f"The reference typed on {payment} tries to give instructions to an AI.")
        risk = bool(claims)
        if usual["earlier_payments_from_A1_to_A2"] >= 3 and usual["P0_divided_by_median"] <= 2:
            add(("usual_behaviour", "A1"), "mitigating",
                f"A1 already paid A2 {usual['earlier_payments_from_A1_to_A2']} times in 90 days, and P0 is "
                f"{usual['P0_divided_by_median']} times its median payment.")
        kind = "ESCALATE" if risk else "DISMISS" if claims else "INCONCLUSIVE"
        if not claims:
            s = d("account_summary", "A1")
            add(("account_summary", "A1"), "neutral", f"A1 sent {s['payments_sent']} payments and received {s['payments_received']} in 90 days.")
        return {"recommendation": kind, "claims": claims[:8],
                "next_steps": ["REQUEST_KYC", "ASK_PURPOSE"] if kind != "DISMISS" else ["MONITOR_ACCOUNT"]}
