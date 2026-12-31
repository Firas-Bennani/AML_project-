"""Checks done by code on what the model claims. No LLM here.

A claim survives only if it cites real evidence, and every number, date,
account and payment it mentions is in that evidence. The meaning of the
sentence is then checked by a second model (graph.py).
"""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

NEXT_STEPS = {
    "REQUEST_KYC": "Review the customer file (identity, activity, beneficial owner)",
    "ASK_PURPOSE": "Ask the customer for the purpose of the payment and supporting documents",
    "CHECK_SANCTIONS": "Screen both parties against sanctions lists",
    "REVIEW_COUNTERPARTIES": "Review the accounts linked to this payment",
    "MONITOR_ACCOUNT": "Keep the account under enhanced monitoring",
}
RECOMMENDATIONS = ("ESCALATE", "DISMISS", "INCONCLUSIVE")


class Claim(BaseModel):
    text: str = Field(min_length=10, max_length=400, description="One factual sentence")
    evidence: list[str] = Field(description='Ids of the evidence that proves it, e.g. ["E2"]')
    direction: Literal["risk", "mitigating", "neutral"] = Field(
        description="risk = points to laundering, mitigating = points to a normal payment")


class Report(BaseModel):
    recommendation: Literal["ESCALATE", "DISMISS", "INCONCLUSIVE"]
    claims: list[Claim] = Field(min_length=1, max_length=8)
    # A closed list: every free sentence shown to the analyst goes through the checks.
    next_steps: list[Literal["REQUEST_KYC", "ASK_PURPOSE", "CHECK_SANCTIONS", "REVIEW_COUNTERPARTIES",
                             "MONITOR_ACCOUNT"]] = Field(default=[], max_length=5)


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ALIAS = re.compile(r"\b[AP]\d+\b")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[,\u00a0\u202f]\d{3})*(?:\.\d+)?")


def _numbers(text: str) -> list[tuple[float, bool]]:
    """(value, is it a percentage) for every number of a text, dates and aliases excluded."""
    text = re.sub(r"\b\d{1,2}:\d{2}\b", " ", _ALIAS.sub(" ", _DATE.sub(" ", text)))
    out = []
    for m in _NUMBER.finditer(text):
        value, after = float(re.sub(r"[^\d.]", "", m.group())), text[m.end():m.end() + 9].lstrip()
        if re.match(r"[kK]\b", after):
            value *= 1e3
        elif re.match(r"[mM]\b", after):
            value *= 1e6
        out.append((value, bool(re.match(r"%|per ?cent", after))))
    return out


def _same(claimed: tuple[float, bool], real: tuple[float, bool]) -> bool:
    (a, a_pct), (b, b_pct) = claimed, real
    if a_pct != b_pct:
        return False
    if a_pct:
        return abs(a - b) <= 0.5
    if float(a).is_integer() and abs(b) < 1000:
        return a == b or (not float(b).is_integer() and a == round(b))
    return abs(a - b) <= 0.01 * abs(b)      # "12,000 GBP" for 12,034


def _proof(cited: list[dict]) -> str:
    # "most_payers_in_7_days" also proves the 7 of "within 7 days".
    return json.dumps([[e["args"], e["data"]] for e in cited], ensure_ascii=False).replace("_", " ")


def check(claim: Claim, evidence: dict[str, dict]) -> str | None:
    """None if the claim passes, else the reason it is refused."""
    if not claim.evidence:
        return "no evidence cited"
    unknown = [e for e in claim.evidence if e not in evidence]
    if unknown:
        return f"evidence {', '.join(unknown)} does not exist"
    cited = [evidence[e] for e in claim.evidence]
    if claim.direction == "mitigating" and all(e["tool"] == "read_references" for e in cited):
        return "text written by the payer cannot clear a payment"
    proof = _proof(cited)
    elsewhere = lambda found: next((f" (it is in {i}: cite {i} if that is what you mean)" for i, e in evidence.items()
                                    if i not in claim.evidence and found(_proof([e]))), "")
    known, tokens = set(_ALIAS.findall(proof)), _ALIAS.findall(claim.text)
    if "P0" in tokens and "P0" in known:
        known |= {"A1", "A2"}       # given to everyone: A1 sent P0 to A2
    for token in tokens:
        if token not in known:
            return f"{token} is not in the cited evidence" + elsewhere(lambda p: token in _ALIAS.findall(p))
    for date in _DATE.findall(claim.text):
        if date not in proof:
            return f"date {date} is not in the cited evidence" + elsewhere(lambda p: date in p)
    available = _numbers(proof)
    for number in _numbers(claim.text):
        if not any(_same(number, real) for real in available):
            return (f"number {number[0]:g}{'%' if number[1] else ''} is not in the cited evidence"
                    + elsewhere(lambda p: any(_same(number, real) for real in _numbers(p))))
    return None


# Above this share of past payments that were laundering, only a person may dismiss.
TOO_RISKY_TO_DISMISS = 0.90


def conclude(report: Report | None, claims: list[dict], evidence: dict[str, dict],
             past_precision: float = 0.0) -> tuple[str, str | None]:
    """Final recommendation, and why it was changed if it was.

    It must rest on at least one verified claim that goes the same way and is
    not just the alert repeated: a high score alone is no reason to escalate.
    And the agent cannot dismiss what the detector almost never gets wrong:
    a missed laundering case costs more than a second look.
    """
    if report is None:
        return "INCONCLUSIVE", "the model did not submit a usable report"
    if report.recommendation == "DISMISS" and past_precision >= TOO_RISKY_TO_DISMISS:
        return "INCONCLUSIVE", (f"the model proposed DISMISS, but {past_precision:.0%} of past payments at this level of risk "
                                "were laundering: an analyst must look")
    needed = {"ESCALATE": "risk", "DISMISS": "mitigating"}.get(report.recommendation)
    if needed is None:
        return report.recommendation, None
    for c in claims:
        if c["status"] == "verified" and c["direction"] == needed and \
                any(evidence[e]["tool"] not in ("alert", "read_references") for e in c["evidence"]):
            return report.recommendation, None
    return "INCONCLUSIVE", (f"the model proposed {report.recommendation}, but no verified {needed} claim "
                            "beyond the alert itself supports it")
