"""The case file: everything the agent can see, and nothing else.

Two protections live here, in code, so they do not depend on the LLM:
- names and account numbers are replaced by aliases (A1, A2...) before anything
  is sent to a model. A1 is always the sender of the alert, A2 the receiver;
- only payments made before the alert are kept.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from detector.fx import to_gbp
from detector.model import LABELS, Detector, percent
from detector.rules import RULES
from detector.schemas import CaseRequest, ScoreRequest

# How much of the neighbourhood is loaded (same values in backend/app/services/casefile.py).
MAX_COUNTERPARTIES = 40     # accounts around the alert whose own payments are loaded
MAX_PER_SIDE = 60           # payments sent, and received, by each of them


@dataclass(frozen=True)
class Payment:
    id: str
    when: datetime
    sender: str
    receiver: str
    amount: float
    currency: str
    gbp: float
    method: str
    route: str
    reference: str

    def __str__(self) -> str:
        gbp = "" if self.currency == "GBP" else f" ({self.gbp:.0f} GBP)"
        return (f"{self.id} {self.when:%Y-%m-%d %H:%M} {self.sender}->{self.receiver} "
                f"{self.amount:.2f} {self.currency}{gbp} {self.method} {self.route}")


def clean_text(text: str | None) -> str:
    """One short line, no control characters."""
    return re.sub(r"\s+", " ", "".join(c if c.isprintable() else " " for c in text or "")).strip()[:140]


class Case:
    def __init__(self, req: CaseRequest, detector: Detector) -> None:
        tx = req.transaction
        past = {p.id: p for p in req.payments if p.id != tx.id and p.timestamp <= tx.timestamp}
        rows = sorted(past.values(), key=lambda p: (p.timestamp, p.id))
        self.accounts: dict[str, str] = {}          # real account -> alias
        near = [p for p in rows if {p.sender_account, p.receiver_account} & {tx.sender_account, tx.receiver_account}]
        for account in [tx.sender_account, tx.receiver_account,
                        *(a for p in near + rows for a in (p.sender_account, p.receiver_account))]:
            self.accounts.setdefault(account, f"A{len(self.accounts) + 1}")
        self.full = {self.accounts[a] for a in req.full_history if a in self.accounts}
        self.payments = [self._payment(p, f"P{i}") for i, p in enumerate(rows, 1)]
        self.alert = self._payment(tx, "P0")
        self.payment_ids = {"P0": tx.id, **{f"P{i}": p.id for i, p in enumerate(rows, 1)}}
        self.score, self.features = detector.score(ScoreRequest(transaction=tx, history=rows))
        self.population = detector.population
        # How often the detector was right at this level of risk, on past data.
        self.record = next((r for r in detector.record if self.score.risk_score >= r["from"]), None)

    def _payment(self, p, alias: str) -> Payment:
        return Payment(alias, p.timestamp.replace(tzinfo=None), self.accounts[p.sender_account],
                       self.accounts[p.receiver_account], round(p.amount, 2), p.currency.upper(),
                       to_gbp(p.amount, p.currency), p.payment_method or "UNKNOWN",
                       f"{p.sender_country or '??'}>{p.receiver_country or '??'}", clean_text(p.reference))

    def known(self, alias: str) -> str:
        if alias not in self.accounts.values():
            raise ValueError(f"unknown account {alias}: this case has A1 to A{len(self.accounts)}")
        return alias

    def coverage(self, alias: str) -> str:
        return "complete" if alias in self.full else "partial: other payments of this account may exist"

    def sent(self, alias: str) -> list[Payment]:
        return [p for p in self.payments if p.sender == alias]

    def received(self, alias: str) -> list[Payment]:
        return [p for p in self.payments if p.receiver == alias]

    def _track_record(self) -> str:
        if self.record is None:
            return "unknown"
        r = self.record
        level = f"risk of {percent(r['from'])} or more" if r["from"] else "risk below the alert threshold"
        return f"{r['laundering']:,} of {r['payments']:,} past payments at this level ({level}) were laundering"

    @property
    def past_precision(self) -> float:
        return self.record["laundering"] / self.record["payments"] if self.record else 0.0

    def card(self) -> dict:
        """The alert itself: first piece of evidence of every investigation."""
        s = self.score
        return {
            "alert_payment": str(self.alert), "sender": "A1", "receiver": "A2",
            "detector_risk": percent(s.risk_score), "alert_threshold": percent(s.threshold),
            "detector_track_record": self._track_record(),
            "closest_pattern": max(s.typologies, key=s.typologies.get),
            "raised_the_score": [f"{LABELS[r.feature]}{'' if r.value is None else f' = {r.value:g}'}" for r in s.reasons],
            "rules_matched": [RULES[r] for r in s.rule_hits],
            "accounts_in_case": len(self.accounts), "payments_in_case": len(self.payments) + 1,
            "payment_references": sum(1 for p in [*self.payments, self.alert] if p.reference),
        }
