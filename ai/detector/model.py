"""Loads the trained models and scores one transaction with its history."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb

from detector.features import MAX_HISTORY, WINDOW_DAYS, compute
from detector.fx import to_gbp
from detector.rules import RULES, run as run_rules
from detector.schemas import Reason, ScoreRequest, ScoreResponse, Tx

CURRENCY = {"GBP": "UK pounds", "EUR": "Euro", "USD": "US dollar", "JPY": "Yen", "CHF": "Swiss franc",
            "AED": "Dirham", "TRY": "Turkish lira", "MAD": "Moroccan dirham", "INR": "Indian rupee",
            "PKR": "Pakistani rupee", "NGN": "Naira", "MXN": "Mexican Peso", "ALL": "Albanian lek"}
COUNTRY = {"AL": "Albania", "AT": "Austria", "FR": "France", "DE": "Germany", "IN": "India", "IT": "Italy",
           "JP": "Japan", "MX": "Mexico", "MA": "Morocco", "NL": "Netherlands", "NG": "Nigeria",
           "PK": "Pakistan", "ES": "Spain", "CH": "Switzerland", "TR": "Turkey", "AE": "UAE",
           "GB": "UK", "US": "USA"}
METHOD = {"ACH": "ACH", "CASH_DEPOSIT": "Cash Deposit", "CASH_WITHDRAWAL": "Cash Withdrawal",
          "CHEQUE": "Cheque", "CREDIT_CARD": "Credit card", "CROSS_BORDER": "Cross-border",
          "DEBIT_CARD": "Debit card"}

LABELS = {
    "amount": "Amount (GBP)", "hour": "Hour of day", "day_of_week": "Day of week",
    "cross_border": "Cross-border payment", "currency_change": "Currency changes on the way",
    "sender_out_count": "Payments sent by the sender (90 days)",
    "sender_out_sum": "Total sent by the sender (90 days)",
    "sender_out_mean": "Sender's average payment", "sender_out_max": "Sender's largest payment",
    "sender_out_counterparties": "Different accounts the sender paid",
    "sender_out_gap_h": "Hours since the sender's previous payment",
    "sender_in_count": "Payments received by the sender (90 days)",
    "sender_in_sum": "Total received by the sender (90 days)",
    "sender_in_counterparties": "Different accounts that paid the sender",
    "sender_in_gap_h": "Hours since the sender last received money",
    "receiver_in_count": "Payments received by the receiver (90 days)",
    "receiver_in_sum": "Total received by the receiver (90 days)",
    "receiver_in_counterparties": "Different accounts that paid the receiver",
    "receiver_in_gap_h": "Hours since the receiver last received money",
    "receiver_out_count": "Payments sent by the receiver (90 days)",
    "receiver_out_sum": "Total sent by the receiver (90 days)",
    "receiver_out_gap_h": "Hours since the receiver last sent money",
    "pair_count": "Earlier payments between these two accounts",
    "pair_gap_h": "Hours since the last payment between them",
    "amount_vs_sender_mean": "Amount / sender's average payment",
    "amount_vs_receiver_mean": "Amount / receiver's average receipt",
    "amount_vs_last_received": "Amount / last amount the sender received",
    "sender_pass_through": "Share of money received that is sent on",
    "payment_type": "Payment method", "payment_currency": "Currency sent",
    "received_currency": "Currency received", "sender_country": "Sender's country",
    "receiver_country": "Receiver's country",
}


def percent(p: float) -> str:
    """A model is never certain: 0.99999 is written ">99.9%", not "100.0%"."""
    return ">99.9%" if p > 0.9995 else f"{p:.1%}"


class Detector:
    def __init__(self, folder: Path, threshold: float | None = None) -> None:
        self.meta = json.loads((folder / "metadata.json").read_text())
        self.features = self.meta["features"]
        self.threshold = self.meta["threshold"] if threshold is None else threshold
        self.version = self.meta["version"]
        self.risk = xgb.Booster(model_file=str(folder / "risk.ubj"))
        self.typology = xgb.Booster(model_file=str(folder / "typology.ubj"))
        self.types = ["c" if f in self.meta["categorical"] else "q" for f in self.features]
        population = folder / "population.json"
        self.population = json.loads(population.read_text())["metrics"] if population.exists() else {}
        record = folder / "track_record.json"
        self.record = json.loads(record.read_text())["levels"] if record.exists() else []
        self.codes = {c: {v: i for i, v in enumerate(vs)} for c, vs in self.meta["vocab"].items()}

    def _code(self, column: str, names: dict, value: str | None) -> float:
        """Category number, or NaN (= unknown) for a value the model never learned."""
        return self.codes[column].get(names.get((value or "").upper()), math.nan)

    def vector(self, req: ScoreRequest) -> tuple[np.ndarray, list[str]]:
        tx = req.transaction
        # Only the past counts, whatever the caller sends.
        past = {h.id: h for h in req.history if h.id != tx.id and h.timestamp <= tx.timestamp}
        rows: list[Tx] = sorted(past.values(), key=lambda h: h.timestamp) + [tx]
        args = ([r.sender_account for r in rows], [r.receiver_account for r in rows],
                [int(r.timestamp.timestamp()) for r in rows], [to_gbp(r.amount, r.currency) for r in rows])
        hist = compute(*args, start=len(rows) - 1)[0]
        hits = run_rules(*args, [r.amount for r in rows], start=len(rows) - 1)[0]
        received = tx.received_currency or tx.currency
        known = tx.sender_country and tx.receiver_country
        cross = float(tx.sender_country.upper() != tx.receiver_country.upper()) if known else math.nan
        row = [to_gbp(tx.amount, tx.currency), tx.timestamp.hour, tx.timestamp.weekday(), cross,
               float(received.upper() != tx.currency.upper())]
        cats = [self._code("payment_type", METHOD, tx.payment_method),
                self._code("payment_currency", CURRENCY, tx.currency),
                self._code("received_currency", CURRENCY, received),
                self._code("sender_country", COUNTRY, tx.sender_country),
                self._code("receiver_country", COUNTRY, tx.receiver_country)]
        return (np.concatenate([row, hist, cats]).astype(np.float32),
                [name for name, hit in zip(RULES, hits) if hit])

    def score(self, req: ScoreRequest) -> tuple[ScoreResponse, dict]:
        x, rule_hits = self.vector(req)
        d = xgb.DMatrix(x[None], feature_types=self.types, enable_categorical=True)
        risk = float(self.risk.predict(d)[0])
        kinds = self.typology.predict(d)[0]
        impact = self.risk.predict(d, pred_contribs=True)[0][:-1]
        top = [i for i in np.argsort(-impact)[:5] if impact[i] > 0]
        cat = set(self.meta["categorical"])
        value = lambda i: None if math.isnan(x[i]) or self.features[i] in cat else round(float(x[i]), 4)
        return ScoreResponse(
            transaction_id=req.transaction.id, risk_score=risk, flagged=risk >= self.threshold,
            threshold=self.threshold, model_version=self.version, rule_hits=rule_hits,
            typologies={t: risk * float(k) for t, k in zip(self.meta["typologies"], kinds)},
            reasons=[Reason(feature=self.features[i], label=LABELS[self.features[i]], value=value(i),
                            impact=round(float(impact[i]), 3)) for i in top],
        ), dict(zip(self.features, x.tolist()))


__all__ = ["Detector", "MAX_HISTORY", "WINDOW_DAYS"]
