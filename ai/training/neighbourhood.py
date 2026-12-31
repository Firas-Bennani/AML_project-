"""Payments around one transaction, with the limits the backend applies
(backend/app/services/casefile.py), but read from the prepared dataset."""
from __future__ import annotations

import numpy as np

from detector.features import MAX_HISTORY, WINDOW_DAYS
from detector.fx import TO_GBP
from detector.model import COUNTRY, CURRENCY, METHOD
from investigator.case import MAX_COUNTERPARTIES, MAX_PER_SIDE

_inv = lambda d: {v: k for k, v in d.items()}
_CURRENCY, _COUNTRY, _METHOD = _inv(CURRENCY), _inv(COUNTRY), _inv(METHOD)


class Neighbourhood:
    def __init__(self, meta, days: int) -> None:
        """`days`: how far back from the last transaction rows can be asked for."""
        self.ts, self.S, self.R = meta["ts"], meta["sender"], meta["receiver"]
        self.lo = int(np.searchsorted(self.ts, self.ts[-1] - (days + WINDOW_DAYS) * 86400))
        self.order = [(col, np.argsort(col[self.lo:], kind="stable") + self.lo) for col in (self.S, self.R)]
        self.keys = [col[o] for col, o in self.order]

    def _side(self, account, side: int, i: int, limit: int) -> np.ndarray:
        keys, o = self.keys[side], self.order[side][1]
        rows = o[np.searchsorted(keys, account):np.searchsorted(keys, account, "right")]
        rows = rows[(rows < i) & (self.ts[rows] >= self.ts[i] - WINDOW_DAYS * 86400)]
        return rows[-limit:]

    def history(self, i: int) -> set[int]:
        """What the detector needs: 90 days of both accounts."""
        return {int(j) for a in (self.S[i], self.R[i]) for side in (0, 1) for j in self._side(a, side, i, MAX_HISTORY)}

    def case(self, i: int) -> tuple[list[int], list[str]]:
        """(rows, accounts whose history is complete)"""
        both, rows, full = (self.S[i], self.R[i]), set(), []
        for a in both:
            sides = [self._side(a, side, i, MAX_HISTORY) for side in (0, 1)]
            rows |= {int(j) for s in sides for j in s}
            if max(map(len, sides)) < MAX_HISTORY:
                full.append(str(a))
        near = dict.fromkeys(a for j in sorted(rows, reverse=True) for a in (self.S[j], self.R[j]) if a not in both)
        for a in list(near)[:MAX_COUNTERPARTIES]:
            sides = [self._side(a, side, i, MAX_PER_SIDE) for side in (0, 1)]
            rows |= {int(j) for s in sides for j in s}
            if max(map(len, sides)) < MAX_PER_SIDE:
                full.append(str(a))
        return sorted(rows), full


def public_row(r: dict) -> dict:
    """A dataset row as the platform stores it: ISO codes, amount in the payment currency."""
    currency = _CURRENCY[r["payment_currency"]]
    return {"t": r["ts"].isoformat(), "from": str(r["Sender_account"]), "to": str(r["Receiver_account"]),
            "amount": round(r["Amount"] / TO_GBP[currency], 2), "currency": currency,
            "received_currency": _CURRENCY[r["received_currency"]], "method": _METHOD[r["payment_type"]],
            "from_country": _COUNTRY[r["sender_country"]], "to_country": _COUNTRY[r["receiver_country"]]}
