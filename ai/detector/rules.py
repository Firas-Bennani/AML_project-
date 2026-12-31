"""Explicit AML scenarios that run next to the model.

Why: the model only knows the patterns of its training data (SAML-D never
simulates deposits kept just under a reporting threshold, for instance). A rule
states exactly what it looks for, so an alert is explainable even when the
pattern is new to the model. Same function for the offline measurement
(training/measure_rules.py) and for the API.
"""
from __future__ import annotations

import numpy as np

from detector.features import njit

REPORTING_THRESHOLD = 10_000   # in the payment currency
RULES = {
    "THRESHOLD_AVOIDANCE": "3 or more payments between 90% and 100% of the 10,000 reporting threshold in 30 days",
    "FAN_IN": "Money received from 10 or more different accounts in 7 days",
    "PASS_THROUGH": "Between 80% and 105% of at least 5,000 GBP received in the last 72 hours is sent on",
}
_DAY = 86400


@njit(cache=False)
def _run(sender, receiver, ts, amt, original, n_accounts, start):
    m = len(ts)
    out = np.zeros((m - start, 3), dtype=np.bool_)
    last_out = np.full(n_accounts, -1, dtype=np.int64)
    last_in = np.full(n_accounts, -1, dtype=np.int64)
    prev_out = np.full(m, -1, dtype=np.int64)
    prev_in = np.full(m, -1, dtype=np.int64)
    stamp = np.full(n_accounts, -1, dtype=np.int64)
    for i in range(m):
        s, r, now = sender[i], receiver[i], ts[i]
        if i >= start:
            near = 0.9 * REPORTING_THRESHOLD <= original[i] < REPORTING_THRESHOLD
            if near:
                n = 1
                j = last_out[s]
                while j >= 0 and now - ts[j] <= 30 * _DAY and n < 3:
                    n += 0.9 * REPORTING_THRESHOLD <= original[j] < REPORTING_THRESHOLD
                    j = prev_out[j]
                out[i - start, 0] = n >= 3
            stamp[s] = i
            n = 1
            j = last_in[r]
            while j >= 0 and now - ts[j] <= 7 * _DAY and n < 10:
                if stamp[sender[j]] != i:
                    stamp[sender[j]] = i
                    n += 1
                j = prev_in[j]
            out[i - start, 1] = n >= 10
            got = 0.0
            j = last_in[s]
            while j >= 0 and now - ts[j] <= 3 * _DAY:
                got += amt[j]
                j = prev_in[j]
            if got >= 5000:
                sent = amt[i]
                j = last_out[s]
                while j >= 0 and now - ts[j] <= 3 * _DAY:
                    sent += amt[j]
                    j = prev_out[j]
                out[i - start, 2] = 0.8 * got <= sent <= 1.05 * got
        prev_out[i], last_out[s] = last_out[s], i
        prev_in[i], last_in[r] = last_in[r], i
    return out


def run(sender, receiver, ts, amount_gbp, amount_original, start: int = 0) -> np.ndarray:
    """Boolean matrix [rows from `start`, rule] in the order of RULES."""
    ids, codes = np.unique(np.concatenate([np.asarray(sender), np.asarray(receiver)]), return_inverse=True)
    codes, n = codes.astype(np.int64), len(sender)
    return _run(codes[:n], codes[n:], np.asarray(ts, dtype=np.int64),
                np.asarray(amount_gbp, dtype=np.float64), np.asarray(amount_original, dtype=np.float64),
                len(ids), start)
