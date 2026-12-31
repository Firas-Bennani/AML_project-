"""Transaction features, computed by ONE function for training and serving.

`compute()` walks a time-ordered list of transactions and describes each one
using only what happened before it. Training runs it over 9.5M rows; the API
runs the very same code over the short history of the two accounts involved.
Sharing the code is what prevents training/serving skew.

Rules that keep both sides identical:
  * history is limited to WINDOW_DAYS and to the MAX_HISTORY latest
    transactions of each kind (sender out, sender in, receiver in, receiver out);
  * a missing value is NaN, which XGBoost handles natively.
"""
from __future__ import annotations

import numpy as np

try:  # numba is only needed to train; serving a few hundred rows is fine without
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)

WINDOW_DAYS = 90
MAX_HISTORY = 200
_WINDOW_S = WINDOW_DAYS * 86400

HISTORY_FEATURES = [
    "sender_out_count", "sender_out_sum", "sender_out_mean", "sender_out_max",
    "sender_out_counterparties", "sender_out_gap_h",
    "sender_in_count", "sender_in_sum", "sender_in_counterparties", "sender_in_gap_h",
    "receiver_in_count", "receiver_in_sum", "receiver_in_counterparties", "receiver_in_gap_h",
    "receiver_out_count", "receiver_out_sum", "receiver_out_gap_h",
    "pair_count", "pair_gap_h",
    "amount_vs_sender_mean", "amount_vs_receiver_mean",
    "amount_vs_last_received", "sender_pass_through",
]
ROW_FEATURES = ["amount", "hour", "day_of_week", "cross_border", "currency_change"]
CATEGORICAL = [
    "payment_type", "payment_currency", "received_currency",
    "sender_country", "receiver_country",
]
FEATURES = ROW_FEATURES + HISTORY_FEATURES + CATEGORICAL


@njit(cache=False)
def _walk(first, link, other, ts, amt, now, stamp, token):
    """Aggregate one chain of past transactions, newest first."""
    n = 0
    total = 0.0
    biggest = np.nan
    unique = 0
    j = first
    while j >= 0 and n < MAX_HISTORY and now - ts[j] <= _WINDOW_S:
        n += 1
        total += amt[j]
        if n == 1 or amt[j] > biggest:
            biggest = amt[j]
        if stamp[other[j]] != token:
            stamp[other[j]] = token
            unique += 1
        j = link[j]
    if n == 0:
        return 0, 0.0, np.nan, 0, np.nan, np.nan
    return n, total, biggest, unique, (now - ts[first]) / 3600.0, amt[first]


@njit(cache=False)
def _compute(sender, receiver, ts, amt, n_accounts, start):
    m = len(ts)
    out = np.empty((m - start, 23), dtype=np.float32)
    last_out = np.full(n_accounts, -1, dtype=np.int64)
    last_in = np.full(n_accounts, -1, dtype=np.int64)
    prev_out = np.full(m, -1, dtype=np.int64)
    prev_in = np.full(m, -1, dtype=np.int64)
    stamp = np.zeros(n_accounts, dtype=np.int64)
    token = 0
    for i in range(m):
        s, r, now, a = sender[i], receiver[i], ts[i], amt[i]
        if i >= start:
            f = out[i - start]
            so = _walk(last_out[s], prev_out, receiver, ts, amt, now, stamp, token + 1)
            si = _walk(last_in[s], prev_in, sender, ts, amt, now, stamp, token + 2)
            ri = _walk(last_in[r], prev_in, sender, ts, amt, now, stamp, token + 3)
            ro = _walk(last_out[r], prev_out, receiver, ts, amt, now, stamp, token + 4)
            token += 4
            pair_n = 0
            pair_gap = np.nan
            j = last_out[s]
            k = 0
            while j >= 0 and k < MAX_HISTORY and now - ts[j] <= _WINDOW_S:
                k += 1
                if receiver[j] == r:
                    if pair_n == 0:
                        pair_gap = (now - ts[j]) / 3600.0
                    pair_n += 1
                j = prev_out[j]
            so_mean = so[1] / so[0] if so[0] else np.nan
            ri_mean = ri[1] / ri[0] if ri[0] else np.nan
            f[0], f[1], f[2], f[3], f[4], f[5] = so[0], so[1], so_mean, so[2], so[3], so[4]
            f[6], f[7], f[8], f[9] = si[0], si[1], si[3], si[4]
            f[10], f[11], f[12], f[13] = ri[0], ri[1], ri[3], ri[4]
            f[14], f[15], f[16] = ro[0], ro[1], ro[4]
            f[17], f[18] = pair_n, pair_gap
            f[19] = a / so_mean if so[0] and so_mean > 0 else np.nan
            f[20] = a / ri_mean if ri[0] and ri_mean > 0 else np.nan
            f[21] = a / si[5] if si[0] and si[5] > 0 else np.nan
            f[22] = (so[1] + a) / si[1] if si[0] and si[1] > 0 else np.nan
        prev_out[i] = last_out[s]
        last_out[s] = i
        prev_in[i] = last_in[r]
        last_in[r] = i
    return out


def compute(sender, receiver, ts, amount, start: int = 0) -> np.ndarray:
    """History features for rows `start:` of a time-ordered transaction list.

    sender/receiver: any hashable account ids. ts: seconds. amount: one currency.
    """
    sender, receiver = np.asarray(sender), np.asarray(receiver)
    ts = np.asarray(ts, dtype=np.int64)
    if len(ts) > 1 and (np.diff(ts) < 0).any():
        raise ValueError("transactions must be sorted by time")
    ids, codes = np.unique(np.concatenate([sender, receiver]), return_inverse=True)
    codes = codes.astype(np.int64)
    n = len(sender)
    return _compute(codes[:n], codes[n:], ts,
                    np.asarray(amount, dtype=np.float64), len(ids), start)
