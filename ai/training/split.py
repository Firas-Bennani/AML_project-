"""Time-based split shared by every experiment, so results are comparable."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WARMUP_DAYS = 30        # first month: accounts have no history yet, not used to train
TRAIN_END, VALID_END = 0.70, 0.85   # share of transactions, in time order

# SAML-D's 17 laundering patterns grouped into the platform's typologies.
TYPOLOGIES = {
    "structuring": ["Structuring", "Cash_Withdrawal", "Deposit-Send"],
    "smurfing": ["Smurfing", "Fan_In", "Fan_Out", "Gather-Scatter", "Scatter-Gather"],
    "layering": ["Layered_Fan_In", "Layered_Fan_Out", "Cycle", "Bipartite", "Stacked Bipartite"],
    "other": ["Single_large", "Behavioural_Change_1", "Behavioural_Change_2", "Over-Invoicing"],
}


def load(prepared: str):
    p = Path(prepared)
    X = np.load(p / "X.npy", mmap_mode="r")
    meta = np.load(p / "meta.npz")
    vocab = json.loads((p / "vocab.json").read_text())
    n = len(X)
    warm = int(np.searchsorted(meta["ts"], meta["ts"][0] + WARMUP_DAYS * 86400))
    return X, meta, vocab, slice(warm, int(n * TRAIN_END)), \
        slice(int(n * TRAIN_END), int(n * VALID_END)), slice(int(n * VALID_END), n)


def typology_labels(kind, vocab):
    """-1 for normal transactions, else index in TYPOLOGIES. Fails on unknown names."""
    names = vocab["laundering_type"]
    table = np.full(len(names), -1)
    for t, members in enumerate(TYPOLOGIES.values()):
        for m in members:
            table[names.index(m)] = t
    return table[kind]
