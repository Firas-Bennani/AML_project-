"""What is usual? Percentiles of key features over the training period, for
normal and for laundering payments. The agent uses them as a base rate.

    python -m training.population
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detector.features import FEATURES
from training.split import load

METRICS = ["amount", "sender_out_count", "sender_out_counterparties", "sender_in_count", "sender_in_counterparties",
           "receiver_in_count", "receiver_in_counterparties", "receiver_out_count", "pair_count", "pair_gap_h",
           "amount_vs_sender_mean", "amount_vs_receiver_mean", "sender_in_gap_h", "sender_pass_through"]


def main(prepared="data/prepared", out="models/population.json") -> None:
    X, meta, _, tr, _, _ = load(prepared)
    y = meta["y"][tr]
    rng = np.random.default_rng(3)
    rows = {"normal": np.sort(rng.choice(np.flatnonzero(y == 0), 500_000, replace=False)), "laundering": np.flatnonzero(y == 1)}
    table = {}
    for m in METRICS:
        col = np.asarray(X[tr.start:tr.stop, FEATURES.index(m)])
        table[m] = {}
        for group, r in rows.items():
            v = col[r]
            seen = v[~np.isnan(v)]
            table[m][group] = {"missing": round(float(np.isnan(v).mean()), 4),
                               "percentiles": [float(f"{q:.6g}") for q in np.percentile(seen, range(0, 101))]}
    Path(out).write_text(json.dumps({"period": "training", "sizes": {g: len(r) for g, r in rows.items()}, "metrics": table}))
    print({g: len(r) for g, r in rows.items()}, "->", out)


if __name__ == "__main__":
    main()
