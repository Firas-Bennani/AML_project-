"""Stress test: can the detector catch a family of laundering it never saw?

For each typology, every example of it is removed from training and validation,
the model is retrained, and we look at the test period.

    python -m training.unseen_patterns
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detector.features import FEATURES
from training.metrics import best_f1_threshold, report
from training.split import TYPOLOGIES, load, typology_labels
from training.train import fit, predict


def main(prepared="data/prepared", out="models/unseen_patterns.json") -> None:
    X, meta, vocab, tr, va, te = load(prepared)
    y, kind = meta["y"], typology_labels(meta["kind"], vocab)
    rng = np.random.default_rng(7)
    result = {}
    for t, name in enumerate(TYPOLOGIES):
        def rows(s, keep_neg):
            idx = np.arange(s.start, s.stop)
            hidden = kind[s] == t
            return idx[~hidden & ((y[s] == 1) | (rng.random(len(idx)) < keep_neg))]
        it, iv = rows(tr, 0.3), rows(va, 1.0)   # 30% of normal rows: 3x faster
        m, types = fit(X[it], y[it], X[iv], y[iv], rounds=200, names=FEATURES,
                       objective="binary:logistic", eval_metric="aucpr",
                       max_depth=7, eta=0.15, min_child_weight=5)
        thr = best_f1_threshold(y[iv], predict(m, X[iv], types))
        p = predict(m, X[te], types)
        only = (y[te] == 0) | (kind[te] == t)
        result[name] = report(y[te][only], p[only], thr)
        print(name, {k: round(result[name][k], 3) for k in ("pr_auc", "recall", "precision")}, flush=True)
        Path(out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
