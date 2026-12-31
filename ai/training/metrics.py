from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def report(y, p, threshold=None) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    r = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
         "pr_auc": float(average_precision_score(y, p))}
    for k in (100, 1000):
        r[f"precision_at_{k}"] = float(y[order[:k]].mean())
        r[f"recall_at_{k}"] = float(y[order[:k]].sum() / y.sum())
    if threshold is not None:
        flag = p >= threshold
        tp = int((flag & (y == 1)).sum())
        r |= {"threshold": float(threshold), "alerts": int(flag.sum()), "true_alerts": tp,
              "precision": tp / max(int(flag.sum()), 1), "recall": tp / int(y.sum())}
        r["f1"] = 2 * r["precision"] * r["recall"] / max(r["precision"] + r["recall"], 1e-9)
    return r


def best_f1_threshold(y, p) -> float:
    order = np.argsort(-p, kind="stable")
    tp = np.cumsum(np.asarray(y)[order])
    f1 = 2 * tp / (np.arange(1, len(tp) + 1) + tp[-1])
    return float(p[order[int(np.argmax(f1))]])
