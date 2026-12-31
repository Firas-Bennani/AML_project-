"""Train the production detector and measure it honestly.

    python -m training.train --prepared data/prepared --models models

Stage 1: is this transaction laundering?   (all rows, probability)
Stage 2: if it is, which typology?         (laundering rows only)
The threshold is picked on validation; the test period is only read at the end.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, f1_score

from detector.features import CATEGORICAL, FEATURES, ROW_FEATURES
from training.metrics import best_f1_threshold, report
from training.split import TYPOLOGIES, load, typology_labels

BASE = dict(tree_method="hist", max_bin=128, subsample=0.8, colsample_bytree=0.8, seed=7)


def fit(Xt, yt, Xv, yv, rounds=600, **params):
    types = ["c" if f in CATEGORICAL else "q" for f in params.pop("names")]
    dt = xgb.QuantileDMatrix(Xt, yt, max_bin=128, feature_types=types, enable_categorical=True)
    dv = xgb.QuantileDMatrix(Xv, yv, ref=dt, max_bin=128, feature_types=types, enable_categorical=True)
    m = xgb.train(BASE | params, dt, rounds, evals=[(dv, "valid")],
                  early_stopping_rounds=30, verbose_eval=50)
    return m[: m.best_iteration + 1], types


def predict(m, X, types):
    return m.predict(xgb.DMatrix(X, feature_types=types, enable_categorical=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default="data/prepared")
    ap.add_argument("--models", default="models")
    a = ap.parse_args()
    t0 = time.time()
    X, meta, vocab, tr, va, te = load(a.prepared)
    y, kind = meta["y"], typology_labels(meta["kind"], vocab)
    assert ((kind >= 0) == (y == 1)).all(), "a laundering type is not mapped to a typology"

    Xt = np.array(X[tr])
    # Production data has values the dataset never shows (other countries...).
    # Hiding 5% of categories teaches the model to cope with "unknown".
    rng = np.random.default_rng(7)
    for c in range(len(FEATURES) - len(CATEGORICAL), len(FEATURES)):
        Xt[rng.random(len(Xt)) < 0.05, c] = np.nan
    binary = dict(objective="binary:logistic", eval_metric="aucpr",
                  max_depth=7, eta=0.1, min_child_weight=5)
    model, types = fit(Xt, y[tr], np.array(X[va]), y[va], names=FEATURES, **binary)
    del Xt
    pv, pt = predict(model, X[va], types), predict(model, X[te], types)
    threshold = best_f1_threshold(y[va], pv)

    # Harder question: accounts never involved in laundering seen during training.
    past = slice(0, va.start)
    known = np.unique(np.concatenate([meta["sender"][past][y[past] == 1],
                                      meta["receiver"][past][y[past] == 1]]))
    fresh = ~(np.isin(meta["sender"][te], known) | np.isin(meta["receiver"][te], known))

    # Baselines on the same rows.
    raw = [FEATURES.index(f) for f in ROW_FEATURES + CATEGORICAL]
    m_raw, t_raw = fit(X[tr][:, raw], y[tr], X[va][:, raw], y[va],
                       names=[FEATURES[i] for i in raw], **binary)
    p_raw = predict(m_raw, X[te][:, raw], t_raw)

    # Stage 2
    pos = lambda s: np.flatnonzero(y[s] == 1) + s.start
    it, iv, ie = pos(tr), pos(va), pos(te)
    typ, ttypes = fit(X[it], kind[it], X[iv], kind[iv], names=FEATURES, rounds=300,
                      objective="multi:softprob", num_class=len(TYPOLOGIES),
                      eval_metric="mlogloss", max_depth=5, eta=0.08)
    kp = predict(typ, X[ie], ttypes).argmax(1)

    names = np.array(vocab["laundering_type"])
    flagged = pt >= threshold
    per_type = {n: {"n": int(m.sum()), "recall": round(float(flagged[m].mean()), 3)}
                for n in names if (m := (names[meta["kind"][te]] == n) & (y[te] == 1)).any()}
    day = lambda i: str(np.datetime64(int(meta["ts"][i]), "s"))[:10]
    result = {
        "dataset": "SAML-D (synthetic), 9,504,852 transactions",
        "split": {"train": [day(tr.start), day(tr.stop - 1)], "validation": [day(va.start), day(va.stop - 1)],
                  "test": [day(te.start), day(te.stop - 1)]},
        "test": report(y[te], pt, threshold),
        "test_accounts_never_seen_laundering": report(y[te][fresh], pt[fresh], threshold),
        "baseline_amount_only": report(y[te], X[te][:, 0]),
        "baseline_xgboost_without_history": report(y[te], p_raw, best_f1_threshold(y[va], predict(m_raw, X[va][:, raw], t_raw))),
        "recall_by_pattern": per_type,
        "typology": {"macro_f1": float(f1_score(kind[ie], kp, average="macro")),
                     "accuracy": float((kind[ie] == kp).mean()),
                     "labels": list(TYPOLOGIES), "confusion": confusion_matrix(kind[ie], kp).tolist()},
        "top_features": sorted(((k, round(v, 1)) for k, v in zip(
            [FEATURES[int(f[1:])] for f in model.get_score(importance_type="gain")],
            model.get_score(importance_type="gain").values())), key=lambda z: -z[1])[:10],
        "train_seconds": round(time.time() - t0),
    }
    out = Path(a.models)
    out.mkdir(exist_ok=True)
    model.save_model(out / "risk.ubj")
    typ.save_model(out / "typology.ubj")
    (out / "metadata.json").write_text(json.dumps({
        "version": "2.0.0", "features": FEATURES, "categorical": CATEGORICAL,
        "vocab": {c: vocab[c] for c in CATEGORICAL}, "typologies": list(TYPOLOGIES),
        "threshold": threshold, "amount_currency": "GBP"}, indent=1))
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(Path(a.prepared) / "test_predictions.npz", p=pt.astype(np.float32))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
