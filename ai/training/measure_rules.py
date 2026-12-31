"""How many alerts does each rule raise on the test period, and how many are right?

    python -m training.measure_rules
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detector.rules import RULES, run
from training.split import load


def main(prepared="data/prepared", models="models") -> None:
    X, meta, _, _, _, te = load(prepared)
    amount = np.array(X[:, 0], dtype=np.float64)
    hit = run(meta["sender"], meta["receiver"], meta["ts"], amount, amount)[te]
    y = meta["y"][te] == 1
    model = np.load(Path(prepared) / "test_predictions.npz")["p"] >= json.loads(
        (Path(models) / "metadata.json").read_text())["threshold"]
    row = lambda f: {"alerts": int(f.sum()), "true_alerts": int((f & y).sum()),
                     "precision": round(float(y[f].mean()), 4) if f.any() else None,
                     "recall": round(float((f & y).sum() / y.sum()), 4)}
    result = {n: row(hit[:, i]) for i, n in enumerate(RULES)}
    result["any_rule"], result["model"], result["model_or_rule"] = row(hit.any(1)), row(model), row(model | hit.any(1))
    (Path(models) / "rules.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
