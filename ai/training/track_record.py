"""How often was the detector right at each level of risk?

    python -m training.track_record

Measured on the validation period, never on the test period: the evaluation
cases come from there. The agent uses it to know how much a score is worth.
The threshold was chosen on this same period, so the figures are a little kind.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from training.split import load

LEVELS = [0.99, 0.9, 0.5]       # then the alert threshold, then everything below it


def main(prepared="data/prepared", models="models") -> None:
    X, meta, _, _, va, _ = load(prepared)
    y = meta["y"][va]
    model = xgb.Booster(model_file=f"{models}/risk.ubj")
    p = model.inplace_predict(np.asarray(X[va.start:va.stop]))
    floor, top, rows = json.loads(Path(models, "metadata.json").read_text())["threshold"], 1.01, []
    for low in [*LEVELS, floor, 0.0]:
        band = (p >= low) & (p < top)
        rows.append({"from": low, "payments": int(band.sum()), "laundering": int(y[band].sum())})
        top = low
    Path(models, "track_record.json").write_text(json.dumps({"period": "validation", "levels": rows}, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
