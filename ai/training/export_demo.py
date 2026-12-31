"""Cut a small, real slice of the SAML-D test period for the demo database.

Each "live" transaction comes with the full 90-day history of both accounts, so
the platform computes exactly the features the model was tested on, and each alert
with the payments of the accounts around it, for the investigation agent. Two known
mistakes of the model (a miss and a false alarm) are included on purpose.

    python -m training.export_demo --csv data/SAML-D.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.neighbourhood import Neighbourhood, public_row
from training.prepare import load as load_csv
from training.split import TYPOLOGIES, load, typology_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/SAML-D.csv")
    ap.add_argument("--prepared", default="data/prepared")
    ap.add_argument("--out", default="../backend/demo/transactions.json")
    a = ap.parse_args()
    X, meta, vocab, _, _, te = load(a.prepared)
    meta = {k: meta[k] for k in meta.files}
    y, ts, S, R = meta["y"], meta["ts"], meta["sender"], meta["receiver"]
    kind = typology_labels(meta["kind"], vocab)
    p = np.load(Path(a.prepared) / "test_predictions.npz")["p"]
    thr = json.loads(Path("models/metadata.json").read_text())["threshold"]
    rng = np.random.default_rng(11)

    near = Neighbourhood(meta, 50)
    history = near.history

    # Last week of the test period only: the demo looks like "this week's work".
    week = np.arange(int(np.searchsorted(ts, ts[-1] - 7 * 86400)), te.stop)
    flag = p[week - te.start] >= thr
    pools = [(week[(kind[week] == t) & flag], 4) for t in range(len(TYPOLOGIES))]
    all_te = np.arange(te.start, te.stop)
    f_all = p >= thr
    pools += [(week[(y[week] == 1) & ~flag], 1), (week[(y[week] == 0) & flag], 1), (week[(y[week] == 0) & ~flag], 44)]
    live: list[int] = []
    for pool, want in pools:
        got = 0
        for i in rng.permutation(pool):
            if got == want:
                break
            if 3 <= len(history(i)) <= 90:
                live.append(int(i)); got += 1
        print(f"pool of {len(pool):,}: kept {got}/{want}")
    need = set(live) | {j for i in live for j in history(i)}
    for i in live:      # the agent also looks at the accounts around an alert
        if p[i - te.start] >= thr:
            need |= set(near.case(i)[0])
    need = sorted(need)
    df = load_csv(a.csv)[need]
    rows = []
    for j, r in zip(need, df.iter_rows(named=True)):
        rows.append(public_row(r) | {
            "live": j in set(live),
            **({"truth": r["Laundering_type"] if r["Is_laundering"] else "normal",
                "expected_score": round(float(p[j - te.start]), 6)} if j in set(live) else {}),
        })
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "source": "SAML-D, Oztas et al., IEEE ICEBE 2023, https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml",
        "license": "CC BY-NC-SA 4.0 (this file only). Changes: small extract, columns renamed, amounts converted from GBP to the payment currency.",
        "transactions": rows}, separators=(",", ":")))
    print(f"{len(live)} live + {len(need) - len(live)} history rows -> {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
