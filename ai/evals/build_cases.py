"""Builds the 50 evaluation cases from the test period of SAML-D.

    python -m evals.build_cases            needs data/SAML-D.csv and data/prepared (see README)

- 24 laundering alerts, 6 per typology;
- 18 false alarms: every one the detector raises on the test period;
- 8 normal payments that a classical rule would have flagged.
This is a hard set on purpose, not a sample of real alerts: 99% of the
detector's alerts are right, so a random sample would hold no innocent case.
"""
from __future__ import annotations

import gzip
import json
from itertools import chain, zip_longest
from pathlib import Path

import numpy as np

from detector.rules import run as run_rules
from training.neighbourhood import Neighbourhood, public_row
from training.prepare import load as load_csv
from training.split import TYPOLOGIES, load, typology_labels

OUT = Path(__file__).parent / "cases.json.gz"


def main(csv="data/SAML-D.csv", prepared="data/prepared") -> None:
    X, meta, vocab, _, _, te = load(prepared)
    meta = {k: meta[k] for k in meta.files}
    y, ts, names = meta["y"], meta["ts"], vocab["laundering_type"]
    kind = typology_labels(meta["kind"], vocab)
    p = np.load(Path(prepared) / "test_predictions.npz")["p"]
    flagged = p >= json.loads(Path("models/metadata.json").read_text())["threshold"]
    test = np.arange(te.start, te.stop)
    amount = np.array(X[:, 0], dtype=np.float64)
    rules = run_rules(meta["sender"], meta["receiver"], ts, amount, amount)[te]
    near = Neighbourhood(meta, (ts[-1] - ts[te.start]) / 86400)
    rng = np.random.default_rng(20261228)

    laundering = []
    for t in range(len(TYPOLOGIES)):        # as many different patterns as possible in each typology
        pool = rng.permutation(test[(kind[te] == t) & flagged])
        by_pattern = [[i for i in pool if meta["kind"][i] == k] for k in dict.fromkeys(meta["kind"][pool])]
        laundering.append([i for i in chain(*zip_longest(*by_pattern)) if i is not None][:6])
    false_alarms = list(test[(y[te] == 0) & flagged])
    ruled = [list(rng.permutation(test[(y[te] == 0) & ~flagged & rules[:, r]])[:4]) for r in (1, 2)]
    guilty = [(i, "laundering") for i in chain(*zip(*laundering))]
    innocent = [(i, "false_alarm") for i in rng.permutation(false_alarms)] + [(i, "rule_alert") for i in chain(*ruled)]
    innocent = [innocent[j] for j in rng.permutation(len(innocent))]
    # Alternated, so that the first N cases are balanced too (run.py --limit N).
    order = [c for c in chain(*zip_longest(guilty, innocent)) if c]

    found = {int(i): near.case(int(i)) for i, _ in order}
    rows = sorted({j for r, _ in found.values() for j in r} | set(found))
    at = {j: n for n, j in enumerate(rows)}
    table = [public_row(r) for r in load_csv(csv)[rows].iter_rows(named=True)]
    cases = [{"id": f"case-{n:02d}", "kind": k, "pattern": names[meta["kind"][i]], "tx": at[int(i)],
              "payments": [at[j] for j in found[int(i)][0]], "full_history": found[int(i)][1],
              "risk": round(float(p[i - te.start]), 6)} for n, (i, k) in enumerate(order, 1)]
    text = json.dumps({
        "source": "SAML-D, Oztas et al., IEEE ICEBE 2023, https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml",
        "license": "CC BY-NC-SA 4.0 (this file only). Changes: small extract, columns renamed, amounts converted from GBP to the payment currency.",
        "transactions": table, "cases": cases}, separators=(",", ":"))
    OUT.write_bytes(gzip.compress(text.encode(), 9, mtime=0))
    print(f"{len(cases)} cases, {len(table):,} payments -> {OUT.name} ({OUT.stat().st_size / 1024:.0f} KB)")
    for c in cases:
        print(c["id"], c["kind"], c["pattern"], c["risk"], len(c["payments"]))


if __name__ == "__main__":
    main()
