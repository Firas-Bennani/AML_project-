"""SAML-D.csv -> feature matrix on disk (about 1 minute, 5 GB RAM).

    python -m training.prepare --csv data/SAML-D.csv --out data/prepared
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from detector.features import CATEGORICAL, FEATURES, ROW_FEATURES, compute

RENAME = {
    "Payment_type": "payment_type", "Payment_currency": "payment_currency",
    "Received_currency": "received_currency", "Sender_bank_location": "sender_country",
    "Receiver_bank_location": "receiver_country",
}


def load(csv: str) -> pl.DataFrame:
    df = pl.read_csv(csv, schema_overrides={"Amount": pl.Float64, "Is_laundering": pl.Int8})
    return (
        df.with_columns((pl.col("Date") + " " + pl.col("Time")).str.to_datetime().alias("ts"))
        .drop("Date", "Time").rename(RENAME).sort("ts", maintain_order=True)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/SAML-D.csv")
    ap.add_argument("--out", default="data/prepared")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(a.csv)
    ts = df["ts"].dt.epoch("s").to_numpy()
    X = np.lib.format.open_memmap(out / "X.npy", "w+", np.float32, (len(df), len(FEATURES)))
    X[:, 0] = df["Amount"].to_numpy()
    X[:, 1] = df["ts"].dt.hour().to_numpy()
    X[:, 2] = df["ts"].dt.weekday().to_numpy() - 1
    X[:, 3] = (df["sender_country"] != df["receiver_country"]).to_numpy()
    X[:, 4] = (df["payment_currency"] != df["received_currency"]).to_numpy()
    vocab = {}
    for i, col in enumerate(CATEGORICAL):
        vocab[col] = sorted(df[col].unique().to_list())
        codes = df[col].replace_strict(vocab[col], list(range(len(vocab[col]))), return_dtype=pl.Float32)
        X[:, len(FEATURES) - len(CATEGORICAL) + i] = codes.to_numpy()
    vocab["laundering_type"] = sorted(df["Laundering_type"].unique().to_list())
    k = len(ROW_FEATURES)
    hist = compute(df["Sender_account"].to_numpy(), df["Receiver_account"].to_numpy(),
                   ts, df["Amount"].to_numpy())
    X[:, k:k + hist.shape[1]] = hist
    X.flush()
    np.savez(out / "meta.npz", y=df["Is_laundering"].to_numpy(), ts=ts,
             sender=df["Sender_account"].to_numpy(), receiver=df["Receiver_account"].to_numpy(),
             kind=df["Laundering_type"].replace_strict(
                 vocab["laundering_type"], list(range(len(vocab["laundering_type"]))),
                 return_dtype=pl.Int8).to_numpy())
    (out / "vocab.json").write_text(json.dumps(vocab, indent=1))
    print(f"{len(df):,} rows, {int(df['Is_laundering'].sum()):,} laundering -> {out}")


if __name__ == "__main__":
    main()
