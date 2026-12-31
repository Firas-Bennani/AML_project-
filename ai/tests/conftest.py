import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from detector.model import Detector  # noqa: E402
from detector.schemas import Tx  # noqa: E402


@pytest.fixture(scope="session")
def detector():
    return Detector(AI / "models")


@pytest.fixture(scope="session")
def demo():
    """(transaction, its history, recorded truth, score computed at training time)"""
    raw = json.loads((AI.parent / "backend/demo/transactions.json").read_text())["transactions"]
    txs = [Tx(id=str(i), timestamp=datetime.fromisoformat(r["t"]), sender_account=r["from"],
              receiver_account=r["to"], amount=r["amount"], currency=r["currency"],
              received_currency=r["received_currency"], payment_method=r["method"],
              sender_country=r["from_country"], receiver_country=r["to_country"])
           for i, r in enumerate(raw)]
    return [(tx, txs[:i], r["truth"], r["expected_score"])
            for i, (tx, r) in enumerate(zip(txs, raw)) if r["live"]]
