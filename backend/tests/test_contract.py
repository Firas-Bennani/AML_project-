"""Backend and AI service must agree on the wire format and history limits."""
from app.schemas import ai as ours
from app.services import casefile, scoring
from detector import features, fx
from detector import schemas as theirs
from investigator import case


def test_same_fields():
    for name in ("Tx", "ScoreRequest", "CaseRequest", "Reason", "ScoreResponse", "Fact", "DraftResponse"):
        assert getattr(ours, name).model_fields.keys() == getattr(theirs, name).model_fields.keys(), name


def test_same_history_window():
    assert (scoring.WINDOW_DAYS, scoring.MAX_HISTORY) == (features.WINDOW_DAYS, features.MAX_HISTORY)


def test_same_case_file_limits():
    assert (casefile.MAX_COUNTERPARTIES, casefile.MAX_PER_SIDE) == (case.MAX_COUNTERPARTIES, case.MAX_PER_SIDE)


def test_every_accepted_currency_has_a_rate():
    from app.schemas.transaction import CURRENCIES
    assert CURRENCIES == fx.TO_GBP.keys()
