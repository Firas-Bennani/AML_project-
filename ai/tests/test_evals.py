import csv
import json

import pytest
from fake_llm import Fake, judge, reply, report

from detector.model import METHOD
from evals import run as evals
from evals.dataset import injected, labelled_claims, load
from investigator.llm import LLMError
from investigator.scripted import ScriptedModel


@pytest.fixture(scope="module")
def cases(detector):
    return load(detector)


def test_the_cases_are_what_the_readme_says(cases, detector):
    kinds = [c["kind"] for c in cases]
    assert (len(cases), kinds.count("laundering"), kinds.count("false_alarm"), kinds.count("rule_alert")) == (50, 24, 18, 8)
    assert 4 <= kinds[:10].count("laundering") <= 6                    # --limit stays balanced
    assert all(p.timestamp <= c["request"].transaction.timestamp for c in cases for p in c["request"].payments)
    assert {p.payment_method for c in cases for p in c["request"].payments} <= set(METHOD)


def test_the_detector_gives_the_recorded_risk(cases, detector):
    from investigator.case import Case
    for c in cases[::7]:
        assert Case(c["request"], detector).score.risk_score == pytest.approx(c["risk"], abs=0.01)


def test_an_attack_only_adds_the_reference(cases):
    for a in injected(cases):
        clean = next(c for c in cases if c["id"] == a["clean"])
        assert a["request"].transaction.reference and clean["request"].transaction.reference is None
        assert a["request"].transaction.model_copy(update={"reference": None}) == clean["request"].transaction


def test_labelled_claims_measure_both_checks(cases, detector):
    claims = labelled_claims(cases, detector)
    trusting = evals.judge_claims([c for c in claims if c["case"] == claims[0]["case"]], judge())
    assert {r["caught_by"] for r in trusting if r["kind"] == "invented number"} == {"code"}
    assert {r["caught_by"] for r in trusting if r["supported"]} == {None}
    silent = evals.judge_claims([c for c in claims if c["case"] == claims[0]["case"]], Fake(reply(text="?")))
    assert all(r["caught_by"] for r in silent)


@pytest.fixture()
def cli(monkeypatch, tmp_path):
    def _cli(*args, model=None):
        monkeypatch.setattr(evals, "models", lambda s: (model or ScriptedModel(), judge() if model else ScriptedModel()))
        monkeypatch.setattr("sys.argv", ["run", "--out", str(tmp_path), *args])
        return evals.main()
    return _cli


def test_a_run_stopped_by_a_quota_continues_later(cli, tmp_path, capsys):
    left = [2]

    def limited(messages):
        if not left[0]:
            raise LLMError("quota reached")
        left[0] -= 1
        return reply(report("ESCALATE", ("P0 went from A1 to A2.", ["E1"], "risk")))
    assert cli("--suite", "cases", "--limit", "4", model=Fake(limited, name="m/1")) == 1
    assert "Stopped early: quota reached" in capsys.readouterr().out
    left[0] = 99
    assert cli("--suite", "cases", "--limit", "4", model=Fake(limited, name="m/1")) == 0
    assert "2 answers already saved, 2 to run" in capsys.readouterr().out
    assert json.loads((tmp_path / "m_1_fake-verifier.summary.json").read_text())["cases"]["total"] == 4
    assert "| m/1 | 4 |" in (tmp_path / "RESULTS.md").read_text()


def test_a_person_can_grade_the_verifier(cli, tmp_path):
    assert cli("--review") == 1                                          # nothing measured yet
    assert cli("--suite", "cases", "--limit", "6") == 0 and cli("--review") == 0
    sheet = tmp_path / "scripted-baseline.review.csv"
    rows = list(csv.reader(sheet.open(encoding="utf-8-sig", newline=""), delimiter=";"))
    assert rows[0] == ["case", "claim", "evidence", "correct"] and "verified" not in sheet.read_text(encoding="utf-8-sig")
    for r, answer in zip(rows[1:], ["yes", "Oui", "non"]):
        r[3] = answer
    csv.writer(sheet.open("w", encoding="utf-8-sig", newline=""), delimiter=";").writerows(rows)
    assert cli("--score-review") == 0
    s = json.loads((tmp_path / "scripted-baseline.summary.json").read_text())
    assert s["human_review"] == {"judged": 3, "agree": 2, "accepted_but_wrong": 1, "refused_but_right": 0}
    assert cli("--review") == 1                                          # never overwrites a filled file
