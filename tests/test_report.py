import hashlib
from pathlib import Path

from sbt import report
from sbt.extras import ANALYSES, declaration

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DATA = report.load(ROOT / "results")


def test_every_readme_number_matches_the_json():
    assert [r for r in report.check(README, DATA) if r[1] != r[2]] == []


def test_check_catches_a_wrong_number():
    assert any(r[1] != r[2] for r in report.check(README.replace("0.115", "0.915"), DATA))


def test_declarations_are_unchanged_since_the_runs_and_each_ran_once():
    extra = DATA["eval_log"][1:]
    assert sorted(e["label"] for e in extra) == sorted(ANALYSES)
    digest = hashlib.sha256(declaration(README).encode()).hexdigest()
    assert {e["declaration_sha256"] for e in extra} == {digest}


def test_no_signal_passes_as_the_readme_says():
    for name, (_, columns, rows) in report.tables(DATA).items():
        if any(key == "passes" for _, key, _ in columns):
            assert not any(row["passes"] for row in rows.values()), name
    assert all(DATA["test_results"][s]["sharpe_ci_bonferroni"][0] <= 0 for s in report.SIGNALS)
