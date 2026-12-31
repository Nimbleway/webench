"""What ``run`` and ``judge`` print about a result, and what they say to do next."""

from pathlib import Path
from typing import Any

import pytest

from webench.api import JudgeOutcome, JudgeWithout, Plan, RunOutcome, StatusCounts, VendorConfigOutcome
from webench.cli.run_output import print_judge, print_run, print_run_dir

RUN_DIR = Path("runs/v3/v2-search-0123abcd")
RESUME = "run the same command with --run <folder> to resume"


def run_output(capsys: pytest.CaptureFixture[str], counts: StatusCounts, **outcome: Any) -> str:
    print_run(RunOutcome(run_dir=RUN_DIR, counts=counts, cost_usd=None, **{"rows": [], **outcome}))
    return capsys.readouterr().out


def test_a_failing_configs_first_error_follows_its_counts_on_one_short_line(capsys: pytest.CaptureFixture[str]) -> None:
    refused = VendorConfigOutcome(
        vendor_config="exa.search@high",
        counts=StatusCounts(our_error=3),
        cost_usd=None,
        first_our_error="auth: HTTP 401:\n  invalid API key " + "x" * 1000,
    )
    fine = VendorConfigOutcome(vendor_config="parallel.search@low", counts=StatusCounts(ok=3), cost_usd=0.1)
    out = run_output(capsys, StatusCounts(ok=3, our_error=3), rows=[refused, fine])
    (line,) = [line for line in out.splitlines() if "first our_error" in line]
    assert "auth: HTTP 401: invalid API key xxx" in line and len(line) < 400
    assert out.index("exa.search@high") < out.index("first our_error") < out.index("parallel.search@low")
    assert out.index("Fix the cause") < out.index(RESUME) and "--retry-failed" not in out


@pytest.mark.parametrize(
    ("counts", "not_run"), [(StatusCounts(pending=1), 0), (StatusCounts(ok=1, our_error=2), 3)], ids=["pending", "cut"]
)
def test_unfinished_calls_are_resumed(capsys: pytest.CaptureFixture[str], counts: StatusCounts, not_run: int) -> None:
    out = run_output(capsys, counts, not_run=not_run, needs_retry_failed=counts.our_error, first_blank_error="empty")
    assert f"never ran: {RESUME}" in out and "Fix the cause" not in out


def test_blank_replies_show_their_error_and_need_a_new_run_or_retry_failed(capsys: pytest.CaptureFixture[str]) -> None:
    """max_tokens is in the run's hash: --run on the old folder would be refused."""
    blank: dict[str, Any] = {"needs_retry_failed": 2, "first_blank_error": "answer writer, empty: raise\n max_tokens"}
    only_blanks = run_output(capsys, StatusCounts(ok=1, our_error=2), **blank)
    assert "2 blank answer-writer replies" in only_blanks and "answer writer, empty: raise max_tokens" in only_blanks
    assert "start a new run" in only_blanks and "--run <folder> --retry-failed" in only_blanks
    assert RESUME not in only_blanks

    mixed = run_output(capsys, StatusCounts(our_error=3), **blank)
    assert RESUME in mixed and "2 blank answer-writer replies" in mixed


@pytest.mark.parametrize("kind", ["run", "dry run"])
def test_a_folder_other_than_the_one_named_gets_a_note(capsys: pytest.CaptureFixture[str], kind: str) -> None:
    def printed(named_folder: str | None) -> str:
        counts = StatusCounts()
        print_run_dir(
            RunOutcome(run_dir=RUN_DIR, counts=counts, rows=[], cost_usd=None, named_folder=named_folder)
            if kind == "run"
            else Plan(run_dir=RUN_DIR, rows=[], already_done=counts, named_folder=named_folder)
        )
        return capsys.readouterr().out

    assert printed(None) == f"{RUN_DIR}\n"
    (note,) = printed("v2-search-0123abcd-try2").splitlines()[1:]
    assert note.startswith("note:") and "v2-search-0123abcd-try2" in note and "resumed" in note


def test_judging_without_a_refused_vendor_says_what_it_takes(capsys: pytest.CaptureFixture[str]) -> None:
    def advice(option: JudgeWithout | None) -> str:
        unscored = JudgeOutcome(run_dir=RUN_DIR, scorer_version="v@2", scored=1, unscored=5, first_error="Exa 402")
        print_judge(unscored.model_copy(update={"without_refused": option}))
        out = capsys.readouterr().out
        assert "1 scored, 5 not scored" in out and "first reason: Exa 402" in out
        return out.partition("Or judge without ")[2]

    assert advice(None) == ""
    plain = advice(JudgeWithout(exclude_evidence=["exa", "nimble"], answers=5))
    assert "--exclude-evidence exa nimble" in plain and "5 answers" in plain
    assert not any(words in plain for words in ("paid for again", "stay unscored", "--scorer-version"))

    full = advice(
        JudgeWithout(exclude_evidence=["exa"], answers=5, scored_again=3, no_neutral=2, other_scorer_versions=["v@1"])
    )
    assert "3 of them" in full and "paid for again" in full
    assert "2 more answers stay unscored" in full
    assert "v@1" in full and "`webench board` then needs --scorer-version" in full
