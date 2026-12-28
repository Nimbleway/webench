"""`webench judge-check calibrate` when a model host is down or our quota is used up: a few answers in a row with the
same error stop the run, the output says why a comparison isn't decided, and our own limits use up no try. Offline: one
fake judge per version, invented answers."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from tests.judge_fakes import dims
from tests.test_judge_calibrate import A, B, World
from tests.test_judge_calibrate_decided_and_protected import fail, saved
from tests.test_judge_calibrate_max_tries import NETWORK, assert_final, assert_open, compare
from tests.test_judge_calibrate_no_dead_end import without
from tests.test_judge_calibrate_planted_and_cli import CliApi, calibrate
from tests.test_judge_calibrate_refused_answers import lines_for
from webench.api import CheckOutcome, exit_code_for_check
from webench.cli import commands, env
from webench.scoring.judge_shapes import Dimension

DOWN, OTHER = "Valar HTTP 503: the host is overloaded", "Valar HTTP 500: internal error"


def down(text: str, scored: int = 0) -> dict[str, Dimension]:
    """What the judge returns when its host is down: every dimension after the first ``scored`` failed with ``text``."""
    made = dims(*[9.0] * scored, errors=5 - scored)
    return {name: replace(d, error=text) if d.status == "error" else d for name, d in made.items()}


# --- an outage stops the run ------------------------------------------------------------------------------------------


def go_wrong(w: World, version: str, first: int, steps: str) -> int:
    """How the version's verdicts go from answer ``first`` on, one letter each: r(aised) or d(own, returned) with one
    error text, R or D with another, p(artly scored, the rest failed with the first text), o(k). The number of
    failures."""
    judge = w.judges[version]
    for case, step in zip(w.cases[first:], steps, strict=False):
        answer, text = case["answer"], OTHER if step.isupper() else DOWN
        if step in "rR":
            judge.raises[answer] = text
        elif step in "dDp":
            judge.judgements[answer] = down(text, scored=1 if step == "p" else 0)
    return len(steps) - steps.count("o")


def count_beside(text: str, reason: str) -> bool:
    """Whether the reason also gives the count 3, not only as a part of the error's own text."""
    return re.search(r"(?i)\b(3|three)\b", reason.replace(text, "")) is not None


@pytest.mark.parametrize("version", [A, B], ids=["reference", "candidate"])
@pytest.mark.parametrize(
    ("steps", "text"),
    [
        ("ddd", DOWN),
        ("drd", DOWN),
        ("rdr", DOWN),
        ("dDDD", OTHER),
        ("ddoddd", DOWN),
        ("ddpddd", DOWN),
        ("ddDddd", DOWN),
        ("ddRrdd", DOWN),
    ],
)
def test_the_third_answer_in_a_row_that_fails_with_one_text_stops_the_run(
    tmp_path: Path, steps: str, text: str, version: str
) -> None:
    w = compare(tmp_path)
    failed = go_wrong(w, version, 2, steps + "d" * 10)  # the host stays down: a run that goes on fails on more
    out = w.run(workers=1)
    assert out.stopped and text in out.stopped and count_beside(text, out.stopped)
    assert (exit_code_for_check(out), out.result and out.result.startswith("not finished")) == (1, True)
    assert w.judges[version].scored == [case["answer"] for case in w.cases[: 2 + len(steps)]]
    assert saved(out)["failed_a_try"] == {A: 0, B: 0, version: failed - 10}


@pytest.mark.parametrize("version", [A, B], ids=["reference", "candidate"])
@pytest.mark.parametrize("steps", ["dd", "ddodd", "ddpdd", "ddDdd", "ddRdd", "drord", "rrprr", "pppp", "dDdDdD"])
def test_fewer_than_three_in_a_row_with_one_text_do_not_stop_the_run(tmp_path: Path, steps: str, version: str) -> None:
    w = compare(tmp_path)
    failed = go_wrong(w, version, 2, steps)
    out = w.run(workers=1)
    assert_open(w, out, left=failed)
    assert out.stopped is None
    assert [sorted(judge.scored) for judge in w.judges.values()] == [w.answers(), w.answers()]
    assert saved(out)["failed_a_try"] == {A: 0, B: 0, version: failed}


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize(("text", "uses_a_try"), [(DOWN, True), (NETWORK, False)], ids=["the host's", "our network's"])
def test_three_runs_during_an_outage_leave_every_answer_a_try_and_the_next_one_decides(
    tmp_path: Path, text: str, uses_a_try: bool, workers: int
) -> None:
    w = compare(tmp_path)
    scores = {version: dict(judge.judgements) for version, judge in w.judges.items()}
    for judge in w.judges.values():
        judge.judgements = {answer: down(text) for answer in w.answers()}
    for n in range(1, 4):
        w.forget_calls()
        out = w.run(workers=workers)
        assert out.stopped and text in out.stopped and exit_code_for_check(out) == 1
        # One worker: exactly three. Eight finish what is under way, never more than one version's turn of 20.
        assert 3 <= len(w.judges[A].scored) <= (3 if workers == 1 else 20)
        assert w.judges[B].scored == []
        failed = saved(out)["failed_a_try"]
        assert (failed[A] >= 3 * n if uses_a_try else failed[A] == 0) and failed[B] == 0
        assert saved(out)["out_of_tries"] == {A: 0, B: 0}
    for version, judge in w.judges.items():
        judge.judgements = scores[version]
    out = w.run(workers=workers)
    assert (out.stopped, exit_code_for_check(out), saved(out)["missing"]) == (None, 0, {A: 0, B: 0})
    assert w.choice()["chosen"] == B


@pytest.mark.parametrize(
    ("max_tries", "max_missing", "ends"),
    [(2, 0.0, "not finished"), (1, 0.0, "not decided, and this is final"), (1, 0.05, "judge-b is chosen")],
    ids=["a try left", "no try left", "no try left, within max_missing"],
)
def test_an_outage_at_the_last_answers_stops_the_run_only_when_something_is_left_to_judge(
    tmp_path: Path, max_tries: int, max_missing: float, ends: str
) -> None:
    w = compare(tmp_path, rule={"max_tries": max_tries, "max_missing": max_missing})  # 0.05: 3 of the 60 answers
    go_wrong(w, B, 57, "ddd")
    out = w.run(workers=1)
    assert out.result and out.result.startswith(ends)
    assert saved(out)["failed_a_try"] == {A: 0, B: 3}
    if max_tries == 2:
        assert out.stopped and DOWN in out.stopped and exit_code_for_check(out) == 1
        out = w.run(workers=1)
        assert_final(w, out, B)
    assert (out.stopped, exit_code_for_check(out), w.plan().judge_calls) == (None, 0, 0)


# --- the output says why ----------------------------------------------------------------------------------------------


def go_wrong_once(w: World, version: str, case_id: str, text: str, way: str) -> None:
    judge, answer = w.judges[version], f"answer {case_id}"
    judge.raises.pop(answer, None)
    if way == "raised":
        judge.raises[answer] = text
    else:
        judge.judgements[answer] = down(text, scored=1 if way == "partly" else 0)


@pytest.mark.parametrize("version", [A, B], ids=["reference", "candidate"])
@pytest.mark.parametrize("way", ["raised", "returned", "partly"])
def test_a_comparison_that_failed_judgings_leave_undecided_shows_a_missing_answers_last_error(
    tmp_path: Path, way: str, version: str
) -> None:
    w = compare(tmp_path)
    complete = dict(w.judges[version].judgements)
    for n, text in enumerate(("the first words", "other words", "the last words"), start=1):
        go_wrong_once(w, version, "number-7-copy", text, way)
        if n == 1:  # this one is earlier in the file, and comes on the second try
            go_wrong_once(w, version, "number-3-copy", "words about an answer that came", way)
        else:
            w.judges[version].raises.pop("answer number-3-copy", None)
            w.judges[version].judgements["answer number-3-copy"] = complete["answer number-3-copy"]
        out = w.run()
        missing = ["number-3-copy", "number-7-copy"] if n == 1 else ["number-7-copy"]
        assert out.first_error in [lines_for(w, version, case_id)[-1]["error"] for case_id in missing]
        assert n == 1 or (out.first_error and text in out.first_error)
        if n < 3:
            assert_open(w, out, left=2 if n == 1 else 1)
    assert_final(w, out, version)
    w.forget_calls()
    again = w.run()
    assert (w.calls(), again.first_error) == ([], out.first_error)


def test_the_error_shown_is_a_missing_answers_own_even_when_another_only_lacks_a_score(tmp_path: Path) -> None:
    w = compare(tmp_path)
    w.judges[B].judgements["answer number-2-copy"] = without(dims(9, 6, 9, 9, 9), "coverage")
    fail(w, B, "number-9-copy")
    out = w.run()
    assert_open(w, out, left=2)
    assert out.first_error and "the judge model failed on number-9-copy" in out.first_error


@pytest.mark.parametrize("failed_before", [False, True], ids=["nothing ever failed", "failed on an earlier try"])
def test_a_comparison_undecided_because_a_success_lacks_a_score_shows_no_error(
    tmp_path: Path, failed_before: bool
) -> None:
    w = compare(tmp_path)
    if failed_before:
        fail(w, B, "number-7-copy")
        w.run()
        w.judges[B].raises.clear()
    w.judges[B].judgements["answer number-7-copy"] = without(dims(9, 6, 9, 9, 9), "coverage")
    out = w.run()
    assert_open(w, out, left=1)
    assert out.first_error is None


@pytest.mark.parametrize("comes_later", [False, True], ids=["one still missing", "all came"])
def test_a_decided_comparison_shows_no_error_though_a_judging_failed(tmp_path: Path, comes_later: bool) -> None:
    w = compare(tmp_path, rule={"max_missing": 0.0 if comes_later else 0.02})  # 0.02: 1 of the 60 answers
    fail(w, B, "number-7-copy")
    out = w.run()
    if comes_later:
        w.judges[B].raises.clear()
        out = w.run()
    assert saved(out)["missing"] == {A: 0, B: 0 if comes_later else 1}
    assert (w.choice()["chosen"], out.first_error) == (B, None)


def test_the_command_prints_the_first_error_until_the_comparison_is_decided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def printed(w: World) -> list[str]:
        w.write()
        monkeypatch.setattr(commands, "real_api", CliApi(w))
        calibrate(w)
        return [line for line in capsys.readouterr().out.splitlines() if line.startswith("first error: ")]

    monkeypatch.setattr(env, "run_env", lambda root: {})
    final, decided = compare(tmp_path / "final", rule={"max_tries": 2}), compare(tmp_path / "decided")
    for w in (final, decided):
        fail(w, B, "number-7-copy")
    for w in (final, final, decided):  # undecided, then final; undecided
        assert ["the judge model failed on number-7-copy" in line for line in printed(w)] == [True]
    decided.judges[B].raises.clear()
    assert printed(decided) == []
    assert decided.choice()["chosen"] == B


# --- our quota --------------------------------------------------------------------------------------------------------


def judged_with(w: World, text: str, way: str) -> CheckOutcome:
    """The candidate's last answer fails with ``text``; by then every other one is judged."""
    go_wrong_once(w, B, "number-29-copy", text, way)
    return w.run(workers=1)


@pytest.mark.parametrize("way", ["raised", "returned"])
@pytest.mark.parametrize(
    "text",
    [
        "RateLimitError: OpenAIException - You exceeded your current quota, "
        "please check your plan and billing details.",
        "Error code: 429 - insufficient_quota",
        "You have reached your specified API usage limits. You will regain access on 2027-01-01 at 00:00 UTC.",
        "This organization has been disabled.",
    ],
    ids=["current quota", "insufficient_quota", "usage limits", "organization disabled"],
)
def test_an_error_that_names_our_accounts_limit_uses_up_no_try(tmp_path: Path, text: str, way: str) -> None:
    w = compare(tmp_path, rule={"max_tries": 1})
    out = judged_with(w, text, way)
    assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 0}
    assert (saved(out)["missing"], exit_code_for_check(out), w.plan().judge_calls) == ({A: 0, B: 1}, 1, 1)


@pytest.mark.parametrize("way", ["raised", "returned"])
@pytest.mark.parametrize(
    "text",
    [
        "HTTP 429",
        "HTTP 429: Too Many Requests",
        "rate limit reached, try again in 2s",
        "the answer says that the organization was disabled in 1999",
    ],
)
def test_a_busy_host_or_an_answers_own_words_about_limits_use_up_a_try(tmp_path: Path, text: str, way: str) -> None:
    w = compare(tmp_path, rule={"max_tries": 1})
    out = judged_with(w, text, way)
    assert_final(w, out, B)
    assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 1}
