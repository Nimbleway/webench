"""In which order `score_run` takes a run's answers: old failures never keep the judge from what no attempt has tried.
Every question and answer here is made up."""

from collections.abc import Collection
from pathlib import Path

import pytest

from tests.fixtures import SCORER, config_hash
from tests.judge_fakes import FakeJudge, dims, scorer, vendor_of
from tests.test_score_run import answered, run_with, verdicts
from webench.errors import ScoringStopped
from webench.scoring.run import score_run
from webench.scoring.store import repeat_pass
from webench.store import RunFolder

NIMBLE, EXA = "nimble.research@high", "exa.research@high"
RUN = [("p7", NIMBLE), ("p2", NIMBLE), ("p9", NIMBLE), ("p2", EXA), ("p5", NIMBLE), ("p1", NIMBLE), ("p8", NIMBLE)]
"""The run's answers in its order, which is no order of their names. Each one's text is its question and vendor."""


def text(answer: tuple[str, str]) -> str:
    return f"{answer[0]} by {answer[1].partition('.')[0]}"


def attempt(folder: RunFolder, judge: FakeJudge, answers: Collection[tuple[str, str]] | None = None) -> list[str]:
    """Scores ``answers`` (all of the run's if unset) with one worker; the texts the judge was given, in order."""
    only = None if answers is None else {(prompt_id, config_hash(name)) for prompt_id, name in answers}
    judge.scored.clear()
    score_run(folder, scorer(judge), vendor_of=vendor_of, only=only, workers=1)
    return [*judge.scored]


def test_the_untried_come_first_and_then_the_failed_each_in_run_order(tmp_path: Path) -> None:
    """The failed ones went wrong in another order than the run's, one with an error and one with a part missing."""
    folder = run_with(tmp_path, [answered(one[0], text(one), one[1]) for one in RUN])
    judge = FakeJudge()
    judge.raises |= {"p2 by nimble": "it refuses this text", "p8 by nimble": "it refuses that text"}
    judge.judgements["p5 by nimble"] = dims(8, 8, 8, 8, errors=1)
    assert attempt(folder, judge, [("p8", NIMBLE), ("p9", NIMBLE)]) == ["p9 by nimble", "p8 by nimble"]
    assert attempt(folder, judge, [("p2", NIMBLE), ("p5", NIMBLE)]) == ["p2 by nimble", "p5 by nimble"]
    judge.raises.clear()
    judge.judgements.clear()

    order = attempt(folder, judge)

    untried, failed = ["p7 by nimble", "p2 by exa", "p1 by nimble"], ["p2 by nimble", "p5 by nimble", "p8 by nimble"]
    assert order == [*untried, *failed]
    assert sorted(one.response_id for one in verdicts(folder) if one.status == "ok") == [
        "r-p1-nimble",
        "r-p2-exa",
        "r-p2-nimble",
        "r-p5-nimble",
        "r-p7-nimble",
        "r-p8-nimble",
        "r-p9-nimble",
    ]
    assert attempt(folder, judge) == []


def test_old_refusals_with_the_same_words_stop_the_judge_only_after_the_untried(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(one[0], text(one), one[1]) for one in RUN])
    judge = FakeJudge()
    judge.raises |= {text(one): "it refuses the text" for one in RUN[:4]}
    with pytest.raises(ScoringStopped):
        attempt(folder, judge)
    assert judge.scored == [text(one) for one in RUN[:3]]

    with pytest.raises(ScoringStopped):
        attempt(folder, judge)

    assert judge.scored == [text(RUN[n]) for n in (3, 4, 5, 6, 0, 1, 2)]


def test_an_answer_that_failed_once_comes_before_those_that_fail_every_time(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(one[0], text(one), one[1]) for one in RUN[:4]])
    judge = FakeJudge()
    judge.raises |= {text(one): "it refuses the text" for one in RUN[:3]} | {text(RUN[3]): "a passing fault"}
    for _ in range(2):  # the refusals stop the first attempt before the last answer, and the second one after it
        with pytest.raises(ScoringStopped):
            attempt(folder, judge)
    del judge.raises[text(RUN[3])]

    with pytest.raises(ScoringStopped):
        attempt(folder, judge)

    assert judge.scored == [text(RUN[n]) for n in (3, 0, 1, 2)]
    assert [one.response_id for one in verdicts(folder) if one.status == "ok"] == ["r-p2-exa"]


def test_a_failure_in_the_first_pass_is_no_failure_of_the_repeat_pass(tmp_path: Path) -> None:
    folder = run_with(tmp_path, [answered(one[0], text(one), one[1]) for one in RUN])
    judge = FakeJudge()
    judge.raises |= {"p7 by nimble": "it refuses this text"}
    attempt(folder, judge)
    judge.scored.clear()

    score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1, judge_pass=repeat_pass(folder, SCORER))

    assert judge.scored == [text(one) for one in RUN]
