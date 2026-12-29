"""What a judging is known to have cost, when some of its costs aren't known: ``api.judge`` reports it. Offline: a fake
judge, made-up prices."""

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Literal

import pytest

from tests.fixtures import SCORER, FakeClock, manifest, prompt, response
from tests.judge_fakes import FakeJudge, scorer, vendor_of, write_run
from tests.troubled_judge_fakes import PRICES, Trouble, TroubledJudge
from webench import api
from webench.models import Verdict
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement
from webench.scoring.repeat import Repeat
from webench.scoring.run import _Outcome, _Workers, score_run
from webench.store import RunFolder, read_jsonl

REPO = Path(__file__).resolve().parents[1]
CONFIG = "nimble.research@high"
PassName = Literal["first", "repeat"]


@pytest.fixture
def hang(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], None]]:
    """Holds its caller until the test ends and puts the clock an hour ahead, past the judge's half-hour limit: the
    answer times out after its web check however slow the machine is."""
    real, ahead, over = time.monotonic, [0.0], threading.Event()
    monkeypatch.setattr(time, "monotonic", lambda: real() + sum(ahead))

    def hold() -> None:
        ahead.append(3600.0)
        over.wait()

    yield hold
    over.set()


def judging(judge: FakeJudge, prices: Mapping[str, float] = PRICES) -> api.Runtime:
    return api.Runtime(
        scorer=lambda env, policy: scorer(judge, policy=policy, price=lambda model, *tokens: prices.get(model)),
        clock=FakeClock(),
    )


def answered_run(root: Path, answers: int) -> RunFolder:
    """A run folder with ``answers`` ok answers, none judged."""
    ids = [f"p{n}" for n in range(1, answers + 1)]
    folder = write_run(root, [prompt(pid) for pid in ids], [response(pid, CONFIG, response_id=pid) for pid in ids])
    folder.manifest.write_text(manifest(CONFIG).model_dump_json())
    return folder


def judge_run(
    root: Path,
    judge: FakeJudge,
    which: PassName,
    *,
    max_usd: float | None = None,
    workers: int = 1,
    prices: Mapping[str, float] = PRICES,
) -> api.JudgeOutcome:
    """Judge the run's answers in the pass ``which``: for the repeat pass, all of them again, after a first pass that
    met no trouble."""
    runtime = judging(judge, prices)
    if which == "first":
        return api.judge(root, {}, runtime=runtime, max_usd=max_usd, workers=workers)
    api.judge(root, {}, runtime=judging(TroubledJudge()), workers=1)
    return api.judge(root, {}, repeat=Repeat(size=100, seed=0), runtime=runtime, max_usd=max_usd, workers=workers)


def verdicts(folder: RunFolder) -> list[Verdict]:
    return read_jsonl(folder.verdicts(SCORER), Verdict)


@pytest.mark.parametrize("which", ["first", "repeat"])
@pytest.mark.parametrize(
    ("trouble", "known_usd"),
    [
        ("scoring raises", 1.75),
        ("scoring raises after a failed web check", 2.0),  # checked twice, and both checks were paid
        ("scoring times out", 1.75),
        ("judge has no price", 1.75),
        ("a second judge model has no price", 2.25),
        ("web check has no price", 2.0),
    ],
)
def test_the_known_spend_is_reported_when_one_answers_cost_is_not(
    tmp_path: Path, hang: Callable[[], None], which: PassName, trouble: Trouble, known_usd: float
) -> None:
    answered_run(tmp_path, 3)
    out = judge_run(tmp_path, TroubledJudge({2: trouble}, hang), which)
    assert (out.judge_pass, out.spent_usd) == (which, known_usd)


@pytest.mark.parametrize("which", ["first", "repeat"])
@pytest.mark.parametrize(("cap", "judged", "known_usd"), [(0.5, 2, 0.5), (0.51, 3, 0.75)])
def test_a_judging_stopped_at_its_cap_reports_its_known_spend(
    tmp_path: Path, which: PassName, cap: float, judged: int, known_usd: float
) -> None:
    answered_run(tmp_path, 5)
    judge = TroubledJudge({n: "judge has no price" for n in range(1, 6)})
    out = judge_run(tmp_path, judge, which, max_usd=cap)
    assert (len(judge.scored), out.spent_usd) == (judged, known_usd)


@pytest.mark.parametrize("which", ["first", "repeat"])
@pytest.mark.parametrize(("refusal", "known_usd"), [("out of credit", 1.75), ("evidence key refused", 1.5)])
def test_a_judging_the_account_stops_reports_its_known_spend(
    tmp_path: Path, which: PassName, refusal: Trouble, known_usd: float
) -> None:
    answered_run(tmp_path, 5)
    judge = TroubledJudge({3: refusal})
    out = judge_run(tmp_path, judge, which)
    assert len(judge.given) == 3
    assert out.spent_usd == known_usd


class OutOfCreditMidway(TroubledJudge):
    """Two answers judged at once: the second is refused for credit, and the first ends only once that has stopped the
    judging."""

    def __init__(self, stop_read: threading.Event) -> None:
        super().__init__({2: "out of credit"})
        self.both = threading.Barrier(2, timeout=30)
        self.stop_read = stop_read

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        self.both.wait()
        if self.nth(item) != 2:
            assert self.stop_read.wait(30)
        return super().score(item, evidence)


def test_the_known_spend_holds_the_answer_still_being_judged_when_the_account_ran_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answered_run(tmp_path, 2)
    stop_read, refused = threading.Event(), threading.Event()
    next_finished = _Workers.next_finished

    def observe_stop(pool: _Workers) -> _Outcome | None:
        if refused.is_set():  # asked for the next answer, so it is done with the refusal
            stop_read.set()
        outcome = next_finished(pool)
        if outcome is not None and outcome.stop:
            refused.set()
        return outcome

    monkeypatch.setattr(_Workers, "next_finished", observe_stop)
    out = judge_run(tmp_path, OutOfCreditMidway(stop_read), "first", workers=2)
    assert (out.scored, out.spent_usd) == (1, 1.0)


def test_an_earlier_judgings_spend_is_not_in_the_known_spend(tmp_path: Path) -> None:
    """The second call judges the one answer the first left, on the web check the first paid for."""
    answered_run(tmp_path, 3)
    judge_run(tmp_path, TroubledJudge({2: "scoring raises"}), "first")
    again = TroubledJudge({1: "a second judge model has no price"})
    out = judge_run(tmp_path, again, "first")
    assert (again.given, again.gathered) == (["prompt p2"], [])
    assert out.spent_usd == 0.5


@pytest.mark.parametrize("which", ["first", "repeat"])
def test_a_judging_with_no_known_cost_reports_zero(tmp_path: Path, which: PassName) -> None:
    answered_run(tmp_path, 3)
    judge = TroubledJudge()
    out = judge_run(tmp_path, judge, which, prices={})
    assert (len(judge.scored), out.spent_usd) == (3, 0)


def test_a_judging_with_nothing_left_to_judge_reports_zero(tmp_path: Path) -> None:
    answered_run(tmp_path, 3)
    assert judge_run(tmp_path, TroubledJudge(), "first").spent_usd == 2.25
    judge = TroubledJudge()
    out = judge_run(tmp_path, judge, "first")
    assert (judge.scored, out.scored, out.spent_usd) == ([], 3, 0)


@pytest.mark.parametrize("which", ["first", "repeat"])
def test_a_judging_whose_costs_are_all_known_reports_their_sum(tmp_path: Path, which: PassName) -> None:
    answered_run(tmp_path, 3)
    assert judge_run(tmp_path, TroubledJudge(), which).spent_usd == 2.25


@pytest.mark.parametrize(
    ("trouble", "known_usd"),
    [
        ("scoring raises", 1.75),
        ("scoring times out", 1.75),
        ("judge has no price", 1.75),
        ("a second judge model has no price", 2.25),
        ("web check has no price", 2.0),
    ],
)
def test_an_unknown_cost_stays_unknown_in_its_verdict_beside_the_known_spend(
    tmp_path: Path, hang: Callable[[], None], trouble: Trouble, known_usd: float
) -> None:
    folder = answered_run(tmp_path, 3)
    priced = scorer(TroubledJudge({2: trouble}, hang), price=lambda model, *tokens: PRICES.get(model))
    summary = score_run(folder, priced, vendor_of=vendor_of, workers=1)
    assert summary.known_usd == known_usd
    assert [verdict.cost_usd for verdict in verdicts(folder)] == [0.75, None, 0.75]


def test_known_costs_stay_in_the_summary_and_in_their_verdicts(tmp_path: Path) -> None:
    folder = answered_run(tmp_path, 3)
    priced = scorer(TroubledJudge(), price=lambda model, *tokens: PRICES.get(model))
    summary = score_run(folder, priced, vendor_of=vendor_of, workers=1)
    assert summary.known_usd == 2.25
    assert [verdict.cost_usd for verdict in verdicts(folder)] == [0.75, 0.75, 0.75]
