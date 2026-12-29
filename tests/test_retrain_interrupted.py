"""`webench router retrain providers` cut short on a made-up repo: Ctrl-C while it asks or judges, a judge out of credit
beside other failures, a killed command; and what its two steps ask, judge and count over the attempts. Every question,
score, price, time and row here is invented."""

import asyncio
import re
import signal
import threading
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from web_router.types import SearchResponse

from tests.fixtures import prompt
from tests.judge_fakes import FakeEvidence, dims, scorer, vendor_of, write_run
from tests.retrain_fakes import (
    CONFIG_OF,
    ENV,
    HIGH,
    LOW,
    RESEARCH_TODAY,
    TAVILY,
    Made,
    RetrainRepo,
    made_answer,
    make_repo,
    question,
    question_number,
    rows,
)
from tests.test_retrain_costs import (
    ALL,
    FAR_ABOVE,
    FAR_BELOW,
    FIRST_LOOK,
    LATER,
    ONE_MORE,
    OPTION,
    OUR_FAILURE,
    STAYS,
    TODAYS,
    WRITER_USD,
    Answer,
    ApiThatEnds,
    Billed,
    BilledJudge,
    BilledRouter,
    _command,
    _failing,
    _plan,
    _research,
    _result,
    _retrain,
    _words,
)
from tests.test_retrain_folder import StumblingWriter
from tests.test_score_run import answered
from tests.vendor_fakes import FakeResearchJob
from webench.api.router_retrain import RetrainOutcome
from webench.cli import commands, env
from webench.errors import RetrainNotReady, ScoringStopped
from webench.router.provider_compare import RivalVerdict
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement
from webench.scoring.run import score_run

WAIT_S = 5.0
"""Longer than any step here takes, so that a wait which never ends fails its test."""


@dataclass(frozen=True)
class Account:
    """What is wrong with the judge's account."""

    error: str
    screen: str  # what the command's reason names
    not_configured: bool = True  # web-evals' error for a missing or refused key


ACCOUNT = [
    pytest.param(Account("HTTP 402: insufficient credits", "out of credit", not_configured=False), id="out of credit"),
    pytest.param(Account("HTTP 401: invalid api key", r"\bkeys?\b"), id="its key is refused"),
    pytest.param(Account("VALAR_API_KEY is not set", r"\bkeys?\b"), id="its key is missing"),
]


class SideBySide(BilledJudge):
    """Goes on with the scores of ``at_once`` when all of those answers have had their fact-check."""

    def __init__(self, at_once: Collection[Answer]) -> None:
        super().__init__()
        self.at_once = {made_answer(*one) for one in at_once}
        self.all_there = threading.Barrier(len(at_once))

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        if item.answer in self.at_once:
            self.meet(item)
        return super().score(item, evidence)

    def meet(self, item: JudgeInput) -> None:
        self.all_there.wait(WAIT_S)

    def find(self, wrong: Account, answers: Collection[str]) -> None:
        """``wrong`` shows at the scores of ``answers``."""
        (self.fatal if wrong.not_configured else self.raises).update(dict.fromkeys(answers, wrong.error))


class LastOfAll(SideBySide):
    """Fails all of ``at_once`` but the last with the same words. When those have ended, the last finds ``wrong``."""

    def __init__(self, at_once: Collection[Answer], wrong: Account) -> None:
        super().__init__(at_once)
        *others, self.last = (made_answer(*one) for one in at_once)
        self.raises.update(dict.fromkeys(others, "the judge's model is down"))
        self.find(wrong, [self.last])
        self.others: list[threading.Thread] = []

    def meet(self, item: JudgeInput) -> None:
        if item.answer != self.last:
            self.others.append(threading.current_thread())
        super().meet(item)
        if item.answer == self.last:
            # A worker's thread ends once its result is handed over, so theirs are all in line before this one.
            for other in self.others:
                other.join(WAIT_S)


class Interrupted(SideBySide):
    """Ctrl-C comes at that moment, or with ``second_check`` when those answers are at their second fact-check. The
    calls under way are never answered or charged."""

    def __init__(self, at_once: Collection[Answer], *, second_check: bool = False) -> None:
        super().__init__(at_once)
        self.second_check = second_check
        self.command_ended = threading.Event()

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        checked = [answer for answer, _ in self.gathered]
        if self.second_check and item.answer in self.at_once and item.answer in checked:
            self.meet(item)
        return super().gather_evidence(item, tools)

    def meet(self, item: JudgeInput) -> None:
        if self.all_there.wait(WAIT_S) == 0:
            main = threading.main_thread().ident
            assert main is not None
            signal.pthread_kill(main, signal.SIGINT)
        self.command_ended.wait(WAIT_S)
        raise RuntimeError("the call was broken off")


class RefusesOnce(BilledJudge):
    """Refuses an answer in ``raises`` only the first time it is asked."""

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        try:
            return super().score(item, evidence)
        finally:
            self.raises.pop(item.answer, None)


@dataclass
class InterruptedRouter(BilledRouter):
    """Ctrl-C comes while ``interrupted`` is asked, and that call is never answered or charged."""

    interrupted: Answer | None = None

    async def search(self, query: str, *, provider: str, **params: Any) -> SearchResponse:
        if (CONFIG_OF["search", provider, params.get("effort")], question_number(query)) == self.interrupted:
            signal.raise_signal(signal.SIGINT)
            await asyncio.wait_for(asyncio.Event().wait(), WAIT_S)
        return await super().search(query, provider=provider, **params)


class LostJob(FakeResearchJob):
    """Its result never comes."""

    async def aresult(self, *, timeout: float | None = None) -> Any:
        raise OUR_FAILURE


@dataclass
class LosingRouter(BilledRouter):
    """Loses the job it took for ``lost``."""

    lost: Answer | None = None

    async def submit_research(self, query: str, *, provider: str, **params: Any) -> FakeResearchJob:
        job = await super().submit_research(query, provider=provider, **params)
        name = CONFIG_OF["submit_research", provider, params.get("effort")]
        return LostJob(**vars(job)) if (name, question_number(query)) == self.lost else job


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suites `forty` and `forty-research` hold just the 40 planned questions, and its settings name one rival."""
    return _repo(tmp_path)


def _repo(root: Path) -> RetrainRepo:
    root.mkdir(exist_ok=True)
    made_up = make_repo(root)
    made_up.suite("forty", rows([question(n) for n in ALL], label="search"))
    made_up.suite("forty-research", rows([question(n) for n in ALL], label="research", tool="research"))
    made_up.settings(suite="forty", rivals=[HIGH])
    return made_up


@pytest.fixture(autouse=True)
def _ctrl_c_is_on() -> Iterator[None]:
    """A shell that starts pytest in the background has it ignore Ctrl-C."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.fixture
def made_up(monkeypatch: pytest.MonkeyPatch) -> ApiThatEnds:
    api = ApiThatEnds()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return api


def _at_ten_cents(judge: BilledJudge | None = None, **trouble: Any) -> Billed:
    """An answer is 10 cents and a tenth of one for the writer, a fact-check 7 cents and a score 2."""
    made = {LOW: replace(TODAYS, usd=0.10), HIGH: replace(FAR_ABOVE, usd=0.10)}
    return Billed(made=made, judge=judge or BilledJudge(), evidence_usd=0.07, score_usd=0.02, **trouble)


def _interrupt(repo: RetrainRepo, outside: Billed, judge: Interrupted, *, workers: int = 1) -> None:
    """An attempt that Ctrl-C ends while ``judge`` is at work."""
    with pytest.raises(KeyboardInterrupt):
        _retrain(repo, outside, workers=workers)
    judge.command_ended.set()


def _score(outside: Billed, name: str, points: Mapping[int, float]) -> None:
    """The points of 100 of ``name``'s answers, by question number."""
    for number, of_100 in points.items():
        outside.judge.judgements[made_answer(name, number)] = dims(*[of_100 / 10] * 5)


def _verdict(outcome: RetrainOutcome, rival: str) -> RivalVerdict:
    (verdict,) = [one for one in _result(outcome).rivals if one.rival == rival]
    return verdict


def _reason(said: str) -> str:
    (reason,) = re.findall(r"^stopped: (.*)$", said, re.MULTILINE)
    return str(reason)


# Money.


@dataclass(frozen=True)
class CtrlC:
    """An attempt ended while the judge was at the answers ``at``, and what the folder cost by then."""

    at: Collection[Answer]
    spent: float
    checked_twice: Collection[Answer] = ()  # their first fact-check came back without its report
    second_check: bool = False


@pytest.mark.parametrize(
    ("attempts", "total"),
    [
        # 20 answers are 2.02 and four of them scored 0.36, and there is one fact-check more. Then the first look is
        # 3.82, the other 60 answers are 6.06, one of them is scored, and there is one fact-check more.
        pytest.param([CtrlC([(LOW, 9)], 2.45), CtrlC([(HIGH, 1)], 10.04)], 15.28, id="in each step"),
        pytest.param([CtrlC([(LOW, 0), (HIGH, 0), (LOW, 2), (HIGH, 2)], 2.30)], 15.28, id="four at a time"),
        # Two fact-checks for an answer with a score, and two for the one under way, which needs a third.
        pytest.param([CtrlC([(LOW, 9)], 2.59, checked_twice=[(LOW, 0), (LOW, 9)])], 15.49, id="fact-checks made twice"),
        pytest.param(
            [CtrlC([(LOW, 9)], 2.45, checked_twice=[(LOW, 9)], second_check=True)], 15.35, id="between two fact-checks"
        ),
    ],
)
def test_every_dollar_the_judge_reported_before_ctrl_c_counts_once_over_the_attempts(
    repo: RetrainRepo, attempts: Sequence[CtrlC], total: float
) -> None:
    """80 answers, written, checked and scored once, are $15.28."""
    charged = 0.0
    for attempt in attempts:
        judge = Interrupted(attempt.at, second_check=attempt.second_check)
        outside = _at_ten_cents(judge)
        judge.gather_fails.update(made_answer(*one) for one in attempt.checked_twice)

        _interrupt(repo, outside, judge, workers=len(attempt.at))

        charged += outside.charged()
        assert charged == pytest.approx(attempt.spent)
        assert _plan(repo).spent_usd == pytest.approx(attempt.spent)

    last = _at_ten_cents()
    finished = _retrain(repo, last)

    assert charged + last.charged() == pytest.approx(total)
    assert finished.spent_usd == _result(finished).spent_usd == pytest.approx(total)


def test_a_fact_check_before_ctrl_c_counts_toward_the_cap_of_the_next_attempt(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first look's 20 answers cost $5, and the only fact-check before Ctrl-C $1. The rest is put at 60 answers of
    30 cents, judging included, and 20 judgings of 5: $19."""
    made = _research(repo, STAYS)
    judge = Interrupted([(RESEARCH_TODAY, 0)])
    _interrupt(repo, Billed(made=made, judge=judge, evidence_usd=1.00), judge)

    codes = [_command(repo, "--dry-run", max_usd=cap) for cap in ("25.00", "24.99")]

    assert (codes, "$6.00" in capsys.readouterr().out) == ([0, 1], True)
    refused, goes_on = Billed(made=made), Billed(made=made)
    with pytest.raises(RetrainNotReady, match="max-usd"):
        _retrain(repo, refused, max_usd=24.99)
    assert refused.calls() == 0
    assert _words(_retrain(repo, goes_on, max_usd=25.00)) == {STAYS: "TEST"}


@pytest.mark.parametrize("wrong", [*ACCOUNT, pytest.param(None, id="Ctrl-C")])
def test_a_fact_check_of_unknown_cost_counts_though_judging_stopped_before_the_score(
    tmp_path: Path, wrong: Account | None
) -> None:
    """Two answers have had their fact-check when judging stops. Whether the calls that were refused then count is left
    open, so beside it stands the same run with a price for each fact-check."""
    two = [(LOW, 0), (HIGH, 0)]
    counted = []
    for name, unpriced in (("priced", []), ("unpriced", two)):
        repo = _repo(tmp_path / name)
        if wrong is None:
            interrupted = Interrupted(two)
            _interrupt(repo, _at_ten_cents(interrupted, unpriced=unpriced), interrupted, workers=2)
        else:
            judge = SideBySide(two)
            judge.find(wrong, judge.at_once)
            assert _retrain(repo, _at_ten_cents(judge, unpriced=unpriced), workers=2).result is None
        counted.append((_plan(repo).unknown_costs, _retrain(repo, _at_ten_cents()).unknown_costs))

    (stopped, finished), (stopped_unpriced, finished_unpriced) = counted
    assert (stopped_unpriced - stopped, finished_unpriced - finished) == (2, 2)


@pytest.mark.parametrize(
    ("unknown", "spent", "unknown_costs"),
    [([], [3.729, 3.729, 15.28], [0, 0, 0]), ([(HIGH, 12)], [3.629, 3.629, 15.18], [1, 1, 1])],
    ids=["at a known cost", "at a cost nobody knows"],
)
def test_a_search_is_paid_once_however_often_the_writer_fails_on_its_results(
    repo: RetrainRepo, unknown: Collection[Answer], spent: Sequence[float], unknown_costs: Sequence[int]
) -> None:
    """The first look's 20 searches are $2.00, and 19 of them written, checked and scored $1.729. The writer fails twice
    on the results of the other, for free."""
    down = {(HIGH, 12): OUR_FAILURE}
    writers = [StumblingWriter(fails=down), StumblingWriter(fails=down), StumblingWriter()]
    outsides, outcomes, planned = [_at_ten_cents(unknown=unknown) for _ in writers], [], []
    for outside, writer in zip(outsides, writers, strict=True):
        outside.completion = writer
        outcomes.append(_retrain(repo, outside))
        planned.append(_plan(repo))

    asked = [{LOW: FIRST_LOOK, HIGH: FIRST_LOOK}, {}, {LOW: LATER, HIGH: LATER}]
    assert [outside.asked_by_name() for outside in outsides] == asked
    written = sum(answer not in writer.fails for writer in writers for answer in writer.asked)
    charged = sum(outside.router.charged + outside.judge.charged for outside in outsides) + WRITER_USD * written
    assert charged == pytest.approx(15.28)
    for counted in (outcomes, planned):
        assert [one.spent_usd for one in counted] == pytest.approx(spent)
        assert [one.unknown_costs for one in counted] == unknown_costs
    assert outcomes[-1].result is not None


def test_a_search_whose_answer_was_written_later_costs_its_provider_what_any_other_does(repo: RetrainRepo) -> None:
    """A search is 10 cents, and 20 on every fourth question, 12 included."""
    first, second = _at_ten_cents(), _at_ten_cents()
    first.router.rare_usd = second.router.rare_usd = 0.10
    first.completion = StumblingWriter(fails={(HIGH, 12): OUR_FAILURE})
    assert _retrain(repo, first).result is None

    numbers = _result(_retrain(repo, second)).numbers

    assert (numbers[LOW].cost, numbers[HIGH].cost) == (0.125, 0.125)


def test_an_answer_the_writers_length_limit_cut_off_is_one_call_of_unknown_cost(repo: RetrainRepo) -> None:
    """80 searches are $8.00, and 78 answers written, checked and scored $7.098."""
    cut_off = [(HIGH, 12), (LOW, 20)]

    stopped = _retrain(repo, _at_ten_cents(cut_off=cut_off, fails={(LOW, 33): OUR_FAILURE}))
    planned = _plan(repo)
    finished = _retrain(repo, _at_ten_cents())

    assert (stopped.result, stopped.missing_answers) == (None, 1)
    assert (stopped.unknown_costs, planned.unknown_costs) == (2, 2)
    assert (finished.unknown_costs, _result(finished).unknown_costs) == (2, 2)
    assert finished.spent_usd == pytest.approx(15.098)


# The two steps.


@pytest.fixture
def three(repo: RetrainRepo) -> dict[str, Made]:
    """Today's choice, a rival the first look drops and one it keeps, as the settings name them."""
    repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    return {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}


@pytest.mark.parametrize(
    "refused",
    [[(HIGH, 12)], [(LOW, 12)], [(TAVILY, 12)], [(TAVILY, 12), (HIGH, 14), (HIGH, 20), (LOW, 29)]],
    ids=["the rival that is in", "today's choice", "the dropped rival", "all three, in both steps"],
)
def test_one_attempt_tries_each_answer_the_judge_refuses_once(
    repo: RetrainRepo, three: dict[str, Made], refused: Collection[Answer]
) -> None:
    outside = Billed(made=three, refused=refused)

    outcome = _retrain(repo, outside, leave_out_unscored=True)

    assert {name: outside.judged(name) for name in three} == {LOW: ALL, TAVILY: FIRST_LOOK, HIGH: ALL}
    assert _words(outcome) == {TAVILY: "OUT", HIGH: "TEST"}
    assert _result(outcome).unscored == len(refused)


def test_a_later_attempt_tries_a_refused_first_look_answer_once_more(repo: RetrainRepo, three: dict[str, Made]) -> None:
    refused = [(TAVILY, 12), (HIGH, 14)]
    first = Billed(made=three, refused=refused, fails={(HIGH, 33): OUR_FAILURE})
    second = Billed(made=three, refused=refused)
    assert _retrain(repo, first, leave_out_unscored=True).result is None

    outcome = _retrain(repo, second, leave_out_unscored=True)

    assert {name: second.judged(name) for name in three} == {LOW: [], TAVILY: [12], HIGH: [14, 33]}
    assert (_words(outcome), _result(outcome).unscored) == ({TAVILY: "OUT", HIGH: "TEST"}, 2)


def test_a_dropped_rival_keeps_the_first_looks_word_though_the_judge_would_score_it_now(
    repo: RetrainRepo, three: dict[str, Made]
) -> None:
    """It is a point behind on nine questions. The judge refuses its answer to the tenth once, and would give it 100
    points the second time."""
    outside = Billed(made={**three, TAVILY: Made(points=59)}, judge=RefusesOnce(), refused=[(TAVILY, 12)])
    _score(outside, TAVILY, {12: 100})

    dropped = _verdict(_retrain(repo, outside, leave_out_unscored=True), TAVILY)

    assert (dropped.word, dropped.why) == ("OUT", "behind on the first questions")
    assert (dropped.asked, dropped.questions) == (10, 9)
    assert dropped.size is not None and dropped.size.change.mean_diff == pytest.approx(-1.0)
    assert outside.asked(TAVILY) == FIRST_LOOK


def test_a_rival_a_late_score_drops_has_the_first_looks_numbers_and_is_not_tried_again(
    repo: RetrainRepo, three: dict[str, Made]
) -> None:
    """It is 2 points ahead on nine questions of the first look, and gets the rest, where it is 30 ahead. Then the tenth
    is scored, 60 behind: 4.2 behind on average. One answer of its own is still missing by then, and one is refused each
    time."""
    made = {**three, TAVILY: Made(points=62)}
    missing = {(TAVILY, 33): OUR_FAILURE, (HIGH, 35): OUR_FAILURE}
    first = Billed(made=made, refused=[(TAVILY, 12), (TAVILY, 20)], fails=missing)
    second = Billed(made=made, refused=[(TAVILY, 20)])
    for outside in (first, second):
        _score(outside, TAVILY, {12: 0, **dict.fromkeys(LATER, 90)})
    assert _retrain(repo, first, leave_out_unscored=True).result is None
    assert {*first.asked(TAVILY)} == {*ALL}

    outcome = _retrain(repo, second, leave_out_unscored=True)

    dropped = _verdict(outcome, TAVILY)
    assert (dropped.word, dropped.why) == ("OUT", "behind on the first questions")
    assert (dropped.asked, dropped.questions) == (10, 10)
    assert dropped.size is not None and dropped.size.change.mean_diff == pytest.approx(-4.2)
    assert (_words(outcome)[HIGH], _result(outcome).first) == ("TEST", HIGH)
    assert second.asked_by_name() == {HIGH: [35]}
    assert second.judged(TAVILY).count(20) <= 1  # the first step may still try it, before the drop


def test_a_late_score_brings_a_dropped_rival_back_and_it_is_asked_the_rest(
    repo: RetrainRepo, three: dict[str, Made]
) -> None:
    """A point behind on nine questions, and 40 ahead on the one that the next attempt gets a score for."""
    made = {**three, TAVILY: Made(points=59)}
    first = Billed(made=made, refused=[(TAVILY, 12)], fails={(HIGH, 33): OUR_FAILURE})
    second = Billed(made=made)
    _score(second, TAVILY, {12: 100})
    assert _retrain(repo, first, leave_out_unscored=True).result is None
    assert first.asked(TAVILY) == FIRST_LOOK

    back = _verdict(_retrain(repo, second, leave_out_unscored=True), TAVILY)

    assert second.asked_by_name() == {TAVILY: LATER, HIGH: [33]}
    assert (back.word, back.asked, back.questions) == ("NO", 40, 40)


# Why it stopped.


@pytest.mark.parametrize("wrong", ACCOUNT)
def test_judging_stops_for_credit_or_a_key_though_the_same_error_in_a_row_came_first(
    tmp_path: Path, wrong: Account
) -> None:
    four = [(LOW, n) for n in range(4)]
    responses = [answered(f"p{n}", made_answer(LOW, n)) for _, n in four]
    folder = write_run(tmp_path, [prompt(f"p{n}") for _, n in four], responses)
    judge = LastOfAll(four, wrong)
    judge.usd = {"valar:verifier": 0.0, "valar:judge": 0.0}

    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, scorer(judge), vendor_of=vendor_of, workers=4)

    assert wrong.error in str(stopped.value.summary.stopped)
    assert "in a row" not in str(stopped.value.summary.stopped)


@pytest.mark.parametrize("flags", [[], [OPTION]], ids=["without the option", "with the option"])
@pytest.mark.parametrize("wrong", ACCOUNT)
def test_a_run_whose_judge_has_no_credit_or_key_neither_ends_nor_names_the_option_though_others_failed_first(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], wrong: Account, flags: Sequence[str]
) -> None:
    """Four answers wait that the attempt before was refused one by one. Three now fail with the same words, and then
    the fourth finds what is wrong with the account."""
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    assert _retrain(repo, Billed(made=made, refused=ONE_MORE[:4])).missing_scores == 4
    made_up.outside = Billed(made=made, judge=LastOfAll(ONE_MORE[:4], wrong))

    code = _command(repo, "--workers", "4", *flags)

    said = capsys.readouterr().out
    assert (code, (repo.out / "retrain_result.json").exists()) == (1, False)
    assert OPTION not in said
    assert re.search(wrong.screen, _reason(said))


@pytest.mark.parametrize(
    ("interrupted", "judged"), [((HIGH, 9), []), ((HIGH, 5), FIRST_LOOK)], ids=["the first look", "the rest"]
)
def test_ctrl_c_while_asking_ends_the_attempt_and_the_next_one_asks_and_judges_only_what_is_missing(
    made_up: ApiThatEnds,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    interrupted: Answer,
    judged: Sequence[int],
) -> None:
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    first, second = Billed(made=made), Billed(made=made)
    first.router = InterruptedRouter(made=made, interrupted=interrupted)
    made_up.outside = first

    code = _command(repo)

    said = capsys.readouterr().out
    assert code == 1
    assert re.search("interrupted", _reason(said), re.IGNORECASE)
    assert "same command" in said
    assert (first.judged(LOW), first.judged(HIGH)) == (judged, judged)
    assert not (repo.out / "retrain_result.json").exists()

    ended = _retrain(repo, second)

    assert _words(ended) == {HIGH: "TEST"}
    for name in made:
        assert len(first.asked(name)) > len(judged)
        assert sorted(first.asked(name) + second.asked(name)) == ALL
        assert sorted(first.judged(name) + second.judged(name)) == ALL


# As before.


def test_a_lost_job_that_was_submitted_again_stays_a_call_of_unknown_cost(repo: RetrainRepo) -> None:
    """Unlike a saved search, it was really paid twice."""
    made = _research(repo, STAYS)
    first, second = Billed(made=made), Billed(made=made)
    first.router = LosingRouter(made=made, lost=(STAYS, 12))

    stopped, finished = _retrain(repo, first), _retrain(repo, second)

    assert (stopped.result, stopped.missing_answers) == (None, 1)
    assert second.asked(STAYS) == sorted([12, *LATER])
    assert (stopped.unknown_costs, finished.unknown_costs) == (1, 1)


def test_a_run_killed_after_every_rival_was_dropped_ends_for_nothing_at_a_cap_of_what_is_spent(
    repo: RetrainRepo,
) -> None:
    made = {LOW: TODAYS, HIGH: FAR_BELOW}
    ended = _retrain(repo, Billed(made=made))
    assert _words(ended) == {HIGH: "OUT"}
    (repo.out / "retrain_result.json").unlink()
    again = Billed(made=made)

    assert _failing(_plan(repo, ended.spent_usd)) == set()
    assert _retrain(repo, again, max_usd=ended.spent_usd) == ended

    assert again.calls() == 0
    assert (repo.out / "retrain_result.json").exists()


@pytest.mark.parametrize("flags", [[], [OPTION]], ids=["without the option", "with the option"])
def test_refused_answers_and_not_the_cap_decide_how_a_run_ends_whose_last_judging_reached_it(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], flags: Sequence[str]
) -> None:
    """80 answers written are $8.08, 79 of them checked and scored $7.11, and the fact-check of the refused one is 7
    cents: $15.26. The last one is started at $15.17."""
    made_up.outside = _at_ten_cents(refused=[(HIGH, 20)])

    code = _command(repo, "--workers", "1", *flags, max_usd="15.20")

    said = capsys.readouterr().out
    assert "$15.26" in said
    if flags:
        assert (code, said.startswith("candidate")) == (0, True)
    else:
        assert (code, OPTION in _reason(said), "max-usd" in _reason(said)) == (1, True, False)
