"""What `webench router retrain providers` counts as spent and as still to pay, on a made-up repo: judging that is owed,
rivals the first look dropped, a finished folder, money no score carries, calls of unknown cost, and answers nobody can
score. Every question, score, price, time and name of a suite here is invented."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from tests.judge_fakes import FakeEvidence, FakeJudge, dims, scorer
from tests.retrain_fakes import (
    ENV,
    HIGH,
    LOW,
    NIMBLE_RESEARCH,
    RESEARCH_TODAY,
    TAVILY,
    YOU_RESEARCH,
    FakeSent,
    Made,
    MadeOutside,
    MadeRouter,
    Outside,
    RetrainRepo,
    made_answer,
    make_repo,
    question,
    rows,
)
from tests.test_retrain_cli import A_CHECK, A_WORD, MadeUpApi
from tests.test_retrain_folder import StumblingWriter
from tests.vendor_fakes import FakeProviderError
from webench import api as real_api
from webench.api import finished_retrain, plan_retrain_providers, retrain_providers
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainPlan,
    RetrainProvidersRequest,
    RetrainResult,
    exit_code_for_retrain,
)
from webench.cli import __main__ as cli
from webench.cli import commands, env
from webench.errors import NotARunFolder, RetrainInputsChanged, RetrainNotReady
from webench.scoring.judge_shapes import Dimension, EvidenceLike, JudgeInput, Judgement, Usage
from webench.scoring.policy import EvidencePolicy
from webench.scoring.web_evals import WebEvalsScorer

STAYS, LOSES = NIMBLE_RESEARCH, YOU_RESEARCH
"""Of two research rivals, the one the first look keeps and the one it drops. Research answers have no writer."""
TODAYS = Made(points=60)
FAR_ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=40, luck=3)
FIRST_LOOK = [0, 2, 9, 11, 12, 14, 17, 19, 21, 24]  # the lowest ten of question(0) to question(39) by sha256
ALL = list(range(40))
LATER = [n for n in ALL if n not in FIRST_LOOK]
FOUR, FIVE = LATER[::8], LATER[::7]
OUR_FAILURE = FakeProviderError("too many calls", kind="rate_limit", status_code=429)
THEIR_FAILURE = FakeProviderError("the provider broke", kind="upstream", status_code=500)
WRITER_USD = 0.001
OPTION = "--leave-out-unscored"

Answer = tuple[str, int]  # the vendor config, and the question's number


class BilledJudge(FakeJudge):
    """Charges for each fact-check it makes and for each score it gives, at the prices of ``usd``, and keeps the bill.
    Nobody knows the price of the model it judges the answers in ``unpriced`` with."""

    def __init__(self) -> None:
        super().__init__()
        self.usd: Mapping[str, float] = {}
        self.unpriced: set[str] = set()
        self.charged = 0.0

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        evidence = super().gather_evidence(item, tools)
        with self._lock:
            self.charged += self.usd["valar:verifier"]
        return evidence.model_copy(update={"usage": self._usage(item, self.verifier_usage)})

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        judgement = super().score(item, evidence)
        with self._lock:
            self.charged += self.usd["valar:judge"]
        return replace(judgement, usage=[*evidence.usage, *self._usage(item, self.judge_usage)])

    def _usage(self, item: JudgeInput, usage: Sequence[Usage]) -> list[Usage]:
        return [replace(one, model="valar:new") if item.answer in self.unpriced else one for one in usage]


@dataclass
class BilledRouter(MadeRouter):
    """Fails the calls in ``fails``, tells nobody the cost of those in ``unknown``, and keeps the bill."""

    fails: Mapping[Answer, Exception] = field(default_factory=dict)
    unknown: Collection[Answer] = ()
    charged: float = 0.0

    def _bill(self, name: str, number: int) -> dict[str, Any]:
        bill = super()._bill(name, number)
        if (name, number) in self.fails:
            raise self.fails[name, number]
        self.charged += bill["cost_usd"]
        return {**bill, "cost_usd": None, "cost_source": None} if (name, number) in self.unknown else bill


@dataclass
class Billed(MadeOutside):
    """Vendors, writer and judge that know what they charged. The judge refuses the answers in ``refused`` each time,
    is out of credit when it comes to score those in ``no_credit``, and fails those in ``same_error`` with one error.
    It scores those in ``part_missing`` but for a dimension, and runs out of credit in the middle of those in
    ``credit_ran_out``, which leaves such a score too. Its key is refused at those in ``key_refused``."""

    router: BilledRouter = field(default_factory=BilledRouter)
    judge: BilledJudge = field(default_factory=BilledJudge)
    fails: Mapping[Answer, Exception] = field(default_factory=dict)
    unknown: Collection[Answer] = ()
    unpriced: Collection[Answer] = ()
    refused: Collection[Answer] = ()
    no_credit: Collection[Answer] = ()
    same_error: Collection[Answer] = ()
    part_missing: Collection[Answer] = ()
    credit_ran_out: Collection[Answer] = ()
    key_refused: Collection[Answer] = ()
    no_key: bool = False
    cut_off: Collection[Answer] = ()
    evidence_usd: float = 0.0
    score_usd: float = 0.03

    def __post_init__(self) -> None:
        super().__post_init__()
        self.router = BilledRouter(made=self.made, fails=self.fails, unknown=self.unknown)
        self.completion = StumblingWriter(blank=self.cut_off)
        self.judge.usd = {"valar:verifier": self.evidence_usd, "valar:judge": self.score_usd}
        self.judge.unpriced.update(made_answer(*answer) for answer in self.unpriced)
        # An error of its own for each: three in a row that say the same stop the judge.
        self.judge.raises.update({made_answer(*one): f"it refuses the text of {one}" for one in self.refused})
        self.judge.raises.update({made_answer(*one): "the judge's model is down" for one in self.same_error})
        self.judge.fatal.update({made_answer(*answer): "no credit left" for answer in self.no_credit})
        self.judge.fatal.update({made_answer(*answer): "HTTP 401: invalid api key" for answer in self.key_refused})
        self.judge.not_configured = "VALAR_API_KEY is not set" if self.no_key else None
        unpaid = Dimension(score=None, text="", status="error", error="HTTP 402: insufficient credits")
        cut_short = {**dims(6, 6, 6, 6), "hallucination": unpaid}
        self.judge.judgements.update({made_answer(*one): dims(6, 6, 6, 6, errors=1) for one in self.part_missing})
        self.judge.judgements.update({made_answer(*one): cut_short for one in self.credit_ran_out})

    def runtime(self) -> real_api.Runtime:
        def judged_by(_: Mapping[str, str], policy: EvidencePolicy) -> WebEvalsScorer:
            return scorer(self.judge, policy=policy, price=lambda model, *tokens: self.judge.usd.get(model))

        return replace(super().runtime(), scorer=judged_by)

    def charged(self) -> float:
        return self.router.charged + WRITER_USD * len(self.completion.calls) + self.judge.charged

    def asked_by_name(self) -> dict[str, list[int]]:
        return {name: self.asked(name) for name in self.made if self.asked(name)}


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suites `forty` and `forty-research` hold just the 40 planned questions."""
    made_up = make_repo(tmp_path)
    made_up.suite("forty", rows([question(n) for n in ALL], label="search"))
    made_up.suite("forty-research", rows([question(n) for n in ALL], label="research", tool="research"))
    return made_up


@pytest.fixture
def made_up(monkeypatch: pytest.MonkeyPatch) -> "ApiThatEnds":
    api = ApiThatEnds()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return api


class ApiThatEnds(MadeUpApi):
    """Reads a finished folder with the made-up judge too."""

    def finished_retrain(self, root: Path, request: Any, env: Any, **given: Any) -> Any:
        return real_api.finished_retrain(root, request, env, self.outside.runtime(), **given)


def _command(repo: RetrainRepo, *flags: str, max_usd: str = "100") -> int:
    command = ["router", "retrain", "providers", "--settings", "settings/retrain.toml", "--out", "retrain-out"]
    return cli.run([*command, "--max-usd", max_usd, *flags], root=repo.root)


def _request(
    repo: RetrainRepo, *, max_usd: float = 100.0, workers: int = 1, leave_out_unscored: bool = False
) -> RetrainProvidersRequest:
    settings = repo.table.with_name("retrain.toml")
    return RetrainProvidersRequest(
        settings=settings, out=repo.out, max_usd=max_usd, workers=workers, leave_out_unscored=leave_out_unscored
    )


def _retrain(repo: RetrainRepo, outside: Outside, **changes: Any) -> RetrainOutcome:
    return retrain_providers(repo.root, _request(repo, **changes), ENV, outside.runtime(), sent=FakeSent())


def _plan(repo: RetrainRepo, max_usd: float = 100.0) -> RetrainPlan:
    request = _request(repo, max_usd=max_usd)
    return plan_retrain_providers(repo.root, request, ENV, MadeOutside().runtime(), sent=FakeSent())


def _failing(plan: RetrainPlan) -> set[str]:
    assert plan.checks
    return {check.name for check in plan.checks if not check.ok}


def _result(outcome: RetrainOutcome) -> RetrainResult:
    assert outcome.result is not None, outcome.stopped
    return outcome.result


def _words(outcome: RetrainOutcome) -> dict[str, str]:
    return {verdict.rival: verdict.word for verdict in _result(outcome).rivals}


def _files(folder: Path) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.is_file() else None for path in folder.rglob("*")}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


def _all_of(names: Sequence[str], numbers: Sequence[int], failure: Exception = OUR_FAILURE) -> dict[Answer, Exception]:
    return {(name, number): failure for name in names for number in numbers}


def _research(repo: RetrainRepo, *rivals: str) -> dict[str, Made]:
    """Settings with ``rivals``, and what is asked delivers: at 25 cents an answer, and 40 for the one that is dropped.
    The settings put a judging at 5 cents."""
    usd = {RESEARCH_TODAY: 0.25, STAYS: 0.25, LOSES: 0.40}
    points = {RESEARCH_TODAY: TODAYS, STAYS: FAR_ABOVE, LOSES: FAR_BELOW}
    repo.vendor_configs(usd)
    repo.settings("research", suite="forty-research", rivals=list(rivals), judge_usd_per_answer=0.05)
    return {name: replace(points[name], usd=usd[name]) for name in (RESEARCH_TODAY, *rivals)}


# An answer that is made and has no score still costs its judging.


@dataclass(frozen=True)
class Owed:
    """What an attempt left undone, and what is still to ask and to pay. The answers made cost 25 cents each and the
    scores given 3."""

    refused: Collection[Answer]
    fails: Mapping[Answer, Exception]
    answers: tuple[int, int]
    usd: tuple[float, float]
    enough: float
    """What was spent and what the rest can cost at most."""


@pytest.mark.parametrize(
    "case",
    [
        # 20 answers and 18 scores: 5.54. 60 answers at 30 cents, and two judgings.
        pytest.param(
            Owed([(RESEARCH_TODAY, 12), (STAYS, 14)], {}, (0, 60), (0.10, 18.10), 23.64), id="two of the first look"
        ),
        # 19 answers and 18 scores: 5.29. 61 answers, and one judging.
        pytest.param(
            Owed([(STAYS, 14)], {(RESEARCH_TODAY, 0): OUR_FAILURE}, (1, 61), (0.35, 18.35), 23.64),
            id="one of the first look, beside an answer that isn't there",
        ),
        # 19 answers and 18 scores: 5.29. 60 answers, and one judging: a provider's own failure has no score to pay.
        pytest.param(
            Owed([(RESEARCH_TODAY, 12)], {(STAYS, 9): THEIR_FAILURE}, (0, 60), (0.05, 18.05), 23.34),
            id="one of the first look, beside a provider's failure",
        ),
        # 79 answers and 76 scores: 22.03. One answer, and three judgings.
        pytest.param(
            Owed(
                [(RESEARCH_TODAY, 20), (STAYS, 29), (STAYS, 33)],
                {(RESEARCH_TODAY, 5): OUR_FAILURE},
                (0, 1),
                (0.0, 0.45),
                22.48,
            ),
            id="three after the first look, beside an answer that isn't there",
        ),
        # 80 answers and 79 scores: 22.37. One judging.
        pytest.param(Owed([(STAYS, 33)], {}, (0, 0), (0.0, 0.05), 22.42), id="the last thing missing"),
    ],
)
def test_an_answer_without_a_score_still_costs_its_judging_up_to_the_cent_of_the_cap(
    repo: RetrainRepo, case: Owed
) -> None:
    made = _research(repo, STAYS)
    assert _retrain(repo, Billed(made=made, refused=case.refused, fails=case.fails)).result is None

    enough, too_little = _plan(repo, case.enough), _plan(repo, case.enough - 0.01)

    assert (enough.dropped, enough.calls_first_look, enough.calls_at_most) == ((), *case.answers)
    assert (enough.first_look_usd, enough.at_most_usd) == pytest.approx(case.usd)
    assert (_failing(enough), _failing(too_little)) == (set(), {"max-usd"})
    refused, goes_on = Billed(made=made), Billed(made=made)
    with pytest.raises(RetrainNotReady, match="max-usd"):
        _retrain(repo, refused, max_usd=case.enough - 0.01)
    assert refused.calls() == 0
    assert _words(_retrain(repo, goes_on, max_usd=case.enough)) == {STAYS: "TEST"}


# A rival dropped at the first look costs nothing more.


@dataclass(frozen=True)
class Dropped:
    """What an attempt with a complete first look left undone, and what the rest costs without the dropped rival."""

    fails: Mapping[Answer, Exception]
    answers: int
    usd: float
    enough: float
    refused: Collection[Answer] = ()


@pytest.mark.parametrize(
    "case",
    [
        # The first look: 20 answers at 25 cents, 10 at 40 and 30 scores, 9.90. Then 60 answers at 30 cents.
        pytest.param(Dropped(_all_of([RESEARCH_TODAY, STAYS], LATER), 60, 18.00, 27.90), id="nothing after it"),
        # The same without an answer at 40 cents and its score.
        pytest.param(
            Dropped(
                {**_all_of([RESEARCH_TODAY, STAYS], LATER), (LOSES, 14): THEIR_FAILURE},
                answers=60,
                usd=18.00,
                enough=27.47,
            ),
            id="with a failure of its provider, which gets no score",
        ),
        # After the first look 58 answers and 56 scores: 26.08 in all. Then two answers, and two judgings.
        pytest.param(
            Dropped(
                {(RESEARCH_TODAY, 5): OUR_FAILURE, (STAYS, 20): OUR_FAILURE},
                answers=2,
                usd=0.70,
                enough=26.78,
                refused=[(RESEARCH_TODAY, 29), (STAYS, 33)],
            ),
            id="most of the rest",
        ),
    ],
)
def test_a_rival_dropped_at_the_first_look_costs_a_resumed_run_nothing_more(repo: RetrainRepo, case: Dropped) -> None:
    made = _research(repo, LOSES, STAYS)
    assert _retrain(repo, Billed(made=made, fails=case.fails, refused=case.refused)).result is None

    enough, too_little = _plan(repo, case.enough), _plan(repo, case.enough - 0.01)

    assert (enough.dropped, enough.today) == ((LOSES,), RESEARCH_TODAY)
    assert STAYS in enough.rivals
    assert (enough.calls_first_look, enough.calls_at_most) == (0, case.answers)
    assert (enough.first_look_usd, enough.at_most_usd) == pytest.approx((0.0, case.usd))
    assert (_failing(enough), _failing(too_little)) == (set(), {"max-usd"})
    refused, goes_on = Billed(made=made), Billed(made=made)
    with pytest.raises(RetrainNotReady, match="max-usd"):
        _retrain(repo, refused, max_usd=case.enough - 0.01)
    assert refused.calls() == 0

    finished = _retrain(repo, goes_on, max_usd=case.enough)

    assert (_result(finished).result, _words(finished)) == ("candidate", {STAYS: "TEST", LOSES: "OUT"})
    assert goes_on.asked(LOSES) == goes_on.judged(LOSES) == []
    assert finished.spent_usd <= case.enough


@pytest.mark.parametrize(
    ("refused", "fails", "answers", "usd"),
    [
        ([(LOSES, 12)], {}, (0, 90), (0.05, 31.55)),
        ([(STAYS, 12)], {}, (0, 90), (0.05, 31.55)),
        ([(RESEARCH_TODAY, 12)], {}, (0, 90), (0.05, 31.55)),
        ([], {(LOSES, 12): OUR_FAILURE}, (1, 91), (0.45, 31.95)),
    ],
    ids=["a score of the one far behind", "a score of the other rival", "a score of today's choice", "an answer"],
)
def test_a_first_look_that_misses_something_drops_nobody(
    repo: RetrainRepo,
    refused: Collection[Answer],
    fails: Mapping[Answer, Exception],
    answers: tuple[int, int],
    usd: tuple[float, float],
) -> None:
    """All three are planned for the 30 questions after it: 60 answers at 30 cents and 30 at 45."""
    made = _research(repo, LOSES, STAYS)
    assert _retrain(repo, Billed(made=made, refused=refused, fails=fails)).result is None

    plan = _plan(repo)

    assert (plan.dropped, set(plan.rivals)) == ((), {LOSES, STAYS})
    assert (plan.calls_first_look, plan.calls_at_most) == answers
    assert (plan.first_look_usd, plan.at_most_usd) == pytest.approx(usd)


@pytest.mark.parametrize(
    ("fails", "refused", "named"),
    [(_all_of([RESEARCH_TODAY, STAYS], LATER), (), True), ({}, [(STAYS, 12)], False)],
    ids=["a complete first look", "a score is missing"],
)
def test_the_dry_run_names_a_dropped_rival_without_a_word_or_a_number(
    made_up: ApiThatEnds,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    fails: Mapping[Answer, Exception],
    refused: Collection[Answer],
    named: bool,
) -> None:
    made_up.outside = Billed(made=_research(repo, LOSES, STAYS), fails=fails, refused=refused)
    assert _command(repo) == 1
    capsys.readouterr()

    code = _command(repo, "--dry-run")

    said = capsys.readouterr().out
    assert code == 0
    assert re.findall(r"^\s*dropped: (\S+)", said, re.MULTILINE) == ([LOSES] if named else [])
    about_it = [line.partition(LOSES)[2] for line in said.splitlines() if "dropped" in line]
    assert [rest for rest in about_it if re.search(r"\d|points", rest)] == []
    assert A_WORD.search(said) is None


# The dry run of a finished folder.


@pytest.mark.parametrize(("high", "ends"), [(FAR_ABOVE, "candidate"), (FAR_BELOW, "keep today's")])
def test_the_dry_run_of_a_finished_folder_prints_what_the_command_prints(
    made_up: ApiThatEnds,
    repo: RetrainRepo,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    high: Made,
    ends: str,
) -> None:
    """Asked without a key and under a cap of a cent, which a run that isn't finished couldn't start with."""
    repo.settings(suite="forty", rivals=[HIGH])
    made_up.outside = MadeOutside(made={LOW: TODAYS, HIGH: high})
    assert _command(repo) == 0
    made_up.outside = Outside()
    monkeypatch.setattr(env, "run_env", lambda root: {})
    capsys.readouterr()
    code = _command(repo, max_usd="0.01")
    printed = capsys.readouterr().out
    before = _files(repo.root)

    dry_code = _command(repo, "--dry-run", max_usd="0.01")

    dry_printed = capsys.readouterr().out
    assert (code, dry_code) == (0, 0)
    assert printed.startswith(ends)
    assert dry_printed == printed
    assert A_CHECK.search(dry_printed) is None
    assert made_up.outside.calls() == 0
    assert _files(repo.root) == before


def test_only_a_finished_folder_has_an_outcome_to_give_again(repo: RetrainRepo) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}

    def given_again(outside: Outside) -> RetrainOutcome | None:
        before = _files(repo.root)
        outcome = finished_retrain(repo.root, _request(repo, max_usd=0.01, workers=2), {}, outside.runtime())
        assert _files(repo.root) == before
        assert outside.calls() == 0
        return outcome

    assert given_again(Outside()) is None
    repo.out.mkdir()
    assert given_again(Outside()) is None
    assert _retrain(repo, Billed(made=made, refused=[(LOW, 20)])).result is None
    assert given_again(Outside()) is None

    finished = _retrain(repo, Billed(made=made))

    assert _result(finished).result == "candidate"
    assert given_again(Outside()) == _retrain(repo, Outside())


@pytest.mark.parametrize(("changed", "named"), [("score_spread", "score_spread"), ("the judge", "judge|scorer")])
def test_the_dry_run_refuses_a_finished_folder_with_other_inputs_as_the_command_does(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], changed: str, named: str
) -> None:
    settings = repo.settings(suite="forty", rivals=[HIGH])
    made_up.outside = MadeOutside(made={LOW: TODAYS, HIGH: FAR_BELOW})
    assert _command(repo) == 0
    made_up.outside = Outside()
    if changed == "the judge":
        made_up.outside.judge.version = "web-evals-v1.1"
    else:
        _replace(settings, "score_spread = 30.0", "score_spread = 20.0")
    capsys.readouterr()
    code = _command(repo)
    said = capsys.readouterr()

    dry_code = _command(repo, "--dry-run")

    assert (code, dry_code) == (2, 2)
    assert re.search(named, said.err.replace(str(repo.root), ""))
    assert capsys.readouterr() == said
    with pytest.raises(RetrainInputsChanged, match=named):
        finished_retrain(repo.root, _request(repo), ENV, made_up.outside.runtime())


def test_another_programs_folder_is_no_finished_run(repo: RetrainRepo) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    repo.out.mkdir()
    (repo.out / "retrain_result.json").write_text("{}")

    with pytest.raises(NotARunFolder):
        finished_retrain(repo.root, _request(repo), ENV, Outside().runtime())


# Every dollar the judge reports counts, whether a score carries it or not.


def _at_ten_cents(
    *,
    no_credit: Collection[Answer] = (),
    refused: Collection[Answer] = (),
    partly_scored: Collection[Answer] = (),
    checked_twice: Collection[Answer] = (),
) -> Billed:
    """Answers at 10 cents, and a tenth of one for the writer. A fact-check is 7 cents and a score 2. The first
    fact-check of those in ``checked_twice`` comes back without its report, and another is made."""
    made = {LOW: replace(TODAYS, usd=0.10), HIGH: replace(FAR_ABOVE, usd=0.10)}
    outside = Billed(made=made, no_credit=no_credit, refused=refused, evidence_usd=0.07, score_usd=0.02)
    outside.judge.judgements.update({made_answer(*answer): dims(6, 6, 6, 6, errors=1) for answer in partly_scored})
    outside.judge.gather_fails.update(made_answer(*answer) for answer in checked_twice)
    return outside


@pytest.mark.parametrize(
    ("trouble", "workers", "total"),
    [
        ({"no_credit": [(LOW, 12)]}, 1, 15.28),
        ({"no_credit": [(HIGH, 20)]}, 1, 15.28),
        ({"no_credit": [(name, n) for name in (LOW, HIGH) for n in ALL]}, 16, 15.28),
        ({"refused": [(LOW, 12), (HIGH, 14)]}, 16, 15.28),
        ({"partly_scored": [(LOW, 12), (HIGH, 14)]}, 16, 15.36),
        ({"checked_twice": [(LOW, 12), (HIGH, 20)]}, 16, 15.42),
        ({}, 16, 15.28),
    ],
    ids=[
        "out of credit in the first look",
        "out of credit after the first look",
        "out of credit from the start, many at a time",
        "two scores that failed",
        "two scores with a part missing, paid for each time",
        "two fact-checks that had to be made again",
        "no trouble",
    ],
)
def test_what_was_spent_is_every_dollar_that_was_charged_after_each_attempt(
    repo: RetrainRepo, trouble: Mapping[str, Collection[Answer]], workers: int, total: float
) -> None:
    """The same trouble in two attempts, and none in the third. 80 answers, written, checked and scored once, are
    $15.28."""
    repo.settings(suite="forty", rivals=[HIGH])
    charged = 0.0

    for outside in (_at_ten_cents(**trouble), _at_ten_cents(**trouble), _at_ten_cents()):
        outcome = _retrain(repo, outside, workers=workers)

        charged += outside.charged()
        assert outcome.spent_usd == pytest.approx(charged)
        assert outcome.result is not None or _plan(repo).spent_usd == pytest.approx(charged)

    assert charged == pytest.approx(total)
    assert _result(outcome).spent_usd == pytest.approx(total)
    assert _retrain(repo, Outside()).spent_usd == pytest.approx(total)


def test_a_fact_check_that_no_score_carries_counts_toward_the_next_attempts_cap(repo: RetrainRepo) -> None:
    """The first look's 20 answers cost $2, and its first fact-check $3 before the judge ran out of credit. The rest is
    put at 60 answers of 20 cents and 20 judgings of 10: $14. Its judging then costs 5 cents a fact-check and 5 a score.
    So $6.05 are left for the vendors after the first look, who take a dollar an answer by now, and it would be $9.05
    if the $3 were forgotten."""
    names = (RESEARCH_TODAY, STAYS)
    repo.vendor_configs(dict.fromkeys(names, 0.10))
    repo.settings("research", suite="forty-research", rivals=[STAYS], judge_usd_per_answer=0.10)
    made = {RESEARCH_TODAY: replace(TODAYS, usd=0.10), STAYS: replace(FAR_ABOVE, usd=0.10)}
    dearer = {name: replace(one, usd=1.00) for name, one in made.items()}
    first = Billed(made=made, no_credit=[(name, n) for name in names for n in ALL], evidence_usd=3.00)
    second, third = (Billed(made=dearer, evidence_usd=0.05, score_usd=0.05) for _ in range(2))
    stopped = _retrain(repo, first, workers=1)
    assert stopped.missing_scores == 20
    assert stopped.spent_usd == pytest.approx(5.00)

    assert (_failing(_plan(repo, 19.00)), _failing(_plan(repo, 18.99))) == (set(), {"max-usd"})
    with pytest.raises(RetrainNotReady, match="max-usd"):
        _retrain(repo, second, max_usd=18.99, workers=1)
    assert second.calls() == 0

    outcome = _retrain(repo, third, max_usd=19.00, workers=1)

    asked = sum(len(numbers) for numbers in third.asked_by_name().values())
    assert 0 < asked <= 7
    assert outcome.spent_usd == pytest.approx(5.00 + 1.95 + asked * 1.10)


# Calls of unknown cost are counted, and named when there are any.


def _numbers_beside(pattern: str, said: str) -> list[list[str]]:
    """The whole numbers on each line of the screen that matches ``pattern``."""
    lines = [line for line in said.splitlines() if re.search(pattern, line, re.IGNORECASE)]
    return [re.findall(r"(?<![\d.$])\d+(?!\.?\d)", line) for line in lines]


@pytest.mark.parametrize(
    ("answers", "judgings", "last", "numbers"),
    [
        ([(LOW, 12), (HIGH, 14), (HIGH, 20)], [(LOW, 9), (LOW, 29)], [(LOW, 33)], (5, 6)),
        ([(LOW, 12), (HIGH, 14), (HIGH, 20)], [], [], (3, 3)),
        ([], [(LOW, 9), (LOW, 29)], [], (2, 2)),
        ([], [], [], (0, 0)),
    ],
    ids=["answers and judgings", "answers", "judgings", "none"],
)
def test_calls_whose_cost_nobody_knows_are_counted_over_the_attempts_and_named_when_there_are_any(
    made_up: ApiThatEnds,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    answers: Collection[Answer],
    judgings: Collection[Answer],
    last: Collection[Answer],
    numbers: tuple[int, int],
) -> None:
    """The first attempt misses question 33 of today's choice, and so does the same command again. Then it is there."""
    repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    missing = {(LOW, 33): OUR_FAILURE}

    def shown() -> list[list[list[str]]]:
        """The numbers beside an unknown cost on the command's screen, and on its dry run's."""
        screens = []
        for flags in ([], ["--dry-run"]):
            _command(repo, *flags)
            screens.append(_numbers_beside("unknown|nobody knows", capsys.readouterr().out))
        return screens

    stopped = _retrain(repo, Billed(made=made, unknown=answers, unpriced=judgings, fails=missing))
    planned = _plan(repo)
    made_up.outside = Billed(made=made, fails=missing)
    stopped_screens = shown()
    finished = _retrain(repo, Billed(made=made, unknown=last))
    made_up.outside = Outside()
    finished_screens = shown()

    before, after = numbers
    assert (stopped.result, stopped.missing_answers) == (None, 1)
    assert (stopped.unknown_costs, planned.unknown_costs) == (before, before)
    assert (finished.unknown_costs, _result(finished).unknown_costs) == (after, after)
    for number, screens in ((before, stopped_screens), (after, finished_screens)):
        assert [[str(number)] in lines for lines in screens] == [True, True] if number else screens == [[], []]


def test_a_research_answer_that_came_with_its_cost_is_no_call_of_unknown_cost(repo: RetrainRepo) -> None:
    """The folder has a line for each job from when it was submitted, before anyone knew its cost."""
    made = _research(repo, STAYS)

    stopped = _retrain(repo, Billed(made=made, fails={(STAYS, 33): OUR_FAILURE}))
    planned = _plan(repo)
    finished = _retrain(repo, Billed(made=made))

    assert (stopped.result, stopped.missing_answers) == (None, 1)
    assert (stopped.unknown_costs, planned.unknown_costs) == (0, 0)
    assert (finished.unknown_costs, _result(finished).unknown_costs) == (0, 0)


# Answers nobody can score.

ONE_MORE = [*((LOW, n) for n in FIVE[:2]), *((HIGH, n) for n in FIVE[2:])]
"""On one question more than a rule with ``min_complete_share = 0.9`` allows to miss, of 40."""


@dataclass(frozen=True)
class Unscored:
    """Answers the judge refuses each time, and how the run ends without their scores."""

    refused: Collection[Answer]
    number: int
    word: str = "TEST"
    ends: str = "candidate"
    points: float = 64
    lead: float | None = 4.0
    first_look_only: bool = False
    cut_off: Collection[Answer] = ()
    fails: Mapping[Answer, Exception] = field(default_factory=dict)
    min_complete_share: float = 0.9


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Unscored([(HIGH, 20)], 1), id="a rival's after the first look"),
        pytest.param(Unscored([(LOW, 20)], 1), id="today's choice's after the first look"),
        pytest.param(Unscored([(HIGH, 12)], 1, first_look_only=True), id="a rival's in the first look"),
        pytest.param(Unscored([(LOW, 12), (LOW, 14)], 2, first_look_only=True), id="two of the first look"),
        pytest.param(Unscored([(name, n) for name in (LOW, HIGH) for n in FOUR], 8), id="both of as many as allowed"),
        pytest.param(
            Unscored([*ONE_MORE], 5, word="NO VERDICT", ends="not shown", lead=None),
            id="one question more than allowed",
        ),
        pytest.param(Unscored([*ONE_MORE], 5, min_complete_share=0.875), id="a rule that allows one more"),
        pytest.param(
            Unscored([(LOW, 20)], 1, cut_off=[(HIGH, 29)], fails={(HIGH, 26): THEIR_FAILURE}, points=80, lead=None),
            id="beside a cut-off answer and a provider's failure, which have no score to miss",
        ),
    ],
)
def test_with_the_option_the_run_ends_without_the_scores_nobody_can_give(repo: RetrainRepo, case: Unscored) -> None:
    """The rival is 4 points ahead on every question, or 20. An answer counted as 0 would make the 4 a 2.4 or a 5.5. The
    rule's limit on failed answers is out of the way."""
    repo.settings(suite="forty", rivals=[HIGH])
    rule = repo.table.with_name("rule.toml")
    _replace(rule, "max_failed_share = 0.1", "max_failed_share = 0.2")
    _replace(rule, "min_complete_share = 0.9", f"min_complete_share = {case.min_complete_share}")
    made = {LOW: TODAYS, HIGH: Made(points=case.points)}
    first, second = (Billed(made=made, refused=case.refused, cut_off=case.cut_off, fails=case.fails) for _ in range(2))

    stopped = _retrain(repo, first)

    assert (stopped.result, stopped.missing_scores, exit_code_for_retrain(stopped)) == (None, case.number, 1)

    ended = _retrain(repo, second, leave_out_unscored=True)

    result = _result(ended)
    assert (result.result, _words(ended), result.unscored) == (case.ends, {HIGH: case.word}, case.number)
    assert (ended.stopped, exit_code_for_retrain(ended)) == (None, 0)
    size = result.rivals[0].size
    assert case.lead is None or (size is not None and size.change.mean_diff == pytest.approx(case.lead))
    still_to_ask = LATER if case.first_look_only else []
    assert [second.asked(name) for name in made] == [still_to_ask, still_to_ask]
    judged_again = {(name, n) for name in made for n in second.judged(name) if n not in still_to_ask}
    assert judged_again == set(case.refused)

    again = Outside()
    assert _retrain(repo, again, leave_out_unscored=True).result == result
    assert again.calls() == 0


def test_a_score_the_judge_gives_at_last_counts_with_the_option_too(repo: RetrainRepo) -> None:
    """The rival is 4 points ahead on 39 questions, and 24 on the one the judge scores only the second time."""
    repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: Made(points=64)}
    first, second = Billed(made=made, refused=[(HIGH, 20)]), Billed(made=made)
    second.judge.judgements[made_answer(HIGH, 20)] = dims(*[8.4] * 5)
    assert _retrain(repo, first).result is None

    result = _result(_retrain(repo, second, leave_out_unscored=True))

    assert second.judged(HIGH) == [20]
    assert result.unscored == 0
    assert result.rivals[0].size is not None and result.rivals[0].size.change.mean_diff == pytest.approx(4.5)


def test_a_new_run_with_the_option_ends_at_once_and_counts_a_dropped_rivals_missing_score(repo: RetrainRepo) -> None:
    repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}
    outside = Billed(made=made, refused=[(TAVILY, 12), (HIGH, 20)])

    outcome = _retrain(repo, outside, leave_out_unscored=True)

    assert _words(outcome) == {TAVILY: "OUT", HIGH: "TEST"}
    assert (_result(outcome).unscored, exit_code_for_retrain(outcome)) == (2, 0)
    assert outside.asked_by_name() == {LOW: ALL, TAVILY: FIRST_LOOK, HIGH: ALL}


@pytest.mark.parametrize(
    ("refused", "fails", "option", "named"),
    [
        ([(LOW, 12)], {}, False, True),
        ([(LOW, 20), (HIGH, 20)], {}, False, True),
        ([(LOW, 12)], {(HIGH, 14): OUR_FAILURE}, False, False),
        ([(LOW, 20)], {(HIGH, 33): OUR_FAILURE}, False, False),
        ([(LOW, 20)], {(HIGH, 33): OUR_FAILURE}, True, False),
        ([], {(HIGH, 33): OUR_FAILURE}, False, False),
    ],
    ids=[
        "a score of the first look",
        "two scores after it",
        "a score and an answer of the first look",
        "a score and an answer after it",
        "a score and an answer after it, with the option",
        "an answer",
    ],
)
def test_a_run_that_stops_names_the_option_when_only_scores_are_missing(
    made_up: ApiThatEnds,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    refused: Collection[Answer],
    fails: Mapping[Answer, Exception],
    option: bool,
    named: bool,
) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    made_up.outside = Billed(made={LOW: TODAYS, HIGH: FAR_ABOVE}, refused=refused, fails=fails)

    code = _command(repo, *([OPTION] if option else []))

    said = capsys.readouterr().out
    assert code == 1
    assert (OPTION in said) == named
    assert not (repo.out / "retrain_result.json").exists()


@pytest.mark.parametrize("number", [2, 0])
def test_the_screen_gives_the_number_of_answers_without_a_score_when_there_are_any(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], number: int
) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    refused = [(LOW, 20), (HIGH, 29)][:number]
    made_up.outside = Billed(made={LOW: TODAYS, HIGH: FAR_ABOVE}, refused=refused)

    code = _command(repo, OPTION)

    said = capsys.readouterr().out
    assert (code, said.startswith("candidate")) == (0, True)
    named = _numbers_beside(r"unscored|\b(no|without( a)?) scores?\b", said)
    assert any("2" in numbers for numbers in named) if number else named == []


@dataclass(frozen=True)
class GivesUp:
    """How a judge stops for money or setup while answers wait that the attempt ``before`` left without a score, and
    which of them it came to."""

    trouble: Mapping[str, Any]
    came_to: Collection[Answer]
    refused: Collection[Answer] = tuple(ONE_MORE[:1])
    before: Mapping[str, Any] = field(default_factory=lambda: {"refused": ONE_MORE})


GIVES_UP = [
    pytest.param(GivesUp({"no_credit": ONE_MORE[1:]}, ONE_MORE[:2]), id="out of credit"),
    pytest.param(
        GivesUp({"no_credit": ONE_MORE[4:]}, ONE_MORE, refused=ONE_MORE[:4]), id="out of credit on the last one"
    ),
    pytest.param(GivesUp({"score_usd": 100.0}, ONE_MORE[:2]), id="the cap"),
    pytest.param(
        GivesUp(
            {"made": {LOW: replace(TODAYS, usd=100.0), HIGH: FAR_ABOVE}},
            came_to=[],
            before={"refused": ONE_MORE, "fails": {(LOW, 33): OUR_FAILURE}},
        ),
        id="the cap, used up by a provider before the judge began",
    ),
    pytest.param(GivesUp({"key_refused": ONE_MORE[1:]}, ONE_MORE[:2]), id="its key is refused"),
    pytest.param(GivesUp({"no_key": True}, came_to=[]), id="its key is missing"),
]


def _attempt(repo: RetrainRepo, **trouble: Any) -> RetrainOutcome:
    repo.settings(suite="forty", rivals=[HIGH])
    return _retrain(repo, Billed(**{"made": {LOW: TODAYS, HIGH: FAR_ABOVE}, **trouble}))


def _stopped_screen(
    made_up: ApiThatEnds,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    trouble: Mapping[str, Any],
    came_to: Collection[Answer],
    *flags: str,
) -> str:
    """What the command prints when its judge came to those answers and the run stopped without a result."""
    repo.settings(suite="forty", rivals=[HIGH])
    outside = Billed(**{"made": {LOW: TODAYS, HIGH: FAR_ABOVE}, **trouble})
    made_up.outside = outside
    capsys.readouterr()

    code = _command(repo, "--workers", "1", *flags)

    assert {(name, n) for name in outside.made for n in outside.judged(name)} == set(came_to)
    assert code == 1
    assert not (repo.out / "retrain_result.json").exists()
    return capsys.readouterr().out


@pytest.mark.parametrize("case", GIVES_UP)
def test_the_option_leaves_out_no_answer_the_judge_never_got_to(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: GivesUp
) -> None:
    """Though the judge before it refused them all. One that works then scores all but the refused ones."""
    assert _attempt(repo, **case.before).result is None

    said = _stopped_screen(made_up, repo, capsys, {"refused": case.refused, **case.trouble}, case.came_to, OPTION)

    assert OPTION not in said
    works = Billed(made={LOW: TODAYS, HIGH: FAR_ABOVE}, refused=case.refused)
    ended = _retrain(repo, works, max_usd=1000.0, leave_out_unscored=True)
    assert (_result(ended).result, _words(ended)) == ("candidate", {HIGH: "TEST"})
    assert (_result(ended).unscored, exit_code_for_retrain(ended)) == (len(case.refused), 0)


@pytest.mark.parametrize("case", GIVES_UP)
def test_a_run_whose_judge_gave_up_names_no_option(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: GivesUp
) -> None:
    assert _attempt(repo, **case.before).result is None

    said = _stopped_screen(made_up, repo, capsys, {"refused": case.refused, **case.trouble}, case.came_to)

    assert OPTION not in said


@dataclass(frozen=True)
class SameWords:
    """Answers the judge refuses with the same words, so it stops at the third in a row. Each answer without a score
    has failed by itself, in this attempt or in the one ``before``."""

    refused: Collection[Answer]
    came_to: Collection[Answer]
    before: Mapping[str, Any] | None
    word: str = "TEST"
    ends: str = "candidate"


SAME_WORDS = [
    pytest.param(SameWords(ONE_MORE[:4], ONE_MORE[:3], {"same_error": ONE_MORE[:4]}), id="four, as before"),
    pytest.param(
        SameWords(ONE_MORE, ONE_MORE[:3], {"same_error": ONE_MORE}, word="NO VERDICT", ends="not shown"),
        id="five, as before, on one question more than allowed",
    ),
    pytest.param(SameWords(ONE_MORE[:4], ONE_MORE[:3], {"refused": ONE_MORE[:4]}), id="four, in other words before"),
    pytest.param(
        SameWords(ONE_MORE[:4], ONE_MORE[:3], {"refused": ONE_MORE[:3], "part_missing": ONE_MORE[3:4]}),
        id="four, one of them scored but for a part before",
    ),
    pytest.param(
        SameWords([(HIGH, 38), (LOW, 39), (HIGH, 39)], [(name, n) for name in (LOW, HIGH) for n in ALL], before=None),
        id="the last three of a new run",
    ),
]


@pytest.mark.parametrize("case", SAME_WORDS)
def test_with_the_option_a_run_ends_whose_answers_are_all_refused_with_the_same_words(
    repo: RetrainRepo, case: SameWords
) -> None:
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    assert case.before is None or _attempt(repo, **case.before).missing_scores == len(case.refused)
    repo.settings(suite="forty", rivals=[HIGH])
    outside = Billed(made=made, same_error=case.refused)

    ended = _retrain(repo, outside, leave_out_unscored=True)

    assert {(name, n) for name in made for n in outside.judged(name)} == set(case.came_to)
    assert (_result(ended).result, _words(ended)) == (case.ends, {HIGH: case.word})
    assert (_result(ended).unscored, exit_code_for_retrain(ended)) == (len(case.refused), 0)


@pytest.mark.parametrize("case", SAME_WORDS)
def test_a_run_whose_answers_are_all_refused_with_the_same_words_names_the_option(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: SameWords
) -> None:
    assert case.before is None or _attempt(repo, **case.before).missing_scores == len(case.refused)

    said = _stopped_screen(made_up, repo, capsys, {"same_error": case.refused}, case.came_to)

    assert OPTION in said


@pytest.mark.parametrize("flags", [[], [OPTION]], ids=["without the option", "with the option"])
def test_the_same_words_end_no_run_with_an_answer_that_never_failed_by_itself(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], flags: Sequence[str]
) -> None:
    """Three in a row are refused, and only the last answer of the run comes after them. The next attempt takes it
    first."""
    three = [(LOW, 38), (HIGH, 38), (LOW, 39)]
    all_but_one = [(name, n) for name in (LOW, HIGH) for n in ALL if (name, n) != (HIGH, 39)]

    assert OPTION not in _stopped_screen(made_up, repo, capsys, {"same_error": three}, all_but_one, *flags)

    again = Billed(made={LOW: TODAYS, HIGH: FAR_ABOVE}, same_error=three)
    ended = _retrain(repo, again, leave_out_unscored=True)
    assert (again.judged(LOW), again.judged(HIGH)) == ([38, 39], [38, 39])
    assert (_words(ended), _result(ended).unscored) == ({HIGH: "TEST"}, 3)


# Old refusals never keep the judge from the answers no attempt has tried.


@pytest.mark.parametrize(
    "not_tried",
    [{"no_credit": [(HIGH, 39)]}, {"credit_ran_out": [(HIGH, 39)]}, {"fails": {(HIGH, 39): OUR_FAILURE}}],
    ids=["out of credit there", "out of credit in the middle of it", "not made"],
)
def test_an_answer_the_attempt_before_left_untried_is_scored_before_the_old_refusals(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], not_tried: Mapping[str, Any]
) -> None:
    """Four answers are always refused with the same words, and come before it in the run."""
    four = ONE_MORE[:4]
    assert _attempt(repo, same_error=four, **not_tried).result is None

    said = _stopped_screen(made_up, repo, capsys, {"same_error": four}, [(HIGH, 39), *four[:3]])

    assert OPTION in said
    again = Billed(made={LOW: TODAYS, HIGH: FAR_ABOVE}, same_error=four)
    ended = _retrain(repo, again, leave_out_unscored=True)
    assert (again.judged(LOW), again.judged(HIGH)) == ([1, 10], [23])
    assert (_words(ended), _result(ended).unscored) == ({HIGH: "TEST"}, 4)


APART, IN_A_ROW = [(LOW, 2), (HIGH, 9), (LOW, 12)], [(LOW, 2), (HIGH, 2), (LOW, 9)]
"""Of the first look, as the judge comes to them the first time. Three in a row stop it."""


@pytest.mark.parametrize(("refused", "attempts"), [(APART, 1), (IN_A_ROW, 2)], ids=["apart", "in a row"])
def test_a_run_ends_though_three_of_the_first_look_are_always_refused_with_the_same_words(
    repo: RetrainRepo, refused: Collection[Answer], attempts: int
) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    outsides = [Billed(made=made, same_error=refused) for _ in range(attempts)]

    outcomes = [_retrain(repo, outside, leave_out_unscored=True) for outside in outsides]

    assert [outcome.result is None for outcome in outcomes] == [*[True] * (attempts - 1), False]
    assert (_result(outcomes[-1]).result, _words(outcomes[-1])) == ("candidate", {HIGH: "TEST"})
    assert (_result(outcomes[-1]).unscored, exit_code_for_retrain(outcomes[-1])) == (3, 0)
    judged = [(name, n) for outside in outsides for name in made for n in outside.judged(name)]
    others = [(name, n) for name in made for n in ALL if (name, n) not in refused]
    assert sorted(answer for answer in judged if answer not in refused) == sorted(others)


def test_the_option_is_named_once_only_the_refused_answers_are_left(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    first_look = {(name, n) for name in (LOW, HIGH) for n in FIRST_LOOK}
    before_the_stop = [(LOW, 0), (HIGH, 0), *IN_A_ROW]
    trouble = {"same_error": IN_A_ROW}

    assert OPTION not in _stopped_screen(made_up, repo, capsys, trouble, before_the_stop)
    assert OPTION in _stopped_screen(made_up, repo, capsys, trouble, first_look - {(LOW, 0), (HIGH, 0)})
    assert OPTION in _stopped_screen(made_up, repo, capsys, trouble, IN_A_ROW)


def test_a_new_run_with_the_option_asks_nothing_after_a_first_look_the_judge_gave_up_on(
    made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    outside = Billed(made=made, refused=[(LOW, 2)], no_credit=[(HIGH, 9)])
    made_up.outside = outside

    code = _command(repo, "--workers", "1", OPTION)

    assert (outside.judged(LOW), outside.judged(HIGH)) == ([0, 2, 9], [0, 2, 9])
    assert outside.asked_by_name() == {LOW: FIRST_LOOK, HIGH: FIRST_LOOK}
    assert code == 1
    assert OPTION not in capsys.readouterr().out
    assert not (repo.out / "retrain_result.json").exists()

    ended = _retrain(repo, Billed(made=made, refused=[(LOW, 2)]), leave_out_unscored=True)

    assert (_words(ended), _result(ended).unscored) == ({HIGH: "TEST"}, 1)


def test_a_folder_that_ended_with_the_option_gives_its_result_again_without_it(repo: RetrainRepo) -> None:
    repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    ended = _retrain(repo, Billed(made=made, refused=[(HIGH, 20)]), leave_out_unscored=True)
    assert (_result(ended).result, _result(ended).unscored) == ("candidate", 1)
    again = Outside()

    assert _retrain(repo, again).result == ended.result
    given = finished_retrain(repo.root, _request(repo), ENV, again.runtime())
    assert given is not None and given.result == ended.result
    assert again.calls() == 0


# The cap keeps the judge's money.


def test_the_cap_keeps_the_judges_money_for_unscored_answers_and_for_those_to_be_asked(repo: RetrainRepo) -> None:
    """The first attempt leaves 20 answers to score and 20 to ask, for $2.60. Of a cap of $5.80 the judge gets 5 cents
    for each of the 40, which leaves the vendors $1.20: at 50 cents by now, the third answer uses it up. Without the
    money for the unscored ones or for those to be asked it would be the fifth."""
    names = (RESEARCH_TODAY, STAYS)
    repo.vendor_configs(dict.fromkeys(names, 0.01))
    repo.settings("research", suite="forty-research", rivals=[STAYS], judge_usd_per_answer=0.05)
    made = {RESEARCH_TODAY: replace(TODAYS, usd=0.01), STAYS: replace(FAR_ABOVE, usd=0.01)}
    dearer = {name: replace(one, usd=0.50) for name, one in made.items()}
    first = Billed(
        made=made,
        fails=_all_of(names, LATER[::3]),
        refused=[(name, number) for name in names for number in LATER[1::3]],
        score_usd=0.05,
    )
    second = Billed(made=dearer, score_usd=0.05)
    stopped = _retrain(repo, first)
    assert (stopped.missing_answers, stopped.missing_scores) == (20, 20)
    assert stopped.spent_usd == pytest.approx(2.60)

    outcome = _retrain(repo, second, max_usd=5.80, workers=1)

    assert sum(len(numbers) for numbers in second.asked_by_name().values()) == 3
    assert (outcome.result, outcome.missing_answers, outcome.missing_scores) == (None, 17, 0)
    assert outcome.stopped is not None and "max-usd" in outcome.stopped
    assert outcome.spent_usd == pytest.approx(5.25)


def test_with_only_the_judges_money_left_no_vendor_is_called_and_what_is_made_is_judged(repo: RetrainRepo) -> None:
    """Both providers were free so far. The first attempt leaves 20 answers to score and 20 to ask, for the 40 scores it
    got at 25 cents. $20 are exactly that and 40 more judgings."""
    names = (RESEARCH_TODAY, STAYS)
    repo.vendor_configs(dict.fromkeys(names, 0.0))
    repo.settings("research", suite="forty-research", rivals=[STAYS], judge_usd_per_answer=0.25)
    made = {RESEARCH_TODAY: replace(TODAYS, usd=0.0), STAYS: replace(FAR_ABOVE, usd=0.0)}
    refused = [(name, number) for name in names for number in LATER[1::3]]
    first = Billed(made=made, fails=_all_of(names, LATER[::3]), refused=refused, score_usd=0.25)
    second = Billed(made=made, score_usd=0.25)
    stopped = _retrain(repo, first)
    assert (stopped.missing_answers, stopped.missing_scores, stopped.spent_usd) == (20, 20, 10.0)

    outcome = _retrain(repo, second, max_usd=20.0, workers=1)

    assert second.asked_by_name() == {}
    assert {(name, number) for name in names for number in second.judged(name)} == set(refused)
    assert (outcome.result, outcome.missing_answers, outcome.missing_scores) == (None, 20, 0)
    assert outcome.stopped is not None and "max-usd" in outcome.stopped
    assert (outcome.spent_usd, exit_code_for_retrain(outcome)) == (15.0, 1)


def test_a_first_look_that_used_up_the_vendors_money_is_judged_and_nothing_more_is_asked(repo: RetrainRepo) -> None:
    """On paper the run costs $4.80. The first look really costs 20 answers at 10 cents and 20 judgings at 5: $3 of $5,
    and the 60 judgings after it would take the other $2 and a dollar more."""
    names = (RESEARCH_TODAY, STAYS)
    repo.vendor_configs(dict.fromkeys(names, 0.01))
    repo.settings("research", suite="forty-research", rivals=[STAYS], judge_usd_per_answer=0.05)
    made = {RESEARCH_TODAY: replace(TODAYS, usd=0.10), STAYS: replace(FAR_ABOVE, usd=0.10)}
    outside = Billed(made=made, score_usd=0.05)

    outcome = _retrain(repo, outside, max_usd=5.0, workers=1)

    assert outside.asked_by_name() == dict.fromkeys(names, FIRST_LOOK)
    assert [outside.judged(name) for name in names] == [FIRST_LOOK, FIRST_LOOK]
    assert (outcome.result, outcome.missing_answers, outcome.missing_scores) == (None, 60, 0)
    assert outcome.stopped is not None and "max-usd" in outcome.stopped
    assert outcome.spent_usd == pytest.approx(3.00)
