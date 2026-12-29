"""`webench router retrain providers` stopped and run again on a made-up repo: its spend cap, what is missing, what a
folder fixes and which folders it refuses. Every question, score, price, time and row here is invented."""

import hashlib
import json
import multiprocessing
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any

import pytest
from web_router.types import SearchResponse

from tests.judge_fakes import FakeEvidence, FakeJudge, dims
from tests.retrain_fakes import (
    CONFIG_OF,
    ENV,
    HIGH,
    LOW,
    TAVILY,
    FakeSent,
    Made,
    MadeOutside,
    MadeRouter,
    RetrainRepo,
    made_answer,
    make_repo,
    name_rivals,
    question,
    question_number,
    rows,
)
from tests.vendor_fakes import FakeProviderError
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainProvidersRequest,
    RetrainResult,
    exit_code_for_retrain,
    retrain_providers,
)
from webench.errors import RetrainInputsChanged, RetrainNotReady, WebenchError
from webench.scoring.judge_shapes import JudgeInput

TODAYS = Made(points=60)
FAR_ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=40, luck=3)
FIRST_LOOK = [0, 2, 9, 11, 12, 14, 17, 19, 21, 24]  # the lowest ten of question(0) to question(39) by sha256
ALL = list(range(40))
LATER = [n for n in ALL if n not in FIRST_LOOK]
WRITER_USD, JUDGE_USD = 0.001, 0.03  # what an answer's writing and judging really cost
WORDS = re.compile(r"\b(TEST|NO|STILL IN|OUT)\b")
OUR_FAILURE = FakeProviderError("too many calls", kind="rate_limit", status_code=429)
THEIR_FAILURE = FakeProviderError("the provider broke", kind="upstream", status_code=500)


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suite holds just the 40 planned questions, half of them odd."""
    made_up = make_repo(tmp_path)
    made_up.suite("forty", rows([question(n) for n in ALL], label="test"))
    return made_up


def _retrain(
    repo: RetrainRepo,
    settings: Path,
    outside: MadeOutside,
    *,
    max_usd: float = 100.0,
    workers: int = 16,
    env: Mapping[str, str] = ENV,
) -> RetrainOutcome:
    request = RetrainProvidersRequest(settings=settings, out=repo.out, max_usd=max_usd, workers=workers)
    return retrain_providers(repo.root, request, env, outside.runtime(), sent=FakeSent())


def _result(outcome: RetrainOutcome) -> RetrainResult:
    assert outcome.result is not None, outcome.stopped
    return outcome.result


def _words(outcome: RetrainOutcome) -> dict[str, str]:
    return {verdict.rival: verdict.word for verdict in _result(outcome).rivals}


def _assert_no_result(repo: RetrainRepo, outcome: RetrainOutcome) -> None:
    assert (outcome.result, exit_code_for_retrain(outcome)) == (None, 1)
    assert not (repo.out / "retrain_result.json").exists()
    assert not (repo.out / "candidate").exists()


def _files(folder: Path) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.is_file() else None for path in folder.rglob("*")}


def _files_but_locks(folder: Path) -> dict[Path, bytes | None]:
    """Trying a lock may leave a file of its own."""
    return {path: content for path, content in _files(folder).items() if "lock" not in str(path.relative_to(folder))}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


def _score(outside: MadeOutside, name: str, points: Mapping[int, float]) -> None:
    """The points of 100 of ``name``'s answers, by question number."""
    for number, of_100 in points.items():
        outside.judge.judgements[made_answer(name, number)] = dims(*[of_100 / 10] * 5)


@dataclass
class FailingRouter(MadeRouter):
    """Fails the calls in ``fails``, which go by config and question number."""

    fails: Mapping[tuple[str, int], Exception] = field(default_factory=dict)

    async def search(self, query: str, *, provider: str, **params: Any) -> SearchResponse:
        found = await super().search(query, provider=provider, **params)
        failure = self.fails.get((CONFIG_OF["search", provider, params.get("effort")], question_number(query)))
        if failure is not None:
            raise failure
        return found


def _failing(made: Mapping[str, Made], fails: Mapping[tuple[str, int], Exception]) -> MadeOutside:
    outside = MadeOutside(made=made)
    outside.router = FailingRouter(made=made, fails=fails)
    return outside


def _cheap_on_paper(repo: RetrainRepo, rivals: Sequence[str] = (HIGH,)) -> Path:
    """Settings of a run that is estimated at just under $5 with one rival, and at just under $7.50 with two."""
    repo.vendor_configs(dict.fromkeys((LOW, *rivals), 0.001))
    return repo.settings(suite="forty", rivals=list(rivals), judge_usd_per_answer=JUDGE_USD)


def _dear(usd: float) -> MadeOutside:
    return MadeOutside(made={LOW: Made(points=60, usd=usd), HIGH: Made(points=80, luck=3, usd=usd)})


def _asked(outside: MadeOutside) -> int:
    return len(outside.asked(LOW)) + len(outside.asked(HIGH))


STOPS = pytest.mark.parametrize(
    ("usd", "made_before", "planned"),
    [(0.30, 0, 20), (0.08, 20, 80)],
    ids=["in the first look", "after the first look"],
)
"""What a vendor's call really costs, for a cap of $5: the step that reaches the cap has more than ``made_before``
answers and fewer than ``planned``."""


@STOPS
def test_answers_stop_while_the_judge_can_still_be_paid(
    repo: RetrainRepo, usd: float, made_before: int, planned: int
) -> None:
    """Asked until the $5 are gone, the answers would leave nothing for the judge."""
    outside = _dear(usd)

    outcome = _retrain(repo, _cheap_on_paper(repo), outside, max_usd=5.0, workers=1)

    assert outcome.result is None
    assert made_before < _asked(outside) < planned
    assert [outside.judged(name) for name in (LOW, HIGH)] == [outside.asked(name) for name in (LOW, HIGH)]
    assert outcome.spent_usd == pytest.approx(_asked(outside) * (usd + WRITER_USD + JUDGE_USD))
    assert outcome.spent_usd <= 5.0 + usd + WRITER_USD


@STOPS
def test_a_run_stopped_by_its_cap_goes_on_under_a_higher_one_and_pays_for_nothing_twice(
    repo: RetrainRepo, usd: float, made_before: int, planned: int
) -> None:
    settings = _cheap_on_paper(repo)
    first, second = _dear(usd), _dear(usd)

    stopped = _retrain(repo, settings, first, max_usd=5.0, workers=1)

    _assert_no_result(repo, stopped)
    assert stopped.stopped is not None and re.search(r"max-usd|\$5\.00", stopped.stopped)
    assert made_before < _asked(first) < planned
    assert stopped.missing_answers == planned - _asked(first)

    finished = _retrain(repo, settings, second, max_usd=100.0, workers=1)

    assert (finished.stopped, exit_code_for_retrain(finished)) == (None, 0)
    assert (_result(finished).result, _words(finished)) == ("candidate", {HIGH: "TEST"})
    assert (repo.out / "retrain_result.json").is_file()
    for name in (LOW, HIGH):
        assert sorted(first.asked(name) + second.asked(name)) == ALL
        assert sorted(first.judged(name) + second.judged(name)) == ALL
    assert finished.spent_usd == pytest.approx(80 * (usd + WRITER_USD + JUDGE_USD))


def test_what_an_earlier_attempt_spent_counts_toward_the_next_ones_cap(repo: RetrainRepo) -> None:
    """The first look's 20 answers cost $2.62. The other 60 are estimated at under $10 and over $7.38, so only with what
    was spent are they too much for a cap of $10. One of $12.50 covers both, until the vendor charges three times as
    much."""
    repo.vendor_configs({LOW: 0.10, HIGH: 0.10})
    settings = repo.settings(suite="forty", rivals=[HIGH], judge_usd_per_answer=JUDGE_USD)
    first = _failing(_dear(0.10).made, {(name, number): OUR_FAILURE for name in (LOW, HIGH) for number in LATER})
    under, second = _dear(0.10), _dear(0.30)
    before = _retrain(repo, settings, first, workers=1)
    assert before.result is None and before.spent_usd == pytest.approx(2.62)

    with pytest.raises(RetrainNotReady, match="max-usd"):
        _retrain(repo, settings, under, max_usd=10.0, workers=1)
    assert under.calls() == 0

    after = _retrain(repo, settings, second, max_usd=12.5, workers=1)

    assert after.result is None and _asked(second) > 0
    assert after.spent_usd == pytest.approx(2.62 + _asked(second) * (0.30 + WRITER_USD + JUDGE_USD))
    assert after.spent_usd <= 12.5 + 0.30 + WRITER_USD


@pytest.mark.parametrize(
    ("unscored", "out_of_credit"),
    [
        ([(LOW, 12)], False),
        ([(LOW, 33), (HIGH, 29)], False),
        ([(name, n) for name in (LOW, TAVILY, HIGH) for n in FIRST_LOOK], True),
    ],
    ids=["one of the first look", "two after the first look", "a judge out of credit"],
)
def test_an_answer_the_judge_could_not_score_leaves_no_word_and_only_its_score_to_get(
    repo: RetrainRepo, unscored: Collection[tuple[str, int]], out_of_credit: bool
) -> None:
    settings = repo.settings(suite="forty")
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}
    first, second = MadeOutside(made=made), MadeOutside(made=made)
    fails = first.judge.fatal if out_of_credit else first.judge.raises
    fails.update({made_answer(name, number): "the judge broke" for name, number in unscored})

    stopped = _retrain(repo, settings, first)

    _assert_no_result(repo, stopped)
    assert stopped.stopped is not None and "max-usd" not in stopped.stopped
    assert (stopped.missing_answers, stopped.missing_scores) == (0, len(unscored))
    assert WORDS.search(stopped.model_dump_json()) is None

    finished = _retrain(repo, settings, second)

    assert (finished.stopped, finished.missing_scores, exit_code_for_retrain(finished)) == (None, 0, 0)
    assert _words(finished) == {HIGH: "TEST", TAVILY: "OUT"}
    for name, numbers in {LOW: ALL, HIGH: ALL, TAVILY: FIRST_LOOK}.items():
        scored = [number for number in first.judged(name) if (name, number) not in unscored]
        assert sorted(scored + second.judged(name)) == numbers
        assert sorted(first.asked(name) + second.asked(name)) == numbers


@pytest.mark.parametrize("ours", [12, 20], ids=["in the first look", "after the first look"])
def test_a_call_that_failed_on_our_side_is_asked_again_and_a_providers_own_failure_counts_zero(
    repo: RetrainRepo, ours: int
) -> None:
    """The rival leads by 4 points on 36 questions, by 64 where today's choice failed, and is 60 behind on the 3 where
    it failed itself: 0.7 on average."""
    settings = repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: Made(points=60), HIGH: Made(points=64)}
    theirs = {(name, n): THEIR_FAILURE for name, n in [(LOW, 8), (HIGH, 26), (HIGH, 29), (HIGH, 33)]}
    first, second = _failing(made, {**theirs, (LOW, ours): OUR_FAILURE}), _failing(made, theirs)

    stopped = _retrain(repo, settings, first)
    _assert_no_result(repo, stopped)
    assert stopped.stopped is not None and stopped.missing_answers == 1

    finished = _retrain(repo, settings, second)

    assert set(first.asked(LOW)) & set(second.asked(LOW)) == {ours}
    assert set(first.asked(HIGH)) & set(second.asked(HIGH)) == set()
    for name in (LOW, HIGH):
        assert set(first.asked(name)) | set(second.asked(name)) == set(ALL)
    (rival,) = _result(finished).rivals
    assert rival.size is not None and rival.size.change.mean_diff == pytest.approx(0.7)
    assert rival.word == "NO"
    assert (finished.missing_answers, exit_code_for_retrain(finished)) == (0, 0)


@pytest.mark.parametrize(
    ("later", "failing", "answers", "word"),
    [({}, LATER, range(10, 11), "TEST"), ({HIGH: 5}, [], range(16, 40), "NO"), ({LOW: 10}, [], range(16, 40), "TEST")],
    ids=["no later answer there", "a rival still in gets worse", "a dropped rival would look better"],
)
def test_the_first_looks_words_stand_when_the_run_is_resumed(
    repo: RetrainRepo, later: Mapping[str, float], failing: Sequence[int], answers: range, word: str
) -> None:
    """On the first look HIGH leads by 20 points and TAVILY is 20 behind. The answers after it have the points in
    ``later``. Read with those the first attempt got, HIGH at 5 would be out by now, and today's choice at 10 would be
    behind TAVILY on average."""
    settings = _cheap_on_paper(repo, [TAVILY, HIGH])
    points = {LOW: 50, TAVILY: 30, HIGH: 70}
    made = {name: Made(points=of_100, usd=0.08) for name, of_100 in points.items()}
    first = _failing(made, {(name, number): OUR_FAILURE for name in (LOW, HIGH) for number in failing})
    second = _failing(made, {})
    for name, of_100 in later.items():
        for outside in (first, second):
            _score(outside, name, dict.fromkeys(LATER, of_100))

    stopped = _retrain(repo, settings, first, max_usd=7.5, workers=1)

    _assert_no_result(repo, stopped)
    there = {name: [number for number in first.asked(name) if number not in failing] for name in (LOW, HIGH)}
    assert len(there[HIGH]) in answers
    assert stopped.missing_answers == 80 - len(there[LOW]) - len(there[HIGH])
    assert first.asked(TAVILY) == FIRST_LOOK

    finished = _retrain(repo, settings, second)

    assert {name: sorted(there[name] + second.asked(name)) for name in there} == {LOW: ALL, HIGH: ALL}
    assert second.asked(TAVILY) == second.judged(TAVILY) == []
    assert _words(finished) == {HIGH: word, TAVILY: "OUT"}


@pytest.mark.parametrize(
    ("high", "ends"),
    [(FAR_ABOVE, "candidate"), (FAR_BELOW, "keep today's"), (Made(points=60.5, luck=15), "not shown")],
    ids=["candidate", "keep today's", "not shown"],
)
def test_a_finished_folder_gives_its_result_again_without_a_call_or_a_key(
    repo: RetrainRepo, high: Made, ends: str
) -> None:
    settings = repo.settings(suite="forty", rivals=[HIGH])
    first = _retrain(repo, settings, MadeOutside(made={LOW: TODAYS, HIGH: high}))
    assert _result(first).result == ends
    candidate = _files(repo.out / "candidate")
    otherwise = MadeOutside(made={LOW: Made(points=90, usd=1.0), HIGH: Made(points=10, usd=1.0)})

    again = _retrain(repo, settings, otherwise, env={}, max_usd=0.01)

    assert otherwise.calls() == 0
    assert (again.result, again.stopped, again.spent_usd) == (first.result, None, first.spent_usd)
    assert (exit_code_for_retrain(first), exit_code_for_retrain(again)) == (0, 0)
    assert _files(repo.out / "candidate") == candidate


Change = Callable[[RetrainRepo, MadeOutside], None]


def _another_spread(repo: RetrainRepo, _: MadeOutside) -> None:
    _replace(repo.table.with_name("retrain.toml"), "score_spread = 30.0", "score_spread = 20.0")


def _one_rival_fewer(repo: RetrainRepo, _: MadeOutside) -> None:
    _replace(repo.table.with_name("retrain.toml"), f'"{TAVILY}", ', "")


def _another_bar(repo: RetrainRepo, _: MadeOutside) -> None:
    _replace(repo.table.with_name("rule.toml"), "may_add_pct = 10.0", "may_add_pct = 12.0")


def _another_row(repo: RetrainRepo, _: MadeOutside) -> None:
    """Of an arm the run doesn't ask, so today's choice stays the same."""
    _replace(repo.table, '"quality": 0.3,', '"quality": 0.31,')


def _another_question(repo: RetrainRepo, _: MadeOutside) -> None:
    """In place of one that comes after the first look."""
    asked, manifest = (repo.root / "data_sets" / "forty" / name for name in ("0.questions.jsonl", "0.toml"))
    before = hashlib.sha256(asked.read_bytes()).hexdigest()
    _replace(asked, question(33), question(50))
    _replace(manifest, before, hashlib.sha256(asked.read_bytes()).hexdigest())


def _another_judge(_: RetrainRepo, outside: MadeOutside) -> None:
    outside.judge.version = "web-evals-v1.1"


FIXED = {
    "score_spread": "score_spread",
    "rivals": "rivals",
    "rule": "rule",
    "table": "table",
    "suite": "suite|question",
    "judge": "judge|scorer",
}
"""What a run's folder fixes, each with how a refusal may name it."""


@pytest.mark.parametrize(
    ("changed", "change", "finished"),
    [
        ("score_spread", _another_spread, False),
        ("rivals", _one_rival_fewer, False),
        ("rule", _another_bar, False),
        ("table", _another_row, False),
        ("suite", _another_question, False),
        ("judge", _another_judge, False),
        ("rule", _another_bar, True),
    ],
    ids=["a setting", "the rivals", "the rule", "the table", "a question", "the judge", "the rule of a finished one"],
)
def test_a_folder_goes_on_only_with_the_inputs_it_was_started_with(
    repo: RetrainRepo, changed: str, change: Change, finished: bool
) -> None:
    settings = repo.settings(suite="forty")
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}
    first, other, again = (MadeOutside(made=made) for _ in range(3))
    if not finished:
        first.judge.raises[made_answer(LOW, 12)] = "the judge broke"
    assert (_retrain(repo, settings, first).result is not None) == finished
    inputs = _files(repo.root / "settings") | _files(repo.root / "data_sets")
    before = _files_but_locks(repo.out)

    change(repo, other)
    with pytest.raises(RetrainInputsChanged) as refused:
        _retrain(repo, settings, other, max_usd=90.0, workers=2)

    said = str(refused.value).replace(str(repo.root), "")
    assert re.search(FIXED[changed], said), said
    assert [name for name in FIXED if name != changed and name in said] == []
    assert other.calls() == 0
    assert _files_but_locks(repo.out) == before

    for path, content in inputs.items():
        if content is not None:
            path.write_bytes(content)
    assert _words(_retrain(repo, settings, again, max_usd=90.0, workers=2)) == {HIGH: "TEST", TAVILY: "OUT"}
    assert set(first.asked(LOW)).isdisjoint(again.asked(LOW))


@pytest.mark.parametrize(
    "theirs", ["notes.txt", "made-up-suite-0123/run.json", "candidate/candidate.json"], ids=lambda name: str(name)
)
def test_a_folder_with_another_programs_files_is_refused_and_left_as_it_was(repo: RetrainRepo, theirs: str) -> None:
    settings = repo.settings(suite="forty", rivals=[TAVILY])
    outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_BELOW})
    file = repo.out / theirs
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"made": "by hand"}))
    before = _files(repo.out)

    with pytest.raises(WebenchError):
        _retrain(repo, settings, outside)

    assert outside.calls() == 0
    assert _files(repo.out) == before

    file.unlink()
    if file.parent != repo.out:
        file.parent.rmdir()
    assert _words(_retrain(repo, settings, outside)) == {TAVILY: "OUT"}


@dataclass
class WaitingRouter(MadeRouter):
    """Waits before each answer."""

    wait: Callable[[], None] = lambda: None

    async def search(self, query: str, *, provider: str, **params: Any) -> SearchResponse:
        self.wait()
        return await super().search(query, provider=provider, **params)


class WaitingJudge(FakeJudge):
    """Waits before it checks an answer's facts."""

    def __init__(self, wait: Callable[[], None]) -> None:
        super().__init__()
        self.wait = wait

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        self.wait()
        return super().gather_evidence(item, tools)


def _retrain_and_wait(repo: RetrainRepo, settings: Path, at: str, reached: Event, go_on: Event) -> None:
    """What the other process does: it sits in its first call to a vendor or to the judge until it may go on."""

    def wait() -> None:
        reached.set()
        go_on.wait(timeout=60)

    outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_BELOW})
    if at == "asks":
        outside.router = WaitingRouter(made=outside.made, wait=wait)
    else:
        scores = outside.judge.judgements
        outside.judge = WaitingJudge(wait)
        outside.judge.judgements = scores
    _retrain(repo, settings, outside, workers=1)


@pytest.mark.parametrize("at", ["asks", "judges"])
def test_a_folder_another_process_is_writing_to_is_refused_and_left_as_it_was(repo: RetrainRepo, at: str) -> None:
    settings = repo.settings(suite="forty", rivals=[TAVILY])
    spawn = multiprocessing.get_context("spawn")
    reached, go_on = spawn.Event(), spawn.Event()
    other = spawn.Process(target=_retrain_and_wait, args=(repo, settings, at, reached, go_on))
    other.start()
    try:
        assert reached.wait(timeout=60)
        before = _files_but_locks(repo.out)
        outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_BELOW})

        with pytest.raises(WebenchError):
            _retrain(repo, settings, outside)

        assert outside.calls() == 0
        assert _files_but_locks(repo.out) == before
    finally:
        go_on.set()
        other.join(timeout=60)
    assert other.exitcode == 0
    assert _words(_retrain(repo, settings, outside)) == {TAVILY: "OUT"}
    assert outside.calls() == 0


@pytest.mark.parametrize("named", [True, False], ids=["the rule names two rivals", "the rule names no number"])
def test_a_rival_dropped_at_the_first_look_still_raises_the_bar_for_a_lead(repo: RetrainRepo, named: bool) -> None:
    """The survivor leads by 3 points give or take 13: in about 93% of the redraws."""

    def outcome(out: RetrainRepo, rivals: list[str]) -> RetrainOutcome:
        settings = out.settings(suite="forty", rivals=rivals)
        _replace(out.table.with_name("rule.toml"), "lead = 0.95", "lead = 0.90")
        if named:
            name_rivals(out, len(rivals))
        made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: Made(points=63, luck=13)}
        return _retrain(out, settings, MadeOutside(made={name: made[name] for name in (LOW, *rivals)}))

    alone_root = repo.root / "alone"
    alone_root.mkdir()
    alone = make_repo(alone_root)
    alone.suite("forty", rows([question(n) for n in ALL], label="test"))

    of_two, single = outcome(repo, [TAVILY, HIGH]), outcome(alone, [HIGH])

    leads = [
        verdict.size.leads
        for ended in (of_two, single)
        for verdict in _result(ended).rivals
        if verdict.rival == HIGH and verdict.size is not None
    ]
    assert len(leads) == 2 and 0.90 < min(leads) <= max(leads) < 0.95
    assert _words(of_two) == {TAVILY: "OUT", HIGH: "NO"}
    assert _words(single) == {HIGH: "TEST"}
