"""`webench router retrain providers` on a made-up repo: a blank answer that was cut off doesn't keep a run open, a
folder fixes its vendor configs and its evidence vendors, and the dry run refuses the folders the run refuses. Every
question, score, price, time and row here is invented."""

import json
import re
import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from web_router.types import SearchResponse

from tests.judge_fakes import dims, scorer
from tests.retrain_fakes import (
    CONFIG_OF,
    ENV,
    HIGH,
    JUDGE_USD_PER_CALL,
    LOW,
    NIMBLE,
    NOT_IN_THE_TABLE,
    TAVILY,
    FakeSent,
    Made,
    MadeOutside,
    MadeRouter,
    Numbers,
    Outside,
    RepeatingWriter,
    RetrainRepo,
    made_answer,
    make_repo,
    question,
    question_number,
    rows,
)
from tests.vendor_fakes import FakeProviderError, completion_response
from webench import api
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainPlan,
    RetrainProvidersRequest,
    RetrainResult,
    exit_code_for_retrain,
    plan_retrain_providers,
    retrain_providers,
)
from webench.errors import NotARunFolder, RetrainInputsChanged, WebenchError
from webench.scoring.policy import EvidencePolicy

TODAYS = Made(points=60)
FAR_ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=40, luck=3)
FIRST_LOOK = [0, 2, 9, 11, 12, 14, 17, 19, 21, 24]  # the lowest ten of question(0) to question(39) by sha256
ALL = list(range(40))
LATER = [n for n in ALL if n not in FIRST_LOOK]
FOUR, FIVE = LATER[::8], LATER[::7]  # apart, since the runner stops asking after three failures of ours in a row
TOO_MANY_CALLS = FakeProviderError("too many calls", kind="rate_limit", status_code=429)
BROKEN = FakeProviderError("the provider broke", kind="upstream", status_code=500)

Answer = tuple[str, int]  # the vendor config, and the question's number


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suite holds just the 40 planned questions, half of them odd."""
    made_up = make_repo(tmp_path)
    made_up.suite("forty", rows([question(n) for n in ALL], label="test"))
    return made_up


@dataclass
class BusyRouter(MadeRouter):
    """Takes no more calls for the answers in ``busy``: a failure on our side."""

    busy: Collection[Answer] = ()

    async def search(self, query: str, *, provider: str, **params: Any) -> SearchResponse:
        found = await super().search(query, provider=provider, **params)
        if (CONFIG_OF["search", provider, params.get("effort")], question_number(query)) in self.busy:
            raise TOO_MANY_CALLS
        return found


@dataclass
class StumblingWriter(RepeatingWriter):
    """Hits its length limit before the first word of the answers in ``blank``, and raises for those in ``fails``."""

    blank: Collection[Answer] = ()
    fails: Mapping[Answer, Exception] = field(default_factory=dict)
    asked: list[Answer] = field(default_factory=list)

    async def __call__(self, **call: Any) -> Any:
        written = await super().__call__(**call)
        text = written.choices[0].message.content
        answer = (text.split(" | ")[0], question_number(text))
        self.asked.append(answer)
        if answer in self.fails:
            raise self.fails[answer]
        return completion_response("", finish_reason="length") if answer in self.blank else written


@dataclass
class OtherEvidence(MadeOutside):
    """Its judge has only the evidence vendors that the policy leaves in, as web-evals' own has."""

    def runtime(self) -> api.Runtime:
        def judged_by(_: Mapping[str, str], policy: EvidencePolicy) -> Any:
            judge = copy(self.judge)  # it records what it was asked in the same lists
            judge.providers = [vendor for vendor in self.judge.providers if vendor not in policy.exclude]
            return scorer(judge, policy=policy, price=lambda *_: JUDGE_USD_PER_CALL)

        return replace(super().runtime(), scorer=judged_by)


def _busy(made: Mapping[str, Made], busy: Collection[Answer]) -> MadeOutside:
    outside = OtherEvidence(made=made)
    outside.router = BusyRouter(made=made, busy=busy)
    return outside


def _stumbling(
    made: Mapping[str, Made], blank: Collection[Answer], fails: Mapping[Answer, Exception] | None = None
) -> tuple[MadeOutside, StumblingWriter]:
    outside, writer = MadeOutside(made=made), StumblingWriter(blank=blank, fails=fails or {})
    outside.completion = writer
    return outside, writer


def _request(repo: RetrainRepo, settings: Path) -> RetrainProvidersRequest:
    return RetrainProvidersRequest(settings=settings, out=repo.out, max_usd=100.0)


def _retrain(repo: RetrainRepo, settings: Path, outside: Outside) -> RetrainOutcome:
    return retrain_providers(repo.root, _request(repo, settings), ENV, outside.runtime(), sent=FakeSent())


def _plan(repo: RetrainRepo, settings: Path, outside: Outside) -> RetrainPlan:
    return plan_retrain_providers(repo.root, _request(repo, settings), ENV, outside.runtime(), sent=FakeSent())


def _result(outcome: RetrainOutcome) -> RetrainResult:
    assert outcome.result is not None, outcome.stopped
    return outcome.result


def _words(outcome: RetrainOutcome) -> dict[str, str]:
    return {verdict.rival: verdict.word for verdict in _result(outcome).rivals}


def _leads(outcome: RetrainOutcome) -> dict[str, float]:
    """The points a call each rival is ahead by, on average."""
    return {verdict.rival: verdict.size.change.mean_diff for verdict in _result(outcome).rivals if verdict.size}


def _missing(outcome: RetrainOutcome) -> tuple[int, int]:
    return outcome.missing_answers, outcome.missing_scores


def _files(folder: Path) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.is_file() else None for path in folder.rglob("*")}


def _files_but_locks(folder: Path) -> dict[Path, bytes | None]:
    """Trying a lock may leave a file of its own."""
    return {path: content for path, content in _files(folder).items() if "lock" not in str(path.relative_to(folder))}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


Change = Callable[[RetrainRepo, MadeOutside], None]


def _params_of(name: str) -> Change:
    """Asks ``name`` for 12 results instead of 10."""

    def change(repo: RetrainRepo, _: MadeOutside) -> None:
        path = repo.root / "vendor_configs.toml"
        blocks = path.read_text().split("[[vendor_config]]")
        for place, block in enumerate(blocks[1:], start=1):
            config = tomllib.loads(block)
            if f"{config['vendor']}.{config['tool']}@{config['tier']}" == name:
                assert block.count("max_results = 10") == 1, block
                blocks[place] = block.replace("max_results = 10", "max_results = 12")
        edited = "[[vendor_config]]".join(blocks)
        assert edited != path.read_text(), name
        path.write_text(edited)

    return change


def _longer_answers(repo: RetrainRepo, _: MadeOutside) -> None:
    """What a user would do about an answer that was cut off."""
    _replace(repo.root / "vendor_configs.toml", "\nmax_tokens = 1500\n", "\nmax_tokens = 8000\n")


def _another_spread(repo: RetrainRepo, _: MadeOutside) -> None:
    _replace(repo.table.with_name("retrain.toml"), "score_spread = 30.0", "score_spread = 20.0")


def _another_bar(repo: RetrainRepo, _: MadeOutside) -> None:
    _replace(repo.table.with_name("rule.toml"), "may_add_pct = 10.0", "may_add_pct = 12.0")


def _another_judge(_: RetrainRepo, outside: MadeOutside) -> None:
    outside.judge.version = "web-evals-v1.1"


def _nothing(_: RetrainRepo, __: MadeOutside) -> None:
    """The same inputs."""


@pytest.mark.parametrize(
    ("blank", "leads"),
    [
        ((HIGH, 12), {HIGH: 4.0, TAVILY: 4.5}),
        ((HIGH, 20), {HIGH: 4.0, TAVILY: 4.5}),
        ((LOW, 20), {HIGH: 4.0, TAVILY: 4.0}),
    ],
    ids=["a rival's in the first look", "a rival's after the first look", "today's choice's"],
)
def test_a_blank_answer_that_was_cut_off_is_left_out_and_the_run_ends_in_a_result(
    repo: RetrainRepo, blank: Answer, leads: Mapping[str, float]
) -> None:
    """Both rivals lead by 4 points a question, and TAVILY by 24 on the one with the blank answer. Counted as 0, a
    blank answer of HIGH would leave it a lead of 2.4, and one of today's choice would give it 5.5."""
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    made = {LOW: TODAYS, TAVILY: Made(points=64), HIGH: Made(points=64)}
    (first, writer), again = _stumbling(made, [blank]), MadeOutside(made=made)
    first.judge.judgements[made_answer(TAVILY, blank[1])] = dims(*[8.4] * 5)

    ended = _retrain(repo, settings, first)

    assert (_result(ended).result, _words(ended)) == ("candidate", {TAVILY: "TEST", HIGH: "TEST"})
    assert _leads(ended) == pytest.approx(leads)
    assert set(_result(ended).numbers) == set(made)
    assert (ended.stopped, _missing(ended), exit_code_for_retrain(ended)) == (None, (0, 0), 0)
    assert sorted(writer.asked) == sorted((name, number) for name in made for number in ALL)
    for name in made:
        assert first.asked(name) == ALL
        assert first.judged(name) == [number for number in ALL if (name, number) != blank]

    assert _retrain(repo, settings, again).result == ended.result
    assert again.calls() == 0


@pytest.mark.parametrize(
    ("min_complete_share", "blank", "word", "ends"),
    [
        (0.9, {HIGH: FOUR}, "TEST", "candidate"),
        (0.9, {HIGH: FIVE}, "NO VERDICT", "not shown"),
        (0.875, {HIGH: FIVE}, "TEST", "candidate"),
        (0.9, {LOW: FIVE[:2], HIGH: FIVE[2:]}, "NO VERDICT", "not shown"),
        (0.9, {LOW: FOUR, HIGH: FOUR}, "TEST", "candidate"),
        (0.9, {HIGH: FIRST_LOOK[:2]}, "TEST", "candidate"),
    ],
    ids=[
        "as many as the rule allows",
        "one more",
        "a rule that allows one more",
        "one more, of both together",
        "both on the same questions",
        "too many for the first look alone",
    ],
)
def test_more_blank_answers_than_the_rule_allows_leave_no_verdict(
    repo: RetrainRepo, min_complete_share: float, blank: Mapping[str, Sequence[int]], word: str, ends: str
) -> None:
    """Of 40 questions, 4 without both answers leave 90% and 5 leave 87.5%. The rule's limit on failed answers is out
    of the way."""
    settings = repo.settings(suite="forty", rivals=[HIGH])
    rule = repo.table.with_name("rule.toml")
    _replace(rule, "max_failed_share = 0.1", "max_failed_share = 0.2")
    _replace(rule, "min_complete_share = 0.9", f"min_complete_share = {min_complete_share}")
    answers = [(name, number) for name, numbers in blank.items() for number in numbers]
    outside, _ = _stumbling({LOW: TODAYS, HIGH: FAR_ABOVE}, answers)

    outcome = _retrain(repo, settings, outside)

    assert (_result(outcome).result, _words(outcome)) == (ends, {HIGH: word})
    assert (outcome.stopped, _missing(outcome), exit_code_for_retrain(outcome)) == (None, (0, 0), 0)
    assert [outside.asked(name) for name in (LOW, HIGH)] == [ALL, ALL]


@pytest.mark.parametrize("beside", [[], [(HIGH, 29), (LOW, 12)]], ids=["alone", "beside two blank answers"])
@pytest.mark.parametrize("failure", [TOO_MANY_CALLS, BROKEN], ids=["too many calls", "a broken provider"])
@pytest.mark.parametrize("number", [14, 20], ids=["in the first look", "after the first look"])
def test_an_answer_the_writer_failed_to_write_for_another_reason_is_still_asked_again(
    repo: RetrainRepo, number: int, failure: Exception, beside: Collection[Answer]
) -> None:
    """The search results are saved, so only the writer is asked again."""
    settings = repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    first, writer = _stumbling(made, beside, {(HIGH, number): failure})
    second, writer_again = _stumbling(made, beside)

    stopped = _retrain(repo, settings, first)

    assert (stopped.result, exit_code_for_retrain(stopped)) == (None, 1)
    assert stopped.stopped is not None and stopped.missing_answers == 1
    assert not (repo.out / "retrain_result.json").exists()

    finished = _retrain(repo, settings, second)

    assert (_result(finished).result, _words(finished), _missing(finished)) == ("candidate", {HIGH: "TEST"}, (0, 0))
    assert set(writer.asked) & set(writer_again.asked) == {(HIGH, number)}
    assert set(writer.asked) | set(writer_again.asked) == {(name, n) for name in made for n in ALL}
    for name in made:
        written = [n for n in ALL if (name, n) not in beside]
        assert sorted(first.judged(name) + second.judged(name)) == written


@pytest.mark.parametrize(
    ("change", "named", "finished"),
    [
        (_params_of(HIGH), {HIGH}, False),
        (_params_of(TAVILY), {TAVILY}, False),
        (_params_of(LOW), {LOW}, False),
        (_longer_answers, {LOW, TAVILY, HIGH}, False),
        (_params_of(HIGH), {HIGH}, True),
        (_params_of(NIMBLE), set(), False),
        (_params_of(NOT_IN_THE_TABLE), set(), False),
    ],
    ids=[
        "a rival",
        "a rival dropped at the first look",
        "today's choice",
        "the answer writer",
        "a rival of a finished run",
        "a rival that was left out",
        "a config nobody named",
    ],
)
def test_an_edit_of_what_the_run_asks_is_refused_by_name_and_of_what_it_does_not_ask_is_not(
    repo: RetrainRepo, change: Change, named: set[str], finished: bool
) -> None:
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH, NIMBLE], without_key=("nimble",))
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}
    first = _busy(made, [] if finished else [(LOW, 20)])
    other, again = MadeOutside(made=made), MadeOutside(made=made)
    assert (_retrain(repo, settings, first).result is not None) == finished
    configs = repo.root / "vendor_configs.toml"
    unedited, before = configs.read_text(), _files_but_locks(repo.out)

    change(repo, other)
    if named:
        with pytest.raises(RetrainInputsChanged) as refused:
            _retrain(repo, settings, other)
        assert {name for name in (LOW, TAVILY, HIGH, NIMBLE) if name in str(refused.value)} == named
        assert other.calls() == 0
        assert _files_but_locks(repo.out) == before
        configs.write_text(unedited)

    ended = _retrain(repo, settings, again)

    assert _result(ended).result == "candidate"
    assert {name: _words(ended)[name] for name in (TAVILY, HIGH)} == {TAVILY: "OUT", HIGH: "TEST"}
    assert {name: again.asked(name) for name in made} == {LOW: [] if finished else [20], TAVILY: [], HIGH: []}


@pytest.mark.parametrize(
    ("holds", "change", "refusal", "says"),
    [
        ("a stopped run", _another_spread, RetrainInputsChanged, "score_spread"),
        ("a stopped run", _another_bar, RetrainInputsChanged, "rule"),
        ("a stopped run", _another_judge, RetrainInputsChanged, "judge|scorer"),
        ("a stopped run", _params_of(HIGH), RetrainInputsChanged, re.escape(HIGH)),
        ("notes.txt", _nothing, NotARunFolder, ""),
        ("made-up-suite-0123/run.json", _nothing, NotARunFolder, ""),
        ("candidate/candidate.json", _nothing, NotARunFolder, ""),
        ("a stopped run", _nothing, None, ""),
        ("nothing", _nothing, None, ""),
    ],
    ids=[
        "another setting",
        "another rule",
        "another judge",
        "an edited rival",
        "a file of the user's",
        "another run",
        "another candidate",
        "the same inputs",
        "an empty folder",
    ],
)
def test_the_dry_run_refuses_the_folders_the_run_refuses_and_writes_nothing(
    repo: RetrainRepo, holds: str, change: Change, refusal: type[WebenchError] | None, says: str
) -> None:
    settings = repo.settings(suite="forty", rivals=[HIGH])
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    still_to_ask, spent = (20, 80), 0.0
    if holds == "a stopped run":
        stopped = _retrain(repo, settings, _busy(made, [(LOW, 20)]))
        assert (stopped.result, stopped.missing_answers) == (None, 1)
        still_to_ask, spent = (0, 1), stopped.spent_usd
    elif holds == "nothing":
        repo.out.mkdir()
    else:
        (repo.out / holds).parent.mkdir(parents=True)
        (repo.out / holds).write_text(json.dumps({"made": "by hand"}))
    outside = MadeOutside(made=made)
    change(repo, outside)
    before = _files(repo.root)

    if refusal is not None:
        with pytest.raises(refusal) as refused:
            _plan(repo, settings, outside)
        assert re.search(says, str(refused.value).replace(str(repo.root), "")), refused.value
    else:
        plan = _plan(repo, settings, outside)
        assert (plan.today, plan.rivals, [check.name for check in plan.checks if not check.ok]) == (LOW, (HIGH,), [])
        assert (plan.calls_first_look, plan.calls_at_most) == still_to_ask
        assert plan.spent_usd == pytest.approx(spent)

    assert outside.calls() == 0
    assert _files(repo.root) == before


@pytest.mark.parametrize(
    ("excluded", "otherwise", "version"),
    [
        (None, ["nimble"], "web-evals-v1.0@1.0.0+no-exa"),
        (["nimble"], None, "web-evals-v1.0@1.0.0+no-exa-nimble"),
        (["parallel"], ["nimble"], "web-evals-v1.0@1.0.0+no-exa-parallel"),
        (["nimble", "exa"], ["nimble"], "web-evals-v1.0@1.0.0+no-exa-nimble"),
    ],
    ids=["none", "nimble", "parallel", "two vendors"],
)
def test_a_vendor_kept_out_of_the_evidence_checks_no_answer_and_the_judge_version_says_so(
    repo: RetrainRepo, excluded: list[str] | None, otherwise: list[str] | None, version: str
) -> None:
    """The first attempt gets no later answer of today's choice, so both attempts have answers to check. Tavily is
    never one of the judge's vendors, and Exa is compared, so it checks no answer."""

    def settings(exclude_evidence: list[str] | None) -> Path:
        return repo.settings(suite="forty", rivals=[TAVILY, HIGH], exclude_evidence=exclude_evidence)

    made = {LOW: TODAYS, TAVILY: Made(points=75, luck=3), HIGH: FAR_ABOVE}
    first = _busy(made, [(LOW, number) for number in LATER])
    other, second = OtherEvidence(made=made), OtherEvidence(made=made)
    assert _retrain(repo, settings(excluded), first).result is None

    with pytest.raises(RetrainInputsChanged, match="exclude_evidence"):
        _retrain(repo, settings(otherwise), other)
    assert other.calls() == 0

    result = _result(_retrain(repo, settings(excluded), second))

    checks = [*first.judge.gathered, *second.judge.gathered]
    for step in (FIRST_LOOK, LATER):
        checked_by = {vendor for answer, vendor in checks if question_number(answer) in step}
        assert checked_by == {"nimble", "parallel"} - set(excluded or ())
    assert [answer for answer, vendor in checks if answer.startswith(f"{vendor}.")] == []
    assert sorted(answer for answer, _ in checks) == sorted(made_answer(name, n) for name in made for n in ALL)
    assert result.scorer_version == version


TODAYS_IS_TAVILY: Mapping[str, Numbers] = {TAVILY: (0.62, 0.005, 0.4), HIGH: (0.60, 0.008, 0.8)}
