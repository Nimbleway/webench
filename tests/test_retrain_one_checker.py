"""`webench router retrain providers` on a made-up repo: no vendor it asks checks an answer, so all answers to one
question have the same checker. Every question, score, price and key here is invented."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from tests.retrain_fakes import (
    ENV,
    HIGH,
    LOW,
    NIMBLE,
    NIMBLE_RESEARCH,
    NOT_IN_THE_TABLE,
    RESEARCH_TODAY,
    TAVILY,
    TURBO,
    YOU_RESEARCH,
    FakeSent,
    Made,
    Numbers,
    RetrainRepo,
    made_answer,
    make_repo,
    question,
    question_number,
    rows,
)
from tests.test_retrain_asked import JUDGE_KEYS, _named, _no, _plan, _retrain
from tests.test_retrain_costs import ApiThatEnds, _command, made_up  # noqa: F401  (made_up is a fixture)
from tests.test_retrain_folder import (
    ALL,
    FIRST_LOOK,
    FOUR,
    LATER,
    TODAYS_IS_TAVILY,
    Answer,
    BusyRouter,
    OtherEvidence,
    _result,
    _words,
)
from webench import api
from webench.errors import RetrainInputsChanged, RetrainNotReady
from webench.models import Vertical
from webench.scoring.policy import EvidencePolicy
from webench.scoring.protocol import Scorer
from webench.scoring.web_evals import web_evals_scorer

TODAYS, ABOVE, FAR_BELOW = Made(points=60), Made(points=75, luck=3), Made(points=40, luck=3)
JUDGES = ("nimble", "exa", "parallel")
"""The vendors that the judge can check an answer with."""
NONE_OF_THE_JUDGES: Mapping[str, Numbers] = {TAVILY: (0.62, 0.005, 0.4), NOT_IN_THE_TABLE: (0.60, 0.008, 0.8)}
VERSION = "web-evals-v1.0@1.0.0"
SUITES: Mapping[Vertical, str] = {"search": "forty", "research": "forty-research"}


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suites hold just the 40 planned questions."""
    made = make_repo(tmp_path)
    for tool, name in SUITES.items():
        made.suite(name, rows([question(n) for n in ALL], label=name, tool=tool))
    return made


@dataclass
class Checked(OtherEvidence):
    """Its judge refuses to leave out what web-evals refuses to: a vendor it doesn't search with, or every one. The
    vendors take no call for the answers in ``busy``."""

    busy: Collection[Answer] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.router = BusyRouter(made=self.made, busy=self.busy)

    def runtime(self) -> api.Runtime:
        runtime = super().runtime()

        def judged_by(env: Mapping[str, str], policy: EvidencePolicy) -> Scorer:
            web_evals_scorer(policy=policy)
            return runtime.scorer(env, policy)

        return replace(runtime, scorer=judged_by)


def _settings(repo: RetrainRepo, tool: Vertical = "search", **changes: Any) -> Path:
    return repo.settings(tool, suite=SUITES[tool], **changes)


def _checkers(*attempts: Checked) -> dict[int, set[str]]:
    """The vendors that checked the answers to each question, over every attempt."""
    checkers: dict[int, set[str]] = {}
    for answer, vendor in (check for attempt in attempts for check in attempt.judge.gathered):
        checkers.setdefault(question_number(answer), set()).add(vendor)
    return checkers


def _verdict_files(repo: RetrainRepo) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in repo.out.glob("*/verdicts/*.jsonl")}


def _check(plan: api.RetrainPlan, name: str) -> str:
    """The detail of the check ``name``."""
    (detail,) = [check.detail for check in plan.checks if check.name == name]
    return detail


# 1. No vendor that the run asks checks an answer.


@pytest.mark.parametrize(
    ("tool", "changes", "asked", "checkers", "kept_out"),
    [
        ("search", {"rivals": [TAVILY]}, [LOW, TAVILY], {"nimble", "parallel"}, "+no-exa"),
        ("search", {"table": TODAYS_IS_TAVILY, "rivals": [HIGH]}, [TAVILY, HIGH], {"nimble", "parallel"}, "+no-exa"),
        ("search", {"rivals": [HIGH, TAVILY]}, [LOW, HIGH, TAVILY], {"nimble", "parallel"}, "+no-exa"),
        ("search", {"rivals": [TAVILY, NIMBLE]}, [LOW, TAVILY, NIMBLE], {"parallel"}, "+no-exa-nimble"),
        ("research", {}, [RESEARCH_TODAY, YOU_RESEARCH, NIMBLE_RESEARCH], {"exa"}, "+no-nimble-parallel"),
        (
            "search",
            {"rivals": [TAVILY, NIMBLE], "without_key": ["nimble"]},
            [LOW, TAVILY],
            {"nimble", "parallel"},
            "+no-exa",
        ),
        ("search", {"rivals": [TAVILY], "exclude_evidence": ["exa"]}, [LOW, TAVILY], {"nimble", "parallel"}, "+no-exa"),
        ("search", {"rivals": [TAVILY], "exclude_evidence": ["nimble"]}, [LOW, TAVILY], {"parallel"}, "+no-exa-nimble"),
        (
            "search",
            {"rivals": [TAVILY], "exclude_evidence": ["nimble", "exa"]},
            [LOW, TAVILY],
            {"parallel"},
            "+no-exa-nimble",
        ),
    ],
    ids=[
        "today's choice's vendor",
        "a rival's vendor",
        "one vendor at two tiers",
        "today's choice's vendor and a rival's",
        "the same in research",
        "a rival left out before the first call",
        "exclude_evidence names the compared one",
        "exclude_evidence names another one",
        "exclude_evidence names both",
    ],
)
def test_all_answers_to_a_question_have_one_checker_and_it_is_no_compared_vendor(
    repo: RetrainRepo,
    tool: Vertical,
    changes: Mapping[str, Any],
    asked: Sequence[str],
    checkers: set[str],
    kept_out: str,
) -> None:
    """The rivals stay in to the end. Tavily and You.com are never the judge's vendors."""
    outside = Checked(made={**dict.fromkeys(asked, ABOVE), asked[0]: TODAYS})

    result = _result(_retrain(repo, _settings(repo, tool, **changes), outside))

    checked = sorted(answer for answer, _ in outside.judge.gathered)
    assert checked == sorted(made_answer(name, n) for name in asked for n in ALL)
    by_question = _checkers(outside)
    assert {n: len(vendors) for n, vendors in by_question.items()} == dict.fromkeys(ALL, 1), by_question
    assert set().union(*by_question.values()) == checkers
    assert result.scorer_version == VERSION + kept_out
    assert set(_verdict_files(repo)) == {f"{VERSION}{kept_out}.jsonl"}


def test_naming_a_compared_vendor_in_exclude_evidence_changes_no_check(repo: RetrainRepo) -> None:
    def checks(*excluded: str) -> tuple[api.Check, ...]:
        return _plan(repo, _settings(repo, rivals=[TAVILY], exclude_evidence=[*excluded]), outside=Checked()).checks

    assert checks("exa") == checks()
    assert checks("exa", "nimble") == checks("nimble")


# 2. The first paid call fixes who checks.


@pytest.mark.parametrize("busy", [(), FOUR], ids=["in one go", "resumed"])
@pytest.mark.parametrize(
    ("at_start", "word", "checkers", "kept_out"),
    [
        (FakeSent(), "OUT", {"parallel"}, "+no-exa-nimble"),
        (FakeSent(differs={NIMBLE: ("max_results",)}), "NO", {"nimble", "parallel"}, "+no-exa"),
    ],
    ids=["dropped at the first look", "left out at the start, and its request is fine now"],
)
def test_who_checks_stays_as_the_run_was_started(
    repo: RetrainRepo, busy: Sequence[int], at_start: FakeSent, word: str, checkers: set[str], kept_out: str
) -> None:
    """The first attempt gets and judges all but the ``busy`` answers of today's choice. The rival's answers to those
    questions are checked in it, and today's choice's in the second."""
    settings = _settings(repo, rivals=[NIMBLE, TAVILY])
    made = {LOW: TODAYS, NIMBLE: FAR_BELOW, TAVILY: ABOVE}
    first, second = Checked(made=made, busy=[(LOW, n) for n in busy]), Checked(made=made)

    assert _retrain(repo, settings, first, sent=at_start).missing_answers == len(busy)
    ended = _retrain(repo, settings, second)

    assert _words(ended) == {TAVILY: "TEST", NIMBLE: word}
    assert sorted(answer for answer, _ in second.judge.gathered) == sorted(made_answer(LOW, n) for n in busy)
    by_question = _checkers(first, second)
    assert {n: len(vendors) for n, vendors in by_question.items()} == dict.fromkeys(ALL, 1), by_question
    for step in (FIRST_LOOK, LATER):
        assert set().union(*(by_question[n] for n in step)) == checkers
    assert _result(ended).scorer_version == VERSION + kept_out
    assert set(_verdict_files(repo)) == {f"{VERSION}{kept_out}.jsonl"}


def test_a_dropped_rivals_vendor_still_does_not_check_so_a_resumed_run_needs_no_key_of_it(repo: RetrainRepo) -> None:
    settings = _settings(repo, rivals=[NIMBLE, TAVILY])
    made = {LOW: TODAYS, NIMBLE: FAR_BELOW, TAVILY: ABOVE}
    at_start = _check(_plan(repo, settings, outside=Checked()), "evidence")
    assert _retrain(repo, settings, Checked(made=made, busy=[(LOW, 20)])).missing_answers == 1

    env = {name: key for name, key in ENV.items() if name != "NIMBLE_API_KEY"}
    resumed = _plan(repo, settings, env=env, outside=Checked())

    assert (resumed.dropped, _no(resumed)) == ((NIMBLE,), {})
    assert _check(resumed, "evidence") == at_start


def test_settings_that_now_leave_nobody_to_check_are_refused_as_changed_on_a_started_folder(repo: RetrainRepo) -> None:
    started = Checked(made={LOW: TODAYS, TAVILY: ABOVE}, busy=[(LOW, 20)])
    assert _retrain(repo, _settings(repo, rivals=[TAVILY]), started).missing_answers == 1
    settings, outside = _settings(repo, rivals=[TAVILY], exclude_evidence=["nimble", "parallel"]), Checked()

    with pytest.raises(RetrainInputsChanged, match="exclude_evidence"):
        _plan(repo, settings, outside=outside)
    with pytest.raises(RetrainInputsChanged, match="exclude_evidence"):
        _retrain(repo, settings, outside)
    assert outside.calls() == 0


# 3. No vendor is left to check.


@dataclass(frozen=True)
class NobodyLeft:
    says: Sequence[str]
    changes: Mapping[str, Any]
    tool: Vertical = "search"


COMPARE_FEWER, EXCLUDE_LESS = ("compared", "fewer"), ("exclude_evidence",)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(NobodyLeft(COMPARE_FEWER, {"rivals": [NIMBLE, TURBO]}), id="every one is compared"),
        pytest.param(
            NobodyLeft(
                [*COMPARE_FEWER, *EXCLUDE_LESS], {"rivals": [TAVILY], "exclude_evidence": ["nimble", "parallel"]}
            ),
            id="one is compared and the others are excluded",
        ),
        pytest.param(
            NobodyLeft([*COMPARE_FEWER, *EXCLUDE_LESS], {"exclude_evidence": ["exa"]}, tool="research"),
            id="two are compared and the other is excluded",
        ),
        pytest.param(
            NobodyLeft(
                EXCLUDE_LESS, {"table": NONE_OF_THE_JUDGES, "rivals": [NOT_IN_THE_TABLE], "exclude_evidence": [*JUDGES]}
            ),
            id="every one is excluded",
        ),
    ],
)
def test_a_run_that_leaves_nobody_to_check_is_not_started_and_says_why_and_what_to_do(
    repo: RetrainRepo, case: NobodyLeft
) -> None:
    settings, outside = _settings(repo, case.tool, **case.changes), Checked()

    refusals = _no(_plan(repo, settings, outside=outside))

    assert set(refusals) == {"evidence"}
    assert [word for word in case.says if word not in refusals["evidence"]] == []
    with pytest.raises(RetrainNotReady, match="evidence: "):
        _retrain(repo, settings, outside)
    assert outside.calls() == 0
    assert not (repo.out / "retrain.json").exists()


# 4. The `evidence` line of the dry run.


def _evidence_line(plan: api.RetrainPlan) -> tuple[set[str], set[str]]:
    """The judge's vendors that the line says check, and those it says don't because they are compared. Its parts end
    at a `;`: the one on the latter says `compared`, and one on the vendors that the settings leave out says
    `exclude_evidence`."""
    parts = _check(plan, "evidence").lower().split(";")
    compared = [part for part in parts if "compared" in part]
    checking = [part for part in parts if "compared" not in part and "exclude_evidence" not in part]
    return _named(" ".join(checking), *JUDGES), _named(" ".join(compared), *JUDGES)


@pytest.mark.parametrize(
    ("tool", "changes", "checking", "compared"),
    [
        ("search", {"rivals": [TAVILY, HIGH]}, {"nimble", "parallel"}, {"exa"}),
        ("search", {"table": TODAYS_IS_TAVILY, "rivals": [HIGH]}, {"nimble", "parallel"}, {"exa"}),
        ("research", {}, {"exa"}, {"nimble", "parallel"}),
        ("search", {"rivals": [NIMBLE, TURBO], "without_key": ["nimble"]}, {"nimble"}, {"exa", "parallel"}),
        ("search", {"rivals": [TAVILY], "exclude_evidence": ["nimble"]}, {"parallel"}, {"exa"}),
        ("search", {"table": NONE_OF_THE_JUDGES, "rivals": [NOT_IN_THE_TABLE]}, {*JUDGES}, set()),
    ],
    ids=[
        "today's choice's and a rival's",
        "a rival's",
        "two are compared",
        "one of three isn't asked",
        "another one is excluded",
        "none is compared",
    ],
)
def test_the_dry_run_names_the_vendors_that_check_and_those_that_do_not_because_they_are_compared(
    repo: RetrainRepo, tool: Vertical, changes: Mapping[str, Any], checking: set[str], compared: set[str]
) -> None:
    plan = _plan(repo, _settings(repo, tool, **changes), outside=Checked())

    assert _no(plan) == {}
    assert _evidence_line(plan) == (checking, compared), _check(plan, "evidence")


@pytest.mark.parametrize(
    ("excluded", "mark", "codes", "named"),
    [([], "ok", (0, 0), {*JUDGES}), (["nimble", "parallel"], "NO", (1, 2), {"compared", "exclude_evidence"})],
    ids=["two are left", "nobody is left"],
)
def test_the_command_prints_the_evidence_line_and_starts_only_when_somebody_is_left_to_check(
    made_up: ApiThatEnds,  # noqa: F811
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    excluded: list[str],
    mark: str,
    codes: tuple[int, int],
    named: set[str],
) -> None:
    _settings(repo, rivals=[TAVILY], exclude_evidence=excluded)
    outside = Checked(made={LOW: TODAYS, TAVILY: ABOVE})
    made_up.outside = outside

    dry_run = _command(repo, "--dry-run")

    printed = re.search(rf"^\s*{mark}\s+evidence\s+(\S.*)$", capsys.readouterr().out, re.MULTILINE)
    assert printed is not None and _named(printed[1], *named) == named
    assert outside.calls() == 0
    assert (dry_run, _command(repo)) == codes
    assert (outside.calls() > 0) == (mark == "ok")
    assert (printed[1] in capsys.readouterr().err) == (mark == "NO")


# 5. The `judge keys` check.


@pytest.mark.parametrize(
    ("tool", "changes", "unset", "failing", "names"),
    [
        ("search", {}, {"EXA"}, {"vendor keys"}, {"VALAR", "NIMBLE", "PARALLEL"}),
        ("research", {}, {"NIMBLE", "PARALLEL"}, {"vendor keys"}, {"VALAR", "EXA"}),
        ("search", {"exclude_evidence": ["nimble"]}, {"NIMBLE"}, set(), {"VALAR", "PARALLEL"}),
        ("search", {}, {"NIMBLE"}, {"judge keys"}, {"NIMBLE"}),
        (
            "search",
            {"rivals": [TAVILY, NIMBLE], "without_key": ["nimble"]},
            {"EXA", "NIMBLE"},
            {"vendor keys", "judge keys"},
            {"NIMBLE"},
        ),
        ("research", {}, {"VALAR", "PARALLEL"}, {"vendor keys", "judge keys"}, {"VALAR"}),
    ],
    ids=[
        "a compared vendor's",
        "two compared vendors'",
        "an excluded vendor's",
        "that of a vendor that is left",
        "a compared vendor's and that of a rival that isn't asked",
        "a compared vendor's and the judge's own",
    ],
)
def test_the_judge_needs_its_own_key_and_those_of_the_vendors_that_are_left(
    repo: RetrainRepo, tool: Vertical, changes: Mapping[str, Any], unset: set[str], failing: set[str], names: set[str]
) -> None:
    """The line names the keys it found, or else those that are missing. A vendor that is asked needs its key anyway."""
    env = {name: key for name, key in ENV.items() if name.removesuffix("_API_KEY") not in unset}

    plan = _plan(repo, _settings(repo, tool, **changes), env=env, outside=Checked())

    assert set(_no(plan)) == failing
    assert _named(_check(plan, "judge keys"), *JUDGE_KEYS) == {f"{name}_API_KEY" for name in names}


# 6. Every other command judges as before.


def test_webench_judge_still_uses_every_vendor_unless_it_is_told_to_keep_the_same_ones_out(repo: RetrainRepo) -> None:
    made = {LOW: TODAYS, TAVILY: ABOVE}
    assert _result(_retrain(repo, _settings(repo, rivals=[TAVILY]), Checked(made=made))).result == "candidate"
    (run,) = repo.out.glob("*/run.json")
    scores = _verdict_files(repo)
    told, not_told = Checked(made=made), Checked(made=made)

    alike = api.judge(run.parent, ENV, evidence=EvidencePolicy(exclude=("exa",)), runtime=told.runtime())
    other = api.judge(run.parent, ENV, runtime=not_told.runtime())

    assert (alike.scorer_version, alike.scored, told.calls()) == (f"{VERSION}+no-exa", 80, 0)
    assert (other.scorer_version, other.scored, len(not_told.judge.gathered)) == (VERSION, 80, 80)
    checked_by = {
        name: {vendor for answer, vendor in not_told.judge.gathered if answer.startswith(f"{name} | ")} for name in made
    }
    assert checked_by == {LOW: {"nimble", "parallel"}, TAVILY: {*JUDGES}}
    assert set(scores) == {f"{VERSION}+no-exa.jsonl"}
    assert scores.items() < _verdict_files(repo).items()
