"""`webench router retrain providers --first-look-only` on a made-up repo: it stops when the first look is done, its cap
covers that alone, and the same folder goes on without it. Every question, score and price here is invented."""

import re
from collections.abc import Callable, Collection, Mapping, Sequence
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
    RESEARCH_TODAY,
    TAVILY,
    YOU_RESEARCH,
    FakeSent,
    Made,
    Outside,
    RetrainRepo,
    make_repo,
    question,
    rows,
)
from tests.test_retrain_cli import A_WORD
from tests.test_retrain_costs import (
    ALL,
    FAR_ABOVE,
    FAR_BELOW,
    FIRST_LOOK,
    LATER,
    OUR_FAILURE,
    THEIR_FAILURE,
    TODAYS,
    Answer,
    ApiThatEnds,
    Billed,
    made_up,  # noqa: F401  (a fixture)
)
from webench.api import finished_retrain, plan_retrain_providers, retrain_providers
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainPlan,
    RetrainProvidersRequest,
    RetrainResult,
    exit_code_for_retrain,
)
from webench.cli import __main__ as cli
from webench.errors import RetrainNotReady
from webench.models import Vertical

OPTION, LEAVE_OUT = "--first-look-only", "--leave-out-unscored"
TODAY, STAYS, LOSES = RESEARCH_TODAY, NIMBLE_RESEARCH, YOU_RESEARCH
"""Today's choice, the rival the first look keeps and the one it drops. Research answers have no writer to pay."""
MADE = {TODAY: replace(TODAYS, usd=0.25), STAYS: replace(FAR_ABOVE, usd=0.25), LOSES: replace(FAR_BELOW, usd=0.40)}
"""A judging is put at 5 cents and costs 3. So the first look can cost $10.50 and costs $9.90, and the whole run can
cost $42.00, or $27.90 once the first look is paid and LOSES dropped."""
DONE = re.compile(r"^stopped: .*first look is done", re.MULTILINE | re.IGNORECASE)
RESULT_FILE = "retrain_result.json"
NOTHING_LATER: Mapping[Answer, Exception] = {(name, n): OUR_FAILURE for name in (TODAY, STAYS) for n in LATER}
HALF_WAY: Mapping[str, Any] = {
    "fails": {(TODAY, 5): OUR_FAILURE, (STAYS, 20): OUR_FAILURE},
    "refused": [(TODAY, 29), (STAYS, 33)],
}
"""Leaves a folder half through its second step: two answers to ask, two to score, $26.08 spent."""


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suites hold just the 40 planned questions. The settings are the research ones ``MADE`` is about."""
    made_up_repo = make_repo(tmp_path)
    tools: Mapping[str, Vertical] = {"forty": "search", "forty-research": "research"}
    for name, tool in tools.items():
        made_up_repo.suite(name, rows([question(n) for n in ALL], label=name, tool=tool))
    made_up_repo.vendor_configs({name: one.usd for name, one in MADE.items()})
    _settings(made_up_repo)
    return made_up_repo


@dataclass(frozen=True)
class Screen:
    code: int
    said: str

    def dropped(self) -> list[str]:
        return re.findall(r"^\s*dropped: (\S+)", self.said, re.MULTILINE)


Command = Callable[..., Screen]


@pytest.fixture
def command(made_up: ApiThatEnds, repo: RetrainRepo, capsys: pytest.CaptureFixture[str]) -> Command:  # noqa: F811
    """Runs the command over ``outside`` with ``flags``."""

    def run(outside: Outside, *flags: str, max_usd: str = "100") -> Screen:
        made_up.outside = outside
        capsys.readouterr()
        folders = ["--settings", "settings/retrain.toml", "--out", "retrain-out"]
        code = cli.run(["router", "retrain", "providers", *folders, "--max-usd", max_usd, *flags], root=repo.root)
        return Screen(code, capsys.readouterr().out)

    return run


def _settings(repo: RetrainRepo, suite: str = "forty-research", rivals: Sequence[str] = (LOSES, STAYS)) -> None:
    repo.settings("research", suite=suite, rivals=list(rivals), judge_usd_per_answer=0.05)


def _request(repo: RetrainRepo, **changes: Any) -> RetrainProvidersRequest:
    fields = {"out": repo.out, "max_usd": 100.0, "workers": 1, "first_look_only": True, **changes}
    return RetrainProvidersRequest(settings=repo.table.with_name("retrain.toml"), **fields)


def _retrain(repo: RetrainRepo, outside: Outside, **changes: Any) -> RetrainOutcome:
    return retrain_providers(repo.root, _request(repo, **changes), ENV, outside.runtime(), sent=FakeSent())


def _plan(repo: RetrainRepo, env: Mapping[str, str] = ENV, **changes: Any) -> RetrainPlan:
    return plan_retrain_providers(repo.root, _request(repo, **changes), env, Outside().runtime(), sent=FakeSent())


def _failing(plan: RetrainPlan) -> set[str]:
    return {check.name for check in plan.checks if not check.ok}


def _result(outcome: RetrainOutcome) -> RetrainResult:
    assert outcome.result is not None, outcome.stopped
    return outcome.result


def _words(outcome: RetrainOutcome) -> dict[str, str]:
    return {verdict.rival: verdict.word for verdict in _result(outcome).rivals}


def _judged_by_name(outside: Billed) -> dict[str, list[int]]:
    return {name: outside.judged(name) for name in outside.made if outside.judged(name)}


def _assert_done_without_a_result(repo: RetrainRepo, outcome: RetrainOutcome) -> None:
    assert (outcome.result, exit_code_for_retrain(outcome)) == (None, 1)
    assert DONE.search(f"stopped: {outcome.stopped}"), outcome.stopped
    assert outcome.dropped == (LOSES,)
    assert not (repo.out / RESULT_FILE).exists()
    assert not (repo.out / "candidate").exists()


# 1. It asks and judges the first look, then stops.


def test_only_the_first_look_is_asked_and_judged_and_the_run_ends_without_a_result(repo: RetrainRepo) -> None:
    outside = Billed(made=MADE)

    outcome = _retrain(repo, outside)

    assert outside.asked_by_name() == dict.fromkeys(MADE, FIRST_LOOK)
    assert _judged_by_name(outside) == dict.fromkeys(MADE, FIRST_LOOK)
    _assert_done_without_a_result(repo, outcome)
    assert outcome.spent_usd == pytest.approx(9.90)


def test_the_screen_says_how_to_ask_the_rest_and_names_the_dropped_rival_without_a_word_or_a_number(
    command: Command,
) -> None:
    screen = command(Billed(made=MADE), OPTION)

    assert screen.code == 1
    assert re.search(
        r"^stopped: .*first look is done.*same command.*without.*\brest\b", screen.said, re.MULTILINE | re.IGNORECASE
    ), screen.said
    assert screen.dropped() == [LOSES]
    assert A_WORD.search(screen.said) is None
    assert re.search(r"points|%", screen.said) is None
    assert [line for line in screen.said.splitlines() if re.search(rf"({LOSES}|{STAYS}).*\d", line)] == []


@pytest.mark.parametrize(
    ("behind", "without_key", "failed", "dropped"),
    [
        ([TAVILY, NIMBLE], (), (), {TAVILY, NIMBLE}),
        ([], (), (), set()),
        ([TAVILY], ("tavily",), (), set()),
        ([TAVILY], (), FIRST_LOOK[:2], set()),
    ],
    ids=["two of three", "nobody", "not one that was never asked", "not one whose first look can't be read"],
)
def test_the_dropped_rivals_are_those_the_first_look_put_out(
    repo: RetrainRepo, behind: Sequence[str], without_key: Sequence[str], failed: Sequence[int], dropped: set[str]
) -> None:
    """The rule reads no first look with more than one of ten answers failed, and such a rival stays in."""
    repo.settings(suite="forty", rivals=[*behind, HIGH], without_key=without_key)
    made: dict[str, Made] = {LOW: TODAYS, HIGH: FAR_ABOVE, **dict.fromkeys(behind, FAR_BELOW)}

    outcome = _retrain(repo, Billed(made=made, fails={(TAVILY, n): THEIR_FAILURE for n in failed}))

    assert outcome.stopped is not None and DONE.search(f"stopped: {outcome.stopped}")
    assert sorted(outcome.dropped) == sorted(dropped)


def test_a_run_stopped_after_its_first_look_names_the_dropped_rival_without_the_option_too(repo: RetrainRepo) -> None:
    outcome = _retrain(repo, Billed(made=MADE, **HALF_WAY), first_look_only=False)

    assert (outcome.result, outcome.missing_answers, outcome.missing_scores) == (None, 2, 2)
    assert outcome.dropped == (LOSES,)
    assert not DONE.search(f"stopped: {outcome.stopped}")


# 2. The `max-usd` check counts the first look alone.


@pytest.mark.parametrize(
    ("before", "first_look", "whole"),
    [
        # 20 answers at 25 cents, 10 at 40 and 30 judgings at 5. Four times that.
        pytest.param(None, 10.50, 42.00, id="a new folder"),
        # 29 answers and 28 scores: 9.59. One answer and two judgings; then 60 answers at 30 cents and 30 at 45.
        pytest.param(
            {"fails": {(TODAY, 0): OUR_FAILURE}, "refused": [(STAYS, 14)]}, 9.94, 41.44, id="most of the first look"
        ),
        # 30 answers and 30 scores. Then 60 answers at 30 cents.
        pytest.param({"fails": NOTHING_LATER}, 9.90, 27.90, id="all of the first look"),
        # 88 answers and 86 scores. Then two answers and two judgings.
        pytest.param(HALF_WAY, 26.08, 26.78, id="half of the second step"),
    ],
)
def test_the_cap_has_to_cover_the_first_look_alone_with_what_is_spent(
    repo: RetrainRepo, before: Mapping[str, Any] | None, first_look: float, whole: float
) -> None:
    if before is not None:
        assert _retrain(repo, Billed(made=MADE, **before), first_look_only=False).result is None

    enough, too_little = _plan(repo, max_usd=first_look), _plan(repo, max_usd=first_look - 0.01)
    without = _plan(repo, max_usd=first_look, first_look_only=False)

    assert (_failing(enough), _failing(too_little), _failing(without)) == (set(), {"max-usd"}, {"max-usd"})
    details = [check.detail for plan in (enough, too_little) for check in plan.checks if check.name == "max-usd"]
    said = f"the first look can cost ${first_look:.2f} with what is spent"
    assert [said in detail for detail in details] == [True, True], details
    assert enough.at_most_usd is not None
    assert enough.spent_usd + enough.at_most_usd == pytest.approx(whole)
    assert enough.model_copy(update={"checks": ()}) == without.model_copy(update={"checks": ()})


def test_of_the_dry_runs_lines_only_that_of_the_cap_changes(command: Command, repo: RetrainRepo) -> None:
    outside = Outside()

    with_it, without = (command(outside, "--dry-run", *flags, max_usd="10.50") for flags in ([OPTION], []))

    lines = zip(with_it.said.splitlines(), without.said.splitlines(), strict=True)
    changed = [pair for pair in lines if pair[0] != pair[1]]
    assert len(changed) == 1, with_it.said
    assert "the first look can cost $10.50 with what is spent" in changed[0][0]
    assert "the run can cost $42.00 with what is spent" in changed[0][1]
    assert re.search(r"^at most.*\$42\.00", with_it.said, re.MULTILINE)
    assert (with_it.code, without.code) == (0, 1)
    assert outside.calls() == 0
    assert not repo.out.exists()


def test_a_first_look_that_takes_the_whole_cap_is_done_and_a_cent_less_starts_nothing(command: Command) -> None:
    """Here a judging costs the 5 cents it is put at."""
    refused, outside, again = (Billed(made=MADE, score_usd=0.05) for _ in range(3))

    assert command(refused, OPTION, max_usd="10.49").code == 2
    assert refused.calls() == 0

    screen = command(outside, OPTION, max_usd="10.50")

    assert screen.code == 1
    assert DONE.search(screen.said), screen.said
    assert "spent: $10.50" in screen.said
    assert outside.asked_by_name() == _judged_by_name(outside) == dict.fromkeys(MADE, FIRST_LOOK)
    assert command(again, OPTION, max_usd="10.50") == screen
    assert again.calls() == 0


# 3. The other checks are as without it.


def test_a_suite_with_enough_for_the_first_look_and_not_for_the_verdict_is_not_started(repo: RetrainRepo) -> None:
    repo.suite("thirty-nine", rows([question(n) for n in ALL[:39]], label="thirty-nine", tool="research"))
    _settings(repo, suite="thirty-nine")
    outside = Billed(made=MADE)

    with pytest.raises(RetrainNotReady, match="questions: 39 different"):
        _retrain(repo, outside)

    assert outside.calls() == 0
    assert not (repo.out / "retrain.json").exists()


def test_a_key_that_only_the_rest_needs_still_fails_its_checks(repo: RetrainRepo) -> None:
    """Nimble's for the rival that is still in, and Exa's for the judge: the two other vendors it has are compared."""
    assert _retrain(repo, Billed(made=MADE, fails=NOTHING_LATER), first_look_only=False).result is None
    env = {name: key for name, key in ENV.items() if name not in ("NIMBLE_API_KEY", "EXA_API_KEY")}

    with_it, without = (
        [check for check in _plan(repo, env, first_look_only=option).checks if check.name != "max-usd"]
        for option in (True, False)
    )

    assert with_it == without
    assert [check.name for check in with_it if not check.ok] == ["vendor keys", "judge keys"]


# 4. A first look that drops every rival ends the run.


def test_a_first_look_that_drops_every_rival_ends_with_its_result_under_a_cap_for_it_alone(
    command: Command, repo: RetrainRepo
) -> None:
    """20 answers, at 25 cents and at 40, and as many judgings at 5: $7.50."""
    _settings(repo, rivals=[LOSES])
    outside = Billed(made=MADE)

    screen = command(outside, OPTION, max_usd="7.50")

    assert screen.code == 0
    assert screen.said.startswith("keep today's")
    assert re.search(rf"^\s*OUT: {LOSES}\b", screen.said, re.MULTILINE)
    assert (repo.out / RESULT_FILE).exists()
    assert outside.asked_by_name() == {TODAY: FIRST_LOOK, LOSES: FIRST_LOOK}


# 5. Everything else stops as it does without it.


@pytest.mark.parametrize(
    ("trouble", "max_usd", "why", "missing"),
    [
        (
            {"fails": {(STAYS, 12): OUR_FAILURE}},
            "100",
            "1 answers are missing",
            "answers missing: 1, scores missing: 0",
        ),
        ({"refused": [(STAYS, 12)]}, "100", "1 answers have no score", "answers missing: 0, scores missing: 1"),
        # The vendors get $9.00 of the cap, and take a dollar an answer.
        (
            {"made": {name: replace(one, usd=1.00) for name, one in MADE.items()}},
            "10.50",
            "--max-usd $10.50 stopped it",
            "answers missing: 21, scores missing: 0",
        ),
    ],
    ids=["an answer is missing", "a score is missing", "the cap"],
)
def test_a_first_look_that_is_not_done_stops_for_its_own_reason_and_drops_nobody(
    command: Command, repo: RetrainRepo, trouble: Mapping[str, Any], max_usd: str, why: str, missing: str
) -> None:
    outside = Billed(**{"made": MADE, **trouble})

    screen = command(outside, OPTION, "--workers", "1", max_usd=max_usd)

    assert screen.code == 1
    assert [part for part in (f"stopped: {why}", missing) if part not in screen.said] == [], screen.said
    assert not re.search("first look is done", screen.said, re.IGNORECASE)
    assert screen.dropped() == []
    assert A_WORD.search(screen.said) is None
    assert not (repo.out / RESULT_FILE).exists()
    assert {n for numbers in outside.asked_by_name().values() for n in numbers} <= set(FIRST_LOOK)


def test_with_unscored_answers_left_out_it_still_stops_after_the_first_look(repo: RetrainRepo) -> None:
    refused = [(STAYS, 12)]
    first, second = (Billed(made=MADE, refused=refused) for _ in range(2))

    stopped = _retrain(repo, first, leave_out_unscored=True)

    assert first.asked_by_name() == dict.fromkeys(MADE, FIRST_LOOK)
    _assert_done_without_a_result(repo, stopped)

    ended = _retrain(repo, second, leave_out_unscored=True, first_look_only=False)

    assert second.asked_by_name() == {TODAY: LATER, STAYS: LATER}
    assert (_words(ended), _result(ended).unscored) == ({STAYS: "TEST", LOSES: "OUT"}, 1)


# 6. It isn't recorded and may change between attempts.


def test_the_folder_is_the_one_a_run_without_it_leaves(repo: RetrainRepo) -> None:
    twin = repo.root / "twin"

    _retrain(repo, Billed(made=MADE))
    _retrain(repo, Billed(made=MADE, fails=NOTHING_LATER), first_look_only=False, out=twin)

    assert {path.name for path in repo.out.iterdir()} == {path.name for path in twin.iterdir()}
    assert (repo.out / "retrain.json").read_bytes() == (twin / "retrain.json").read_bytes()


def test_without_it_the_same_folder_asks_and_judges_the_rest_and_ends(repo: RetrainRepo) -> None:
    """Under a cap of what is spent and what the rest can cost."""
    _assert_done_without_a_result(repo, _retrain(repo, Billed(made=MADE)))
    outside = Billed(made=MADE)

    ended = _retrain(repo, outside, first_look_only=False, max_usd=27.90)

    assert outside.asked_by_name() == _judged_by_name(outside) == {TODAY: LATER, STAYS: LATER}
    assert (_result(ended).result, _words(ended)) == ("candidate", {STAYS: "TEST", LOSES: "OUT"})
    assert ended.spent_usd == pytest.approx(26.70)


def test_with_it_a_run_started_without_it_gets_what_its_first_look_misses_and_no_more(repo: RetrainRepo) -> None:
    missing: Mapping[str, Any] = {"fails": {(TODAY, 0): OUR_FAILURE}, "refused": [(STAYS, 14)]}
    assert _retrain(repo, Billed(made=MADE, **missing), first_look_only=False).result is None
    outside = Billed(made=MADE)

    outcome = _retrain(repo, outside)

    assert outside.asked_by_name() == {TODAY: [0]}
    assert _judged_by_name(outside) == {TODAY: [0], STAYS: [14]}
    _assert_done_without_a_result(repo, outcome)


# 7. On a folder whose first look is done it asks nothing.


@pytest.mark.parametrize(
    ("before", "spent"),
    [({"fails": NOTHING_LATER}, 9.90), (HALF_WAY, 26.08)],
    ids=["nothing after the first look", "answers and scores of the second step are missing"],
)
def test_a_folder_past_its_first_look_is_asked_nothing_and_judged_nothing(
    repo: RetrainRepo, before: Mapping[str, Any], spent: float
) -> None:
    assert _retrain(repo, Billed(made=MADE, **before), first_look_only=False).result is None
    outside = Billed(made=MADE)

    outcome = _retrain(repo, outside)

    assert outside.calls() == 0
    _assert_done_without_a_result(repo, outcome)
    assert outcome.spent_usd == pytest.approx(spent)


def test_the_same_command_again_says_the_same(command: Command) -> None:
    first, again = command(Billed(made=MADE), OPTION), Outside()

    screens = [command(again, OPTION) for _ in range(2)]

    assert DONE.search(first.said), first.said
    assert screens == [first, first]
    assert again.calls() == 0


@pytest.mark.parametrize(
    ("rivals", "ended_with_it", "ends"),
    [([LOSES, STAYS], False, "candidate"), ([LOSES], True, "keep today's")],
    ids=["ended without it", "ended with it"],
)
def test_a_folder_that_has_its_result_gives_it_again_with_or_without_it(
    command: Command, repo: RetrainRepo, rivals: Collection[str], ended_with_it: bool, ends: str
) -> None:
    _settings(repo, rivals=[*rivals])
    ended = _retrain(repo, Billed(made=MADE), first_look_only=ended_with_it)
    assert _result(ended).result == ends
    again = Outside()

    for option in (True, False):
        assert _retrain(repo, again, first_look_only=option, max_usd=0.01).result == ended.result
        given = finished_retrain(repo.root, _request(repo, first_look_only=option), ENV, again.runtime())
        assert given is not None and given.result == ended.result
    screens = [command(again, *flags) for flags in ([], [OPTION], [OPTION, "--dry-run"])]

    assert screens[0].code == 0 and screens[0].said.startswith(ends)
    assert screens == [screens[0]] * 3
    assert again.calls() == 0
