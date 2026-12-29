"""`webench router retrain providers` on a made-up repo: today's choice and its rivals are asked and judged in two
steps, and the answers end in a new method table, in keeping today's, or in neither. Every question, score, price, time
and row here is invented."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from webrouter_data_driven.methods import checked_rows

from tests.retrain_fakes import (
    ENV,
    HIGH,
    HIGH_IS_TODAYS,
    LOW,
    LOW_IS_TODAYS,
    NIMBLE_RESEARCH,
    RESEARCH_TABLE,
    RESEARCH_TODAY,
    TAVILY,
    YOU_RESEARCH,
    FakeSent,
    Made,
    MadeOutside,
    Numbers,
    RetrainRepo,
    add_rows,
    make_repo,
    name_first,
    name_rivals,
    question,
    rows,
)
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainProvidersRequest,
    RetrainResult,
    plan_retrain_providers,
    retrain_providers,
)
from webench.errors import InvalidProviderRule, RetrainNotReady
from webench.models import Vertical
from webench.router.method_table import candidate_table
from webench.router.pick_grid import pick

TODAYS = Made(points=60)
FAR_ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=40, luck=3)
LUCK = 15.0  # points: over 40 questions it can hide a lead of 4 points a call, which is 2 on a whole answer
LOWEST_SHA256, HIGHEST_SHA256 = 12, 33  # the first and the last of question(0) to question(39) in the asking order
EXTRACT = {"arm": "exa.extract@base", "method": "extract", "provider": "exa", "effort": None, "mode": None}
BROWSE = {"arm": "nimble.browse@base", "method": "browse", "provider": "nimble", "effort": None, "mode": None}
OTHER_TOOLS: tuple[Mapping[str, Any], ...] = (
    {**EXTRACT, "quality": 0.7, "cost": 0.001, "latency": 1.0},
    {**BROWSE, "quality": 0.5, "cost": 0.1, "latency": 60.0, "cost_p90": 0.3},
)


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    return make_repo(tmp_path)


def _retrain(
    repo: RetrainRepo,
    settings: Path,
    outside: MadeOutside,
    *,
    sent: FakeSent | None = None,
    env: Mapping[str, str] = ENV,
    out: Path | None = None,
    max_usd: float = 100.0,
) -> RetrainOutcome:
    request = RetrainProvidersRequest(settings=settings, out=out or repo.out, max_usd=max_usd)
    return retrain_providers(repo.root, request, env, outside.runtime(), sent=sent or FakeSent())


def _result(outcome: RetrainOutcome) -> RetrainResult:
    assert outcome.result is not None, outcome.stopped
    return outcome.result


def _words(result: RetrainResult) -> dict[str, str]:
    return {verdict.rival: verdict.word for verdict in result.rivals}


def _json(path: Path) -> dict[str, Any]:
    read = json.loads(path.read_text())
    assert isinstance(read, dict)
    return read


def _candidate(repo: RetrainRepo) -> Path:
    return repo.out / "candidate"


def _by_arm(table: Path) -> dict[str, dict[str, Any]]:
    found = _json(table)["rows"]
    by_arm = {row["arm"]: row for row in found}
    assert len(by_arm) == len(found) > 0
    return by_arm


def _days_by_config(recorded: Any, configs: set[str]) -> dict[str, Any]:
    """The part of a candidate.json entry that is kept by config, for just these configs."""
    parts = list(recorded.values()) if isinstance(recorded, dict) else []
    found = [part for part in parts if isinstance(part, dict) and set(part) == configs]
    assert len(found) == 1, recorded
    return found[0]


def _forty(repo: RetrainRepo) -> str:
    """A suite of just the planned questions, half of them odd, beside others that aren't for a test."""
    texts = [question(n) for n in range(63)]
    return repo.suite("forty", rows(texts[40:], label="pick", split="pick"), rows(texts[:40], label="test"))


@pytest.mark.parametrize(
    ("tool", "table", "today", "winner", "version", "other_tools_first"),
    [
        ("search", LOW_IS_TODAYS, LOW, HIGH, "0.2.1", {"research": NIMBLE_RESEARCH}),
        ("search", HIGH_IS_TODAYS, HIGH, TAVILY, "0.3.7", {}),
        ("research", RESEARCH_TABLE, RESEARCH_TODAY, YOU_RESEARCH, "0.2.1", {"search": TAVILY}),
    ],
    ids=["search", "search, another winner", "research"],
)
def test_a_clear_winner_is_named_first_in_a_new_table(
    repo: RetrainRepo,
    tool: Vertical,
    table: Mapping[str, Numbers],
    today: str,
    winner: str,
    version: str,
    other_tools_first: dict[str, str],
) -> None:
    every_tool = {**LOW_IS_TODAYS, **RESEARCH_TABLE, **table}
    settings = repo.settings(tool, table=every_tool, rivals=[winner], version=version)
    add_rows(repo, *OTHER_TOOLS)
    name_first(repo, **other_tools_first)

    result = _result(_retrain(repo, settings, MadeOutside(made={today: TODAYS, winner: FAR_ABOVE})))

    assert (result.result, result.today, result.first) == ("candidate", today, winner)
    assert _words(result) == {winner: "TEST"}
    built = _candidate(repo) / "method_table.json"
    assert _json(built)["first"] == {**other_tools_first, tool: winner}
    assert set(_by_arm(built)) == set(every_tool) | {"exa.extract@base", "nimble.browse@base"}
    recorded = _json(_candidate(repo) / "candidate.json")
    assert recorded["files"] == {"method_table.json": hashlib.sha256(built.read_bytes()).hexdigest()}
    assert recorded["artifacts"]["method_table"]["version"] == version


def test_the_new_table_has_the_costs_times_and_days_measured_in_the_run(repo: RetrainRepo) -> None:
    """Every fourth question costs 0.4 cents and takes 8 seconds more, so a mean and a median differ. The day changes
    after the 20 calls of the first look."""
    settings = repo.settings(suite=_forty(repo), table={**LOW_IS_TODAYS, **RESEARCH_TABLE}, rivals=[HIGH])
    add_rows(repo, *OTHER_TOOLS)
    made = {LOW: Made(points=60, usd=0.006, seconds=0.6), HIGH: Made(points=80, luck=3, usd=0.008, seconds=1.1)}
    outside = MadeOutside(made=made, rare_usd=0.004, rare_seconds=8.0, next_day_after=20)

    result = _result(_retrain(repo, settings, outside))

    assert result.result == "candidate"
    days = ("2026-11-24", "2026-11-25")
    assert {name: (one.first_day, one.last_day) for name, one in result.numbers.items()} == {LOW: days, HIGH: days}
    measured = {LOW: (0.007, 0.6), HIGH: (0.009, 1.1)}
    before, after = _by_arm(repo.table), _by_arm(_candidate(repo) / "method_table.json")
    for name, numbers in measured.items():
        assert (result.numbers[name].cost, result.numbers[name].latency) == pytest.approx(numbers)
        assert (after[name]["cost"], after[name]["latency"]) == pytest.approx(numbers)
        assert after[name] == {**before[name], "cost": after[name]["cost"], "latency": after[name]["latency"]}
    others = set(before) - set(measured)
    assert len(others) == 8
    assert {arm: after[arm] for arm in others} == {arm: before[arm] for arm in others}
    recorded = _days_by_config(_json(_candidate(repo) / "candidate.json")["artifacts"]["method_table"], set(measured))
    assert [day in json.dumps(recorded[name]) for name in measured for day in days] == [True] * 4


@pytest.mark.parametrize("rivals", [(TAVILY,), (TAVILY, HIGH)], ids=["one rival", "two rivals"])
def test_clear_losers_are_asked_the_first_look_only_and_todays_choice_stays(
    repo: RetrainRepo, rivals: tuple[str, ...]
) -> None:
    outside = MadeOutside(made={LOW: TODAYS, **dict.fromkeys(rivals, FAR_BELOW)})

    result = _result(_retrain(repo, repo.settings(suite=_forty(repo), rivals=list(rivals)), outside))

    assert (result.result, result.first, _words(result)) == ("keep today's", None, dict.fromkeys(rivals, "OUT"))
    assert not _candidate(repo).exists()
    first_look = outside.asked(LOW)
    assert len(first_look) == len(set(first_look)) == 10
    assert LOWEST_SHA256 in first_look and HIGHEST_SHA256 not in first_look
    assert [outside.asked(name) for name in rivals] == [first_look] * len(rivals)
    assert [outside.judged(name) for name in (LOW, *rivals)] == [first_look] * (1 + len(rivals))


@pytest.mark.parametrize(
    ("tie", "beside", "word", "ends"),
    [
        (Made(points=60.5, luck=LUCK), {}, "NO", "not shown"),
        (Made(points=60.0, luck=LUCK), {}, "OUT", "not shown"),
        (Made(points=60.5, luck=LUCK), {TAVILY: FAR_BELOW}, "NO", "not shown"),
        (Made(points=60.2, luck=4), {}, "NO", "keep today's"),
        (Made(points=60.5, luck=LUCK, usd=0.03), {}, "OUT", "keep today's"),
        (Made(points=60.5, luck=LUCK, seconds=10.4), {}, "OUT", "keep today's"),
    ],
    ids=[
        "luck could hide a gain worth a test",
        "luck could hide it when the rival is dropped at the first look",
        "beside a clear loser",
        "luck could hide a point a call but not on a whole answer",
        "surely too dear",
        "surely too slow",
    ],
)
def test_a_tie_is_not_shown_while_a_gain_worth_a_test_is_possible(
    repo: RetrainRepo, tie: Made, beside: Mapping[str, Made], word: str, ends: str
) -> None:
    rivals = {HIGH: tie, **beside}
    outside = MadeOutside(made={LOW: TODAYS, **rivals})

    result = _result(_retrain(repo, repo.settings(suite=_forty(repo), rivals=list(rivals)), outside))

    assert _words(result)[HIGH] == word
    assert (result.result, result.first) == (ends, None)
    assert not _candidate(repo).exists()
    assert ends == "keep today's" or [name for name in rivals if name not in result.why] == []


@pytest.mark.parametrize(("loser", "winner"), [(TAVILY, HIGH), (HIGH, TAVILY)])
def test_a_loser_is_dropped_after_the_first_look_and_the_winner_is_asked_the_rest(
    repo: RetrainRepo, loser: str, winner: str
) -> None:
    outside = MadeOutside(made={LOW: TODAYS, loser: FAR_BELOW, winner: FAR_ABOVE})

    result = _result(_retrain(repo, repo.settings(rivals=[TAVILY, HIGH]), outside))

    assert (result.result, result.first, _words(result)) == ("candidate", winner, {loser: "OUT", winner: "TEST"})
    every, first_look = outside.asked(LOW), outside.asked(loser)
    assert (len(every), len(set(every)), len(first_look), len(set(first_look))) == (40, 40, 10, 10)
    assert set(first_look) < set(every)
    assert outside.asked(winner) == every
    assert [outside.judged(name) for name in (LOW, winner, loser)] == [every, every, first_look]
    assert set(result.numbers) == {LOW, winner}
    assert _by_arm(_candidate(repo) / "method_table.json")[loser] == _by_arm(repo.table)[loser]


@pytest.mark.parametrize(("best", "good"), [(HIGH, TAVILY), (TAVILY, HIGH)])
def test_of_two_winners_the_first_in_the_comparisons_order_is_the_one_named(
    repo: RetrainRepo, best: str, good: str
) -> None:
    """The comparison puts the better one first, whatever the order in the settings."""
    outside = MadeOutside(made={LOW: TODAYS, good: Made(points=75, luck=3), best: Made(points=90, luck=3)})

    result = _result(_retrain(repo, repo.settings(rivals=[TAVILY, HIGH]), outside))

    assert [(verdict.rival, verdict.word) for verdict in result.rivals] == [(best, "TEST"), (good, "TEST")]
    assert (result.result, result.first) == ("candidate", best)
    assert _json(_candidate(repo) / "method_table.json")["first"] == {"search": best}
    assert set(result.numbers) == {LOW, best, good}


def test_todays_choice_is_asked_every_question_whatever_another_run_holds(repo: RetrainRepo) -> None:
    """Read from the other run, today's choice would be far ahead of the rival."""
    settings = repo.settings(rivals=[HIGH])
    other = MadeOutside(made={LOW: Made(points=75, luck=3), HIGH: FAR_ABOVE})
    _retrain(repo, settings, other, out=repo.root / "runs" / "v3")
    outside = MadeOutside(made={LOW: Made(points=50), HIGH: Made(points=65, luck=3)})

    result = _result(_retrain(repo, settings, outside))

    asked = outside.asked(LOW)
    assert (len(asked), len(set(asked))) == (40, 40)
    assert asked == other.asked(LOW) == outside.judged(LOW)
    assert (result.result, result.first) == ("candidate", HIGH)
    assert len(list(repo.out.glob("*/run.json"))) == 1


@pytest.mark.parametrize(
    ("no_key", "differs", "max_usd", "named"),
    [
        ("TAVILY_API_KEY", (), 100.0, ("vendor keys", "TAVILY_API_KEY")),
        (None, ("max_results",), 100.0, ("request", "max_results")),
        (None, (), 1.0, ("max-usd", "1.00")),
        (
            "TAVILY_API_KEY",
            ("max_results",),
            1.0,
            ("vendor keys", "TAVILY_API_KEY", "request", "max_results", "max-usd", "1.00"),
        ),
    ],
    ids=["a vendor's key", "today's request", "the cap", "all three"],
)
def test_a_check_that_says_no_stops_it_before_any_call(
    repo: RetrainRepo, no_key: str | None, differs: tuple[str, ...], max_usd: float, named: Sequence[str]
) -> None:
    outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE})
    env = {name: value for name, value in ENV.items() if name != no_key}

    with pytest.raises(RetrainNotReady) as refused:
        _retrain(repo, repo.settings(), outside, sent=FakeSent(differs={LOW: differs}), env=env, max_usd=max_usd)

    assert [name for name in named if name not in str(refused.value)] == []
    assert outside.calls() == 0
    assert not (repo.out / "retrain_result.json").exists() and not _candidate(repo).exists()


def test_a_winner_whose_new_table_fails_the_whole_line_is_not_shown(repo: RetrainRepo) -> None:
    """The rival is better and cheaper, but slower than a limit allows: callers who set that limit would then pay more
    than those who set none, which today's table asks of nobody."""
    settings = repo.settings(table=HIGH_IS_TODAYS, rivals=[TAVILY])
    made = {HIGH: Made(points=60, usd=0.010, seconds=0.9), TAVILY: Made(points=80, luck=3, usd=0.006, seconds=1.2)}

    result = _result(_retrain(repo, settings, MadeOutside(made=made)))

    assert _words(result) == {TAVILY: "TEST"}
    assert (result.result, result.first) == ("not shown", None)
    assert result.line is not None and result.line.word == "FAILS"
    assert len(result.line.why) > 0
    assert [reason for reason in result.line.why if reason not in result.why] == []
    assert not _candidate(repo).exists()


@pytest.mark.parametrize("out_of_reach", ["another request", "no key"])
@pytest.mark.parametrize(
    ("asked", "ends"),
    [(FAR_BELOW, "keep today's"), (Made(points=60.5, luck=LUCK), "not shown")],
    ids=["beside a clear loser", "beside a tie"],
)
def test_a_rival_users_calls_cannot_run_counts_as_surely_no_better(
    repo: RetrainRepo, out_of_reach: str, asked: Made, ends: str
) -> None:
    """The rival out of reach would win if it were asked."""
    another_request = out_of_reach == "another request"
    settings = repo.settings(suite=_forty(repo), without_key=() if another_request else ("tavily",))
    sent = FakeSent(differs={TAVILY: ("max_results",)} if another_request else {})
    outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_ABOVE, HIGH: asked})

    result = _result(_retrain(repo, settings, outside, sent=sent))

    assert result.result == ends
    assert outside.asked(TAVILY) == [] and len(outside.asked(HIGH)) >= 10
    assert TAVILY in result.model_dump_json()
    assert not _candidate(repo).exists()


def test_the_result_file_holds_the_result_its_judge_and_all_that_was_spent(repo: RetrainRepo) -> None:
    """40 answers at 1.0 cent, 40 at 1.2 and 10 at 0.8 make $0.96; writing 90 answers $0.09 and judging them $2.70."""
    made = {LOW: Made(usd=0.010), HIGH: Made(points=80, luck=3, usd=0.012), TAVILY: Made(points=40, luck=3, usd=0.008)}

    outcome = _retrain(repo, repo.settings(), MadeOutside(made=made))

    result = _result(outcome)
    assert _json(outcome.out / "retrain_result.json") == result.model_dump(mode="json")
    assert (outcome.out, outcome.stopped) == (repo.out, None)
    assert (result.result, _words(result)) == ("candidate", {HIGH: "TEST", TAVILY: "OUT"})
    assert result.line is not None and result.line.word == "PASSES"
    assert result.scorer_version == "web-evals-v1.0@1.0.0+no-exa"
    assert (result.spent_usd, outcome.spent_usd) == pytest.approx((3.75, 3.75))


def test_the_installed_router_picks_the_named_arm_from_the_new_table(repo: RetrainRepo) -> None:
    settings = repo.settings(table={**LOW_IS_TODAYS, **RESEARCH_TABLE}, rivals=[TAVILY])
    _retrain(repo, settings, MadeOutside(made={LOW: TODAYS, TAVILY: FAR_ABOVE}))

    table = candidate_table(_candidate(repo))
    search = [row for row in checked_rows(table.rows) if row.method == "search"]
    picked = pick(search, "search", prefer=None, cap=None, limit_s=None, first=table.first["search"])
    assert picked is not None and picked.point.id == TAVILY


@pytest.mark.parametrize(
    ("usd", "word", "ends", "first"),
    [(0.005, "SHARED TEST", "candidate", HIGH), (0.006, "NO", "keep today's", None)],
    ids=["free", "at a price"],
)
def test_a_gain_too_small_for_a_test_of_its_own_is_enough_when_it_is_free(
    repo: RetrainRepo, usd: float, word: str, ends: str, first: str | None
) -> None:
    outside = MadeOutside(made={LOW: TODAYS, HIGH: Made(points=61, luck=1, usd=usd)})

    result = _result(_retrain(repo, repo.settings(suite=_forty(repo), rivals=[HIGH]), outside))

    assert _words(result) == {HIGH: word}
    assert (result.result, result.first, _candidate(repo).exists()) == (ends, first, first is not None)


@pytest.mark.parametrize(
    ("rival", "made", "ends", "first"),
    [
        (TAVILY, {HIGH: Made(points=70), TAVILY: TODAYS, LOW: Made(points=50)}, "keep today's", None),
        (LOW, {HIGH: TODAYS, LOW: FAR_ABOVE}, "candidate", LOW),
    ],
    ids=["a rival that beats only the unnamed pick", "the unnamed pick as the rival"],
)
def test_the_arm_todays_table_names_first_is_the_one_to_beat(
    repo: RetrainRepo, rival: str, made: Mapping[str, Made], ends: str, first: str | None
) -> None:
    """Without the name the table would pick LOW."""
    settings = repo.settings(table=LOW_IS_TODAYS, rivals=[rival])
    name_first(repo, search=HIGH)
    outside = MadeOutside(made=made)

    result = _result(_retrain(repo, settings, outside))

    assert (result.today, result.result, result.first) == (HIGH, ends, first)
    assert len(outside.asked(HIGH)) == len(outside.asked(rival)) == (10 if first is None else 40)
    assert [name for name in made if outside.asked(name)] == [HIGH, rival]
    assert first is None or _json(_candidate(repo) / "method_table.json")["first"] == {"search": LOW}


def test_more_rivals_than_the_rule_named_before_the_run_are_refused(repo: RetrainRepo) -> None:
    settings = repo.settings(rivals=[TAVILY, HIGH])
    outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_BELOW})
    request = RetrainProvidersRequest(settings=settings, out=repo.out, max_usd=100.0)
    unnamed = (repo.table.with_name("rule.toml")).read_text()

    name_rivals(repo, 1)
    with pytest.raises(InvalidProviderRule):
        plan_retrain_providers(repo.root, request, ENV, outside.runtime(), sent=FakeSent())
    with pytest.raises(InvalidProviderRule):
        _retrain(repo, settings, outside)
    assert outside.calls() == 0

    repo.table.with_name("rule.toml").write_text(unnamed)
    name_rivals(repo, 2)
    plan = plan_retrain_providers(repo.root, request, ENV, outside.runtime(), sent=FakeSent())
    assert plan.rivals == (TAVILY, HIGH)
    assert _words(_result(_retrain(repo, settings, outside))) == {TAVILY: "OUT", HIGH: "OUT"}
