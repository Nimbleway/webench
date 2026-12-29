"""`webench router retrain providers --dry-run` on a made-up repo: what would be asked, what it would cost, what stops
it and how likely each result is. Every question, score, price and name of a suite here is invented."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.retrain_fakes import (
    ENV,
    HIGH,
    HIGH_IS_TODAYS,
    LOW,
    LOW_IS_TODAYS,
    NIMBLE,
    NIMBLE_RESEARCH,
    NOT_IN_THE_TABLE,
    RESEARCH_TODAY,
    TAVILY,
    TURBO,
    YOU_RESEARCH,
    FakeSent,
    Numbers,
    Outside,
    RetrainRepo,
    make_repo,
    question,
    rows,
)
from webench.api.models import Check
from webench.api.router_retrain import Odds, RetrainPlan, RetrainProvidersRequest, plan_retrain_providers
from webench.errors import InvalidRetrainSettings, UnknownVendorConfig
from webench.models import ResultsAs, Vertical

LOWEST_SHA256, HIGHEST_SHA256 = question(12), question(33)  # of the texts question(0) to question(39)


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    return make_repo(tmp_path)


def _plan(
    repo: RetrainRepo,
    settings: Path,
    *,
    sent: FakeSent | None = None,
    env: Mapping[str, str] = ENV,
    max_usd: float = 100.0,
    outside: Outside | None = None,
) -> RetrainPlan:
    request = RetrainProvidersRequest(settings=settings, out=repo.out, max_usd=max_usd)
    runtime = (outside or Outside()).runtime()
    return plan_retrain_providers(repo.root, request, env, runtime, sent=sent or FakeSent())


def _check(plan: RetrainPlan, name: str) -> Check:
    (found,) = [check for check in plan.checks if check.name == name]
    return found


def _failing(plan: RetrainPlan) -> set[str]:
    assert plan.checks
    return {check.name for check in plan.checks if not check.ok}


def _counts(plan: RetrainPlan) -> tuple[int, int, int, int]:
    return plan.first_look_questions, plan.questions, plan.calls_first_look, plan.calls_at_most


@pytest.mark.parametrize(
    ("table", "today", "rivals"),
    [(LOW_IS_TODAYS, LOW, (TAVILY, HIGH)), (HIGH_IS_TODAYS, HIGH, (TAVILY, LOW))],
    ids=["a cheap one is good enough", "the best is far ahead"],
)
def test_a_new_folder_asks_the_tables_choice_and_the_settings_rivals_in_their_order(
    repo: RetrainRepo, table: Mapping[str, Numbers], today: str, rivals: tuple[str, ...]
) -> None:
    sent = FakeSent()
    plan = _plan(repo, repo.settings(table=table, rivals=list(rivals)), sent=sent, max_usd=80.0)

    assert (plan.today, plan.rivals, plan.left_out) == (today, rivals, {})
    assert _counts(plan) == (10, 40, 30, 120)
    assert (plan.spent_usd, plan.max_usd) == (0, 80.0)
    assert sent.calls == [((today, *rivals), repo.table, "search")]
    names = ["vendor keys", "answer writer", "judge", "judge keys", "suite"]
    names += ["questions", "text", "request", "prices", "max-usd"]
    assert {name: _check(plan, name).ok for name in names} == dict.fromkeys(names, True)


def test_a_text_under_two_prompt_ids_is_one_question_and_both_ids_are_asked(repo: RetrainRepo) -> None:
    """The texts at the two ends of the sha256 order: one is in the first look and the other after it. The suite's own
    order, the texts' alphabet and the ids' sha256 have both on the same side."""

    def twice(text: str, suite: str) -> RetrainPlan:
        once = rows([question(n) for n in range(40)], label="once")
        repo.suite(suite, once, rows([text], label="again"))
        return _plan(repo, repo.settings(suite=suite))

    plans = [twice(LOWEST_SHA256, "lowest-twice"), twice(HIGHEST_SHA256, "highest-twice")]
    assert [(plan.first_look_questions, plan.questions) for plan in plans] == [(10, 40), (10, 40)]
    assert sorted(plan.calls_first_look for plan in plans) == [30, 33]
    assert [plan.calls_at_most for plan in plans] == [123, 123]


def test_the_questions_picked_do_not_depend_on_the_order_of_the_suites_rows_or_files(repo: RetrainRepo) -> None:
    """The text with two ids comes first in one suite and last in the other, so taking questions as they come would ask
    33 and 123 answers in the one and 30 and 120 in the other."""
    first = rows([LOWEST_SHA256, LOWEST_SHA256, *(question(n) for n in range(40, 101))], label="first")
    second = rows([question(n) for n in range(101, 164)], label="second")
    repo.suite("forwards", first, second)
    repo.suite("backwards", second[::-1], first[::-1])

    forwards, backwards = (_plan(repo, repo.settings(suite=suite)) for suite in ("forwards", "backwards"))
    assert (forwards.first_look_questions, forwards.questions) == (10, 40)
    assert _counts(forwards) == _counts(backwards)


def test_only_the_tools_test_questions_count(repo: RetrainRepo) -> None:
    texts = [question(n) for n in range(63)]
    others = [rows(texts, label="pick", split="pick"), rows(texts, label="research", tool="research")]
    repo.suite("enough", rows(texts[:40], label="test"), *others)
    repo.suite("too-few", rows(texts[:39], label="test"), *others)

    enough = _plan(repo, repo.settings(suite="enough"))
    assert (_counts(enough), _failing(enough)) == ((10, 40, 30, 120), set())
    assert _failing(_plan(repo, repo.settings(suite="too-few"))) == {"questions"}


def test_the_cost_is_the_vendors_the_writers_and_the_judges_for_every_answer(repo: RetrainRepo) -> None:
    repo.vendor_configs({RESEARCH_TODAY: 0.02, YOU_RESEARCH: 0.05, NIMBLE_RESEARCH: 0.08})
    research = _plan(repo, repo.settings("research", judge_usd_per_answer=0.05))
    assert (research.first_look_usd, research.at_most_usd) == pytest.approx((3.00, 12.00))

    one_left_out = _plan(repo, repo.settings("research"), sent=FakeSent(differs={YOU_RESEARCH: ("effort",)}))
    assert (one_left_out.first_look_usd, one_left_out.at_most_usd) == pytest.approx((2.00, 8.00))

    once = rows([question(n) for n in range(40)], label="once", tool="research")
    repo.suite("one-twice", once, rows([LOWEST_SHA256], label="again", tool="research"))
    assert _plan(repo, repo.settings("research", suite="one-twice")).at_most_usd == pytest.approx(12.30)

    repo.vendor_configs({LOW: 0.02, TAVILY: 0.05, HIGH: 0.08})
    search = _plan(repo, repo.settings(judge_usd_per_answer=0.05))
    assert search.first_look_usd is not None and search.at_most_usd is not None
    writer = search.first_look_usd - 3.00
    assert writer > 0
    assert search.at_most_usd - 12.00 == pytest.approx(4 * writer)

    repo.vendor_configs({YOU_RESEARCH: None})
    unpriced = _plan(repo, repo.settings("research"))
    assert (unpriced.first_look_usd, unpriced.at_most_usd) == (None, None)
    prices = _check(unpriced, "prices")
    assert not prices.ok
    assert YOU_RESEARCH in prices.detail and NIMBLE_RESEARCH not in prices.detail


@pytest.mark.parametrize(("max_usd", "fits"), [(6.00, True), (5.99, False)])
def test_a_run_fits_a_cap_of_exactly_what_it_can_cost(repo: RetrainRepo, max_usd: float, fits: bool) -> None:
    """120 answers at one cent for the vendor and four for the judge."""
    plan = _plan(repo, repo.settings("research", judge_usd_per_answer=0.04), max_usd=max_usd)

    assert plan.at_most_usd == pytest.approx(6.00)
    assert _failing(plan) == (set() if fits else {"max-usd"})
    detail = _check(plan, "max-usd").detail
    assert "6.00" in detail and f"{max_usd:.2f}" in detail


@pytest.mark.parametrize(("different", "enough"), [(40, True), (39, False)])
def test_a_suite_needs_as_many_different_texts_as_the_verdict(repo: RetrainRepo, different: int, enough: bool) -> None:
    """One text has two ids, so the smaller suite still has 40 prompts."""
    texts = [question(n) for n in range(different)]
    repo.suite("few", rows([*texts, texts[0]], label="few"))
    plan = _plan(repo, repo.settings(suite="few"))

    assert (_check(plan, "questions").ok, plan.questions) == (enough, different)
    assert _failing(plan) == (set() if enough else {"questions"})


@pytest.mark.parametrize(
    ("tool", "results_as", "failing"),
    [("search", "page_starts", {"text"}), ("search", "server_reply", set()), ("research", "page_starts", set())],
)
def test_search_answers_have_to_be_written_from_the_servers_reply(
    repo: RetrainRepo, tool: Vertical, results_as: ResultsAs, failing: set[str]
) -> None:
    repo.vendor_configs(results_as=results_as)
    assert _failing(_plan(repo, repo.settings(tool))) == failing


@dataclass(frozen=True)
class Requests:
    """How a run's requests compare with users' calls, and what the plan makes of it."""

    differs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    direct_differs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    may_differ: tuple[str, ...] = ()
    without_key: tuple[str, ...] = ()
    asked: tuple[str, ...] = (TAVILY, HIGH)
    left_out: Mapping[str, str] = field(default_factory=dict)  # each with a word of its reason
    answers: tuple[int, int] = (30, 120)
    refused: bool = False
    names: str = ""  # what the `request` check has to name


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Requests(differs={LOW: ("max_results",)}, refused=True, names="max_results"), id="today's differs"
        ),
        pytest.param(
            Requests(differs={LOW: ("max_results",)}, may_differ=("max_results",)), id="today's differs where it may"
        ),
        pytest.param(
            Requests(
                differs={LOW: ("max_results", "search_depth")},
                may_differ=("max_results",),
                refused=True,
                names="search_depth",
            ),
            id="today's differs where it may and where it may not",
        ),
        pytest.param(
            Requests(
                differs={TAVILY: ("max_results",)}, asked=(HIGH,), left_out={TAVILY: "max_results"}, answers=(20, 80)
            ),
            id="a rival's differs",
        ),
        pytest.param(
            Requests(differs={TAVILY: ("max_results",)}, may_differ=("max_results",)),
            id="a rival's differs where it may",
        ),
        pytest.param(
            Requests(
                differs={TAVILY: ("max_results",), HIGH: ("search_depth",)},
                asked=(),
                left_out={TAVILY: "max_results", HIGH: "search_depth"},
                answers=(10, 40),
                refused=True,
            ),
            id="every rival's differs",
        ),
        pytest.param(
            Requests(direct_differs={LOW: ("max_results",), TAVILY: ("max_results",)}),
            id="only the server's own tool differs",
        ),
        pytest.param(
            Requests(without_key=("tavily",), asked=(HIGH,), left_out={TAVILY: "key"}, answers=(20, 80)),
            id="users hold no key for a rival",
        ),
    ],
)
def test_only_what_users_calls_would_send_is_asked(repo: RetrainRepo, case: Requests) -> None:
    settings = repo.settings(may_differ=list(case.may_differ), without_key=case.without_key)
    plan = _plan(repo, settings, sent=FakeSent(differs=case.differs, direct_differs=case.direct_differs))

    assert (plan.today, plan.rivals) == (LOW, case.asked)
    assert set(plan.left_out) == set(case.left_out)
    assert [name for name, word in case.left_out.items() if word not in plan.left_out[name]] == []
    assert (plan.calls_first_look, plan.calls_at_most) == case.answers
    assert _failing(plan) == ({"request"} if case.refused else set())
    assert case.names in _check(plan, "request").detail
    assert [(one.vendor_config, one.differs, one.direct_differs) for one in plan.sent] == [
        (name, case.differs.get(name, ()), case.direct_differs.get(name, ())) for name in (LOW, TAVILY, HIGH)
    ]


@pytest.mark.parametrize(
    ("no_key", "suite", "check", "named", "counts"),
    [
        ("TAVILY_API_KEY", "made-up-search", "vendor keys", "TAVILY_API_KEY", (10, 40, 30, 120)),
        ("VALAR_API_KEY", "made-up-search", "judge keys", "VALAR_API_KEY", (10, 40, 30, 120)),
        (None, "no-such-suite", "suite", "no-such-suite", (0, 0, 0, 0)),
    ],
    ids=["a vendor's key", "the judge's key", "the suite"],
)
def test_what_is_missing_fails_its_own_check_and_the_plan_still_comes_back(
    repo: RetrainRepo, no_key: str | None, suite: str, check: str, named: str, counts: tuple[int, int, int, int]
) -> None:
    env = {name: value for name, value in ENV.items() if name != no_key}
    plan = _plan(repo, repo.settings(suite=suite), env=env)

    assert _failing(plan) - {"questions"} == {check}  # a suite that can't be read has too few questions as well
    assert named in _check(plan, check).detail
    assert (plan.today, plan.rivals, _counts(plan)) == (LOW, (TAVILY, HIGH), counts)


def _most_frequent(odds: Odds) -> str:
    shares = {"candidate": odds.candidate, "keep today's": odds.keep_todays, "not shown": odds.not_shown}
    return max(shares, key=lambda name: shares[name])


@pytest.mark.parametrize("rivals", [(TAVILY,), (TAVILY, HIGH, NIMBLE, TURBO)], ids=["one rival", "four rivals"])
def test_the_odds_follow_from_the_rule_and_what_is_true_of_the_rivals(
    repo: RetrainRepo, rivals: tuple[str, ...]
) -> None:
    """On 40 questions a spread of 30 points hides a lead of 2 or 4 points a call, and a spread of 5 doesn't. With the
    wide one only the rule's bar keeps lucky rivals out, and it has to rise with their number."""
    hidden = _plan(repo, repo.settings(rivals=list(rivals), score_spread=30.0)).odds
    again = _plan(repo, repo.settings(rivals=list(rivals), score_spread=30.0)).odds
    clear = _plan(repo, repo.settings(rivals=list(rivals), score_spread=5.0)).odds

    assert again == hidden
    assert (len(hidden), len(clear)) == (4, 4)
    for one in (*hidden, *clear):
        assert one.candidate + one.keep_todays + one.not_shown == pytest.approx(1)
        assert min(one.candidate, one.keep_todays, one.not_shown) >= 0
    assert hidden[0].candidate <= 0.07 and clear[0].candidate <= 0.07
    assert clear[0].candidate < clear[1].candidate < clear[2].candidate
    assert hidden[2].candidate < clear[2].candidate
    assert _most_frequent(clear[2]) == "candidate"
    assert _most_frequent(clear[3]) == "keep today's"
    assert clear[3].candidate <= 0.01


@pytest.mark.parametrize(
    ("changes", "error", "named"),
    [
        ({"colour": "blue"}, InvalidRetrainSettings, "colour"),
        ({"tool": None}, InvalidRetrainSettings, "tool"),
        ({"suite": None}, InvalidRetrainSettings, "suite"),
        ({"rivals": None}, InvalidRetrainSettings, "rivals"),
        ({"rule": None}, InvalidRetrainSettings, "rule"),
        ({"version": None}, InvalidRetrainSettings, "version"),
        ({"judge_usd_per_answer": None}, InvalidRetrainSettings, "judge_usd_per_answer"),
        ({"score_spread": None}, InvalidRetrainSettings, "score_spread"),
        ({"judge_usd_per_answer": 0}, InvalidRetrainSettings, "judge_usd_per_answer"),
        ({"score_spread": 0}, InvalidRetrainSettings, "score_spread"),
        ({"rivals": []}, InvalidRetrainSettings, "rivals"),
        ({"rivals": [TAVILY, HIGH, TAVILY]}, InvalidRetrainSettings, TAVILY),
        ({"rivals": [TAVILY, LOW]}, InvalidRetrainSettings, LOW),
        ({"rivals": [TAVILY, NOT_IN_THE_TABLE]}, InvalidRetrainSettings, NOT_IN_THE_TABLE),
        ({"rivals": [TAVILY, NOT_IN_THE_TABLE]}, InvalidRetrainSettings, "router build plan-providers"),
        ({"rivals": [TAVILY, "exa.search@medium"]}, UnknownVendorConfig, "exa.search@medium"),
        ({"rivals": [TAVILY, YOU_RESEARCH]}, UnknownVendorConfig, YOU_RESEARCH),
    ],
    ids=[
        "an unknown field",
        "no tool",
        "no suite",
        "no list of rivals",
        "no rule",
        "no version",
        "no judge price",
        "no spread",
        "a free judge",
        "a spread of 0",
        "an empty list of rivals",
        "a rival twice",
        "today's choice as a rival",
        "a rival without a row",
        "what to do about a rival without a row",
        "no such config",
        "a config of the other tool",
    ],
)
def test_settings_that_cannot_be_followed_are_refused(
    repo: RetrainRepo, changes: dict[str, Any], error: type[Exception], named: str
) -> None:
    settings = repo.settings(**changes)
    with pytest.raises(error) as refused:
        _plan(repo, settings)
    said = str(refused.value)
    assert named in said.replace(str(settings), "")
    assert error is UnknownVendorConfig or settings.name in said


def test_the_dry_run_writes_nothing_and_calls_nobody(repo: RetrainRepo) -> None:
    outside = Outside()
    plan = _plan(repo, repo.settings(), outside=outside)

    assert plan.calls_at_most == 120
    assert not repo.out.exists()
    assert outside.calls() == 0
