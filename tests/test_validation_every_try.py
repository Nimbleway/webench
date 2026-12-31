"""An answer's cost and time are those of all its tries: the loop records what each try took, and the report's changes
add them up, for the answer that counts and no other."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.agent_fakes import LIMITS, FakeRouter, FakeSession, asks, says
from tests.fixtures import T0, agent_config
from tests.test_validation_commands import report_of, root
from tests.test_validation_final_failures import (
    BASE,
    CANDIDATE,
    EMPTY_TWICE,
    RATE_LIMIT,
    Scripted,
    Tries,
    a_try,
    run_stage,
    stage_spend,
)
from webench.agent.loop import Answer, Attempt, Call, ModelReply, ToolResult, Turn, TurnFailed, answer, attempt
from webench.agent.web import WebTool
from webench.agent.wire import AnswerLine
from webench.hashing import agent_config_hash
from webench.validation.records import responses_of

__all__ = ["root"]

Pair = tuple[float, float]  # base, candidate


def after_a_retry(first: tuple[float, float], then: tuple[float, float]) -> Tries:
    """An ok answer whose first try, of those seconds and dollars, was thrown away on a rate limit."""
    return a_try(first, error=RATE_LIMIT), a_try(then, text="An answer.")


RETRIED = after_a_retry((10.0, 0.01), (30.0, 0.05))
RETRIED_ON_THE_WEB = (  # 9 s of a web call, 4 of them spent waiting on our own side
    Attempt(
        error=RATE_LIMIT,
        turns=[Turn(10.0, 100, 10, 0.01)],
        calls=[Call("q", latency_s=9.0, wait_s=4.0, method="search", fee_usd=0.04, fee_source="reported")],
    ),
    a_try((20.0, 0.05), text="An answer."),
)


@pytest.mark.parametrize(
    ("base", "candidate", "seconds", "dollars", "time_changes", "cost_changes"),
    [
        pytest.param(None, None, (8.0, 8.0), (0.08, 0.08), (0.0, 0.0), (0.0, 0.0), id="one try each"),
        pytest.param(
            None, (a_try((30.0, 0.05), text="An answer."),),
            (8.0, 37.0), (0.08, 0.12), (3.625, 0.529819), (0.5, 0.222845), id="one long try",
        ),
        pytest.param(
            None, RETRIED, (8.0, 47.0), (0.08, 0.13), (4.875, 0.585833), (0.625, 0.251033), id="candidate retried"
        ),
        pytest.param(
            RETRIED, None, (47.0, 8.0), (0.13, 0.08), (-0.829787, -0.369417), (-0.384615, -0.200661), id="base retried"
        ),
        pytest.param(
            RETRIED, after_a_retry((60.0, 0.02), (20.0, 0.01)),
            (47.0, 87.0), (0.13, 0.10), (0.851064, 0.090508), (-0.230769, -0.082996), id="both retried",
        ),
        pytest.param(
            None, RETRIED_ON_THE_WEB,
            (8.0, 42.0), (0.08, 0.17), (4.25, 0.559583), (1.125, 0.333521), id="a web call in the first try",
        ),
        pytest.param(
            None, EMPTY_TWICE,
            (8.0, 37.0), (0.08, 0.10), (3.625, 0.529819), (0.25, 0.147203), id="a failed answer's first try",
        ),
    ],
)  # fmt: skip
def test_the_cost_and_time_changes_hold_every_try_of_an_answer(
    root: Path,
    base: Tries | None,
    candidate: Tries | None,
    seconds: Pair,
    dollars: Pair,
    time_changes: Pair,
    cost_changes: Pair,
) -> None:
    """Eight questions, seven of them answered in a second for a cent on both sides: ``seconds`` and ``dollars`` are
    each side's sum over the eight, and the changes are of those sums and of the typical answer."""
    scripts = {name: {"s1": tries} for name, tries in ((BASE, base), (CANDIDATE, candidate)) if tries is not None}
    report = report_of(run_stage(root, Scripted(scripts)))
    for measure, sums, changes in (("time", seconds, time_changes), ("cost", dollars, cost_changes)):
        change = report[measure]
        assert (change["pairs"], change["unpriced_steps"]) == (8, 0)
        assert (change["base"] * 8, change["candidate"] * 8) == pytest.approx(sums), measure
        assert (change["total"]["change"], change["typical"]["change"]) == pytest.approx(changes, abs=1e-6), measure


@pytest.mark.parametrize("side", [BASE, CANDIDATE])
@pytest.mark.parametrize(
    ("then", "seconds", "dollars"),
    [
        pytest.param((a_try((30.0, 0.05), text="An answer."),), 37.0, 0.12, id="then answered"),
        pytest.param(after_a_retry((5.0, 0.02), (30.0, 0.05)), 42.0, 0.14, id="then answered after a retry"),
        pytest.param(EMPTY_TWICE, 37.0, 0.10, id="then failed for good"),
    ],
)
def test_the_tries_of_an_answer_of_ours_count_for_neither_side_once_it_was_asked_again(
    root: Path, side: str, then: Tries, seconds: float, dollars: float
) -> None:
    ours = tuple(a_try((100.0, 0.3), error=RATE_LIMIT) for _ in range(3))
    first = run_stage(root, Scripted({side: {"s1": ours}}))
    again = run_stage(root, Scripted({side: {"s1": then}}))
    assert (first.lost, again.answered + again.failed) == (1, 1)
    report = report_of(again)
    this, other = ("base", "candidate") if side == BASE else ("candidate", "base")
    assert (report["time"]["pairs"], report["cost"]["pairs"]) == (8, 8)
    assert (report["time"][this] * 8, report["time"][other] * 8) == pytest.approx((seconds, 8.0))
    assert (report["cost"][this] * 8, report["cost"][other] * 8) == pytest.approx((dollars, 0.08))
    assert stage_spend(again) == pytest.approx(0.16 + 0.9 + dollars)  # the other two configs' and every try


# --- what the loop records of a try that broke off --------------------------------------------------------------------


class Watch:
    """A clock that moves only when a session takes time."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class SlowSession(FakeSession):
    """A FakeSession whose turns take the seconds given with each reply, the ones that raise too."""

    def __init__(self, watch: Watch, *turns: tuple[float, ModelReply | Exception]) -> None:
        super().__init__(*(reply for _, reply in turns))
        self.watch = watch
        self.seconds = [seconds for seconds, _ in turns]

    async def turn(self, results: Sequence[ToolResult] | None) -> ModelReply:
        self.watch.now += self.seconds[len(self.given)]
        return await super().turn(results)


def web(watch: Watch) -> WebTool:
    return WebTool(FakeRouter(), max_calls=LIMITS.max_calls, clock=watch)


def recorded(turns: Sequence[Turn]) -> list[tuple[float, int, int, float | None]]:
    return [(turn.latency_s, turn.tokens_in, turn.tokens_out, turn.cost_usd) for turn in turns]


class RateLimitError(Exception):
    """Named as the anthropic SDK's, which isn't installed here: the loop reads an error by its name and text."""


class APIConnectionError(Exception):
    """As RateLimitError: named as the SDK's."""


REFUSED = RateLimitError(RATE_LIMIT.removeprefix("RateLimitError: "))
DROPPED = APIConnectionError("Connection error.")
A_TURN = (3.0, 1000, 100, 0.003)  # 1000 tokens in at $2 a million and 100 out at $10


async def test_a_try_that_broke_off_inside_a_model_turn_records_the_turns_seconds_at_no_cost() -> None:
    watch = Watch()
    session = SlowSession(watch, (3.0, asks("a")), (12.0, DROPPED))
    made = await attempt(session, web(watch), LIMITS, clock=watch)
    assert (made.text, made.error, len(made.calls)) == ("", "APIConnectionError: Connection error.", 1)
    assert recorded(made.turns) == [pytest.approx(A_TURN), (12.0, 0, 0, 0.0)]


async def test_a_try_that_broke_off_inside_its_first_model_turn_records_only_that_turn() -> None:
    watch = Watch()
    made = await attempt(SlowSession(watch, (12.0, REFUSED)), web(watch), LIMITS, clock=watch)
    assert recorded(made.turns) == [(12.0, 0, 0, 0.0)]


async def test_a_turn_billed_in_part_before_it_failed_is_recorded_once_with_what_it_was_billed() -> None:
    watch = Watch()
    billed = TurnFailed(DROPPED, 1000, 100)
    made = await attempt(SlowSession(watch, (3.0, asks("a")), (12.0, billed)), web(watch), LIMITS, clock=watch)
    assert made.error == "APIConnectionError: Connection error."
    assert recorded(made.turns) == [pytest.approx(A_TURN), pytest.approx((12.0, 1000, 100, 0.003))]


async def answered_on_the_second_try() -> Answer:
    """3 s, then 12 s that broke off on a rate limit; 30 s of our own waiting; then 20 s."""
    watch = Watch()
    sessions = iter([SlowSession(watch, (3.0, asks("a")), (12.0, REFUSED)), SlowSession(watch, (20.0, says("Paris.")))])

    async def sleep(seconds: float) -> None:
        watch.now += seconds

    return await answer(lambda: next(sessions), web(watch), LIMITS, sleep=sleep, clock=watch)


async def test_a_thrown_away_try_keeps_the_seconds_of_the_turn_it_broke_off_in() -> None:
    made = await answered_on_the_second_try()
    (thrown_away,) = made.discarded
    assert (made.ok, made.attempts) == (True, 2)
    assert recorded(thrown_away.turns) == [pytest.approx(A_TURN), (12.0, 0, 0, 0.0)]
    assert recorded(made.turns) == [pytest.approx((20.0, 1000, 100, 0.003))]


async def test_the_stored_tries_of_an_answer_add_up_to_its_turns_without_the_loops_own_waits() -> None:
    """35 s of model turns; the 30 s between the tries are ours. The turn that broke off has a known cost: none."""
    made = await answered_on_the_second_try()
    line = AnswerLine(
        "q1", made.ok, made.text, made.error, made.attempts, made.turns, made.calls, made.discarded,
        latency_s=made.latency_s, latency_net_s=made.latency_net_s,
    )  # fmt: skip
    config = agent_config()
    stored = responses_of(line, config, agent_config_hash(config), started_at=T0, redact=str)
    turns = [step for response in stored for step in response.steps if step.kind == "model_turn"]
    assert [(turn.latency_s, turn.cost_usd) for turn in turns] == [
        (3.0, pytest.approx(0.003)),
        (12.0, 0.0),
        (20.0, pytest.approx(0.003)),
    ]
    assert {response.started_at for response in stored} == {T0}
