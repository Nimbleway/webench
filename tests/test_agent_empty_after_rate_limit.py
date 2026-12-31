"""An empty answer has one more try of its own, whatever an earlier try was lost to."""

import pytest

from tests.agent_fakes import LIMITS, FakeClock, FakeRouter, FakeSession, says
from webench.agent.loop import ModelReply, answer
from webench.agent.web import WebTool

LIMITED = RuntimeError("HTTP 429: slow down")
OVERLOADED = RuntimeError("Overloaded")
EMPTY, BLANK, PARIS = says(""), says(" \n"), says("Paris.")


async def outcome(*replies: ModelReply | Exception) -> tuple[bool, int, list[float]]:
    """Whether the question was answered, after how many tries, and the waits between them."""
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    sessions = iter([FakeSession(reply) for reply in replies])
    web = WebTool(FakeRouter(), max_calls=LIMITS.max_calls, clock=FakeClock())
    made = await answer(lambda: next(sessions), web, LIMITS, sleep=sleep)
    return made.ok, made.attempts, waited


@pytest.mark.parametrize(
    ("replies", "ok"),
    [
        pytest.param([LIMITED, EMPTY, PARIS], True, id="rate limited, empty, answered"),
        pytest.param([OVERLOADED, BLANK, PARIS], True, id="overloaded, blank, answered"),
        pytest.param([LIMITED, EMPTY, EMPTY, PARIS], False, id="rate limited, then empty twice"),
        pytest.param([LIMITED, EMPTY, LIMITED, PARIS], False, id="rate limited around an empty one"),
    ],
)
async def test_an_empty_answer_after_a_try_lost_to_a_rate_limit_is_tried_once_more(
    replies: list[ModelReply | Exception], ok: bool
) -> None:
    assert await outcome(*replies) == (ok, 3, [30])


@pytest.mark.parametrize(
    ("replies", "expected"),
    [
        pytest.param([EMPTY, PARIS], (True, 2, []), id="empty, answered"),
        pytest.param([EMPTY, EMPTY, PARIS], (False, 2, []), id="empty twice"),
        pytest.param([EMPTY, LIMITED, PARIS], (True, 3, [60]), id="empty, rate limited, answered"),
        pytest.param([EMPTY, LIMITED, EMPTY, PARIS], (False, 3, [60]), id="empty around a rate limit"),
        pytest.param([LIMITED, LIMITED, EMPTY, PARIS], (False, 3, [30, 60]), id="empty on the last try"),
    ],
)
async def test_a_second_empty_answer_stands_and_no_question_gets_a_fourth_try(
    replies: list[ModelReply | Exception], expected: tuple[bool, int, list[float]]
) -> None:
    assert await outcome(*replies) == expected
