"""The agent's one web tool: WebRouter's reply as text, and what each call records."""

import asyncio
from types import SimpleNamespace

import pytest

from tests.agent_fakes import FakeClock, FakeRouter, decision, hit, search_response
from webench.agent.loop import Call, ToolRequest
from webench.agent.prompt import HIT_CHARS, RESULT_CHARS
from webench.agent.web import WebTool, as_text, router_release

NS = SimpleNamespace


@pytest.mark.parametrize(
    ("response", "text"),
    [
        (
            search_response(hit(1, "first"), hit(2, "second"), answer="Short."),
            "Short.\n\n[1] Title 1\nhttps://example.com/1\nfirst\n\n[2] Title 2\nhttps://example.com/2\nsecond",
        ),
        (
            NS(documents=[NS(url="https://a.example", content="A"), NS(url="https://b.example", content=None)]),
            "https://a.example\n\nA\n\nhttps://b.example\n\n",
        ),
        (
            NS(answer="An answer.", structured=None, citations=[NS(url="https://a.example"), NS(url=None)]),
            "An answer.\n\nSources:\nhttps://a.example",
        ),
        (NS(answer=None, structured={"price": 499}, citations=[]), '{"price": 499}'),
        (NS(answer=None, structured=None, citations=None), '""'),  # research can't come back empty
    ],
    ids=["search", "extract", "research", "structured", "empty"],
)
def test_a_response_as_the_text_the_model_reads(response: object, text: str) -> None:
    assert as_text(response) == text


def test_each_hit_is_cut() -> None:
    text = as_text(search_response(hit(1, "x" * (HIT_CHARS + 50))))
    assert text.endswith("x" * HIT_CHARS) and not text.endswith("x" * (HIT_CHARS + 1))


@pytest.mark.parametrize(
    ("reason", "release"),
    [
        ("data-driven 0.2.0: search ranked first", "data-driven 0.2.0"),
        ("data-driven 0.10.12 extract, url given", "data-driven 0.10.12"),
        ("data-driven 0.1.3+abc123: search ranked first", "data-driven 0.1.3+abc123"),
        ("rules: a URL was given", None),
        ("", None),
        (None, None),
    ],
)
def test_the_router_and_release_lead_the_reason(reason: str | None, release: str | None) -> None:
    assert router_release(reason) == release


async def call(tool: WebTool, request: str = "the price of a PS5", left: float = 0.2) -> tuple[str, list[Call]]:
    calls: list[Call] = []
    return await tool.call(ToolRequest("call-0", request), left, calls), calls


async def test_a_call_records_what_webrouter_did() -> None:
    router = FakeRouter(search_response(hit(1), decision=decision(("extract:nimble", "search:parallel"), ran=1)))
    text, (made,) = await call(WebTool(router, clock=FakeClock(0.5), max_calls=10), left=0.2)
    assert router.asked == [("the price of a PS5", 0.2)]
    assert text.startswith("[1] Title 1")
    assert (made.request, made.method, made.served_by) == ("the price of a PS5", "search", "search:parallel")
    assert (made.router, made.reason) == ("data-driven 0.2.0", "data-driven 0.2.0: search ranked first")
    assert (made.fee_usd, made.fee_source, made.error) == (0.005, "reported", None)
    assert made.latency_s == 0.5


@pytest.mark.parametrize(
    ("response", "recorded"),
    [
        (search_response(hit(1), cost=None), ("search", "search:parallel", "data-driven 0.2.0", 0.004, "estimated")),
        (
            search_response(hit(1), cost=None, decision=decision(estimate=None)),
            ("search", "search:parallel", "data-driven 0.2.0", None, None),
        ),
        (search_response(hit(1), cost=None, decision=None), (None, "parallel", None, None, None)),  # only the provider
        (
            search_response(hit(1), decision=decision(None, ran=None, attempts=(), reason=None)),
            (None, "parallel", None, 0.005, "reported"),
        ),
        (
            search_response(
                hit(1),
                decision=decision(
                    ("research:parallel:pro", "search:exa"), ran=None, attempts=("research:parallel:pro",)
                ),
            ),
            ("research", "research:parallel:pro", "data-driven 0.2.0", 0.005, "reported"),
        ),  # ran None reads the first merged entry
        (
            search_response(hit(1), cost_source="estimated"),
            ("search", "search:parallel", "data-driven 0.2.0", 0.005, "estimated"),
        ),  # a cost WebRouter gives may itself be an estimate: its source is kept
    ],
    ids=["estimated fee", "unknown fee", "no decision", "bare decision", "ran none", "webrouter's own estimate"],
)
async def test_what_a_call_records_from_the_decision(response: object, recorded: tuple[object, ...]) -> None:
    _, (made,) = await call(WebTool(FakeRouter(response), max_calls=10))
    assert (made.method, made.served_by, made.router, made.fee_usd, made.fee_source) == recorded


async def test_a_failed_call_is_redacted_then_cut_and_the_model_is_told() -> None:
    """Cutting first could leave half a key, which no longer matches the value to redact."""
    key = "sk-" + "k" * 40
    router = FakeRouter(RuntimeError("x" * 180 + f" api_key={key} " + "y" * 300))
    text, (made,) = await call(WebTool(router, redact=lambda t: t.replace(key, "***"), max_calls=10))
    assert made.error == "RuntimeError: " + "x" * 180 + " api_key=*** " + "y" * 7  # 200 characters after redaction
    assert (made.method, made.served_by, made.fee_usd) == (None, None, None)
    assert text == f"The web tool failed on this request ({made.error[:150]}). Try another request."


async def test_an_empty_result_is_a_failed_call_that_was_still_paid_for() -> None:
    text, (made,) = await call(WebTool(FakeRouter(search_response()), max_calls=10))
    assert (made.error, made.fee_usd) == ("empty result", 0.005)
    assert text == "The web tool failed on this request (empty result). Try another request."


async def test_the_request_and_the_result_are_cut() -> None:
    long = NS(
        answer="y" * (RESULT_CHARS + 10), structured=None, citations=[], cost_usd=None, provider="p", decision=None
    )
    text, (made,) = await call(WebTool(FakeRouter(long), max_calls=10), request="r" * 600)
    assert (len(text), made.request) == (RESULT_CHARS, "r" * 500)


class SlotClock:
    """A clock that reads ``now``; the tests move it to stand for time spent queued or answering."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_a_call_that_waited_in_our_own_queue_reports_the_wait() -> None:
    clock = SlotClock()
    slots = asyncio.Semaphore(1)
    await slots.acquire()  # another question holds the one slot

    class Slow(FakeRouter):
        async def __call__(self, request: str, left_usd: float) -> object:
            clock.now += 2.0  # the provider's own time
            return await super().__call__(request, left_usd)

    tool = WebTool(Slow(), max_calls=10, clock=clock, slots=slots)
    calls: list[Call] = []
    pending = asyncio.create_task(tool.call(ToolRequest("call-0", "q"), 0.2, calls))
    await asyncio.sleep(0)
    clock.now += 5.0  # five seconds in our queue
    slots.release()
    await pending
    (made,) = calls
    assert (made.wait_s, made.latency_s) == (5.0, 7.0)


class Naps:
    """A ``sleep`` that keeps what it was asked for and moves the clock by it, plus ``late`` seconds each time."""

    def __init__(self, clock: SlotClock, late: float = 0.0) -> None:
        self.clock, self.late = clock, late
        self.asked: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.asked.append(seconds)
        self.clock.now += seconds + self.late


def backing_off(router: FakeRouter, late: float = 0.0, retries: int = 2) -> tuple[WebTool, Naps]:
    clock = SlotClock()
    naps = Naps(clock, late)
    return WebTool(router, max_calls=10, clock=clock, rate_limit_retries=retries, sleep=naps), naps


async def test_rate_limit_backoff_is_part_of_the_wait_and_other_errors_are_not_retried() -> None:
    router = FakeRouter(RuntimeError("429 Too Many Requests"), RuntimeError("rate limited"), search_response(hit(1)))
    tool, naps = backing_off(router)
    text, (made,) = await call(tool)
    assert text.startswith("[1] Title 1") and made.error is None
    assert (naps.asked, made.wait_s, made.latency_s, len(router.asked)) == ([20, 40], 60.0, 60.0, 3)

    failing = FakeRouter(RuntimeError("bad request"))
    tool, naps = backing_off(failing)
    _, (failed,) = await call(tool)
    assert (len(failing.asked), failed.wait_s, naps.asked) == (1, 0.0, [])


@pytest.mark.parametrize(
    "message",
    [
        "the model failed to generate a reply",
        "accurate results need a narrower request",
        "moderate content was refused",
        "the page took 4290 ms and was dropped",
        "separate the URLs with commas",
    ],
)
async def test_an_error_that_only_mentions_rate_inside_a_word_is_not_retried(message: str) -> None:
    router = FakeRouter(RuntimeError(message))
    tool, naps = backing_off(router)
    _, (made,) = await call(tool)
    assert (len(router.asked), naps.asked, made.wait_s) == (1, [], 0.0)


class Throttled(RuntimeError):
    """An error shaped as WebRouter's: what it is in its fields, whatever its text says."""

    def __init__(self, message: str, **fields: object) -> None:
        super().__init__(message)
        self.__dict__.update(fields)


@pytest.mark.parametrize(
    "error",
    [
        Throttled("the backend refused the call", status_code=429),
        Throttled("the backend refused the call", kind="rate_limit"),
        Throttled(
            "every backend failed",
            failures={"a": Throttled("no", status_code=500), "b": Throttled("slow down", kind="rate_limit")},
        ),
        RuntimeError("Rate limit exceeded"),
        RuntimeError("rate-limited by the provider"),
        RuntimeError("Too Many Requests"),
        RuntimeError("concurrency limit reached"),
    ],
    ids=[
        "status 429",
        "kind",
        "one backend of several",
        "rate limit",
        "rate-limited",
        "too many requests",
        "concurrency",
    ],
)
async def test_a_rate_limit_is_read_from_the_errors_fields_then_its_text(error: Exception) -> None:
    router = FakeRouter(error, search_response(hit(1)))
    tool, naps = backing_off(router)
    _, (made,) = await call(tool)
    assert (len(router.asked), naps.asked, made.error) == (2, [20], None)


async def test_the_wait_recorded_is_how_long_the_backoff_took_not_how_long_was_asked_for() -> None:
    router = FakeRouter(RuntimeError("429"), search_response(hit(1)))
    tool, naps = backing_off(router, late=1.5)  # the event loop gave the call back a second and a half late
    _, (made,) = await call(tool)
    assert (naps.asked, made.wait_s, made.latency_s) == ([20], 21.5, 21.5)


@pytest.mark.parametrize(
    ("retry_after", "slept"),
    [
        (75.0, 75.0),
        (5.0, 20),
        (None, 20),
        (float("nan"), 20),
        (float("inf"), 20),
        (-3.0, 20),
        (9_000.0, 600),
        ("soon", 20),
    ],
    ids=["longer", "shorter", "none", "nan", "inf", "negative", "over the cap", "not a number"],
)
async def test_a_backoff_lasts_at_least_as_long_as_webrouter_says_its_backend_is_cooling_down(
    retry_after: object, slept: float
) -> None:
    router = FakeRouter(Throttled("cooling down", kind="rate_limit", retry_after=retry_after), search_response(hit(1)))
    tool, naps = backing_off(router)
    _, (made,) = await call(tool)
    assert (naps.asked, made.wait_s, made.error) == ([slept], slept, None)


async def test_with_no_queue_and_no_retries_a_call_waits_nothing() -> None:
    _, (made,) = await call(WebTool(FakeRouter(), max_calls=10, clock=FakeClock(0.5)))
    assert made.wait_s == 0.0


async def test_a_partial_extract_tells_the_model_which_page_to_retry_without_rebuying_the_other() -> None:
    response = NS(
        documents=[NS(url="https://ok.example", content="Found" * RESULT_CHARS)],
        failures=[NS(url="https://missing.example", error="429 throttled")],
        cost_usd=0.02,
    )
    router = FakeRouter(response)
    text, (made,) = await call(WebTool(router, max_calls=3, rate_limit_retries=1))
    assert "https://missing.example" in text and "https://ok.example" in text
    assert len(router.asked) == 1 and made.fee_usd == 0.02


@pytest.mark.parametrize("crowded", [False, True])
async def test_partial_extract_preserves_evidence_and_identifies_retryable_pages_within_the_limit(
    crowded: bool,
) -> None:
    failures = [NS(url="https://first.example", error="err" * RESULT_CHARS)]
    if crowded:
        failures.append(NS(url="https://oversized.example/" + "x" * RESULT_CHARS, error="unavailable"))
    failures.append(NS(url="https://last.example", error="busy"))
    response = NS(
        documents=[NS(url="https://ok.example", content="useful evidence " * RESULT_CHARS)], failures=failures
    )
    text, _ = await call(WebTool(FakeRouter(response), max_calls=1))
    assert "useful evidence" in text and len(text) <= RESULT_CHARS
    assert "https://first.example" in text and "https://last.example" in text
    if crowded:
        assert "1 more failed URL omitted" in text
        assert "oversized.example" not in text
