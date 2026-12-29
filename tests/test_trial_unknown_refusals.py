"""A trial meets an error that no list of words holds: it stops after that block and asks it again, unless the error is
an ending that webench or the program's own result names, or names what is wrong with this one request."""

import re
from pathlib import Path

import pytest

from tests.harness_fakes import TIMEOUT_ERROR
from tests.test_trial_asking import kept, once, schedule, sent
from tests.test_trial_provider_refuses import (
    EXITED,
    NO_CREDIT,
    NO_FILES_LEFT,
    NeverBegan,
    Refusing,
    faster,
    nothing_was_read,
    three_blocks,
)
from tests.trial_asking_fakes import Asker, Asking, Reply, Sides, planned
from tests.trial_command_fakes import ALL_KEYS
from tests.trial_fakes import SONNET, TODAY
from tests.trial_run_fakes import AGAIN, Made, Paid, folder_of, headings, numbers, run_paid, words_in


def assert_stops_after_its_block(tmp_path: Path, error: str) -> None:
    """One answer of the second of three blocks fails with ``error``, before the block's three others are in."""
    plan = planned(tmp_path, 6, at_once=2)
    first, second, _ = schedule(plan)
    refused = Asking("faster", SONNET, *second[0])
    asker = Asker(Sides(lambda asking: Reply(error=error) if asking == refused else Reply(delay_s=0.02)))

    asked = asker.ask(plan)

    assert (asked.blocks, asked.done, asked.finished) == (3, 1, False)
    assert asked.stopped
    assert error.removeprefix("is_error").removeprefix(": ") in asked.stopped
    events = asker.sides.taken()
    assert sent(events) == once([TODAY, "faster"], [SONNET], [*first, *second])
    assert len([one for one in events if one.kind == "answered"]) == 8
    judged = [(one.question, one.time) for one in events if one.kind == "judged"]
    assert sorted(judged) == sorted([*first, *first])


AS_THE_PROGRAMS_PRINT_THEM = [
    "is_error: API Error: Connection refused — a firewall or proxy may be blocking it (ECONNREFUSED)",
    "is_error: API Error: No internet route — check your connection or VPN (ENETUNREACH)",
    "is_error: API Error: Connection dropped (ECONNRESET)",
    "is_error: API Error: Couldn't connect through your proxy (ERR_PROXY_TUNNEL)",
    "is_error: API Error: Connection to the API was lost (socket hang up)",
    "is_error: API Error: No response from API (60 s)",
    "is_error: Request timed out",
    "is_error: There's an issue with the selected model (some-model).",
    "is_error: API Error: api.example.com | 502: Bad gateway. This is a server-side issue",
    "Quota exceeded. Check your plan and billing details.",
    "We're currently experiencing high demand, which may cause temporary errors.",
    "Selected model is at capacity.",
    "stream disconnected before completion: the other end hung up",
    "Connection failed: nobody picked up",
]

SEEN_BY_NOBODY = [
    pytest.param("is_error", id="no words at all"),
    "is_error: The heron has left the pond.",
    "The heron has left the pond.",
    "is_error: Der Dienst ruht bis morgen früh.",
    "is_error: ???",
    "is_error: API Error: 4290 rows were asked for, more than the table holds",
    "is_error: the cheapest plan costs $500 a month",
    "is_error: nothing was found for req_429abc",
    "is_error: API Error: 404 There is no model of that name.",
]

LIKE_A_SIDES_OWN_FAILURE = [
    "is_error: API Error: 4001 others are waiting before you",
    "is_error: API Error: 4130 of 9000 shards are away",
    "is_error: The provider took too long.",
    "is_error: The queue is too long, come back tomorrow.",
    "is_error: The backlog is too large right now.",
    "is_error: The context window is shut for repairs.",
    "is_error: API Error: The gateway gave up on a timeout",
    "is_error: The gateway gave no answer",
    "is_error: Our own server failed, and nobody knows why.",
    "The heron says that the CLI exited",
    "error_ is all that the gateway wrote",
]


@pytest.mark.parametrize("error", [*AS_THE_PROGRAMS_PRINT_THEM, *SEEN_BY_NOBODY, *LIKE_A_SIDES_OWN_FAILURE])
def test_an_error_that_names_no_fault_of_the_side_stops_the_trial_after_its_block(tmp_path: Path, error: str) -> None:
    assert_stops_after_its_block(tmp_path, error)


@pytest.mark.parametrize(
    "error",
    [
        "is_error: You have reached your specified API usage limits.",
        "is_error: API Error: 400 You have reached your specified API usage limits. You will regain access on "
        "2031-02-01 at 00:00 UTC.",
        'is_error: API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
        '"You have reached your specified API usage limits."}}',
        "is_error: api error: 400 YOU HAVE REACHED YOUR SPECIFIED API USAGE LIMITS.",
        "is_error: This organization has been disabled.",
        'is_error: API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
        '"This organization has been disabled."}}',
        "is_error: Your ANTHROPIC_API_KEY belongs to a disabled organization",
        "is_error: API Error: 400 Your ANTHROPIC_API_KEY belongs to a disabled organization · Take another key",
        'is_error: API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
        '"Your credit balance is too low to go on. Add credits first."}}',
        "is_error: Credit balance is too low · Prompt is too long",
        "is_error: API Error: 400 You have reached your specified API usage limits: the prompt is too long for them.",
        "is_error: API Error: 429 The input is too long for what is left of this minute.",
        "is_error: API Error: 504 The prompt is too long to get through in time.",
        "is_error: API Error: 502",
        "is_error: API Error: 504 Gateway timeout",
        "is_error: API Error: 520",
        "is_error: API Error: 599 Nobody is there.",
        "is_error: API Error: 529",
        "RuntimeError: HTTP 502",
        "RuntimeError: HTTP 429",
    ],
)
def test_words_that_every_request_would_meet_stop_the_trial_whatever_stands_beside_them(
    tmp_path: Path, error: str
) -> None:
    assert_stops_after_its_block(tmp_path, error)


ENDINGS = [
    TIMEOUT_ERROR,
    "timeout: stopped at its time limit after 429 seconds",
    "TIMEOUT: stopped at its time limit after 503 seconds",
    "timeout: stopped at its time limit, unable to connect to API (ECONNREFUSED)",
    "isolation: was offered WebSearch",
    "isolation: called a page named HTTP 503",
    "isolation: called mcp__other__rate_limit_error",
    "server failed: webrouter",
    "server failed: webrouter (connection error)",
    "the CLI exited with exit code 1",
    "the CLI exited with exit code -9",
    "the CLI exited with exit code 1: API Error: 529 Overloaded",
    "the answer is empty",
    "no result",
    "No Result",
    "no answer",
    "no turn completed",
    "error_max_turns",
    "error_during_execution",
    "error_max_budget_usd",
    "error_nobody_has_seen_before",
    "error_after_an_overloaded_error",
]

THIS_REQUESTS_OWN_FAULT = [
    "is_error: Prompt is too long",
    "is_error: PROMPT IS TOO LONG",
    "prompt is too long: 204290 tokens > 200000 maximum",
    "is_error: Input is too long for requested model.",
    "Your input exceeds the context window of this model.",
    "is_error: Your input exceeds the context window of this model.",
    "is_error: YOUR INPUT EXCEEDS THE CONTEXT WINDOW OF THIS MODEL.",
    "is_error: The prompt exceeds the context window of some-model.",
    "Codex ran out of room in the model's context window. Start a new thread or clear earlier history before retrying.",
    "Request too large",
    "is_error: Request too large",
    "is_error: request too large (max 32 MB). Send less at once.",
    "is_error: API Error: 413",
    'is_error: API Error: 413 {"type":"error","error":{"type":"request_too_large","message":"Send less at once."}}',
    'is_error: {"type":"error","error":{"type":"request_too_large","message":"Send less at once."}}',
    "is_error: API Error: 400",
    "is_error: API Error: 400 due to tool use concurrency issues.",
    'is_error: API Error: 400 {"type":"error","error":{"type":"invalid_request_error","message":'
    '"max_tokens: 5000 > 4290"},"request_id":"req_503abc"}',
    "is_error: Claude's response exceeded the 32000 output token maximum",
    "is_error: API Error: Claude's response exceeded the 8192 output token maximum. Ask for less at once.",
    "is_error: Output blocked by content filtering policy",
    "is_error: API Error: Output blocked by content filtering policy",
    "is_error: Request rejected as unprocessable by the model",
    "is_error: API Error: Request rejected as unprocessable by the model",
    "is_error: API Error: Claude Code is unable to respond to this request, which appears to violate our Usage "
    "Policy (https://www.anthropic.com/legal/aup).",
    "Your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt.",
]


@pytest.mark.parametrize("error", [*ENDINGS, *THIS_REQUESTS_OWN_FAULT])
def test_an_ending_with_a_name_and_a_fault_of_the_request_itself_are_final_and_the_trial_goes_on(
    tmp_path: Path, error: str
) -> None:
    plan = planned(tmp_path, 4, at_once=2)
    first, second = schedule(plan)
    failed = Asking("faster", SONNET, *first[0])
    asker = Asker(Sides(lambda asking: Reply(error=error if asking == failed else None)))

    asked = asker.ask(plan)

    assert (asked.blocks, asked.done, asked.unjudged, asked.stopped, asked.finished) == (2, 2, 0, None, True)
    events = asker.sides.taken()
    assert sent(events) == once([TODAY, "faster"], [SONNET], [*first, *second])
    assert len([one for one in events if one.kind == "judged"]) == 7
    assert kept(plan, 1)["faster", SONNET, failed.question].error == error

    assert asker.ask(plan).finished
    assert asker.sides.taken() == []


def why_it_stopped(tmp_path: Path, *failed: Reply) -> str:
    """What a trial gives as its reason when the first answers of its second block fail as ``failed`` says."""
    plan = planned(tmp_path, 6, at_once=2)
    first, second, _ = schedule(plan)
    askings = [Asking(side, SONNET, *question) for question in second for side in ("faster", TODAY)]
    replies = dict(zip(askings, failed, strict=False))
    asker = Asker(Sides(lambda asking: replies.get(asking, Reply())))

    asked = asker.ask(plan)

    assert (asked.done, asked.finished) == (1, False)
    assert sent(asker.sides.taken()) == once([TODAY, "faster"], [SONNET], [*first, *second])
    assert asked.stopped
    return asked.stopped


CONNECTION_REFUSED = "is_error: API Error: Connection refused (ECONNREFUSED)"
THE_PROVIDER_DID_IT = r"(?i)\brefused\b|\breached\b"


@pytest.mark.parametrize(
    "beside", [(), (Reply(error=TIMEOUT_ERROR),)], ids=["alone", "beside one that ran out of time"]
)
@pytest.mark.parametrize(
    "error",
    [
        NO_FILES_LEFT,
        "FileNotFoundError: [Errno 2] No such file or directory: 'claude'",
        "made up: the side couldn't be set up",
        EXITED,
        "RuntimeError: HTTP 503",
        f"is_error: {NO_CREDIT}",
        CONNECTION_REFUSED,
    ],
)
def test_the_reason_says_that_an_answer_never_began_and_blames_no_provider(
    tmp_path: Path, error: str, beside: tuple[Reply, ...]
) -> None:
    reason = why_it_stopped(tmp_path, *beside, NeverBegan(error=error))

    assert error in reason
    assert "never began" in reason.lower()
    assert not re.search(THE_PROVIDER_DID_IT, reason.replace(error, "")), reason


@pytest.mark.parametrize("never", [NO_FILES_LEFT, CONNECTION_REFUSED], ids=["no files left", "in words of an outage"])
@pytest.mark.parametrize("never_first", [True, False], ids=["it comes first", "it comes last"])
def test_the_reason_names_the_answers_that_were_refused_beside_one_that_never_began(
    tmp_path: Path, never: str, never_first: bool
) -> None:
    """Of the four answers of block 2, three began and were refused."""
    refused = [Reply(error=f"is_error: {NO_CREDIT}", delay_s=0.02)] * 3
    if never_first:
        reason = why_it_stopped(tmp_path, NeverBegan(error=never), *refused)
    else:
        reason = why_it_stopped(tmp_path, *refused, NeverBegan(error=never, delay_s=0.04))

    assert NO_CREDIT in reason
    assert re.search(THE_PROVIDER_DID_IT, reason.replace(never, "")), reason
    assert 3 in numbers(reason.replace(never, "")), reason


@pytest.mark.parametrize(
    "words",
    [
        pytest.param(
            "API Error: Connection refused — a firewall or proxy may be blocking it (ECONNREFUSED)", id="refused"
        ),
        pytest.param("", id="without a word"),
    ],
)
def test_a_paid_run_that_loses_its_provider_says_so_and_the_same_command_finishes_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], words: str
) -> None:
    """Nobody is there from the second block on."""
    root, path, (first, second, third) = three_blocks(tmp_path)

    def refuses(asking: Asking) -> str | None:
        return None if asking.question in first else words

    def made(asking: Asking) -> Made:
        return faster(asking) if refuses(asking) is None else Made(seconds=1.0, model_usd=0.0, ended="failed")

    paid = Refusing(made, refuses)
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code == 2, ran.after
    assert words in ran.after
    assert AGAIN in ran.after.lower()
    assert not words_in(ran.during + ran.after)
    assert nothing_was_read(root)
    assert sorted(one.question for one in paid.asked) == sorted(2 * [*first, *second])
    assert len(paid.judge.scored) == 8

    later = Paid(faster)
    finished = run_paid(later, root, ALL_KEYS, capsys, str(path))

    assert finished.code == 0, finished.after
    assert headings(finished.after, ["ash"])["ash"][0] == "KEEP"
    assert AGAIN not in finished.after.lower()
    assert (folder_of(root, path) / "report.json").is_file()
    assert sorted(one.question for one in later.asked) == sorted(2 * [*second, *third])
