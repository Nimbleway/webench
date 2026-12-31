"""`webench judge-check calibrate`: a refused evidence key uses up no try, and an outage is one error whatever id or
time its host puts in each text. And what counts as three in a row: answers, not failures, over batches and versions,
and timeouts too. `webench judge` and its repeat pass still compare whole texts. Offline: fake judges, invented
answers."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pytest

from tests.judge_fakes import FakeJudge, FakeJudgeNotConfigured
from tests.test_judge_calibrate import A, B, C, WatchedJudge, World
from tests.test_judge_calibrate_decided_and_protected import saved
from tests.test_judge_calibrate_max_tries import assert_final
from tests.test_judge_calibrate_order_and_others import eight_answers, verdict_lines
from tests.test_judge_calibrate_outage import count_beside, down
from tests.test_judge_calibrate_refused_answers import lines, lines_for, runs_until_it_ends
from tests.test_judge_check import runtime_for
from webench import api
from webench.api import CalibrateRequest, CheckOutcome, exit_code_for_check
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement
from webench.scoring.repeat import Repeat
from webench.scoring.run import score_run

Way = Literal["refused in scoring", "refused in gathering", "no evidence", "raised", "returned"]
RAISED_OR_RETURNED: list[Way] = ["raised", "returned"]
TIME_LIMIT_S, HANGS_S = 0.5, 5.0


class TroubledJudge(WatchedJudge):
    """A WatchedJudge that fails as web-evals does at the answers in ``trouble`` (answer text → how, and the error). It
    raises, when a host refuses the answer or its evidence; or it returns a judgement whose scores all failed, when a
    host is down or its reply can't be read. That goes for the evidence too: it has no report then, and an error. Given
    several errors, each score has one of its own."""

    def __init__(self, version: str, log: list[tuple[str, str]], watched: Path) -> None:
        super().__init__(version, log, watched)
        self.trouble: dict[str, tuple[Way, Sequence[str]]] = {}

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> Any:
        evidence = super().gather_evidence(item, tools)
        way, errors = self.trouble.get(item.answer, (None, ()))
        if way == "refused in gathering":
            raise FakeJudgeNotConfigured(errors[0])
        return evidence.model_copy(update={"report": None, "error": errors[0]}) if way == "no evidence" else evidence

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        judgement = super().score(item, evidence)
        way, errors = self.trouble.get(item.answer, (None, ()))
        if way is None:
            return judgement
        if way == "refused in scoring":
            raise FakeJudgeNotConfigured(errors[0])
        if way == "raised":
            raise RuntimeError(errors[0])
        failed = down(errors[0])
        for name, error in zip(list(failed)[:5], errors, strict=False):
            failed[name] = replace(failed[name], error=error)
        return replace(judgement, dimensions=failed, scored=0)


class TroubledWorld(World):
    """30 pairs, so 60 answers for each version, judged 20 at a time: the first version's 20, the next one's, and so on.
    Every candidate is 10 points better when no score is missing."""

    def __init__(self, tmp_path: Path, versions: Sequence[str] = (A, B), **rule: Any) -> None:
        super().__init__(tmp_path, versions, **rule)
        self.troubled = {v: TroubledJudge(v, self.log, self.folder / "plan.json") for v in versions}
        self.judges = dict(self.troubled)
        self.kind("number", 30, 20, *[30] * (len(versions) - 1))

    def go_wrong(self, version: str, case: int, way: Way, *errors: str) -> None:
        self.troubled[version].trouble[self.cases[case]["answer"]] = way, errors

    def recover(self) -> None:
        for judge in self.troubled.values():
            judge.trouble.clear()

    def judged(self) -> dict[str, int]:
        return {version: len(judge.scored) for version, judge in self.judges.items()}

    def saved_error(self, version: str, case: int) -> str:
        """The error in the version's last line for the answer."""
        return str(lines_for(self, version, self.cases[case]["id"])[-1]["error"])


def assert_stopped_for(out: CheckOutcome, errors: Sequence[str], third_in_a_row: bool = True) -> None:
    """The reason holds one of the errors as it was, and beside it the count; an unfinished run exits with 1."""
    assert out.stopped
    quoted = [error for error in errors if error in out.stopped]
    assert quoted, out.stopped
    assert not third_in_a_row or count_beside(quoted[0], out.stopped)
    assert out.result and out.result.startswith("not finished")
    assert exit_code_for_check(out) == 1


def assert_not_stopped(w: World, out: CheckOutcome, failed: dict[str, int]) -> None:
    """Every version judged all it had to; ``failed`` counts the answers each one failed at."""
    assert out.stopped is None
    assert [sorted(set(judge.scored)) for judge in w.judges.values()] == [w.answers()] * len(w.judges)
    assert saved(out)["failed_a_try"] == failed


# --- a refused evidence key is ours -----------------------------------------------------------------------------------

REFUSED_KEY = {
    "Nimble": 'Nimble rejected the request (401): {"status":"error","code":"AUTH_01"}',
    "an empty body": "Exa rejected the request (401): ",
    "a page": "Parallel rejected the request (401): <html>",
    "a body of several lines": "Parallel rejected the request (401): <html>\r\n<head><title>Error</title></head>\r\n",
    "a body cut off": 'Nimble rejected the request (401): {"status":"err',
    "a body with another status": 'Exa rejected the request (401): {"status":403,"message":"flagged by moderation"}',
}


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("way", ["refused in scoring", "refused in gathering"])
@pytest.mark.parametrize("error", REFUSED_KEY.values(), ids=REFUSED_KEY)
def test_a_refused_evidence_key_uses_up_no_try_and_the_comparison_finishes_once_it_works(
    tmp_path: Path, error: str, way: Way, workers: int
) -> None:
    w = TroubledWorld(tmp_path, max_tries=1)
    for version in (A, B):
        for case in range(60):
            w.go_wrong(version, case, way, error)
    for _ in range(2):
        out = w.run(workers=workers)
        assert error.strip() in w.saved_error(A, 0)
        assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 0}
        assert exit_code_for_check(out) == 1
    w.recover()
    out = w.run(workers=workers)
    assert (out.stopped, exit_code_for_check(out), saved(out)["missing"]) == (None, 0, {A: 0, B: 0})
    assert w.choice()["chosen"] == B


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("way", ["refused in scoring", "refused in gathering"])
@pytest.mark.parametrize("version", [A, B], ids=["reference", "candidate"])
def test_a_key_refused_at_one_answer_more_often_than_max_tries_leaves_that_answer_its_tries(
    tmp_path: Path, version: str, way: Way, workers: int
) -> None:
    w = TroubledWorld(tmp_path, max_tries=3)
    w.go_wrong(version, 3, way, REFUSED_KEY["Nimble"])
    for n in range(1, 5):
        out = w.run(workers=workers)
        assert len([line for line in lines(w, version) if line["status"] == "error"]) == n
        assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 0}
    w.recover()
    out = w.run(workers=workers)
    assert (exit_code_for_check(out), saved(out)["missing"], w.choice()["chosen"]) == (0, {A: 0, B: 0}, B)


REFUSED_PAGE = 'Nimble refused this request (403): {"status":"error"}'
SECTION_401, PLAN_401K = ("the reply isn't JSON: 'Section 14 (401) applies'", "the reply isn't JSON: 'a 401(k) plan'")


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize(
    ("error", "way"),
    [
        (REFUSED_PAGE, "refused in scoring"),
        (REFUSED_PAGE, "refused in gathering"),
        (REFUSED_PAGE, "no evidence"),
        (SECTION_401, "returned"),
        (SECTION_401, "no evidence"),
        (PLAN_401K, "returned"),
        (PLAN_401K, "no evidence"),
    ],
)
def test_a_refused_page_or_a_reply_that_mentions_401_still_uses_up_a_try(
    tmp_path: Path, error: str, way: Way, workers: int
) -> None:
    w = TroubledWorld(tmp_path, max_tries=1)
    w.go_wrong(B, 3, way, error)
    out = runs_until_it_ends(w, at_most=2, workers=workers)[-1]  # the first may stop at a refusal
    assert_final(w, out, B)
    assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 1}
    assert error in w.saved_error(B, 3)


# --- one outage is one error ------------------------------------------------------------------------------------------

# How a host words one error, and what it makes up for each of three requests.
MADE_UP: dict[str, tuple[str, tuple[str, str, str]]] = {
    "a request id": (
        'Valar HTTP 503: {"error":"overloaded","request_id":"<it>"}',
        ("req_011CabC4fQz9", "req_011CacTm7RwX", "req_9KpLz2VbNq4d"),
    ),
    "a message id": (
        "Valar HTTP 503: overloaded (<it>), try again later",
        ("msg_01Hq2LmX9pRt", "msg_01Jw8NcB4sKe", "msg_7TzGd5YhQ3vM"),
    ),
    "a UUID": (
        "Exa HTTP 503: no capacity for request <it>.",
        (
            "0b8f7c1e-52d4-4f0a-9c1b-6a7e8d9f0a1b",
            "f3d2a9b4-0c6e-4b57-8a21-d94e7f10c3b8",
            "7e41c0d9-b8f3-4d6a-b5e2-01a9f8c7d635",
        ),
    ),
    "a hexadecimal id": (
        "Valar HTTP 503: the host is overloaded, trace=<it>",
        ("8f3a2b1c9d4e5f60", "c07e91d4a6b2f853", "1b9d4f7a3c60e82d"),
    ),
    "a longer hexadecimal id": (
        "Valar HTTP 503: the host is overloaded [<it>]",
        ("4bf92f3577b34da6a3ce929d0e0e4736", "a81c5de09f7243b6d2e7f4901b3c6a58", "0d6e3b9a72f1c845e0b7d94a16f8c325"),
    ),
    "a time": (
        'Valar HTTP 503: {"error":"overloaded","at":"<it>"}',
        ("2026-12-28T10:15:02Z", "2026-12-28T10:15:09Z", "2026-12-29T00:00:31Z"),
    ),
    "a time with a space": (
        "Valar HTTP 503: [<it>] the host is overloaded",
        ("2026-12-28 10:15:02.123", "2026-12-28 10:15:02.870", "2026-12-28 10:16:44.005"),
    ),
    "a date": ("Valar HTTP 503: no capacity left on <it>", ("2026-12-28", "2026-12-29", "2027-01-03")),
    "a time of day": ("Valar HTTP 503: overloaded since <it>", ("10:15:02", "10:15:09", "23:07:44")),
    "a time and an id": (
        'Valar HTTP 503: {"error":"overloaded","at":<it>"}',
        (
            '"2026-12-28T10:15:02Z","request_id":"req_011CabC4fQz9',
            '"2026-12-28T10:15:09Z","request_id":"req_011CacTm7RwX',
            '"2026-12-29T00:00:31Z","request_id":"req_9KpLz2VbNq4d',
        ),
    ),
}


def one_outage(kind: str) -> list[str]:
    """Three texts of one error, each with an id or a time of its own."""
    words, made_up = MADE_UP[kind]
    return [words.replace("<it>", it) for it in made_up]


def overloaded(n: int) -> str:
    return f'Valar HTTP 503: {{"error":"overloaded","request_id":"req_0{n:02}CabC4fQz9"}}'


@pytest.mark.parametrize("way", RAISED_OR_RETURNED)
@pytest.mark.parametrize("kind", MADE_UP)
def test_three_errors_in_a_row_that_differ_only_in_what_a_host_makes_up_stop_the_run(
    tmp_path: Path, kind: str, way: Way
) -> None:
    errors = one_outage(kind)
    assert len(set(errors)) == 3
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(errors):
        w.go_wrong(A, case, way, error)
    out = w.run(workers=1)
    assert w.judged() == {A: 3, B: 0}
    assert_stopped_for(out, errors)
    assert [error in w.saved_error(A, case) for case, error in enumerate(errors)] == [True] * 3
    assert saved(out)["failed_a_try"] == {A: 3, B: 0}


@pytest.mark.parametrize("workers", [1, 8])
def test_an_outage_stops_the_run_when_every_score_of_every_answer_has_an_id_of_its_own(
    tmp_path: Path, workers: int
) -> None:
    w = TroubledWorld(tmp_path)
    errors = {case: [overloaded(10 * case + score) for score in range(5)] for case in range(20)}
    assert len({error for own in errors.values() for error in own}) == 100
    for case, own in errors.items():
        w.go_wrong(A, case, "returned", *own)
    out = w.run(workers=workers)
    # One worker: exactly three. Eight finish what is under way, never more than one version's turn of 20.
    assert 3 <= w.judged()[A] <= (3 if workers == 1 else 20)
    assert w.judged()[B] == 0
    assert_stopped_for(out, [error for own in errors.values() for error in own], third_in_a_row=workers == 1)
    failed = [line for line in lines(w, A) if line["status"] == "error"]
    assert len(failed) >= 3
    for line in failed:
        (case,) = [case for case in errors if w.cases[case]["id"] == line["response_id"]]
        assert [error for error in errors[case] if error in line["error"]]


OTHER = 'Valar HTTP 500: {"error":"overloaded","request_id":"req_0XYCabC4fQz9"}'


@pytest.mark.parametrize("way", RAISED_OR_RETURNED)
@pytest.mark.parametrize(
    ("steps", "stops"),
    [("xxyxx", False), ("xxyxxx", True), ("xxoxx", False), ("xxoxxx", True), ("xyxyx", False), ("yxxx", True)],
)
def test_another_status_or_an_answer_that_is_judged_starts_the_count_of_an_outage_again(
    tmp_path: Path, steps: str, stops: bool, way: Way
) -> None:
    """x: one outage, each time with an id of its own. y: another status. o: judged."""
    w = TroubledWorld(tmp_path)
    for case, step in enumerate(steps):
        if step != "o":
            w.go_wrong(B, case, way, overloaded(case) if step == "x" else OTHER)
    out = w.run(workers=1)
    failed = {A: 0, B: len(steps) - steps.count("o")}
    if not stops:
        assert_not_stopped(w, out, failed)
        return
    assert w.judged() == {A: 20, B: len(steps)}
    assert_stopped_for(out, [overloaded(case) for case in range(len(steps) - 3, len(steps))])
    assert saved(out)["failed_a_try"] == failed


DIFFERENT: dict[str, tuple[str, str, str]] = {
    "another status": (
        'Valar HTTP 503: {"error":"overloaded","request_id":"req_011CabC4fQz9"}',
        'Valar HTTP 500: {"error":"overloaded","request_id":"req_011CacTm7RwX"}',
        'Valar HTTP 503: {"error":"overloaded","request_id":"req_9KpLz2VbNq4d"}',
    ),
    "other words": (
        "Valar HTTP 503: overloaded at 2026-12-28T10:15:02Z",
        "Valar HTTP 503: bad gateway at 2026-12-28T10:15:09Z",
        "Valar HTTP 503: overloaded at 2026-12-28T10:15:31Z",
    ),
    "another type of error": (
        'Valar HTTP 503: {"type":"overloaded_error"}',
        'Valar HTTP 503: {"type":"unavailable_error"}',
        'Valar HTTP 503: {"type":"overloaded_error"}',
    ),
    "another model": (
        "the model judge-a-2 does not exist",
        "the model judge-b-2 does not exist",
        "the model judge-a-2 does not exist",
    ),
    "another version of a model": (
        "the model judge-a-2 does not exist",
        "the model judge-a-3 does not exist",
        "the model judge-a-2 does not exist",
    ),
    "another size": (
        "prompt is too long: 213455 tokens > 200000 maximum",
        "prompt is too long: 220113 tokens > 200000 maximum",
        "prompt is too long: 260007 tokens > 200000 maximum",
    ),
    "another size in bytes": (
        "the request is too large: 41943040 bytes > 33554432 maximum",
        "the request is too large: 50331648 bytes > 33554432 maximum",
        "the request is too large: 134217728 bytes > 33554432 maximum",
    ),
}


@pytest.mark.parametrize("way", RAISED_OR_RETURNED)
@pytest.mark.parametrize("kind", DIFFERENT)
def test_errors_in_a_row_that_differ_in_status_words_model_or_size_are_no_outage(
    tmp_path: Path, kind: str, way: Way
) -> None:
    w = TroubledWorld(tmp_path)
    for case, error in enumerate(DIFFERENT[kind]):
        w.go_wrong(A, case, way, error)
    assert_not_stopped(w, w.run(workers=1), failed={A: 3, B: 0})
    assert [error in w.saved_error(A, case) for case, error in enumerate(DIFFERENT[kind])] == [True] * 3


def test_three_answers_a_host_refuses_as_too_long_are_no_outage_though_each_has_an_id_of_its_own(
    tmp_path: Path,
) -> None:
    w = TroubledWorld(tmp_path)
    for case, (tokens, request) in enumerate(((213455, "C4fQz9"), (220113, "Tm7RwX"), (260007, "Vb2Nq4"))):
        said = f'"message":"prompt is too long: {tokens} tokens > 200000 maximum"'
        error = f'Valar HTTP 400: {{"type":"invalid_request_error",{said},"request_id":"req_011Cab{request}"}}'
        w.go_wrong(A, case, "refused in scoring", error)
    assert_not_stopped(w, w.run(workers=1), failed={A: 3, B: 0})


# --- three in a row are three answers, over the whole calibration -----------------------------------------------------

ONE_TEXT = ["Valar HTTP 503: the host is overloaded"] * 9
OWN_IDS = [overloaded(n) for n in range(9)]


@pytest.mark.parametrize("errors", [ONE_TEXT, OWN_IDS], ids=["one text", "own ids"])
@pytest.mark.parametrize(
    ("failing", "judged"),
    [
        ([(B, 18), (B, 19), (A, 20)], {A: 21, B: 20}),
        ([(A, 18), (A, 19), (B, 0)], {A: 20, B: 1}),
        ([(A, 19), (B, 0), (B, 1)], {A: 20, B: 2}),
    ],
    ids=["over two batches", "over two versions", "two of the second version"],
)
def test_the_three_in_a_row_are_counted_over_batches_and_versions(
    tmp_path: Path, failing: list[tuple[str, int]], judged: dict[str, int], errors: list[str]
) -> None:
    w = TroubledWorld(tmp_path)
    for (version, case), error in zip(failing, errors, strict=False):
        w.go_wrong(version, case, "returned", error)
    out = w.run(workers=1)
    assert w.judged() == judged
    assert_stopped_for(out, errors)


@pytest.mark.parametrize("errors", [ONE_TEXT, OWN_IDS], ids=["one text", "own ids"])
@pytest.mark.parametrize(
    "failing",
    [[(B, 18), (B, 19), (A, 21)], [(B, 18), (B, 19), (B, 20)]],
    ids=["one judged answer between them", "the other version's turn between them"],
)
def test_an_answer_judged_by_any_version_in_the_next_batch_starts_the_count_again(
    tmp_path: Path, failing: list[tuple[str, int]], errors: list[str]
) -> None:
    w = TroubledWorld(tmp_path)
    for (version, case), error in zip(failing, errors, strict=False):
        w.go_wrong(version, case, "returned", error)
    out = w.run(workers=1)
    assert_not_stopped(w, out, failed={v: [version for version, _ in failing].count(v) for v in (A, B)})


@pytest.mark.parametrize("errors", [ONE_TEXT, OWN_IDS], ids=["one text", "own ids"])
@pytest.mark.parametrize(
    ("failing", "stops"),
    [
        ([(A, 5), (B, 5), (C, 5)], False),
        ([(A, 5), (A, 15), (B, 5), (B, 15), (C, 5), (C, 15)], False),
        ([(A, 5), (B, 15), (C, 10)], True),
    ],
    ids=["one answer", "two answers", "three answers"],
)
def test_one_or_two_answers_that_every_version_fails_at_do_not_stop_the_run_and_three_do(
    tmp_path: Path, failing: list[tuple[str, int]], stops: bool, errors: list[str]
) -> None:
    w = TroubledWorld(tmp_path, (A, B, C))
    for (version, case), error in zip(failing, errors, strict=False):
        w.go_wrong(version, case, "returned", error)
    failed = {v: [version for version, _ in failing].count(v) for v in (A, B, C)}
    assert_not_stopped(w, w.run(workers=1), failed)  # no two of them in a row, yet

    w.log.clear()
    out = w.run(workers=1)  # judges only these: one failure after another
    assert w.log == [(version, w.cases[case]["answer"]) for version, case in failing]
    if stops:
        assert_stopped_for(out, errors)
    else:
        assert_not_stopped(w, out, failed)


# --- timeouts ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def short_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every command's time limit for one answer, much shorter than an answer that hangs."""
    defaults = score_run.__kwdefaults__
    assert defaults is not None
    monkeypatch.setitem(defaults, "item_timeout_s", TIME_LIMIT_S)


@pytest.mark.usefixtures("short_time_limit")
@pytest.mark.parametrize("workers", [1, 8])
def test_three_answers_in_a_row_that_run_into_the_time_limit_stop_a_calibration(tmp_path: Path, workers: int) -> None:
    w = TroubledWorld(tmp_path)
    w.judges[A].sleeps = {case["answer"]: HANGS_S for case in w.cases[: 3 if workers == 1 else 20]}
    out = w.run(workers=workers)
    assert 3 <= w.judged()[A] <= (3 if workers == 1 else 20)
    assert w.judged()[B] == 0
    assert_stopped_for(out, ["timeout"], third_in_a_row=workers == 1)
    assert saved(out)["failed_a_try"] == {A: len(lines(w, A)), B: 0}


@pytest.mark.usefixtures("short_time_limit")
def test_judge_goes_on_through_timeouts_in_a_row_and_judges_the_answers_after_them(tmp_path: Path) -> None:
    folder = eight_answers(tmp_path, judged=False)
    judge = FakeJudge()
    judge.sleeps = {f"Depot p{i} shipped 1,250 crates.": HANGS_S for i in range(4)}
    out = api.judge(folder.root, {}, runtime=runtime_for(judge), workers=1)
    assert (out.scored, out.unscored) == (4, 4)
    rows = verdict_lines(folder)
    assert [(row["response_id"], row["status"]) for row in rows] == [
        *[(f"r-p{i}", "error") for i in range(4)],
        *[(f"r-p{i}", "ok") for i in range(4, 8)],
    ]


# --- the first error --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("way", RAISED_OR_RETURNED)
def test_the_first_error_of_an_undecided_calibration_holds_no_key(tmp_path: Path, way: Way) -> None:
    keys = {"VALAR_API_KEY": "valar-" + "k" * 16, "NIMBLE_API_KEY": "nimble-" + "k" * 16}
    w = TroubledWorld(tmp_path)
    w.go_wrong(B, 7, way, f"Valar HTTP 503: no capacity for {keys['VALAR_API_KEY']} and {keys['NIMBLE_API_KEY']}")
    w.write()
    out = api.judge_check(w.root, CalibrateRequest(config=w.config_path), keys, runtime=w.runtime())
    assert out.stopped is None
    assert out.first_error and "Valar HTTP 503: no capacity for " in out.first_error
    assert [name for name, key in keys.items() if key in out.first_error] == []


@pytest.mark.parametrize(
    ("failing", "way", "error", "max_usd", "reason"),
    [
        ([5, 6, 7], "returned", ONE_TEXT[0], None, ONE_TEXT[0]),
        ([5], "refused in scoring", "HTTP 403: Forbidden", None, "HTTP 403: Forbidden"),
        ([], "returned", "", 6.0, "$6.00"),
    ],
    ids=["an outage", "a refusal", "the cap"],
)
def test_a_calibration_that_stopped_early_shows_no_first_error(
    tmp_path: Path, failing: list[int], way: Way, error: str, max_usd: float | None, reason: str
) -> None:
    w = TroubledWorld(tmp_path)
    w.go_wrong(A, 0, "raised", "the judge model gave up")  # an error it could show
    for case in failing:
        w.go_wrong(A, case, way, error)
    out = w.run(max_usd=max_usd, workers=1)
    assert out.stopped and reason in out.stopped
    assert "the judge model gave up" in w.saved_error(A, 0)
    assert out.result and out.result.startswith("not finished")
    assert out.first_error is None


# --- webench judge and its repeat pass --------------------------------------------------------------------------------


class FirstThreeFail(FakeJudge):
    """Raises an error of its own for each of the first three answers it is sent, whichever they are."""

    def __init__(self, errors: Sequence[str]) -> None:
        super().__init__()
        self.errors = errors

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        judgement = super().score(item, evidence)
        if len(self.scored) <= 3:
            raise RuntimeError(self.errors[len(self.scored) - 1])
        return judgement


@pytest.mark.parametrize("repeat", [None, Repeat(size=8, seed=0)], ids=["judge", "repeat pass"])
@pytest.mark.parametrize("kind", ["one text", *MADE_UP])
def test_judge_and_its_repeat_pass_stop_at_three_equal_texts_and_not_at_three_with_ids_of_their_own(
    tmp_path: Path, kind: str, repeat: Repeat | None
) -> None:
    errors = ONE_TEXT if kind == "one text" else one_outage(kind)
    folder = eight_answers(tmp_path, judged=repeat is not None)
    before = len(verdict_lines(folder))
    judge = FirstThreeFail(errors)
    out = api.judge(folder.root, {}, runtime=runtime_for(judge), workers=1, repeat=repeat)
    statuses = [row["status"] for row in verdict_lines(folder)][before:]
    if kind == "one text":
        assert (len(judge.scored), out.scored, out.unscored, statuses) == (3, 0, 8, ["error"] * 3)
        assert out.first_error and errors[0] in out.first_error and count_beside(errors[0], out.first_error)
    else:
        assert (len(judge.scored), out.scored, out.unscored) == (8, 5, 3)
        assert statuses == ["error"] * 3 + ["ok"] * 5
