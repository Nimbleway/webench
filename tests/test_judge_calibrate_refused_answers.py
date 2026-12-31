"""`webench judge-check calibrate`: an answer a model host refuses gets a saved line, so it uses up its tries and can't
keep a version from the other answers; and an answer nobody is left to fact-check is refused before any call. Offline:
one fake judge per version, or the real judge behind a fake HTTP client, and invented answers."""

import io
import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest
import requests

from tests.fixtures import FakeClock
from tests.judge_fakes import FakeJudgeNotConfigured
from tests.test_judge_calibrate import A, B, WatchedJudge, World, tree
from tests.test_judge_calibrate_decided_and_protected import saved
from tests.test_judge_calibrate_max_tries import assert_final
from tests.test_judge_calibrate_messages import no_network
from tests.test_judge_calibrate_no_dead_end import KEYS, MADE, SHIPPED, ship
from tests.test_judge_calibrate_planted_and_cli import PlantedWorld
from webench import api
from webench.api import CalibrateRequest, CheckOutcome, Runtime, exit_code_for_check
from webench.errors import InvalidCalibration
from webench.scoring.judge_shapes import JudgeInput, Judgement

FORBIDDEN, BAD_KEY, NO_CREDIT = "HTTP 403: Forbidden", "HTTP 401: Unauthorized", "HTTP 402 payment required"


class HostJudge(WatchedJudge):
    """A WatchedJudge whose host can also refuse an answer while its evidence is gathered (``no_facts``), and refuse
    several at the same moment: none is refused before ``together`` of them were sent."""

    def __init__(self, version: str, log: list[tuple[str, str]], watched: Path) -> None:
        super().__init__(version, log, watched)
        self.no_facts: dict[str, str] = {}  # answer text → JudgeNotConfigured raised by gather_evidence()
        self.together: threading.Barrier | None = None

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> Any:
        evidence = super().gather_evidence(item, tools)
        if item.answer in self.no_facts:
            self.wait_for_the_others()
            raise FakeJudgeNotConfigured(self.no_facts[item.answer])
        return evidence

    def score(self, item: JudgeInput, evidence: Any) -> Judgement:
        if item.answer in self.fatal:
            self.wait_for_the_others()
        return super().score(item, evidence)

    def wait_for_the_others(self) -> None:
        if self.together is not None:
            self.together.wait(timeout=30)


class HostWorld(World):
    """30 pairs, so 60 answers for each of the two versions. The candidate is 10 points better when none is missing."""

    def __init__(self, tmp_path: Path, **rule: Any) -> None:
        super().__init__(tmp_path, **rule)
        self.hosts = {version: HostJudge(version, self.log, self.folder / "plan.json") for version in self.judges}
        self.judges = dict(self.hosts)
        self.kind("number", 30, 20, 30)

    def refuse(self, version: str, case_id: str, text: str, place: str = "scoring") -> None:
        host = self.hosts[version]
        (host.fatal if place == "scoring" else host.no_facts)[f"answer {case_id}"] = text


def lines(w: World, version: str) -> list[dict[str, Any]]:
    """The version's saved verdict lines, in order."""
    path = w.folder / "verdicts" / f"{version}@1.0.0.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def lines_for(w: World, version: str, case_id: str) -> list[dict[str, Any]]:
    return [line for line in lines(w, version) if line["response_id"] == case_id]


def ids(w: World, version: str, status: str) -> list[str]:
    return sorted(line["response_id"] for line in lines(w, version) if line["status"] == status)


def runs_until_it_ends(w: World, at_most: int, workers: int) -> list[CheckOutcome]:
    """The same command again and again, until it says there is nothing more to do."""
    outs: list[CheckOutcome] = []
    while not outs or exit_code_for_check(outs[-1]) != 0:
        assert len(outs) < at_most, f"not ended after {at_most} runs: {outs[-1].result}"
        outs.append(w.run(workers=workers))
    return outs


# --- a refusal is saved -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("version", [A, B], ids=["reference", "candidate"])
@pytest.mark.parametrize("place", ["scoring", "gathering"])
@pytest.mark.parametrize(
    ("text", "used"),
    [
        (FORBIDDEN, 1),
        ("Valar HTTP 403: your input was flagged by moderation", 1),
        ("HTTP 404: the model x does not exist", 1),
        (BAD_KEY, 0),
        (NO_CREDIT, 0),
    ],
)
def test_a_refused_answer_gets_one_error_line_with_the_refusal_and_the_run_stops_for_it(
    tmp_path: Path, text: str, used: int, place: str, version: str
) -> None:
    w = HostWorld(tmp_path)
    w.refuse(version, "number-7-copy", text, place)
    out = w.run(workers=1)
    assert (out.stopped, exit_code_for_check(out)) == (text, 1)
    assert out.result and out.result.startswith("not finished")
    assert {v: ids(w, v, "error") for v in (A, B)} == {A: [], B: [], version: ["number-7-copy"]}
    (line,) = lines_for(w, version, "number-7-copy")
    assert text in line["error"]
    assert [score for score in line["dims"].values() if score is not None] == []
    assert out.done == len(ids(w, A, "ok")) + len(ids(w, B, "ok"))
    assert saved(out)["failed_a_try"] == {A: 0, B: 0, version: used}
    assert saved(out)["out_of_tries"] == {A: 0, B: 0}


@pytest.mark.parametrize("place", ["scoring", "gathering"])
def test_answers_refused_at_the_same_moment_by_several_workers_each_get_one_line(tmp_path: Path, place: str) -> None:
    w = HostWorld(tmp_path)
    refused = [case["id"] for case in w.cases[:4]]  # with 8 workers, all four are under way together
    texts = {case_id: f"HTTP 403: {case_id} was flagged by moderation." for case_id in refused}
    for case_id, text in texts.items():
        w.refuse(A, case_id, text, place)
    w.hosts[A].together = threading.Barrier(len(refused))
    out = w.run(workers=8)
    assert out.stopped in texts.values()
    errors = {case_id: [line["error"] for line in lines_for(w, A, case_id)] for case_id in refused}
    assert {case_id: len(said) for case_id, said in errors.items()} == dict.fromkeys(refused, 1)
    assert [case_id for case_id, said in errors.items() if texts[case_id] not in said[0]] == []
    assert saved(out)["failed_a_try"] == {A: 4, B: 0}


# --- every other answer is reached ------------------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("place", ["scoring", "gathering"])
@pytest.mark.parametrize("version", [A, B], ids=["reference", "candidate"])
@pytest.mark.parametrize("max_missing", [0.0, 0.02], ids=["none may be missing", "one may be missing"])
def test_an_answer_refused_every_time_is_left_alone_after_three_and_all_the_others_are_judged(
    tmp_path: Path, max_missing: float, version: str, place: str, workers: int
) -> None:
    w = HostWorld(tmp_path, max_missing=max_missing)
    w.refuse(version, "number-1-copy", FORBIDDEN, place)  # the fourth answer of 60
    # Three tries, one per run that stops, and at most one run for what the last refusal left.
    outs = runs_until_it_ends(w, at_most=4, workers=workers)
    assert [out.stopped for out in outs] == [FORBIDDEN] * (len(outs) - 1) + [None]

    others = sorted(case["id"] for case in w.cases if case["id"] != "number-1-copy")
    assert len(others) == 59
    assert [v for v in (A, B) if [i for i in ids(w, v, "ok") if i != "number-1-copy"] != others] == []
    assert "number-1-copy" not in ids(w, version, "ok")
    refusals = len(ids(w, version, "error"))
    if max_missing:
        assert 1 <= refusals <= 3
        assert (saved(outs[-1])["missing"], w.choice()["chosen"]) == ({A: 0, B: 0, version: 1}, B)
    else:
        assert refusals == 3
        assert_final(w, outs[-1], version)
        assert saved(outs[-1])["out_of_tries"] == {A: 0, B: 0, version: 1}

    w.forget_calls()
    assert w.plan().judge_calls == 0
    again = w.run(workers=workers)
    assert (w.calls(), again.result) == ([], outs[-1].result)


@pytest.mark.parametrize("workers", [1, 8])
@pytest.mark.parametrize("refused", ["one answer", "every answer"])
@pytest.mark.parametrize("text", [BAD_KEY, NO_CREDIT])
def test_refusals_of_our_key_never_use_up_a_try_and_the_comparison_finishes_once_it_works(
    tmp_path: Path, text: str, refused: str, workers: int
) -> None:
    w = HostWorld(tmp_path, max_tries=1)
    if refused == "one answer":
        w.refuse(B, "number-1-copy", text)
    else:
        for host in w.hosts.values():
            host.fatal = dict.fromkeys(w.answers(), text)
    for n in range(1, 6):
        out = w.run(workers=workers)
        assert (out.stopped, exit_code_for_check(out)) == (text, 1)
        assert out.result and "final" not in out.result
        assert saved(out)["failed_a_try"] == saved(out)["out_of_tries"] == {A: 0, B: 0}
        if refused == "one answer":
            assert ids(w, B, "error") == ["number-1-copy"] * n
        else:
            assert len(ids(w, A, "error")) >= n
    for host in w.hosts.values():
        host.fatal = {}
    out = w.run(workers=workers)
    assert (out.stopped, exit_code_for_check(out), saved(out)["missing"]) == (None, 0, {A: 0, B: 0})
    assert w.choice()["chosen"] == B


# --- nobody left to check the facts -----------------------------------------------------------------------------------


def assert_nobody_can_check(w: World, case_id: str, vendor: str) -> None:
    """The dry run and the run both say whose answer it is and which version can't have it checked, and do nothing."""
    w.write()
    before = tree(w.root)
    for start in (w.plan, w.run):
        with pytest.raises(InvalidCalibration) as caught:
            start()
        message = str(caught.value).replace(str(w.root.parent), "")
        said = [re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", message) for name in (A, case_id, vendor)]
        assert None not in said, message
        assert w.calls() == [] and tree(w.root) == before


@pytest.mark.parametrize(
    ("vendor", "reference", "candidate"),
    [
        ("exa", ["exa"], ["exa"]),
        ("parallel", ["parallel"], ["parallel"]),
        ("exa", ["exa"], ["nimble", "exa"]),  # the reference picks who checks, for every version
    ],
    ids=["exa alone", "parallel alone", "only the candidate has a second one"],
)
def test_an_answer_by_the_only_search_provider_of_the_reference_is_refused_by_name(
    tmp_path: Path, vendor: str, reference: list[str], candidate: list[str]
) -> None:
    w = HostWorld(tmp_path)
    w.case("number-7-copy")["vendor"] = vendor
    w.judges[A].providers, w.judges[B].providers = reference, candidate
    assert_nobody_can_check(w, "number-7-copy", vendor)


def test_a_planted_answer_by_the_only_search_provider_of_the_reference_is_refused_by_name(tmp_path: Path) -> None:
    w = PlantedWorld(tmp_path, good=20)  # every answer is by exa
    for judge in w.judges.values():
        judge.providers = ["exa"]
    w.write()
    before = tree(tmp_path)
    for start in (w.plan, w.run):
        with pytest.raises(InvalidCalibration) as caught:
            start()
        message = str(caught.value).replace(str(tmp_path), "")
        assert re.search(r"\bjudge-a\b", message) and re.search(r"\bexa\b", message), message
        assert re.search(r"\br-good-\d+", message), message
        assert w.calls() == [] and tree(tmp_path) == before


@pytest.mark.parametrize("providers", [["exa", "nimble"], ["nimble", "exa"], ["nimble"]], ids=",".join)
def test_an_answer_that_another_search_provider_can_check_is_accepted(tmp_path: Path, providers: list[str]) -> None:
    w = HostWorld(tmp_path)
    w.case("number-7-copy")["vendor"] = "exa"
    for judge in w.judges.values():
        judge.providers = providers
    assert w.plan().judge_calls == 120
    out = w.run()
    assert (exit_code_for_check(out), w.choice()["chosen"]) == (0, B)
    assert [dict(judge.gathered)["answer number-7-copy"] for judge in w.judges.values()] == ["nimble", "nimble"]


# --- the real judge ---------------------------------------------------------------------------------------------------

REPLIES: dict[str, Any] = {  # by a field of the reply the judge's request asks for
    "score": {"score": 7, "text": "fine"},
    "requirements": {
        "set_question": False,
        "requirements": [{"id": "r1", "requirement": "the number", "critical": True}],
        "derivation": ["look it up"],
    },
    "checks": {"checks": [{"id": "r1", "status": "covered"}]},
}
FACTS = {"claims": [], "citation_checks": [], "missed_items": [], "hallucinations": [], "summary": "Right."}


def http_response(status: int, body: str) -> requests.Response:
    made = requests.Response()
    made.status_code, made.raw = status, io.BytesIO(body.encode())
    return made


def streamed(value: Any) -> requests.Response:
    """A model's whole answer, as Valar streams it."""
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {"content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": json.dumps(value)}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    return http_response(200, "".join(f"data: {json.dumps(event)}\n\n" for event in events))


class RefusingHost:
    """Valar behind ``requests``: it answers every request but the ones that hold ``refused``, which get ``status``.
    With ``only_scoring`` it still answers those that gather the evidence."""

    def __init__(self, refused: str, status: int, body: str, only_scoring: bool) -> None:
        self.refused, self.status, self.body, self.only_scoring = refused, status, body, only_scoring

    def post(self, session: requests.Session, url: str, *, json: dict[str, Any], **_: Any) -> requests.Response:
        schema = json.get("output_config", {}).get("format", {}).get("schema", {})
        asked = next((name for name in REPLIES if name in schema.get("properties", {})), "facts")
        if self.refused in str(json) and (asked == "score" or not self.only_scoring):
            return http_response(self.status, self.body)
        return streamed(REPLIES.get(asked, FACTS))


@pytest.mark.parametrize("only_scoring", [False, True], ids=["gathering", "scoring"])
@pytest.mark.parametrize(
    ("status", "body", "used"),
    [(403, "your input was flagged by moderation", 1), (401, "invalid x-api-key", 0)],
    ids=["403", "401"],
)
def test_the_real_judges_refusal_is_saved_and_a_403_uses_up_a_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, body: str, used: int, only_scoring: bool
) -> None:
    ship(monkeypatch, tmp_path, lambda data: data["answer_format"].update(max_chars=777))
    for key in KEYS:
        monkeypatch.setenv(key, "placeholder")
    attempts = no_network(monkeypatch)
    host = RefusingHost("answer number-1-copy", status, body, only_scoring)
    monkeypatch.setattr(requests.Session, "post", lambda session, url, **sent: host.post(session, url, **sent))
    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30)
    w.config.update(reference=SHIPPED, candidates=[MADE])
    w.write()

    request = CalibrateRequest(config=w.config_path, workers=1)
    out = api.judge_check(w.root, request, dict.fromkeys(KEYS, "placeholder"), runtime=Runtime(clock=FakeClock()))
    assert attempts == []
    assert out.stopped and f"HTTP {status}: {body}" in out.stopped
    (path,) = (w.folder / "verdicts").glob(f"{SHIPPED}@*.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["response_id"], row["status"]) for row in rows] == [
        ("number-0", "ok"),
        ("number-0-copy", "ok"),
        ("number-1", "ok"),
        ("number-1-copy", "error"),
    ]
    assert f"HTTP {status}: {body}" in rows[-1]["error"]
    assert saved(out)["failed_a_try"] == {SHIPPED: used, MADE: 0}
