"""`webench judge-check calibrate`: a version gets at most ``max_tries`` tries at an answer, and a comparison that no
further try can decide ends there. Offline: one fake judge per version, invented answers."""

import json
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock
from tests.judge_fakes import dims
from tests.test_judge_calibrate import A, B, C, World, tree
from tests.test_judge_calibrate_decided_and_protected import assert_counts_only, fail, saved, says_it_lacks
from tests.test_judge_calibrate_no_dead_end import MADE, SHIPPED, assert_refused, ship, unscored, without
from tests.test_judge_calibrate_planted_and_cli import CliApi, calibrate
from webench import api
from webench.api import CalibrateRequest, CheckOutcome, Runtime, exit_code_for_check
from webench.cli import commands, env
from webench.errors import CalibrationChanged, InvalidCalibration, ScorerNotConfigured

NETWORK = "[Errno 8] nodename nor servname provided, or not known"


def compare(tmp_path: Path, *more: str, rule: dict[str, Any] | None = None) -> World:
    """30 pairs, so 60 answers per version. Every candidate is 10 points better when nothing is missing."""
    w = World(tmp_path, (A, B, *more), **rule or {})
    w.kind("number", 30, 20, 30, *[30] * len(more))
    return w


def report_files(out: CheckOutcome) -> list[bytes]:
    assert out.report_json and out.report_md
    return [out.report_json.read_bytes(), out.report_md.read_bytes()]


def assert_open(w: World, out: CheckOutcome, left: int) -> None:
    """Undecided, and the same command would judge ``left`` answers."""
    assert_counts_only(w, out, "not decided")
    assert out.result and "final" not in out.result
    assert (exit_code_for_check(out), w.plan().judge_calls) == (1, left)


def assert_final(w: World, out: CheckOutcome, *named: str) -> None:
    assert_counts_only(w, out, "final")
    assert out.result and out.result.startswith("not decided")
    assert [version for version in named if version not in out.result] == []
    assert (out.not_done, out.stopped, exit_code_for_check(out)) == (0, None, 0)
    assert w.plan().judge_calls == 0


@pytest.mark.parametrize(("rule", "tries"), [({"max_tries": 1}, 1), ({"max_tries": 2}, 2), ({}, 3)], ids=str)
@pytest.mark.parametrize("lacking", [{A: 0, B: 1}, {A: 1, B: 0}, {A: 1, B: 1}], ids=["candidate", "reference", "both"])
def test_a_version_that_keeps_failing_gets_max_tries_tries_and_the_comparison_ends_final(
    tmp_path: Path, lacking: dict[str, int], rule: dict[str, int], tries: int
) -> None:
    w = compare(tmp_path, rule=rule)
    failing = [version for version, count in lacking.items() if count]
    for n in range(1, tries + 1):
        for version in failing:
            w.judges[version].raises["answer number-7-copy"] = f"{version} gave up, attempt {n}"
        out = w.run()
        if n < tries:
            assert_open(w, out, left=len(failing))
    assert_final(w, out, *failing)
    assert [w.judges[version].scored.count("answer number-7-copy") for version in failing] == [tries] * len(failing)
    report = saved(out)
    assert report["missing"] == report["failed_a_try"] == report["out_of_tries"] == lacking

    kept = report_files(out)
    w.forget_calls()
    for judge in w.judges.values():
        judge.raises.clear()  # one more try would succeed
    again = w.run()
    assert_final(w, again, *failing)
    assert again.result == out.result and w.calls() == [] and report_files(again) == kept


@pytest.mark.parametrize(
    "ways",
    [["lacks"] * 3, ["partly"] * 3, ["fails", "lacks", "partly"]],
    ids=["succeeds without a needed score", "scored partly", "another way each time"],
)
def test_a_verdict_without_a_needed_score_uses_up_a_try_like_a_failure(tmp_path: Path, ways: list[str]) -> None:
    w = compare(tmp_path)
    w.add("wrong", 2.0, 2.0, label="wrong")
    judge, answer = w.judges[B], "answer number-7-copy"
    judge.judgements["answer wrong"] = without(dims(2, 2, 2, 2, 2), "coverage")  # no line needs it: not a try
    scores = {"lacks": without(dims(9, 6, 9, 9, 9), "coverage"), "partly": dims(9, errors=4), "fails": dims(9)}
    for n, way in enumerate(ways, start=1):
        judge.judgements[answer] = scores[way]
        judge.raises = {answer: "the judge model gave up"} if way == "fails" else {}
        out = w.run()
        if n < 3:
            assert_open(w, out, left=1)
        assert saved(out)["failed_a_try"] == {A: 0, B: 1}
    assert_final(w, out, B)
    assert saved(out)["out_of_tries"] == {A: 0, B: 1}
    assert (judge.scored.count(answer), judge.scored.count("answer wrong")) == (3, 1)


@pytest.mark.parametrize(("version", "failed"), [(B, {A: 0, B: 1}), (A, {A: 1, B: 0})], ids=["candidate", "reference"])
def test_a_last_try_that_succeeds_decides_as_if_it_had_never_failed(
    tmp_path: Path, version: str, failed: dict[str, int]
) -> None:
    w = compare(tmp_path / "failed twice")
    for n in (1, 2):
        w.judges[version].raises = {"answer number-7-copy": f"gave up, attempt {n}"}
        assert_open(w, w.run(), left=1)
    w.judges[version].raises = {}
    out = w.run()
    report, smooth = saved(out), compare(tmp_path / "never failed").report()
    assert (out.not_done, out.stopped, exit_code_for_check(out), w.plan().judge_calls) == (0, None, 0, 0)
    assert (report["failed_a_try"], report["out_of_tries"]) == (failed, {A: 0, B: 0})
    assert report["candidates"][B]["lines"]["number"]["questions"] == 30
    for field in ("candidates", "missing", "reason"):
        assert report[field] == smooth[field]
    assert (report["chosen"], w.choice()["chosen"]) == (B, B)


POOL = "judge failed after 5 attempts: HTTPSConnectionPool(host='api.example.com', port=443): "
OURS = [
    f"{POOL}Max retries exceeded (Caused by NameResolutionError(\"Failed to resolve 'api.example.com' ({NETWORK})\"))",
    "[Errno -2] Name or service not known",
    "[Errno -3] Temporary failure in name resolution",
    "[Errno 11001] getaddrinfo failed",
    "[Errno 51] Network is unreachable",
    "[Errno 101] Network is unreachable",
    "[Errno 50] Network is down",
    "[Errno 65] No route to host",
    "HTTP 401: authentication_error",
    "invalid api key",
]
UNCLEAR = [
    "[Errno 61] Connection refused",
    f"{POOL}Max retries exceeded (Caused by NewConnectionError('[Errno 61] Connection refused'))",
    "Connection reset by peer",
    "timeout",
    f"{POOL}Read timed out. (read timeout=120)",
    "HTTP 429",
    "HTTP 503",
    "evidence loop got no web results: all 7 tool calls failed",
    "the model x does not exist",
    "not a JSON object",
]


@pytest.mark.parametrize(
    ("text", "partly", "used"),
    [
        *[pytest.param(text, False, 0, id=f"ours: {text[-40:]}") for text in OURS],
        # Every dimension but one failed on our side: the verdict is saved, scored partly.
        pytest.param("HTTP 402: our account is out of credit", True, 0, id="ours: partly, out of credit"),
        pytest.param("[Errno 50] Network is down", True, 0, id="ours: partly, network"),
        *[pytest.param(text, False, 1, id=f"unclear: {text[-40:]}") for text in UNCLEAR],
    ],
)
def test_only_an_error_that_clearly_names_our_account_key_or_network_uses_up_no_try(
    tmp_path: Path, text: str, partly: bool, used: int
) -> None:
    w = compare(tmp_path)
    judge, answer = w.judges[B], "answer number-29-copy"  # the last one: a run it stops has judged all the others
    complete = judge.judgements[answer]
    if partly:
        scores = dims(9, errors=4).items()
        judge.judgements[answer] = {k: replace(d, error=text) if d.status == "error" else d for k, d in scores}
    else:
        judge.raises[answer] = text
    for n in range(1, 4 if used else 6):
        out = w.run(workers=1)
        final = used == 1 and n == 3
        assert (saved(out)["failed_a_try"], saved(out)["out_of_tries"]) == ({A: 0, B: used}, {A: 0, B: int(final)})
        assert (exit_code_for_check(out), w.plan().judge_calls) == ((0, 0) if final else (1, 1))
    judge.raises.clear()
    judge.judgements[answer] = complete
    out = w.run()
    assert judge.scored.count(answer) == (3 if used else 6)
    if used:
        assert_final(w, out, B)
    else:
        assert (saved(out)["missing"], w.choice()["chosen"]) == ({A: 0, B: 0}, B)


@pytest.mark.parametrize("succeeds", [True, False], ids=["2 out of tries", "3 out of tries"])
def test_an_answer_out_of_tries_rests_and_the_comparison_ends_only_above_max_missing(
    tmp_path: Path, succeeds: bool
) -> None:
    w = compare(tmp_path, rule={"max_missing": 0.04})  # 2 of the 60 answers
    fail(w, B, "number-0-copy", "number-1-copy")
    w.judges[B].raises["answer number-2-copy"] = NETWORK
    w.judges[A].raises["answer number-0-copy"] = NETWORK  # A still judges it when B is out of tries on it
    for left in (4, 4, 2):
        out = w.run()
        assert_open(w, out, left)
    assert (saved(out)["missing"], saved(out)["out_of_tries"]) == ({A: 1, B: 3}, {A: 0, B: 2})

    w.forget_calls()
    for judge in w.judges.values():
        judge.raises.clear()
    if not succeeds:
        fail(w, B, "number-2-copy")
    out = w.run()
    assert (w.judges[A].scored, w.judges[B].scored) == (["answer number-0-copy"], ["answer number-2-copy"])
    if succeeds:
        assert saved(out)["missing"] == saved(out)["out_of_tries"] == {A: 0, B: 2}
        assert (w.choice()["chosen"], w.plan().judge_calls) == (B, 0)
        return
    for _ in range(2):
        assert_open(w, out, left=1)
        out = w.run()
    assert_final(w, out, B)
    assert saved(out)["out_of_tries"] == {A: 0, B: 3}
    assert w.judges[B].scored == ["answer number-2-copy"] * 3


@pytest.mark.parametrize(
    ("lacking", "passes"),
    [
        # each missing copy counts as a fall of 0 where the reference has 20
        ({A: 0, B: 10}, False),
        ({A: 0, B: 3}, True),
        ({A: 10, B: 0}, True),
        ({A: 10, B: 10}, True),  # the same ten: 20 together, but neither version is above 12
    ],
    ids=["candidate sunk", "candidate holds", "reference", "both"],
)
def test_answers_out_of_tries_within_max_missing_leave_it_decided_and_count_against_a_candidate(
    tmp_path: Path, lacking: dict[str, int], passes: bool
) -> None:
    w = compare(tmp_path, rule={"max_missing": 0.2, "max_tries": 2})  # 12 of the 60 answers
    failing = [version for version, count in lacking.items() if count]
    for version in failing:
        fail(w, version, *[f"number-{i}-copy" for i in range(13)])
    assert_open(w, w.run(), left=13 * len(failing))
    for version in failing:
        w.judges[version].raises.clear()
        fail(w, version, *[f"number-{i}-copy" for i in range(lacking[version])])
    out = w.run()
    report = saved(out)
    assert report["missing"] == report["out_of_tries"] == lacking
    assert (out.stopped, w.plan().judge_calls) == (None, 0)
    assert (report["candidates"][B]["passes"], report["chosen"]) == (passes, B if passes else None)
    assert w.choice() == {"chosen": report["chosen"], "reference": A, "reason": out.result}
    assert passes or ("none is better: keep judge-a" in report["reason"] and says_it_lacks(report["reason"], B, 10))


def run_until(w: World, state: str) -> CheckOutcome:
    """After two runs A has failed on one answer, which then came, and B on four: two are out of tries, one came, and
    one has a try left, since its first error was our network's."""
    fail(w, A, "number-0-copy")
    fail(w, B, "number-1-copy", "number-2-copy")
    if state == "unfinished":
        return w.run(max_usd=50, workers=1)
    fail(w, B, "number-3-copy")
    w.judges[B].raises["answer number-4-copy"] = NETWORK
    w.run()
    del w.judges[A].raises["answer number-0-copy"], w.judges[B].raises["answer number-3-copy"]
    fail(w, B, "number-4-copy")
    out = w.run()
    if state == "decided":
        del w.judges[B].raises["answer number-4-copy"]
    return out if state == "undecided" else w.run()


@pytest.mark.parametrize(
    ("state", "max_tries", "result", "missing", "failed", "used_up"),
    [
        ("unfinished", 1, "not finished", None, (1, 2), (1, 2)),  # missing: also what the cap left unjudged
        ("undecided", 2, "not decided", (0, 3), (1, 4), (0, 2)),
        ("decided", 2, "judge-b is chosen", (0, 2), (1, 4), (0, 2)),
        ("final", 2, "not decided", (0, 3), (1, 4), (0, 3)),
    ],
)
def test_the_report_counts_answers_that_failed_a_try_and_that_are_out_of_tries_in_every_state(
    tmp_path: Path, state: str, max_tries: int, result: str, missing: Any, failed: Any, used_up: Any
) -> None:
    w = compare(tmp_path, rule={"max_missing": 0.04, "max_tries": max_tries})  # 2 of the 60 answers
    out = run_until(w, state)
    assert out.report_md and out.result and out.result.startswith(result)
    assert ("final" in out.result) == (state == "final")
    report = saved(out)
    missing = missing or (report["missing"][A], report["missing"][B])
    counts = [report[field] for field in ("missing", "failed_a_try", "out_of_tries")]
    assert counts == [{A: a, B: b} for a, b in (missing, failed, used_up)]
    page = out.report_md.read_text().splitlines()
    assert "| Version | Answers | Missing scores | Failed a try | Out of tries | Verdicts' cost |" in page
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in page if line.startswith("| judge-")]
    assert [row[:5] for row in rows] == [
        [version, "60", *[str(count[i]) for count in (missing, failed, used_up)]] for i, version in enumerate((A, B))
    ]


def test_each_candidate_shows_how_many_scores_only_the_reference_lacks(tmp_path: Path) -> None:
    w = compare(tmp_path, C, rule={"max_missing": 0.1})
    w.add("wrong", 2.0, 2.0, 2.0, label="wrong")
    w.judges[A].judgements["answer wrong"] = without(dims(2, 2, 2, 2, 2), "coverage")  # no line needs it
    w.judges[A].judgements["answer number-0-copy"] = without(dims(9, 7, 9, 9, 9), "coverage")
    fail(w, A, "number-1-copy", "number-2-copy")
    fail(w, B, "number-2-copy", "number-3-copy")
    fail(w, C, "number-1-copy", "number-2-copy", "number-4-copy")
    out = w.run()
    report = saved(out)
    assert report["missing"] == {A: 3, B: 2, C: 3}
    assert {v: c["only_reference_lacks"] for v, c in report["candidates"].items()} == {B: 2, C: 1}
    assert out.report_md
    page = out.report_md.read_text()
    for candidate, count in ((B, 2), (C, 1)):
        section = page.split(f"\n## {candidate}")[1].split("\n## ")[0]
        assert [line for line in section.splitlines() if says_it_lacks(line, A, count)]


@pytest.mark.parametrize(("text", "uses_up"), [("timeout", True), (NETWORK, False)], ids=["uses up tries", "network"])
@pytest.mark.parametrize("version", [B, A], ids=["candidate", "reference"])
def test_an_error_that_stops_every_run_at_the_same_answers_does_not_keep_the_others_from_being_judged(
    tmp_path: Path, version: str, text: str, uses_up: bool
) -> None:
    w = compare(tmp_path)
    stuck, others = [case["answer"] for case in w.cases[:3]], [case["answer"] for case in w.cases[3:]]
    w.judges[version].raises = dict.fromkeys(stuck, text)
    out = w.run(workers=1)
    assert out.stopped and out.result and out.result.startswith("not finished")
    untouched = set(others) - {answer for _, answer in w.log}
    assert len(untouched) >= 40

    w.log.clear()
    assert exit_code_for_check(w.run(workers=1)) == 1
    for judge in w.judges.values():
        assert sorted(answer for answer in judge.scored if answer in others) == sorted(others)
    tried = [answer for _, answer in w.log]
    assert max(tried.index(answer) for answer in untouched) < min(tried.index(answer) for answer in stuck)
    grouped = groupby([row for row in w.log if row[1] in untouched], key=lambda row: row[0])
    turns = [(judge, [answer for _, answer in turn]) for judge, turn in grouped]
    assert len(turns) >= 2 and [judge for judge, _ in turns] == [A, B] * (len(turns) // 2)
    assert [batch for judge, batch in turns if judge == A] == [batch for judge, batch in turns if judge == B]

    w.log.clear()
    out = w.run(workers=1)
    assert w.log == [(version, answer) for answer in stuck]
    if uses_up:
        assert_final(w, out, version)
        return
    out = w.run(workers=1)
    assert out.result and "final" not in out.result
    assert exit_code_for_check(out) == 1 and w.plan().judge_calls > 0
    w.judges[version].raises.clear()
    assert w.report()["missing"] == {A: 0, B: 0} and w.choice()["chosen"] == B


@pytest.mark.parametrize(
    ("stuck", "max_tries", "max_missing", "max_usd", "final"),
    [
        pytest.param(slice(-3, None), 1, 0.0, None, True, id="the last answers, first run"),
        pytest.param(slice(-3, None), 2, 0.0, None, True, id="the last answers, second run"),
        pytest.param(slice(-3, None), 1, 0.05, None, False, id="the last answers, within max_missing"),
        pytest.param(slice(0, 1), 1, 0.0, 30.0, True, id="the first answer, and the cap"),
    ],
)
def test_a_run_stopped_by_its_last_tries_ends_final_or_decided_in_that_run(
    tmp_path: Path, stuck: slice, max_tries: int, max_missing: float, max_usd: float | None, final: bool
) -> None:
    w = compare(tmp_path, rule={"max_tries": max_tries, "max_missing": max_missing})
    answers = [case["answer"] for case in w.cases[stuck]]
    w.judges[B].raises = dict.fromkeys(answers, "timeout")
    for _ in range(max_tries - 1):
        out = w.run(workers=1)
        assert out.stopped and exit_code_for_check(out) == 1
    out = w.run(max_usd=max_usd, workers=1)
    assert saved(out)["out_of_tries"] == {A: 0, B: len(answers)}
    if final:
        assert_final(w, out, B)
        return
    assert (out.stopped, exit_code_for_check(out), w.plan().judge_calls) == (None, 0, 0)
    assert w.choice()["reason"] == out.result and set(saved(out)["candidates"]) == {B}


def test_a_final_comparison_needs_no_key_and_an_undecided_one_does(tmp_path: Path) -> None:
    w = compare(tmp_path, rule={"max_tries": 2})
    fail(w, B, "number-7-copy")
    w.run()
    for judge in w.judges.values():
        judge.not_configured = "set VALAR_API_KEY"
    assert_refused(w, ScorerNotConfigured, "set VALAR_API_KEY")
    for judge in w.judges.values():
        judge.not_configured = None
    out = w.run()
    assert_final(w, out, B)
    kept = report_files(out)
    for judge in w.judges.values():
        judge.not_configured = "set VALAR_API_KEY"
    w.forget_calls()
    again = w.run()
    assert_final(w, again, B)  # and so does its dry run
    assert w.calls() == [] and report_files(again) == kept


@pytest.mark.parametrize(
    ("first", "then", "error"),
    [
        pytest.param(None, {"max_tries": 0}, InvalidCalibration, id="0"),
        pytest.param(None, {"max_tries": -1}, InvalidCalibration, id="-1"),
        pytest.param(None, {"max_tries": 2.5}, InvalidCalibration, id="2.5"),
        pytest.param({"max_tries": 1}, {"max_tries": 2}, CalibrationChanged, id="raised after it ran out"),
        pytest.param({}, {"max_tries": 4}, CalibrationChanged, id="default raised"),
        pytest.param({"max_tries": 3}, {}, None, id="3 is the default"),
    ],
)
# Refusals print the config's path, which holds this test's name: so the name leaves the setting's out.
def test_the_limit_is_a_whole_number_of_1_or_more_and_fixed_by_the_first_run(
    tmp_path: Path, first: dict[str, int] | None, then: dict[str, float], error: type[Exception] | None
) -> None:
    w = compare(tmp_path, rule=first)
    fail(w, B, "number-7-copy")
    if first is not None:
        w.run()
    w.rule = {"target": "number", **then}
    if error is None:
        assert w.plan().judge_calls == 1
    else:
        assert_refused(w, error, "max_tries" if first is None else "(?i)rule|max_tries")


THIRD = "web-evals-v1.2"


def with_clarity(data: dict[str, Any]) -> None:
    for scored in (data["metrics"], data["evidence"]["metric_sections"]):
        scored["clarity"] = scored["coverage"]


@pytest.mark.parametrize(
    ("versions", "change", "refused"),
    [
        pytest.param([THIRD], with_clarity, THIRD, id="last candidate scores one more"),
        pytest.param([MADE], with_clarity, MADE, id="first candidate scores one more"),
        pytest.param([SHIPPED, THIRD], with_clarity, SHIPPED, id="reference scores one more than a candidate"),
        pytest.param([SHIPPED, MADE, THIRD], with_clarity, None, id="all score the same one more"),
        pytest.param([SHIPPED], unscored("schema_compliance"), None, id="reference without schema_compliance"),
        pytest.param([THIRD], unscored("schema_compliance"), None, id="candidate without schema_compliance"),
    ],
)
def test_versions_that_do_not_score_the_same_quality_dimensions_are_refused_by_version_and_dimension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, versions: list[str], change: Any, refused: str | None
) -> None:
    ship(monkeypatch, tmp_path, lambda data: None)
    released = (tmp_path / "versions" / f"{SHIPPED}.json").read_text(encoding="utf-8")
    for version in (SHIPPED, MADE, THIRD):
        data = {**json.loads(released), "version": version}
        if version in versions:
            change(data)
        (tmp_path / "versions" / f"{version}.json").write_text(json.dumps(data), encoding="utf-8")
    w = compare(tmp_path / "world", C)
    w.config.update(reference=SHIPPED, candidates=[MADE, THIRD])
    w.write()
    before = tree(tmp_path)
    for start in (api.plan_judge_check, api.judge_check):
        with pytest.raises((InvalidCalibration, ScorerNotConfigured)) as caught:
            start(w.root, CalibrateRequest(config=w.config_path), {}, runtime=Runtime(clock=FakeClock()))
        # A comparison that is accepted gets as far as the missing key.
        assert caught.type is (InvalidCalibration if refused else ScorerNotConfigured)
        said = (refused, "clarity") if refused else ("VALAR_API_KEY",)
        assert [part for part in said if part not in str(caught.value)] == []
        assert tree(tmp_path) == before


def test_the_command_says_to_run_an_undecided_comparison_again_but_not_a_final_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    w = compare(tmp_path, rule={"max_tries": 2})
    fail(w, B, "number-7-copy")
    w.write()
    monkeypatch.setattr(commands, "real_api", CliApi(w))
    monkeypatch.setattr(env, "run_env", lambda root: {})
    for final in (False, True, True):  # the second run ends it, and a third only shows it again
        assert calibrate(w) == (0 if final else 1)
        out = capsys.readouterr().out
        reason = json.loads((w.folder / "checks" / "calibrate.json").read_text())["reason"]
        assert reason.startswith("not decided") and reason in out
        assert ("final" in reason, "same command again" in out.lower()) == (final, not final)
    assert calibrate(w, "--dry-run") == 0
    assert " 0 answers to judge" in capsys.readouterr().out
