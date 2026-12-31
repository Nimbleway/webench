"""`webench judge-check calibrate`: when a comparison is decided and stays so, what a missing score costs a version,
which versions and cases are refused, and how ranges, limits and stops behave. Offline: one fake judge per version,
invented answers."""

import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from web_evals.scoring import judge_version

from tests.fixtures import FakeClock, prompt
from tests.judge_fakes import dims
from tests.test_judge_calibrate import A, B, C, WatchedJudge, World, tree
from tests.test_judge_calibrate_planted_and_cli import PlantedWorld
from webench import api
from webench.api import CalibrateRequest, CheckOutcome, Runtime
from webench.errors import CalibrationChanged, InvalidCalibration, ScorerNotConfigured
from webench.models import Response
from webench.scoring.judge_shapes import Citation, Dimension, EvidenceLike, JudgeInput, Judgement
from webench.store import read_jsonl

SPREAD = (-20.0, -10.0, 0.0, 10.0, 20.0)  # variance 200: over 200 questions the mean's standard error is 1 point


def saved(out: CheckOutcome) -> Any:
    assert out.report_json is not None
    return json.loads(out.report_json.read_text())


def published(w: World) -> dict[str, bytes]:
    paths = w.folder / "checks" / "calibrate.json", w.folder / "checks" / "calibrate.md", w.folder / "choice.json"
    return {path.name: path.read_bytes() for path in paths}


def assert_counts_only(w: World, out: CheckOutcome, says: str) -> None:
    report = saved(out)
    assert (report["candidates"], report["chosen"], report["reason"]) == ({}, None, out.result)
    assert out.result is not None and says in out.result
    assert out.report_md is not None
    shown = out.report_md.read_text().lower()
    assert not [word for word in ("better", "worse", "not shown", "undamaged", "passes") if word in shown]
    assert not (w.folder / "choice.json").exists()


def fail(w: World, version: str, *case_ids: str) -> None:
    """Each failure has its own words: the same error three times in a row would stop the run."""
    for case_id in case_ids:
        w.judges[version].raises[f"answer {case_id}"] = f"the judge model failed on {case_id}"


def says_it_lacks(reason: str, version: str, count: int) -> bool:
    """The count on its own, not as part of a number of points such as +10.0."""
    return version in reason and re.search(rf"(?<![\d.+-]){count}(?![\d.])(?! points)", reason) is not None


def right_answers(w: World, count: int, *shifts: Sequence[float]) -> None:
    """Answers labelled right that the reference gives 70 and each candidate 70 plus its shifts in turn, in points."""
    for i in range(count):
        w.add(f"right-{i}", 7.0, *[7 + s[i % len(s)] / 10 for s in shifts], label="right")


# --- decided, or not --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failing", "reference", "candidate", "chosen"),
    [
        # 20 questions gain 10 points; the five that failed would lose 70 each: a mean of -6
        (A, [20] * 20 + [80] * 5, [30] * 20 + [10] * 5, B),
        # 20 gain 3; the five failed count as a gain of 0, and would lose 10 each: a mean of 0.4, from -10 to 3
        (B, [20] * 20 + [0] * 5, [23] * 20 + [-10] * 5, B),
        # 20 gain nothing; the five that failed would gain 70 each: a mean of +14
        (A, [20] * 20 + [10] * 5, [20] * 20 + [80] * 5, None),
    ],
    ids=["chosen, reference failed", "chosen, candidate failed", "none is better"],
)
def test_a_decided_comparison_stays_decided_when_its_failed_verdicts_would_now_succeed(
    tmp_path: Path, failing: str, reference: list[float], candidate: list[float], chosen: str | None
) -> None:
    w = World(tmp_path, max_missing=0.2)
    w.kind("number", 25, reference, candidate)
    judge = w.judges[failing]
    scores = dict(judge.judgements)
    judge.judgements["answer number-20-copy"] = dims(9, errors=4)  # no coverage score
    fail(w, failing, *[f"number-{i}-copy" for i in range(21, 25)])
    first = w.run()
    report = saved(first)
    assert report["missing"] == {A: 0, B: 0, failing: 5}
    assert report["chosen"] == chosen
    assert report["candidates"][B]["lines"]["number"]["questions"] == 20
    assert w.choice() == {"chosen": chosen, "reference": A, "reason": first.result}
    kept = published(w)

    judge.judgements, judge.raises = scores, {}
    w.config["usd_per_answer"] = 0.05
    w.forget_calls()
    planned = w.plan()
    assert (planned.judge_calls, planned.judge_cost_usd) == (0, 0.0)
    for workers in (8, 1):
        assert w.run(workers=workers).result == first.result
        assert w.calls() == [] and published(w) == kept

    w.rule["max_missing"] = 0.0
    for start in (w.plan, w.run):
        with pytest.raises(CalibrationChanged, match="(?i)rule"):
            start()
    assert w.calls() == [] and published(w) == kept


@pytest.mark.parametrize(
    ("version", "missing", "decided"),
    [(B, 21, False), (A, 21, False), (B, 20, True)],
    ids=["candidate above", "reference above", "at the limit"],
)
def test_above_max_missing_only_counts_are_shown_until_a_later_run_decides(
    tmp_path: Path, version: str, missing: int, decided: bool
) -> None:
    w = World(tmp_path, max_missing=0.2)  # 20 of the 100 answers
    w.kind("number", 25, 20, 30)
    w.kind("sideline", 25, 0, 17.5)
    failed = [f"sideline-{i}-copy" for i in range(missing)]
    fail(w, version, *failed)
    out = w.run()
    assert saved(out)["missing"] == {A: 0, B: 0, version: missing}
    if not decided:
        assert_counts_only(w, out, "not decided")
        assert out.result and all(part in out.result for part in (A, B, "21"))
        assert out.report_json and out.report_md and out.stopped is None
        for text in (out.report_json.read_text(), out.report_md.read_text()):
            assert "sideline" not in text and "17.5" not in text

        del w.judges[version].raises["answer sideline-3-copy"]
        w.forget_calls()
        assert w.plan().judge_calls == 21
        out = w.run()
        other = A if version == B else B
        assert sorted(w.judges[version].scored) == sorted(f"answer {case_id}" for case_id in failed)
        assert w.judges[other].scored == []
    report = saved(out)
    assert report["missing"] == {A: 0, B: 0, version: 20}
    assert set(report["candidates"][B]["lines"]) == {"number", "sideline", "undamaged"}
    assert (report["chosen"], w.choice()["chosen"]) == (B, B)
    assert w.plan().judge_calls == 0


# --- what a missing score costs ---------------------------------------------------------------------------------------


def number_line(w: World) -> None:
    w.kind("number", 30, 20, 30)


def date_line(w: World) -> None:
    w.kind("number", 20, 20, 30)
    w.kind("date", 30, 20, 20)


def undamaged_line(w: World) -> None:
    w.rule["max_loss"] = {"undamaged": 5.0}
    w.kind("number", 20, 20, 30)
    right_answers(w, 40, [0])


def wrong_side(w: World) -> None:
    w.rule["target"] = "right_wrong"
    for i in range(30):
        w.add(f"right-{i}", 7.0, 7.0, label="right")
        w.add(f"wrong-{i}", 4.0, 1.0, label="wrong")


def right_side(w: World) -> None:
    w.rule["target"] = "right_wrong"
    for i in range(30):
        w.add(f"right-{i}", 6.0, 9.0, label="right")
        w.add(f"wrong-{i}", 2.0, 2.0, label="wrong")


@pytest.mark.parametrize(
    ("cases", "missing", "lacking", "line", "questions", "difference", "passes"),
    [
        # each missing copy counts as a fall of 0 where the reference has 20
        pytest.param(number_line, "number-{}-copy", {B: 10}, "number", 20, 10.0, False, id="target sunk"),
        pytest.param(number_line, "number-{}-copy", {B: 3}, "number", 27, 10.0, True, id="target holds"),
        pytest.param(date_line, "date-{}-copy", {B: 10}, "date", 20, 0.0, False, id="other error sunk"),
        pytest.param(date_line, "date-{}-copy", {B: 1}, "date", 29, 0.0, True, id="other error holds"),
        # each missing one counts 0 where the reference has 70, over 60 answers: a low end of about -6, or -3.5
        pytest.param(undamaged_line, "right-{}", {B: 2}, "undamaged", 58, 0.0, False, id="max_loss sunk"),
        pytest.param(undamaged_line, "right-{}", {B: 1}, "undamaged", 59, 0.0, True, id="max_loss holds"),
        # each missing one counts 60 points against the candidate, each scored one 30 for it
        pytest.param(wrong_side, "wrong-{}", {B: 10}, "right_wrong", 20, 30.0, False, id="wrong side sunk"),
        pytest.param(wrong_side, "wrong-{}", {B: 3}, "right_wrong", 27, 30.0, True, id="wrong side holds"),
        pytest.param(right_side, "right-{}", {B: 10}, "right_wrong", 20, 30.0, False, id="right side sunk"),
        pytest.param(right_side, "right-{}", {B: 3}, "right_wrong", 27, 30.0, True, id="right side holds"),
        pytest.param(number_line, "number-{}-copy", {A: 10}, "number", 20, 10.0, True, id="only the reference lacks"),
        pytest.param(number_line, "number-{}-copy", {A: 10, B: 10}, "number", 20, 10.0, True, id="both lack"),
    ],
)
def test_a_candidate_must_also_pass_with_its_missing_scores_counted_against_it(
    tmp_path: Path,
    cases: Callable[[World], None],
    missing: str,
    lacking: dict[str, int],
    line: str,
    questions: int,
    difference: float,
    passes: bool,
) -> None:
    w = World(tmp_path, max_missing=0.2)
    cases(w)
    for version, count in lacking.items():
        fail(w, version, *[missing.format(i) for i in range(count)])
    report = w.report()
    assert report["missing"] == {A: 0, B: 0, **lacking}
    candidate = report["candidates"][B]
    shown = candidate["lines"][line]
    assert (shown["questions"], shown["difference"]) == (questions, pytest.approx(difference))
    assert (shown["low"], shown["high"]) == (pytest.approx(difference), pytest.approx(difference))
    assert candidate["lines"][w.rule["target"]]["verdict"] == "better"
    assert (candidate["passes"], report["chosen"]) == (passes, B if passes else None)
    assert w.choice() == {"chosen": report["chosen"], "reference": A, "reason": report["reason"]}
    if not passes:
        assert "none is better: keep judge-a" in report["reason"]
        assert says_it_lacks(report["reason"], B, lacking[B])


def test_a_missing_copy_counts_as_the_references_own_fall_below_0_averaged_with_the_questions_other_copies(
    tmp_path: Path,
) -> None:
    w = World(tmp_path, max_missing=0.2)
    fell = {"error": "number", "dimension": "coverage"}
    for i in range(15):
        # The first copy gains 20. The second, which the reference puts 40 above its original, is missing: it counts
        # as a gain of 0, so the question gains 10. A plain fall of 0 would make it gain 30, and the candidate pass.
        ask = {"question": f"twice {i}"}
        w.add(f"twice-{i}", dims(9, 5, 9, 9, 9), dims(9, 5, 9, 9, 9), **ask)
        w.add(f"twice-{i}-one", dims(9, 5, 9, 9, 9), dims(9, 3, 9, 9, 9), original=f"twice-{i}", **fell, **ask)
        w.add(f"twice-{i}-two", dims(9, 9, 9, 9, 9), dims(9, 9, 9, 9, 9), original=f"twice-{i}", **fell, **ask)
        fail(w, B, f"twice-{i}-two")
        w.pair(f"once-{i}", "number", 10, 4)
    report = w.report()
    candidate = report["candidates"][B]
    number = candidate["lines"]["number"]
    assert (number["questions"], number["difference"], number["verdict"]) == (30, pytest.approx(7.0), "better")
    assert (candidate["passes"], report["chosen"]) == (False, None)
    assert says_it_lacks(report["reason"], B, 15)


def test_a_larger_gain_that_missing_scores_would_sink_loses_to_a_smaller_one_that_holds(tmp_path: Path) -> None:
    w = World(tmp_path, (A, B, C), max_missing=0.2)
    w.kind("number", 30, 20, 30, 25)
    fail(w, B, *[f"number-{i}-copy" for i in range(12)])
    w.kind("number-more", 5, 20, 30, 25)
    for i in range(5):
        w.case(f"number-more-{i}-copy")["error"] = "number"
    report = w.report()
    gains = {version: report["candidates"][version]["lines"]["number"]["difference"] for version in (B, C)}
    assert gains == pytest.approx({B: 10.0, C: 5.0})
    assert [report["candidates"][version]["passes"] for version in (B, C)] == [False, True]
    assert (report["chosen"], w.choice()["chosen"]) == (C, C)
    assert says_it_lacks(report["reason"], B, 12)


# --- refused before any call ------------------------------------------------------------------------------------------

VERSION = "web-evals-v1.1"


@pytest.mark.parametrize("role", ["candidate", "reference"])
@pytest.mark.parametrize(
    "spoil",
    [
        lambda data: data.update(evidense={}),
        lambda data: data["answer_format"].update(max_charz=1),
        lambda data: data.pop("evidence"),
        lambda data: data["answer_format"].pop("max_chars"),
    ],
    ids=["unknown key", "unknown nested key", "lacks a section", "lacks a nested key"],
)
def test_a_judge_version_whose_file_cannot_be_read_is_refused_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spoil: Callable[[dict[str, Any]], object], role: str
) -> None:
    for key in ("VALAR_API_KEY", "NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    shipped = tmp_path / "versions"
    shipped.mkdir()
    released = (judge_version.VERSIONS_DIR / "web-evals-v1.0.json").read_text(encoding="utf-8")
    (shipped / "web-evals-v1.0.json").write_text(released, encoding="utf-8")
    monkeypatch.setattr(judge_version, "VERSIONS_DIR", shipped)
    data = {**json.loads(released), "version": VERSION}
    file = shipped / f"{VERSION}.json"

    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30)
    names = ("web-evals-v1.0", VERSION) if role == "candidate" else (VERSION, "web-evals-v1.0")
    w.config.update(reference=names[0], candidates=[names[1]])
    w.write()

    def assert_refused(error: type[Exception], match: str) -> None:
        before = tree(tmp_path)
        for start in (api.plan_judge_check, api.judge_check):
            with pytest.raises(error, match=match):
                start(w.root, CalibrateRequest(config=w.config_path), {}, runtime=Runtime(clock=FakeClock()))
        assert tree(tmp_path) == before

    file.write_text(json.dumps(data), encoding="utf-8")
    assert_refused(ScorerNotConfigured, "VALAR_API_KEY")  # a readable file gets as far as the missing key
    spoil(data)
    file.write_text(json.dumps(data), encoding="utf-8")
    assert_refused(InvalidCalibration, r"web-evals-v1\.1")


@pytest.mark.parametrize("without", ["shape-copy", "shape", None], ids=["copy", "original", "neither"])
def test_a_copy_compared_on_schema_compliance_needs_an_output_schema_on_it_and_its_original(
    tmp_path: Path, without: str | None
) -> None:
    def shaped(score: float) -> dict[str, Dimension]:
        return {**dims(9, 9, 9, 9, 9), "schema_compliance": Dimension(score=score, text="", status="scored")}

    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    shared = {"question": "question shape", "output_schema": {"type": "object", "properties": {"crates": {}}}}
    fell = {"error": "shape", "original": "shape", "dimension": "schema_compliance"}
    w.add("shape", shaped(9), shaped(9), **shared)
    w.add("shape-copy", shaped(5), shaped(3), **fell, **shared)
    if without is None:
        assert w.plan().judge_calls == 84
        line = w.lines()["shape"]
        assert [line[f] for f in ("questions", "reference", "candidate")] == pytest.approx([1, 40.0, 60.0])
        return
    del w.case(without)["output_schema"]
    w.write()
    before = tree(tmp_path)
    for start in (w.plan, w.run):
        with pytest.raises(InvalidCalibration, match="shape-copy"):
            start()
    assert w.calls() == [] and tree(tmp_path) == before


# --- the range --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("versions", "half_width"), [((A, B), 1.96), ((A, B, C), 2.241)], ids=["one candidate", "two candidates"]
)
def test_the_range_is_as_wide_as_its_level_says(tmp_path: Path, versions: tuple[str, ...], half_width: float) -> None:
    w = World(tmp_path, versions, target="undamaged")
    right_answers(w, 200, *[SPREAD, SPREAD[::-1]][: len(versions) - 1])
    candidates = w.report()["candidates"]
    assert set(candidates) == set(versions[1:])
    for candidate in candidates.values():
        line = candidate["lines"]["undamaged"]
        assert (line["questions"], line["difference"]) == (200, pytest.approx(0.0, abs=1e-6))
        assert line["high"] - line["low"] == pytest.approx(2 * half_width, rel=0.05)
        assert [-line["low"], line["high"]] == pytest.approx([half_width] * 2, rel=0.1)


@pytest.mark.parametrize(
    ("varying", "width"),
    # standard errors over 100 answers: sqrt(200 / 100) = 1.414 for one label, sqrt(2 + 2) = 2 for both
    [({"wrong"}, 5.54), ({"right"}, 5.54), ({"right", "wrong"}, 7.84)],
    ids=["wrong", "right", "both"],
)
def test_right_and_wrong_answers_are_both_resampled_and_apart(tmp_path: Path, varying: set[str], width: float) -> None:
    w = World(tmp_path, target="right_wrong")
    for label, score in (("right", 7.0), ("wrong", 3.0)):
        for i in range(100):
            shift = SPREAD[i % 5] / 10 if label in varying else 0.0
            w.add(f"{label}-{i}", score, score + shift, label=label)
    line = w.lines()["right_wrong"]
    assert line["difference"] == pytest.approx(0.0, abs=1e-6)
    assert line["high"] - line["low"] == pytest.approx(width, rel=0.05)


def test_another_seed_gives_another_range_and_the_same_seed_the_same_one(tmp_path: Path) -> None:
    def line(name: str, seed: int) -> Any:
        w = World(tmp_path / name, target="undamaged")
        w.config["seed"] = seed
        right_answers(w, 40, [(i * i * 7 % 101) / 5 for i in range(40)])
        return w.lines()["undamaged"]

    first, again, other = line("first", 3), line("again", 3), line("other", 4)
    assert again == first
    assert other["difference"] == first["difference"]
    assert (other["low"], other["high"]) != (first["low"], first["high"])


@pytest.mark.parametrize(("max_loss", "passes"), [(1.65, False), (1.85, True)], ids=["just inside", "just outside"])
def test_max_loss_is_held_against_the_low_end_of_the_range(tmp_path: Path, max_loss: float, passes: bool) -> None:
    w = World(tmp_path, max_loss={"undamaged": max_loss})
    w.kind("number", 20, 20, 30)
    right_answers(w, 200, SPREAD)
    report = w.report()
    candidate = report["candidates"][B]
    undamaged = candidate["lines"]["undamaged"]
    # 200 spread answers and 20 unchanged originals: 1.96 * sqrt(200 * 200 / 220 / 220) = 1.78
    assert (undamaged["questions"], undamaged["low"]) == (220, pytest.approx(-1.78, rel=0.07))
    assert (undamaged["verdict"], candidate["lines"]["number"]["verdict"]) == ("not shown", "better")
    assert (candidate["passes"], report["chosen"]) == (passes, B if passes else None)


# --- keys -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("version", [A, B])
def test_a_key_refused_during_a_call_stops_the_run_with_counts_only(tmp_path: Path, version: str) -> None:
    w = World(tmp_path, max_missing=0.99)
    w.kind("number", 20, 20, 30)
    judge = w.judges[version]
    judge.fatal = dict.fromkeys([f"answer number-{i}-copy" for i in range(20)], "the judge key was refused")
    out = w.run(workers=1)
    assert out.stopped and "the judge key was refused" in out.stopped
    assert len(judge.scored) < 40
    assert out.done > 0 and out.not_done >= 20 and out.done + out.not_done == 80
    assert_counts_only(w, out, "not finished")
    assert out.result and out.result.startswith("not finished")

    judge.fatal = {}
    finished = w.run()
    assert (finished.done, finished.not_done, finished.stopped) == (80, 0, None)
    assert w.choice()["chosen"] == B


@pytest.mark.parametrize("version", [A, B, C])
def test_a_version_without_its_key_is_refused_in_a_dry_run_and_a_real_one(tmp_path: Path, version: str) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 20, 20, 30, 30)
    w.judges[version].not_configured = "set VALAR_API_KEY"
    w.write()
    before = tree(tmp_path)
    for start in (w.plan, w.run):
        with pytest.raises(ScorerNotConfigured, match="set VALAR_API_KEY"):
            start()
    assert w.calls() == [] and tree(tmp_path) == before
    w.judges[version].not_configured = None
    assert w.plan().judge_calls == 120


# --- what is saved and what the judge is given ------------------------------------------------------------------------


def test_the_plan_names_each_version_with_its_digests_and_fixes_the_candidates_order(tmp_path: Path) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 20, 20, 30, 30)
    assert w.run(max_usd=5).not_done > 0
    assert json.loads((w.folder / "plan.json").read_text())["versions"] == [
        {"name": "judge-a", "scorer_version": "judge-a@1.0.0", "version_sha256": "sha of judge-a"},
        {"name": "judge-b", "scorer_version": "judge-b@1.0.0", "version_sha256": "sha of judge-b"},
        {"name": "judge-c", "scorer_version": "judge-c@1.0.0", "version_sha256": "sha of judge-c"},
    ]
    w.forget_calls()
    w.config["candidates"] = [C, B]
    before = tree(w.folder)
    for start in (w.plan, w.run):
        with pytest.raises(CalibrationChanged, match="(?i)version|candidate"):
            start()
    assert w.calls() == [] and tree(w.folder) == before


class ReadingJudge(WatchedJudge):
    """A WatchedJudge that keeps every input it was given, for its evidence and for its scores."""

    def __init__(self, version: str, log: list[tuple[str, str]], watched: Path) -> None:
        super().__init__(version, log, watched)
        self.given: list[JudgeInput] = []

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> Any:
        self.given.append(item)
        return super().gather_evidence(item, tools)

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        self.given.append(item)
        return super().score(item, evidence)


def test_the_judge_is_given_a_cases_citations_and_output_schema(tmp_path: Path) -> None:
    w = World(tmp_path)
    readers = [ReadingJudge(version, w.log, w.folder / "plan.json") for version in (A, B)]
    w.judges = {judge.version: judge for judge in readers}
    w.kind("number", 20, 20, 30)
    schema = {"type": "object", "properties": {"crates": {"type": "integer"}}}
    links = ["https://example.com/second", "https://example.com/first"]
    w.case("number-4").update(citations=links, output_schema=schema)
    w.case("number-4-copy").update(citations=links[:1])
    assert w.run().not_done == 0
    cited = [Citation(url=link) for link in links]
    expected = [
        JudgeInput("question number-4", "answer number-4", cited, schema),
        JudgeInput("question number-4", "answer number-4-copy", cited[:1], None),
        JudgeInput("question number-5", "answer number-5", [], None),
    ]
    for judge in readers:
        for item in expected:
            assert [given for given in judge.given if given.answer == item.answer] == [item, item]


def test_planted_copies_are_judged_as_of_the_day_their_original_was_asked(tmp_path: Path) -> None:
    w = PlantedWorld(tmp_path, good=20)
    folder = w.run_folder
    rows = read_jsonl(folder.responses, Response)
    asked = [r.model_copy(update={"asked_at": datetime(2026, 10, i + 1, tzinfo=UTC)}) for i, r in enumerate(rows)]
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in asked))
    dated = [prompt(r.prompt_id, text=f"Crates of {r.prompt_id} by {{today}}?") for r in rows]
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in dated))
    assert w.run().done == 80
    expected = sorted([f"Crates of good-{i} by 2026-10-{i + 1:02}?" for i in range(20)] * 2)
    for judge in w.judges.values():
        assert sorted(judge.questions) == expected
