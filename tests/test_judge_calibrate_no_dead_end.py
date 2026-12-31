"""`webench judge-check calibrate`: an undecided comparison can always be finished, an impossible one is refused before
any call, and neither a decision nor a folder without its plan is built on. Offline: one fake judge per version,
invented answers."""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from web_evals.scoring import judge_version

from tests.fixtures import FakeClock
from tests.judge_fakes import dims
from tests.test_judge_calibrate import A, B, C, World, tree
from tests.test_judge_calibrate_decided_and_protected import (
    assert_counts_only,
    fail,
    published,
    right_answers,
    saved,
    says_it_lacks,
)
from webench import api
from webench.api import CalibrateRequest, Runtime
from webench.errors import CalibrationChanged, InvalidCalibration, ScorerNotConfigured
from webench.scoring.judge_shapes import Dimension
from webench.scoring.web_evals import web_evals_scorer

SHIPPED, MADE = "web-evals-v1.0", "web-evals-v1.1"
QUALITY = ("factual_accuracy", "coverage", "result_quality", "sources_cited", "hallucination")
KEYS = ("VALAR_API_KEY", "NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY")
SCHEMA = {"type": "object", "properties": {"crates": {"type": "integer"}}}


def without(scores: dict[str, Dimension], *names: str) -> dict[str, Dimension]:
    """A verdict that succeeds all the same: the judge calls these dimensions not applicable, not failed."""
    return {**scores, **dict.fromkeys(names, Dimension(score=None, text="n/a", status="not_applicable"))}


def schema_score(score: float) -> dict[str, Dimension]:
    return {"schema_compliance": Dimension(score=score, text="", status="scored")}


def assert_refused(w: World, error: type[Exception], match: str) -> None:
    """A dry run and a real run both refuse, call no judge and leave every file as it was."""
    w.write()
    w.forget_calls()
    before = tree(w.root)
    for start in (w.plan, w.run):
        with pytest.raises(error, match=match):
            start()
        assert w.calls() == [] and tree(w.root) == before


# --- an undecided comparison can be finished --------------------------------------------------------------------------


@pytest.mark.parametrize(("lacking", "decided"), [(5, False), (4, True)], ids=["above max_missing", "at max_missing"])
@pytest.mark.parametrize(
    ("case_id", "names"),
    [("number-{}-copy", ("coverage",)), ("number-{}", ("coverage",)), ("right-{}", QUALITY)],
    ids=["a copy's dimension", "an original's dimension", "overall quality"],
)
@pytest.mark.parametrize("version", [B, A], ids=["candidate", "reference"])
def test_a_verdict_that_lacks_a_needed_value_is_judged_again_until_the_comparison_is_decided(
    tmp_path: Path, version: str, case_id: str, names: tuple[str, ...], lacking: int, decided: bool
) -> None:
    w = World(tmp_path, max_missing=0.05, max_tries=4)  # 4 of the 80 answers
    w.kind("number", 30, 20, 30)
    right_answers(w, 18, [10])
    w.add("unused", 5.0, 5.0)
    w.add("wrong", 2.0, 2.0, label="wrong")
    judge = w.judges[version]
    complete = dict(judge.judgements)
    # No line needs what these two lack: one is in no line, the other still has an overall quality.
    judge.judgements["answer unused"] = without({**dims(5, 5, 5, 5, 5), **schema_score(5)}, *QUALITY)
    judge.judgements["answer wrong"] = without(dims(2, 2, 2, 2, 2), "coverage")
    affected = sorted(f"answer {case_id.format(i)}" for i in range(lacking))
    for answer in affected:
        judge.judgements[answer] = without({**judge.judgements[answer], **schema_score(5)}, *names)

    out = w.run()
    assert out.stopped is None and saved(out)["missing"] == {A: 0, B: 0, version: lacking}
    if not decided:
        for _ in range(2):  # judged again to no avail, then again
            assert (out.done, out.not_done) == (155, 5)
            assert_counts_only(w, out, "not decided")
            assert w.plan().judge_calls == 5
            w.forget_calls()
            out = w.run()
            assert {v: sorted(j.scored) for v, j in w.judges.items()} == {A: [], B: [], version: affected}
        judge.judgements = complete
        out = w.run()
        assert (out.done, out.not_done, saved(out)["missing"]) == (160, 0, {A: 0, B: 0})
        lines = saved(out)["candidates"][B]["lines"]
        assert (lines["number"]["questions"], lines["undamaged"]["questions"]) == (30, 48)
        assert lines["number"]["difference"] == pytest.approx(10.0)

    assert (saved(out)["chosen"], w.choice()["chosen"]) == (B, B)
    kept = published(w)
    judge.judgements = complete
    w.forget_calls()
    assert w.plan().judge_calls == 0
    w.run()
    assert w.calls() == [] and published(w) == kept


# --- impossible comparisons -------------------------------------------------------------------------------------------


def ship(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    """The shipped version beside MADE, a changed copy of it, in a temporary versions folder; no key is set."""
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    folder = tmp_path / "versions"
    folder.mkdir()
    released = (judge_version.VERSIONS_DIR / f"{SHIPPED}.json").read_text(encoding="utf-8")
    data = {**json.loads(released), "version": MADE}
    change(data)
    (folder / f"{SHIPPED}.json").write_text(released, encoding="utf-8")
    (folder / f"{MADE}.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(judge_version, "VERSIONS_DIR", folder)


def unscored(dimension: str) -> Callable[[dict[str, Any]], object]:
    """A version file, valid as it is, that nowhere names ``dimension``."""

    def change(data: dict[str, Any]) -> None:
        del data["metrics"][dimension]
        data["evidence"]["metric_sections"].pop(dimension, None)
        kept = [name for name in data["evidence"]["score_without_evidence"] if name != dimension]
        data["evidence"]["score_without_evidence"] = kept
        for setting in ("thinking_budget", "effort"):
            data["params"][setting]["judge"]["dimensions"].pop(dimension, None)

    return change


@pytest.mark.parametrize("role", ["candidate", "reference"])
@pytest.mark.parametrize(
    ("dimension", "compared_on", "refused"),
    [
        ("schema_compliance", "schema_compliance", True),
        *[(name, "coverage", True) for name in QUALITY],
        ("schema_compliance", "coverage", False),
        (None, "schema_compliance", False),
    ],
)
def test_a_version_that_does_not_score_a_needed_dimension_is_refused_by_version_and_dimension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dimension: str | None, compared_on: str, refused: bool, role: str
) -> None:
    ship(monkeypatch, tmp_path, unscored(dimension) if dimension else lambda data: None)
    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30, output_schema=SCHEMA)
    for case in w.cases:
        if "original" in case:
            case["dimension"] = compared_on
    names = (SHIPPED, MADE) if role == "candidate" else (MADE, SHIPPED)
    w.config.update(reference=names[0], candidates=[names[1]])
    w.write()
    before = tree(tmp_path)
    for start in (api.plan_judge_check, api.judge_check):
        # A comparison that is possible gets as far as the missing key.
        with pytest.raises(InvalidCalibration if refused else ScorerNotConfigured) as caught:
            start(w.root, CalibrateRequest(config=w.config_path), {}, runtime=Runtime(clock=FakeClock()))
        said = (MADE, str(dimension)) if refused else ("VALAR_API_KEY",)
        assert [part for part in said if part not in str(caught.value)] == []
        assert tree(tmp_path) == before


@pytest.mark.parametrize("place", ["layout-0-copy", "layout-0"], ids=["copy", "original"])
@pytest.mark.parametrize(
    ("schema", "accepted"),
    [
        ({"type": "object"}, False),
        ({"type": "object", "properties": {}}, False),
        ({"type": "string"}, False),
        (SCHEMA, True),
        ({"properties": {"crates": {"type": "integer"}}}, True),
        ({"type": "array"}, True),
        ({"type": "array", "items": {"type": "string"}}, True),
    ],
    ids=["type alone", "empty properties", "a string", "properties", "properties alone", "array", "array of strings"],
)
def test_schema_compliance_is_compared_only_on_an_output_schema_the_judge_scores(
    tmp_path: Path, schema: dict[str, Any], accepted: bool, place: str
) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    w.kind("layout", 1, 20, 30, output_schema=SCHEMA)
    w.case("layout-0-copy")["dimension"] = "schema_compliance"
    for judge in w.judges.values():
        judge.judgements["answer layout-0"].update(schema_score(9))
        judge.judgements["answer layout-0-copy"].update(schema_score(5))
    w.case(place)["output_schema"] = schema
    if not accepted:
        assert_refused(w, InvalidCalibration, place)
        return
    assert w.plan().judge_calls == 84
    line = w.lines()["layout"]
    assert [line[f] for f in ("questions", "reference", "candidate")] == pytest.approx([1, 40.0, 40.0])


# --- a decision is not rewritten --------------------------------------------------------------------------------------


def verdict_rows(w: World, version: str) -> tuple[Path, list[dict[str, Any]]]:
    path = w.folder / "verdicts" / f"{version}@1.0.0.jsonl"
    return path, [json.loads(line) for line in path.read_text().splitlines()]


def lose_a_verdict(w: World) -> None:
    path, rows = verdict_rows(w, B)
    kept = [row for row in rows if row["response_id"] != "number-3-copy"]
    assert len(kept) == len(rows) - 1
    path.write_text("".join(json.dumps(row) + "\n" for row in kept))


def edit_a_score(w: World) -> None:
    path, rows = verdict_rows(w, B)
    (row,) = [row for row in rows if row["response_id"] == "number-3-copy"]
    row["dims"]["coverage"] = 9.0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def choice_file(text: str) -> Callable[[World], object]:
    return lambda w: (w.folder / "choice.json").write_text(text)


HAND_MADE = json.dumps({"chosen": None, "reference": A, "reason": "none is better: keep judge-a"})
EMPTY, DAMAGED, BY_HAND = choice_file(""), choice_file('{"chosen": "judge-b", "refe'), choice_file(HAND_MADE)


@pytest.mark.parametrize(
    ("finished", "max_missing", "change"),
    [
        pytest.param(True, 0.0, lose_a_verdict, id="lost verdict leaves it undecided"),
        # still decided, but with 19 questions the target can't be shown
        pytest.param(True, 0.05, lose_a_verdict, id="lost verdict leaves another choice"),
        # 19 questions gain 1 point and the edited one loses 20
        pytest.param(True, 0.0, edit_a_score, id="edited score"),
        pytest.param(True, 0.0, EMPTY, id="empty choice"),
        pytest.param(True, 0.0, DAMAGED, id="damaged choice"),
        pytest.param(True, 0.0, BY_HAND, id="hand-made choice"),
        pytest.param(False, 0.0, EMPTY, id="empty choice, unfinished"),
        pytest.param(False, 0.0, DAMAGED, id="damaged choice, unfinished"),
        pytest.param(False, 0.0, BY_HAND, id="hand-made choice, unfinished"),
        pytest.param(True, 0.0, None, id="deleted report"),
    ],
)
def test_a_decision_its_verdicts_no_longer_give_is_refused_and_only_a_deleted_report_is_written_again(
    tmp_path: Path, finished: bool, max_missing: float, change: Callable[[World], object] | None
) -> None:
    w = World(tmp_path, max_missing=max_missing)
    w.kind("number", 20, 20, 21)
    w.run(max_usd=None if finished else 5)
    assert (w.folder / "choice.json").exists() is finished
    if change is not None:
        change(w)
        assert_refused(w, CalibrationChanged, r"(?i)choice|decision|decided")
        return

    kept = published(w)
    assert w.choice()["chosen"] == B
    reports = [w.folder / "checks" / name for name in ("calibrate.json", "calibrate.md")]
    w.forget_calls()
    for gone in (reports, reports[:1], reports[1:]):
        for report in gone:
            report.unlink()
        assert w.plan().judge_calls == 0
        assert not [report for report in gone if report.exists()]
        w.run()
        assert w.calls() == [] and published(w) == kept


# --- no plan, no resume -----------------------------------------------------------------------------------------------


def forget_verdicts(w: World, *versions: str) -> None:
    for version in versions:
        verdict_rows(w, version)[0].unlink()


@pytest.mark.parametrize("rule_changed", [True, False], ids=["another rule", "the same rule"])
@pytest.mark.parametrize(
    ("finished", "forgotten", "refused"),
    [
        pytest.param(True, (), True, id="decided"),
        pytest.param(True, (A, B), True, id="only a choice left"),
        pytest.param(False, (), True, id="unfinished"),
        pytest.param(False, (A,), True, id="only the candidate's verdicts left"),
        pytest.param(False, (B,), True, id="only the reference's verdicts left"),
        pytest.param(False, (A, B), False, id="no verdict and no choice"),
    ],
)
def test_a_folder_with_verdicts_or_a_choice_but_no_plan_is_refused(
    tmp_path: Path, finished: bool, forgotten: Sequence[str], refused: bool, rule_changed: bool
) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    w.run(max_usd=None if finished else 70, workers=1)  # $70 of $80 leaves both versions with verdicts
    (w.folder / "plan.json").unlink()
    forget_verdicts(w, *forgotten)
    if rule_changed:
        w.rule["max_loss"] = {"undamaged": 3.0}
    if refused:
        assert_refused(w, CalibrationChanged, r"plan\.json")
        return
    w.forget_calls()
    assert w.plan().judge_calls == 80
    out = w.run()
    assert (out.done, out.not_done, w.choice()["chosen"]) == (80, 0, B)
    assert (w.folder / "plan.json").exists()


# --- the production judge ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "name", "models", "max_chars"),
    [
        (MADE, MADE, {"judge": "valar:example/grader", "verifier": "valar:example/checker"}, 777),
        (None, SHIPPED, {"judge": "valar:zai-org/GLM-5.3", "verifier": "valar:zai-org/GLM-5.3"}, 100_000),
    ],
    ids=["named", "default"],
)
def test_the_production_scorer_runs_the_named_version_on_that_versions_own_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str | None,
    name: str,
    models: dict[str, str],
    max_chars: int,
) -> None:
    def change(data: dict[str, Any]) -> None:
        data["reference_models"] = {"judge": "valar:example/grader", "verifier": "valar:example/checker"}
        data["answer_format"]["max_chars"] = 777

    ship(monkeypatch, tmp_path, change)
    scorer = web_evals_scorer(version=version)
    judge: Any = scorer.judge
    file = json.loads((tmp_path / "versions" / f"{name}.json").read_text(encoding="utf-8"))
    assert file["answer_format"]["max_chars"] == max_chars
    assert scorer.version_sha256 == judge_version.JudgeVersion.from_file(file).sha256
    assert (judge.version, dict(judge.models)) == (name, models)
    assert scorer.scorer_version.startswith(f"{name}@")


@pytest.mark.parametrize("missing", ["NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY", None])
def test_a_dry_run_without_an_evidence_vendors_key_is_refused_by_the_keys_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str | None
) -> None:
    ship(monkeypatch, tmp_path, lambda data: data["answer_format"].update(max_chars=777))
    for key in KEYS:
        if key != missing:
            monkeypatch.setenv(key, "placeholder")
    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30)
    w.config.update(reference=SHIPPED, candidates=[MADE])
    w.write()
    before = tree(tmp_path)
    request, runtime = CalibrateRequest(config=w.config_path), Runtime(clock=FakeClock())
    if missing is None:
        assert api.plan_judge_check(w.root, request, {}, runtime=runtime).judge_calls == 80
    else:
        with pytest.raises(ScorerNotConfigured) as caught:
            api.plan_judge_check(w.root, request, {}, runtime=runtime)
        assert [key for key in KEYS if key in str(caught.value)] == [missing]
    assert tree(tmp_path) == before


# --- limits, order and dates ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("right", "wrong", "accepted"),
    [(25, 19, False), (19, 25, False), (20, 20, True)],
    ids=["19 wrong", "19 right", "20 of each"],
)
def test_a_right_wrong_target_needs_20_questions_on_each_side(
    tmp_path: Path, right: int, wrong: int, accepted: bool
) -> None:
    w = World(tmp_path, target="right_wrong")
    for label, questions, scores in (("right", right, (7.0, 8.0)), ("wrong", wrong, (3.0, 2.0))):
        w.labelled(label, questions, *scores)
        # Four more answers to a question already asked are no more questions.
        for i in range(4):
            w.add(f"{label}-again-{i}", *scores, label=label, question=f"question {label}-0")
    if not accepted:
        assert_refused(w, InvalidCalibration, r"calibrate\.toml")
        return
    assert w.plan().judge_calls == 96
    line = w.lines()["right_wrong"]
    assert (line["difference"], line["verdict"]) == (pytest.approx(20.0), "better")


def test_no_version_judges_more_than_58_answers_before_every_version_has_judged_one(tmp_path: Path) -> None:
    w = World(tmp_path, target="undamaged")
    right_answers(w, 200, [10])
    w.run(workers=1)
    order = [version for version, _ in w.log]
    assert (order.count(A), order.count(B)) == (200, 200)
    assert max(order.index(A), order.index(B)) <= 58


@pytest.mark.parametrize(
    ("versions", "answers", "gain", "missing", "passes"),
    [
        pytest.param((A, B), 21, 1.0, 0, True, id="none missing"),
        # 20 answers gain 1 point and the missing one loses 70
        pytest.param((A, B), 21, 1.0, 1, False, id="one missing"),
        # A resample's mean is above 0 with up to 28 missing among its 100. The missing are binomial(100, 0.2): 98.0%
        # of resamples have 28 or fewer, more than the 97.5% below a 95% range's end, less than a 97.5% range's 98.75%.
        pytest.param((A, B), 100, 27.9, 20, True, id="above 0 at 95%"),
        pytest.param((A, B, C), 100, 27.9, 20, False, id="not above 0 at 97.5%"),
    ],
)
def test_one_missing_score_can_sink_a_candidate_and_is_held_to_the_same_range_level(
    tmp_path: Path, versions: tuple[str, ...], answers: int, gain: float, missing: int, passes: bool
) -> None:
    w = World(tmp_path, versions, target="undamaged", max_missing=0.2)
    right_answers(w, answers, *[[gain]] * (len(versions) - 1))
    fail(w, B, *[f"right-{i}" for i in range(missing)])
    report = w.report()
    candidate = report["candidates"][B]
    shown = candidate["lines"]["undamaged"]
    assert (shown["questions"], shown["low"], shown["verdict"]) == (answers - missing, pytest.approx(gain), "better")
    assert candidate["passes"] is passes
    others = versions[2:]
    assert report["chosen"] == (B if passes else C if others else None)
    assert says_it_lacks(report["reason"], B, missing) is (not passes)


def test_answers_judged_on_a_later_day_are_judged_as_of_the_first_runs_day(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    for case in w.cases:
        case["question"] += " by {today}?"
    assert w.run(max_usd=5).not_done > 0
    later = replace(w.runtime(), clock=FakeClock(datetime(2026, 11, 27, 9, 0, tzinfo=UTC)))
    out = api.judge_check(w.root, CalibrateRequest(config=w.config_path), {}, runtime=later)
    assert (out.done, out.not_done) == (80, 0)
    expected = sorted([f"question number-{i} by 2026-11-24?" for i in range(20)] * 2)
    for judge in w.judges.values():
        assert sorted(judge.questions) == expected
