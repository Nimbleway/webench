"""`webench check`: health gates, the effort check and question quality, on fake run folders. Offline, no keys."""

import fcntl
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, T0, WRITER, FakeClock, config, manifest, prompt, response, verdict
from webench import api
from webench.check import CheckThresholds, check_of, is_saturated, load_check, render_check
from webench.check import data as check_data
from webench.check import report as check_report
from webench.check.gates import GATES, NO_CALL
from webench.cli import __main__ as cli
from webench.cli.settings import Check, Webench
from webench.errors import MixedScorerVersions, RepeatVerdictsMissing, UnknownCheckStage, UnreadableRelease
from webench.models import Response, Verdict
from webench.release import read_check_release
from webench.report import board
from webench.store import FileLock, RunFolder, atomic_write
from webench.store.folder import manifest_entries

LOW, HIGH = "exa.research@low", "exa.research@high"
FULL = {"factual_accuracy": 9.0, "coverage": 9.0, "hallucination": 9.0}


def ids(n: int) -> list[str]:
    return [f"q{i}" for i in range(1, n + 1)]


def write_run(
    root: Path,
    names: Sequence[str],
    prompt_ids: Sequence[str],
    responses: Sequence[Response],
    verdicts: Sequence[Verdict] = (),
) -> RunFolder:
    folder = RunFolder(root)
    root.mkdir(parents=True, exist_ok=True)
    folder.manifest.write_text(manifest(*names).model_dump_json())
    folder.prompts.write_text("".join(prompt(i).model_dump_json(by_alias=True) + "\n" for i in prompt_ids))
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in responses))
    if verdicts:
        path = folder.verdicts(SCORER)
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(v.model_dump_json() + "\n" for v in verdicts))
    return folder


def scored(r: Response, dims: dict[str, float] = FULL) -> Verdict:
    return verdict(r).model_copy(update={"dims": dims})


def answered(names: Sequence[str], prompt_ids: Sequence[str]) -> tuple[list[Response], list[Verdict]]:
    responses = [response(i, name) for name in names for i in prompt_ids]
    return responses, [scored(r) for r in responses]


def healthy(root: Path, n: int = 10) -> RunFolder:
    responses, verdicts = answered((LOW, HIGH), ids(n))
    return write_run(root, (LOW, HIGH), ids(n), responses, verdicts)


def test_a_healthy_run_passes_every_gate(tmp_path: Path) -> None:
    report = check_of(load_check(healthy(tmp_path)), CheckThresholds(), created_at=T0)
    assert report.passed
    assert [gate.name for gate in report.gates] == list(GATES)
    assert all(gate.passed and not gate.failures for gate in report.gates)
    assert {row.vendor_config: row.answered_share for row in report.health} == {LOW: 1.0, HIGH: 1.0}


def test_a_config_at_ninety_percent_answered_fails_and_is_named(tmp_path: Path) -> None:
    low, low_verdicts = answered((LOW,), ids(10))
    high = [response(i, HIGH) for i in ids(9)] + [response("q10", HIGH, status="vendor_error")]
    folder = write_run(tmp_path, (LOW, HIGH), ids(10), low + high, low_verdicts + [scored(r) for r in high[:9]])
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert not report.passed
    gate = next(gate for gate in report.gates if gate.name == "answered_share")
    assert gate.failures == [f"{HIGH}: answered 90.0% (9 of 10), under 95.0%"]


def test_unjudged_answers_lower_the_judged_share_and_vendor_errors_do_not(tmp_path: Path) -> None:
    ok = [response(i, LOW) for i in ids(9)]
    failed = response("q10", LOW, status="vendor_error")
    error = Verdict.model_validate({**verdict(ok[8]).model_dump(), "status": "error", "dims": {}, "error": "judge"})
    folder = write_run(tmp_path, (LOW,), ids(10), [*ok, failed], [scored(r) for r in ok[:7]] + [error])
    row = check_of(load_check(folder), CheckThresholds(), created_at=T0).health[0]
    assert (row.answered, row.vendor_error, row.judged, row.judge_errors, row.unjudged) == (9, 1, 7, 1, 2)
    assert row.answered_share == 0.9
    assert row.judged_share == round(7 / 9, 6)


def test_a_vendor_error_alone_keeps_the_judged_share_whole(tmp_path: Path) -> None:
    ok = [response(i, LOW) for i in ids(19)]
    folder = write_run(
        tmp_path, (LOW,), ids(20), [*ok, response("q20", LOW, status="vendor_error")], [verdict(r) for r in ok]
    )
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert report.health[0].judged_share == 1.0
    assert next(gate for gate in report.gates if gate.name == "judged_share").passed


def test_a_run_never_judged_fails_the_judged_gate(tmp_path: Path) -> None:
    folder = write_run(tmp_path, (LOW,), ids(2), [response(i, LOW) for i in ids(2)])
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert report.scorer_version is None
    gate = next(gate for gate in report.gates if gate.name == "judged_share")
    assert gate.failures == [f"{LOW}: judged 0.0% (0 of 2), under 95.0%"]


def effort_run(root: Path) -> RunFolder:
    """High beats low on 8 questions, loses on 2 and ties on 2."""
    names = (LOW, HIGH)
    low = [response(i, LOW) for i in ids(12)]
    high = [response(i, HIGH) for i in ids(12)]
    high_scores = [8.0] * 8 + [2.0] * 2 + [5.0] * 2
    verdicts = [verdict(r, coverage=5.0) for r in low] + [
        verdict(r, coverage=s) for r, s in zip(high, high_scores, strict=True)
    ]
    return write_run(root, names, ids(12), low + high, verdicts)


def test_effort_check_uses_a_sign_test_and_drops_ties(tmp_path: Path) -> None:
    report = check_of(load_check(effort_run(tmp_path)), CheckThresholds(), created_at=T0)
    [effort] = report.effort
    assert (effort.lower, effort.higher) == (LOW, HIGH)
    assert (effort.pairs, effort.wins, effort.losses) == (12, 8, 2)
    assert effort.sign_test_p == pytest.approx(2 * (1 + 10 + 45) / 2**10, abs=1e-4)
    assert effort.gain == pytest.approx((8 * 0.3 - 2 * 0.3) / 12, abs=1e-4)
    assert effort.verdict == "too early"


@pytest.mark.parametrize(
    ("thresholds", "expected"),
    [
        (CheckThresholds(min_effort_pairs=10, effort_alpha=0.2), "pass"),
        (CheckThresholds(min_effort_pairs=10), "not significant"),
    ],
)
def test_effort_verdict_follows_the_thresholds(tmp_path: Path, thresholds: CheckThresholds, expected: str) -> None:
    assert check_of(load_check(effort_run(tmp_path)), thresholds, created_at=T0).effort[0].verdict == expected


def test_effort_check_fails_when_high_is_not_better(tmp_path: Path) -> None:
    low, high = [response(i, LOW) for i in ids(3)], [response(i, HIGH) for i in ids(3)]
    verdicts = [verdict(r, coverage=8.0) for r in low] + [verdict(r, coverage=4.0) for r in high]
    folder = write_run(tmp_path, (LOW, HIGH), ids(3), low + high, verdicts)
    report = check_of(load_check(folder), CheckThresholds(min_effort_pairs=1), created_at=T0)
    assert report.effort[0].verdict == "fail"
    assert report.ladders[0].ordered is False


def test_spread_names_best_revisions_only_on_comparable_questions(tmp_path: Path) -> None:
    other = "you.research@low"
    configs = manifest_entries([config(LOW, revision=r) for r in range(4)] + [config(other)], WRITER)
    first, second, tied, solo = sorted(h for h, c in configs.items() if c.name == LOW)
    peer = next(h for h, c in configs.items() if c.name == other)
    responses = []
    verdicts = []
    for q, scores in (
        ("q1", {first: 5, second: 8, peer: 6}),
        ("q2", {second: 8, tied: 8, peer: 6}),
        ("q3", {solo: 10}),
    ):
        for h, value in scores.items():
            r = response(q, configs[h].name).model_copy(update={"vendor_config_hash": h})
            responses.append(r)
            verdicts.append(verdict(r, coverage=value))
    folder = write_run(tmp_path, (), ids(3), responses, verdicts)
    folder.manifest.write_text(manifest().model_copy(update={"vendor_configs": configs}).model_dump_json())
    out = api.check(folder.root)
    [quality] = json.loads(out.check_json.read_text())["quality"]
    assert quality["provider_hashes"] == {"exa": [first], "you": [peer]}
    assert quality["spread"] == {"n": 2, "mean": 0.2, "best_config_hashes": {"exa": [second, tied], "you": [peer]}}
    md = out.check_md.read_text()
    assert f"Lowest-tier representatives: exa ({LOW} [{first}]), you ({other})." in md
    assert f"spread (ties included): exa ({LOW} [{second}], {LOW} [{tied}]), you ({other})." in md


def test_imported_config_names_stay_in_one_markdown_cell(tmp_path: Path) -> None:
    folder = effort_run(tmp_path)
    data = json.loads(folder.manifest.read_text())
    for c in data["vendor_configs"].values():
        c["name"] += "|v\r\n2"
        c["vendor"] = "exa|import"
    folder.manifest.write_text(json.dumps(data))
    out = api.check(folder.root)
    md = out.check_md.read_text()
    high, low = (name + r"\|v 2" for name in (HIGH, LOW))
    assert f"| {high} | 12 |" in md
    assert f"| {high} | {low} | 12 |" in md
    assert rf"| exa\|import research | {low} 50.0, {high} 65.0 |" in md
    assert json.loads(out.check_json.read_text())["effort"][0]["higher"] == HIGH + "|v\r\n2"


def test_revisions_with_opposite_effort_results_name_the_selected_hashes(tmp_path: Path) -> None:
    configs = manifest_entries([config(name, revision=rev) for name in (LOW, HIGH) for rev in (1, 2)], WRITER)
    low, other_low = sorted(h for h, c in configs.items() if c.name == LOW)
    high, other_high = sorted(h for h, c in configs.items() if c.name == HIGH)
    responses = []
    verdicts = []
    for h, score in ((low, 5.0), (high, 8.0), (other_high, 3.0)):
        for q in ids(12):
            r = response(q, configs[h].name).model_copy(update={"vendor_config_hash": h})
            responses.append(r)
            verdicts.append(verdict(r, coverage=score))
    folder = write_run(tmp_path, (), ids(12), responses, verdicts)
    folder.manifest.write_text(manifest().model_copy(update={"vendor_configs": configs}).model_dump_json())
    out = api.check(folder.root, overrides={"min_effort_pairs": 10})
    report = json.loads(out.check_json.read_text())
    assert [(e["lower_hash"], e["higher_hash"], e["verdict"]) for e in report["effort"]] == [
        (low, high, "pass"),
        (low, other_high, "fail"),
    ]
    [ladder] = report["ladders"]
    assert ladder["config_hashes"] == {"low": low, "high": high}
    assert ladder["variant_hashes"] == {"low": [other_low], "high": [other_high]}
    assert report["quality"][0]["provider_hashes"] == {"exa": [low]}
    md = out.check_md.read_text()
    assert f"| {HIGH} [{high}] | {LOW} [{low}] | 12 | +30.0 | 12–0 | 0.0005 | pass |" in md
    assert f"| {HIGH} [{other_high}] | {LOW} [{low}] | 12 | -20.0 | 0–12 | 0.0005 | fail |" in md
    assert f"{LOW} [{low}] 50.0, {HIGH} [{high}] 80.0" in md
    assert f"{HIGH} [{other_high}] (high is scored by {HIGH} [{high}])" in md
    assert f"Lowest-tier representatives: exa ({LOW} [{low}])." in md
    assert f"| {LOW} [{other_low}] | 0 |" in md
    assert out.failures == [f"answered_share: {LOW} [{other_low}]: no settled call yet"]


@pytest.mark.parametrize(("high_score", "ordered"), [(0.6, True), (0.59999, False)])
def test_ladder_allows_a_one_point_drop_at_report_precision(tmp_path: Path, high_score: float, ordered: bool) -> None:
    low, high = response("q1", LOW), response("q1", HIGH)
    folder = write_run(
        tmp_path, (LOW, HIGH), ["q1"], [low, high], [verdict(low, coverage=0.7), verdict(high, coverage=high_score)]
    )
    [ladder] = check_of(load_check(folder), CheckThresholds(), created_at=T0).ladders
    assert ladder.ordered is ordered


def test_load_check_reads_one_verdict_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = healthy(tmp_path)
    reads = []
    read_bytes = Path.read_bytes

    def counted_read(path: Path) -> bytes:
        reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read)
    assert load_check(folder).verdicts
    assert reads.count(folder.verdicts(SCORER)) == 1


@pytest.mark.parametrize(
    ("fully_correct", "expected"),
    [
        ([True], None),
        ([True, True], True),
        ([True, False], False),
        ([True, True, False], False),
        ([True, True, True, False], True),
        ([True, True, False, False], False),
        ([True, True, True, True, False], True),
    ],
)
def test_saturation_allows_one_miss_from_four_vendors_up(fully_correct: list[bool], expected: bool | None) -> None:
    assert is_saturated(fully_correct) is expected


def test_saturation_reads_each_vendors_lowest_tier(tmp_path: Path) -> None:
    names = ("exa.research@low", "exa.research@high", "parallel.research@low", "you.research@medium")
    responses = [response(i, name) for name in names for i in ids(2)]
    verdicts = []
    for r in responses:
        easy = r.prompt_id == "q1" or r.vendor_config == "exa.research@high"
        verdicts.append(scored(r, FULL if easy else {"factual_accuracy": 3.0, "coverage": 9.0}))
    folder = write_run(tmp_path, names, ids(2), responses, verdicts)
    [quality] = check_of(load_check(folder), CheckThresholds(), created_at=T0).quality
    assert quality.tool == "research"
    assert (quality.saturation.checked, quality.saturation.saturated) == (2, 1)
    assert quality.saturation.prompt_ids == ["q1"]
    assert quality.spread is not None and quality.spread.n == 2


def test_friedman_and_spread_over_vendors(tmp_path: Path) -> None:
    names = ("a.research@low", "b.research@low", "c.research@low")
    scores = {"a": 9.0, "b": 6.0, "c": 3.0}
    responses = [response(i, name) for name in names for i in ids(6)]
    verdicts = [verdict(r, coverage=scores[r.vendor_config[0]]) for r in responses]
    folder = write_run(tmp_path, names, ids(6), responses, verdicts)
    [quality] = check_of(load_check(folder), CheckThresholds(), created_at=T0).quality
    assert quality.friedman is not None
    assert quality.friedman.n == 6 and quality.friedman.providers == ["a", "b", "c"]
    assert quality.friedman.statistic == pytest.approx(12.0)
    assert quality.spread is not None and quality.spread.mean == pytest.approx(0.6)


def vendors_run(root: Path, coverage: dict[str, Sequence[float]]) -> RunFolder:
    """One research config per vendor, scored ``coverage[vendor][i]`` on question i."""
    names = [f"{vendor}.research@low" for vendor in coverage]
    prompt_ids = ids(len(next(iter(coverage.values()))))
    responses = [response(i, name) for name in names for i in prompt_ids]
    verdicts = [
        scored(r, {**FULL, "coverage": coverage[r.vendor_config[0]][prompt_ids.index(r.prompt_id)]}) for r in responses
    ]
    return write_run(root, names, prompt_ids, responses, verdicts)


def question_gate(folder: RunFolder, name: str, **limits: float) -> tuple[bool, list[str]]:
    report = check_of(load_check(folder), CheckThresholds.model_validate(limits), created_at=T0)
    [gate] = [gate for gate in report.gates if gate.name == name]
    assert gate.passed or not report.passed
    return gate.passed, gate.failures


def test_the_gap_margin_is_half_the_95_range_of_the_middle_pair(tmp_path: Path) -> None:
    # b's coverage is 5.4 of 10 lower on every second question, a third of the quality: gaps of 0 and 0.18
    folder = vendors_run(tmp_path, {"a": [9.0, 9.0] * 5, "b": [9.0, 3.6] * 5})
    [quality] = check_of(load_check(folder), CheckThresholds(), created_at=T0).quality
    assert quality.gap_margin is not None
    assert (quality.gap_margin.pairs, quality.gap_margin.questions) == (1, 10)
    assert quality.gap_margin.margin == pytest.approx(1.96 * 0.094868 / 10**0.5, abs=1e-5)


def test_too_few_questions_fail_and_the_failure_says_how_many_would_do(tmp_path: Path) -> None:
    folder = vendors_run(tmp_path, {"a": [9.0, 9.0] * 15, "b": [9.0, 3.6] * 15})
    passed, failures = question_gate(folder, "gap_margin", max_gap_margin=0.03)
    assert not passed
    assert failures == [
        "research: a gap between two vendors may be off by 3.3 points on 30 questions, over 3.0; about 36 questions "
        "like these would do"
    ]
    assert question_gate(folder, "gap_margin", max_gap_margin=0.07) == (True, [])


def test_a_handful_of_questions_never_passes_by_luck(tmp_path: Path) -> None:
    folder = vendors_run(tmp_path, {"a": [9.0] * 29, "b": [6.0, 6.3] * 14 + [6.0]})
    assert question_gate(folder, "gap_margin", max_gap_margin=0.03) == (
        False,
        ["research: 29 questions with two vendors scored are too few to tell how far a gap may be off; ask 30 or more"],
    )


def test_the_middle_pair_decides_not_the_best_or_the_worst(tmp_path: Path) -> None:
    # gaps that vary by 0.02 (a and b), 0.18 (a and c) and 0.16 (b and c)
    folder = vendors_run(tmp_path, {"a": [9.0] * 30, "b": [9.0, 8.4] * 15, "c": [9.0, 3.6] * 15})
    [quality] = check_of(load_check(folder), CheckThresholds(), created_at=T0).quality
    assert quality.gap_margin is not None
    assert quality.gap_margin.pairs == 3
    assert quality.gap_margin.margin == pytest.approx(1.96 * 0.16 / 2 * (30 / 29) ** 0.5 / 30**0.5, abs=1e-4)


def test_the_question_gates_never_read_who_leads(tmp_path: Path) -> None:
    ahead = vendors_run(tmp_path / "ahead", {"a": [9.0, 9.0] * 15, "b": [9.0, 3.6] * 15})
    behind = vendors_run(tmp_path / "behind", {"a": [9.0, 3.6] * 15, "b": [9.0, 9.0] * 15})
    for name, limit in (("gap_margin", {"max_gap_margin": 0.03}), ("saturated_share", {"max_saturated_share": 0.3})):
        assert question_gate(ahead, name, **limit) == question_gate(behind, name, **limit)


def test_questions_nearly_every_vendor_answers_fail_the_saturated_gate(tmp_path: Path) -> None:
    folder = vendors_run(tmp_path, {"a": [9.0] * 10, "b": [9.0] * 5 + [3.0] * 5})
    assert question_gate(folder, "saturated_share", max_saturated_share=0.5) == (True, [])
    passed, failures = question_gate(folder, "saturated_share", max_saturated_share=0.33)
    assert not passed
    assert failures == [
        "research: 50.0% of the questions (5 of 10) are answered fully by nearly every vendor's lowest tier, over "
        "33.0%: they need harder ones"
    ]


@pytest.mark.parametrize("behind", [3.0, 6.0])
def test_a_gap_that_never_varies_says_nothing_of_its_range(tmp_path: Path, behind: float) -> None:
    folder = vendors_run(tmp_path, {"a": [3.0] * 30, "b": [behind] * 30})
    assert question_gate(folder, "gap_margin", max_gap_margin=0.03) == (
        False,
        ["research: two vendors are equally far apart on every question, so their gap's range can't be told"],
    )


def test_one_vendor_alone_cannot_pass_a_question_gate(tmp_path: Path) -> None:
    folder = healthy(tmp_path)
    limits = {"max_gap_margin": 0.03, "max_saturated_share": 0.33}
    assert question_gate(folder, "gap_margin", **limits)[1] == [
        "research: no two vendors scored on the same two questions"
    ]
    assert question_gate(folder, "saturated_share", **limits)[1] == ["research: no question with two vendors scored"]


def test_the_question_gates_run_only_when_their_limit_is_set(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    release = read_check_release(root / "release.toml")
    data = load_check(healthy(tmp_path))
    default = check_of(data, release.for_stage(None), created_at=T0)
    assert [gate.name for gate in default.gates] == list(GATES)
    stage = check_of(data, release.for_stage("vendor-questions"), created_at=T0)
    assert [gate.name for gate in stage.gates] == [*GATES, "gap_margin", "saturated_share"]


def test_friedman_needs_five_questions(tmp_path: Path) -> None:
    names = ("a.research@low", "b.research@low", "c.research@low")
    responses, verdicts = answered(names, ids(4))
    folder = write_run(tmp_path, names, ids(4), responses, verdicts)
    assert check_of(load_check(folder), CheckThresholds(), created_at=T0).quality[0].friedman is None


def test_judge_noise_baseline_from_repeat_verdicts(tmp_path: Path) -> None:
    names = ("a.research@low", "b.research@low")
    responses = [response(i, name) for name in names for i in ids(10)]
    first = [verdict(r, coverage=5.0) for r in responses]
    repeat = [verdict(r, coverage=6.0 if n % 2 else 4.0) for n, r in enumerate(responses)]
    folder = write_run(tmp_path, names, ids(10), responses, first)
    report = check_of(load_check(folder, repeat_verdicts=repeat), CheckThresholds(), created_at=T0)
    noise = report.quality[0].noise
    assert noise is not None
    assert noise.repeat_pairs == 20
    assert noise.per_answer_sd == pytest.approx(0.1 / 2**0.5, abs=1e-4)
    assert noise.providers == 2
    assert noise.observed_spread == 0.0
    assert 0 < noise.noise_only_spread < 0.2


def test_no_noise_baseline_without_repeat_verdicts(tmp_path: Path) -> None:
    assert check_of(load_check(healthy(tmp_path)), CheckThresholds(), created_at=T0).quality[0].noise is None


def test_a_run_in_progress_is_checked_and_marked(tmp_path: Path) -> None:
    responses, verdicts = answered((LOW,), ids(3))
    folder = write_run(tmp_path, (LOW,), ids(4), [*responses, response("q4", LOW, status="pending")], verdicts)
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert report.in_progress
    assert report.health[0].pending == 1
    assert report.health[0].answered_share == 1.0
    assert "In progress: 1 call pending" in render_check(report)


def test_thresholds_come_from_release_stage_then_flags(tmp_path: Path) -> None:
    release = tmp_path / "release.toml"
    release.write_text(
        "[check]\nmin_answered_share = 0.9\nmin_judged_share = 0.8\n\n[check.stages.probe]\nmin_judged_share = 0.5\n"
    )
    read = read_check_release(release)
    assert read.for_stage(None) == CheckThresholds(min_answered_share=0.9, min_judged_share=0.8)
    assert read.for_stage("probe") == CheckThresholds(min_answered_share=0.9, min_judged_share=0.5)
    with pytest.raises(UnknownCheckStage, match="pilot.*probe"):
        read.for_stage("pilot")


def test_a_bad_check_table_is_refused(tmp_path: Path) -> None:
    release = tmp_path / "release.toml"
    release.write_text("[check]\nmin_answered_share = 1.5\n")
    with pytest.raises(UnreadableRelease, match="check.min_answered_share"):
        read_check_release(release)


def test_the_repo_release_has_a_check_table() -> None:
    root = Path(__file__).resolve().parents[1]
    assert read_check_release(root / "release.toml").for_stage(None) == CheckThresholds()


def test_check_writes_both_files_and_echoes_thresholds(tmp_path: Path) -> None:
    folder = effort_run(tmp_path / "run")
    release = tmp_path / "release.toml"
    release.write_text("[check]\nmin_answered_share = 0.9\n\n[check.stages.probe]\nmin_effort_pairs = 10\n")
    out = api.check(folder.root, release=release, stage="probe", overrides={"effort_alpha": 0.2})
    assert isinstance(out, api.RunHealthOutcome)
    assert out.passed and out.check_json == folder.root / "check.json"
    written = json.loads(out.check_json.read_text())
    assert written["stage"] == "probe"
    assert written["thresholds"] == {
        "min_answered_share": 0.9,
        "min_judged_share": 0.95,
        "min_effort_pairs": 10,
        "effort_alpha": 0.2,
        "max_gap_margin": None,
        "max_saturated_share": None,
    }
    assert out.check_md.read_text() == SNAPSHOT


SNAPSHOT = """\
# Run check

Run 0123456789abcdef, scorer web-evals-v1.0@1.0.0, stage probe. Gates: **PASS**.

Thresholds: answered ≥ 90.0%, judged ≥ 95.0%; the effort verdict needs ≥ 10 pairs and p < 0.2.

## Health

| Vendor config | Asked | Answered | Failed | Pending | Judged | Judge errors | Answered share | Judged share \
| Score | Fully correct |
|---|---|---|---|---|---|---|---|---|---|---|
| exa.research@high | 12 | 12 | 0 | 0 | 12 | 0 | 100.0% | 100.0% | 65.0 | 0% |
| exa.research@low | 12 | 12 | 0 | 0 | 12 | 0 | 100.0% | 100.0% | 50.0 | 0% |

## Does effort pay?

| Higher | Lower | Pairs | Gain (pts) | Wins–losses | p | Verdict |
|---|---|---|---|---|---|---|
| exa.research@high | exa.research@low | 12 | +15.0 | 8–2 | 0.1094 | pass |

| Ladder | Score by tier | Tiers ordered |
|---|---|---|
| exa research | exa.research@low 50.0, exa.research@high 65.0 | yes |

## Question quality: research

Saturated: 0 of 0 questions (lower is better): fully correct at each scored vendor's lowest eligible tier, \
or of all but one of four or more.
Gap between two vendors: not measured (needs two vendors on two questions).
Vendor spread: none (needs two vendors on a question).
Lowest-tier representatives: exa (exa.research@low).
Friedman test: not run (needs 3 vendors on 5 questions).
Judge noise: no baseline (needs 10 repeat pairs on this tool's questions and two vendors).
"""


def test_cli_exits_one_when_a_gate_fails(tmp_path: Path) -> None:
    low, low_verdicts = answered((LOW,), ids(10))
    high = [response(i, HIGH) for i in ids(5)] + [response(i, HIGH, status="vendor_error") for i in ids(10)[5:]]
    folder = write_run(tmp_path / "run", (LOW, HIGH), ids(10), low + high, low_verdicts)
    assert cli.run(["check", "--run", str(folder.root)], root=tmp_path) == 1
    assert json.loads((folder.root / "check.json").read_text())["passed"] is False
    assert (folder.root / "CHECK.md").exists()


def test_cli_flags_override_the_release(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    low, low_verdicts = answered((LOW,), ids(10))
    high = [response(i, HIGH) for i in ids(9)] + [response("q10", HIGH, status="vendor_error")]
    folder = write_run(tmp_path / "run", (LOW, HIGH), ids(10), low + high, low_verdicts + [verdict(r) for r in high])
    argv = ["check", "--run", str(folder.root), "--min-answered-share", "0.9", "--min-judged-share", "0.9"]
    assert cli.run(argv, root=tmp_path) == 0
    assert "gates: PASS" in capsys.readouterr().out
    assert json.loads((folder.root / "check.json").read_text())["thresholds"]["min_answered_share"] == 0.9


def test_explicit_missing_release_cannot_pass_a_stricter_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    answered_rows, verdicts = answered((LOW,), ids(19))
    folder = write_run(
        tmp_path / "run", (LOW,), ids(20), [*answered_rows, response("q20", LOW, status="vendor_error")], verdicts
    )
    args = ["check", "--run", str(folder.root)]
    (tmp_path / "release.toml").write_text("[check]\nmin_answered_share = 1.0\n")
    assert cli.run(args, root=tmp_path) == 1
    reports = [folder.root / "check.json", folder.root / "CHECK.md"]
    previous = [p.read_bytes() for p in reports]
    missing = tmp_path / "typo.toml"
    assert cli.run([*args, "--release", str(missing)], root=tmp_path) == 2
    assert str(missing) in capsys.readouterr().err
    with pytest.raises(UnreadableRelease, match="typo.toml"):
        api.check(folder.root, release=missing)
    assert [p.read_bytes() for p in reports] == previous


def test_explicit_release_named_null_uses_the_supplied_file(tmp_path: Path) -> None:
    folder = healthy(tmp_path / "run")
    args = ["check", "--run", str(folder.root), "--release", "null"]
    assert cli.run(args, root=tmp_path) == 2
    assert not (folder.root / "check.json").exists()
    (tmp_path / "null").write_text("[check]\nmin_effort_pairs = 123\n")
    assert cli.run(args, root=tmp_path) == 0
    assert json.loads((folder.root / "check.json").read_text())["thresholds"]["min_effort_pairs"] == 123


def test_python_check_discovers_the_same_checkout_as_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = healthy(tmp_path / "run")
    (tmp_path / "data_sets").mkdir()
    (tmp_path / "vendor_configs.toml").touch()
    (tmp_path / "release.toml").write_text("[check]\nmin_effort_pairs = 123\n")
    monkeypatch.chdir(folder.root)
    assert api.check(folder.root).passed
    assert json.loads((folder.root / "check.json").read_text())["thresholds"]["min_effort_pairs"] == 123


def test_stage_named_null_applies_its_own_thresholds(tmp_path: Path) -> None:
    folder = healthy(tmp_path / "run")
    (tmp_path / "release.toml").write_text("[check.stages.null]\nmin_effort_pairs = 123\n")
    assert cli.run(["check", "--run", str(folder.root), "--stage", "null"], root=tmp_path) == 0
    report = json.loads((folder.root / "check.json").read_text())
    assert report["stage"] == "null" and report["thresholds"]["min_effort_pairs"] == 123


def test_default_python_check_ignores_unrelated_cwd_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = healthy(tmp_path / "run")
    (tmp_path / "release.toml").write_text("invalid TOML")
    monkeypatch.chdir(tmp_path)
    out = api.check(folder.root)
    assert json.loads(out.check_json.read_text())["thresholds"] == CheckThresholds().model_dump()


def test_check_settings_round_trip_explicit_none(tmp_path: Path) -> None:
    settings = Check(run=[tmp_path])
    assert Check.model_validate(settings.model_dump()) == settings
    assert Check.model_validate_json(settings.model_dump_json()) == settings
    command = Webench(_cli_parse_args=["check", "--run", str(tmp_path)])
    restored = Webench(_cli_parse_args=False, **command.model_dump(by_alias=True))
    assert restored.check == command.check == settings


@pytest.mark.parametrize(
    "flag", ["min-answered-share", "min-judged-share", "min-effort-pairs", "effort-alpha", "split"]
)
def test_cli_rejects_explicit_null_for_typed_check_options(
    tmp_path: Path, flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    run = healthy(tmp_path / "run").root
    assert cli.run(["check", "--run", str(run), f"--{flag}=null"], root=tmp_path) == 2
    assert f"check.{flag}" in capsys.readouterr().err
    assert not (run / "check.json").exists()


def test_cli_accepts_literal_scorer_and_repeat_file_named_null(tmp_path: Path) -> None:
    folder = healthy(tmp_path / "run")
    records = folder.verdicts(SCORER).read_text().replace(SCORER, "null")
    folder.verdicts("null").write_text(records)
    args = ["check", "--run", str(folder.root), "--scorer-version=null", "--repeat-verdicts", "null"]
    assert cli.run(args, root=tmp_path) == 2
    (tmp_path / "null").write_text(records)
    assert cli.run(args, root=tmp_path) == 0
    assert json.loads((folder.root / "check.json").read_text())["scorer_version"] == "null"


def test_check_holds_the_writer_lock_across_both_report_replacements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = healthy(tmp_path / "run")
    writes: list[str] = []
    descriptor = os.open(folder.root, os.O_RDONLY)
    try:

        def observe(path: Path, content: bytes) -> None:
            with pytest.raises(BlockingIOError):
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            writes.append(path.name)
            atomic_write(path, content)

        monkeypatch.setattr(check_report, "atomic_write", observe)
        assert api.check(folder.root, root=tmp_path).passed
        assert writes == ["check.json", "CHECK.md"]
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(descriptor)


def test_missing_target_of_default_release_is_a_configuration_error(tmp_path: Path) -> None:
    folder = healthy(tmp_path / "run")
    (tmp_path / "release.toml").symlink_to(tmp_path / "missing.toml")
    with pytest.raises(UnreadableRelease):
        api.check(folder.root, root=tmp_path)
    assert cli.run(["check", "--run", str(folder.root)], root=tmp_path) == 2
    assert not (folder.root / "check.json").exists()


def test_cli_reports_an_unknown_stage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = healthy(tmp_path / "run")
    assert cli.run(["check", "--run", str(folder.root), "--stage", "nope"], root=tmp_path) == 2
    assert "no [check.stages.nope]" in capsys.readouterr().err


def test_a_score_is_rounded_once_for_display(tmp_path: Path) -> None:
    responses = [response(i, LOW) for i in ids(2)]
    verdicts = [verdict(responses[0], coverage=9.0), verdict(responses[1], coverage=9.0508)]
    report = check_of(
        load_check(write_run(tmp_path, (LOW,), ids(2), responses, verdicts)), CheckThresholds(), created_at=T0
    )
    assert "| 90.3 |" in render_check(report)


@pytest.mark.parametrize(("answered_of_ten", "passes"), [(7, True), (6, False)])
def test_a_gate_compares_the_exact_share(tmp_path: Path, answered_of_ten: int, passes: bool) -> None:
    ok = [response(i, LOW) for i in ids(answered_of_ten)]
    failed = [response(i, LOW, status="vendor_error") for i in ids(10)[answered_of_ten:]]
    folder = write_run(tmp_path, (LOW,), ids(10), ok + failed, [scored(r) for r in ok])
    report = check_of(load_check(folder), CheckThresholds(min_answered_share=0.7), created_at=T0)
    assert report.gates[0].passed is passes


def test_a_share_just_under_the_bar_is_not_rounded_up_to_it(tmp_path: Path) -> None:
    ok = [response(i, LOW) for i in ids(2)]
    folder = write_run(
        tmp_path, (LOW,), ids(3), [*ok, response("q3", LOW, status="vendor_error")], [scored(ok[0]), scored(ok[1])]
    )
    report = check_of(load_check(folder), CheckThresholds(min_answered_share=0.666667), created_at=T0)
    assert report.gates[0].failures == [f"{LOW}: answered 66.66667% (2 of 3), under 66.66670%"]


def test_a_config_is_not_owed_another_tools_prompts(tmp_path: Path) -> None:
    folder = healthy(tmp_path, 2)
    with folder.prompts.open("a") as handle:
        handle.write(prompt("s1", "search").model_dump_json(by_alias=True) + "\n")
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert [row.not_asked for row in report.health] == [0, 0]
    assert report.not_asked == 0


def test_a_config_is_not_owed_another_tiers_prompts(tmp_path: Path) -> None:
    low, high = response("q1", LOW), response("q2", HIGH)
    folder = write_run(tmp_path, (LOW, HIGH), (), [low, high], [scored(low), scored(high)])
    hinted = manifest(LOW, HIGH).model_copy(update={"tier_hint_table": {"low": [LOW], "high": [HIGH]}})
    folder.manifest.write_text(hinted.model_dump_json())
    lines = [prompt("q1", tier_hint="low"), prompt("q2", tier_hint="high")]
    folder.prompts.write_text("".join(line.model_dump_json(by_alias=True) + "\n" for line in lines))
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert [(row.answered, row.not_asked) for row in report.health] == [(1, 0), (1, 0)]


def test_calls_not_asked_yet_are_counted_and_shown(tmp_path: Path) -> None:
    responses, verdicts = answered((LOW,), ids(3))
    folder = write_run(tmp_path / "run", (LOW,), ids(4), responses, verdicts)
    report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert report.not_asked == 1 and not report.in_progress
    assert "Not asked yet: 1 call" in render_check(report)
    assert api.check(folder.root, root=tmp_path).not_asked == 1


def test_effort_fails_when_the_higher_tier_loses_significantly_more_often(tmp_path: Path) -> None:
    low, high = [response(i, LOW) for i in ids(12)], [response(i, HIGH) for i in ids(12)]
    verdicts = [verdict(r, coverage=5.0) for r in low] + [
        verdict(r, coverage=score) for r, score in zip(high, [10.0] * 2 + [4.5] * 10, strict=True)
    ]
    folder = write_run(tmp_path, (LOW, HIGH), ids(12), low + high, verdicts)
    [effort] = check_of(load_check(folder), CheckThresholds(min_effort_pairs=10), created_at=T0).effort
    assert effort.gain > 0 and (effort.wins, effort.losses) == (2, 10) and effort.sign_test_p < 0.05
    assert effort.verdict == "fail"


def test_a_config_with_no_prompt_of_its_own_in_the_split_fails_no_gate(tmp_path: Path) -> None:
    low, high = response("q1", LOW), response("q2", HIGH)
    folder = write_run(tmp_path, (LOW, HIGH), (), [low, high], [scored(low), scored(high)])
    hinted = manifest(LOW, HIGH).model_copy(update={"tier_hint_table": {"low": [LOW], "high": [HIGH]}})
    folder.manifest.write_text(hinted.model_dump_json())
    lines = [prompt("q1", split="pick", tier_hint="low"), prompt("q2", tier_hint="high")]
    folder.prompts.write_text("".join(line.model_dump_json(by_alias=True) + "\n" for line in lines))
    assert check_of(load_check(folder), CheckThresholds(), created_at=T0, split="test").passed


def test_a_run_holding_the_folders_lock_is_in_progress(tmp_path: Path) -> None:
    folder = healthy(tmp_path)
    assert not check_of(load_check(folder), CheckThresholds(), created_at=T0).in_progress
    with FileLock(folder.responses, owner="webench run", clock=FakeClock()):
        report = check_of(load_check(folder), CheckThresholds(), created_at=T0)
    assert report.in_progress and report.running and report.pending == 0
    assert "In progress: a run is writing to this folder, 0 calls pending" in render_check(report)


def test_a_release_that_is_a_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(UnreadableRelease, match="a directory"):
        read_check_release(tmp_path)


def test_a_check_setting_that_is_not_a_table_is_refused(tmp_path: Path) -> None:
    release = tmp_path / "release.toml"
    release.write_text("check = false\n")
    with pytest.raises(UnreadableRelease, match="check"):
        read_check_release(release)


def test_a_missing_repeat_verdicts_file_is_refused(tmp_path: Path) -> None:
    folder = healthy(tmp_path / "run")
    with pytest.raises(RepeatVerdictsMissing, match="nope.jsonl"):
        api.check(folder.root, repeat_verdicts=tmp_path / "nope.jsonl")


def test_repeat_verdicts_of_another_scorer_are_refused(tmp_path: Path) -> None:
    responses, verdicts = answered((LOW,), ids(2))
    folder = write_run(tmp_path, (LOW,), ids(2), responses, verdicts)
    with pytest.raises(MixedScorerVersions, match="other-judge"):
        load_check(folder, repeat_verdicts=[verdict(responses[0], version="other-judge")])


def test_a_response_repeated_twice_is_one_noise_pair(tmp_path: Path) -> None:
    names = ("a.research@low", "b.research@low")
    responses = [response(i, name) for name in names for i in ids(4)]
    folder = write_run(tmp_path, names, ids(4), responses, [verdict(r, coverage=5.0) for r in responses])
    repeat = [verdict(r, coverage=6.0) for r in responses] * 2
    report = check_of(load_check(folder, repeat_verdicts=repeat), CheckThresholds(), created_at=T0)
    assert report.quality[0].noise is None
    assert "Judge noise: no baseline (needs 10 repeat pairs" in render_check(report)


def test_a_selection_with_no_call_to_check_fails(tmp_path: Path) -> None:
    report = check_of(load_check(healthy(tmp_path)), CheckThresholds(), created_at=T0, split="pick")
    assert not report.passed
    assert report.gates[0].failures == [NO_CALL]


def test_a_run_that_finishes_while_it_is_read_is_still_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = healthy(tmp_path)
    lock = FileLock(folder.responses, owner="webench run", clock=FakeClock())
    lock.__enter__()
    read = board.load_run_with_verdict_lines

    def read_then_finish(*args: Any, **kwargs: Any) -> Any:
        run = read(*args, **kwargs)
        lock.__exit__(None, None, None)
        return run

    monkeypatch.setattr(check_data, "load_run_with_verdict_lines", read_then_finish)
    assert check_of(load_check(folder), CheckThresholds(), created_at=T0).running


def test_a_run_that_starts_while_it_is_read_is_in_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = healthy(tmp_path)
    lock = FileLock(folder.responses, owner="webench run", clock=FakeClock())
    read = board.load_run_with_verdict_lines

    def read_then_start(*args: Any, **kwargs: Any) -> Any:
        run = read(*args, **kwargs)
        lock.__enter__()
        return run

    monkeypatch.setattr(check_data, "load_run_with_verdict_lines", read_then_start)
    try:
        assert check_of(load_check(folder), CheckThresholds(), created_at=T0).running
    finally:
        lock.__exit__(None, None, None)


def test_a_release_that_cannot_be_reached_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = tmp_path / "locked" / "release.toml"
    stat = Path.stat

    def denied(self: Path, **kwargs: Any) -> Any:
        if self == release:
            raise PermissionError(13, "Permission denied")
        return stat(self, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(UnreadableRelease, match="Permission denied"):
        read_check_release(root=release.parent)


def test_no_release_file_gives_the_defaults(tmp_path: Path) -> None:
    assert read_check_release(root=tmp_path).for_stage(None) == CheckThresholds()
