"""``run_report.json``: written beside every finished result, read back only at a version this code knows."""

import json
from pathlib import Path
from typing import Any

import jsonschema  # type: ignore[import-untyped]
import pytest

from tests.release_run_fakes import Outside, attempt, golden_baseline, make_root, stop_at_the_cap, written
from webench.api.release_models import ReleaseResult
from webench.api.run_report import REPORT_FILE, RunReport, build_run_report, read_run_report
from webench.errors import CorruptRecord, RunReportSourceMissing, UnknownSchemaVersion

SCHEMA = Path(__file__).resolve().parents[1] / "docs" / "run-report.schema.json"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def report_of(root: Path) -> dict[str, Any]:
    return written(root, REPORT_FILE)


def test_a_passed_run_writes_a_report_that_follows_the_schema_and_points_to_each_step(root: Path) -> None:
    assert attempt(root, Outside()).result.result == "passed"
    report = report_of(root)
    result = written(root, "release_result.json")

    jsonschema.validate(report, json.loads(SCHEMA.read_text()))
    assert report["schema_version"] == 2
    assert (report["inputs"], report["result"]) == ("release_run.json", "release_result.json")
    assert (report["candidate"], report["router_eval"]) == ("candidate/candidate.json", "candidate/router_eval.json")
    for path in (report["inputs"], report["candidate"], report["router_eval"]):
        assert (root / "out" / path).is_file()
    [stage] = report["validation"]
    assert (stage["stage"], stage["arms"]) == ("pilot", ["base", "candidate", "alone"])
    assert (root / "out" / stage["outcome"]).is_file()
    assert (root / "out" / stage["report"]).is_file() and (root / "out" / stage["gate"]).is_file()
    assert report["gate"] == {"result": "passed", "failures": [], "stopped": None, "unchanged_against": None}
    pilot = {cost["step"]: cost for cost in report["cost"]}["pilot"]
    outcome = json.loads((root / "out" / stage["outcome"]).read_text())
    spend = outcome["spend"]["answers_usd"] + outcome["spend"]["judging_usd"]
    assert (pilot["estimate_usd"], pilot["actual_usd"]) == (outcome["estimate_usd"], pytest.approx(spend))
    assert pilot["estimate_usd"] > result["budget_bound_usd"] and pilot["actual_usd"] >= result["spent_usd"]
    assert pilot["actual_usd"] > 0


def test_build_and_router_eval_cost_nothing(root: Path) -> None:
    attempt(root, Outside())
    costs = {cost["step"]: cost for cost in report_of(root)["cost"]}
    assert set(costs) == {"build", "router_eval", "pilot"}
    for step in ("build", "router_eval"):
        assert (costs[step]["estimate_usd"], costs[step]["actual_usd"]) == (0, 0)


def test_an_unchanged_run_names_the_baseline_it_matches_and_has_no_validation(root: Path) -> None:
    assert attempt(root, Outside(baseline=golden_baseline())).result.result == "unchanged"
    report = report_of(root)

    assert report["gate"]["result"] == "unchanged" and report["gate"]["unchanged_against"] == "0.18.0"
    assert report["validation"] == []
    assert all(cost["actual_usd"] == 0 for cost in report["cost"])
    jsonschema.validate(report, json.loads(SCHEMA.read_text()))


def test_an_incomplete_run_has_a_report_with_its_stop_reason(root: Path) -> None:
    stop_at_the_cap(root)
    report = report_of(root)
    assert report["gate"]["result"] == "incomplete" and report["gate"]["stopped"]
    assert [stage["stage"] for stage in report["validation"]] == ["pilot"]


def test_a_run_that_errors_leaves_no_report_not_even_the_last_one(root: Path) -> None:
    stop_at_the_cap(root)
    assert (root / "out" / REPORT_FILE).is_file()

    def fall_over() -> None:
        raise RuntimeError("the worker pool fell over")

    with pytest.raises(RuntimeError):
        attempt(root, Outside(on_start=fall_over))
    assert not (root / "out" / REPORT_FILE).exists()
    assert not (root / "out" / "release_result.json").exists()


def test_a_rerun_that_reuses_a_finished_result_writes_its_report_again(root: Path) -> None:
    attempt(root, Outside())
    first = (root / "out" / REPORT_FILE).read_bytes()
    (root / "out" / REPORT_FILE).unlink()

    outside = Outside()
    assert attempt(root, outside).result.result == "passed" and outside.asked() == []
    assert (root / "out" / REPORT_FILE).read_bytes() == first


@pytest.mark.parametrize("missing", ["release_run.json", "candidate/candidate.json", "candidate/router_eval.json"])
def test_a_missing_source_file_is_an_error_not_a_partial_report(root: Path, missing: str) -> None:
    attempt(root, Outside())
    result = ReleaseResult.model_validate(written(root, "release_result.json"))
    (root / "out" / missing).unlink()
    with pytest.raises(RunReportSourceMissing, match=missing):
        build_run_report(root / "out", result)


def test_a_missing_pilot_report_is_an_error_when_the_run_was_piloted(root: Path) -> None:
    attempt(root, Outside())
    result = ReleaseResult.model_validate(written(root, "release_result.json"))
    (root / "out" / "validation" / "stages" / "pilot" / "report.json").unlink()
    with pytest.raises(RunReportSourceMissing, match="validation/stages/pilot/report.json"):
        build_run_report(root / "out", result)


def test_a_written_report_reads_back_equal(root: Path) -> None:
    attempt(root, Outside())
    path = root / "out" / REPORT_FILE
    assert read_run_report(path) == RunReport.model_validate(json.loads(path.read_bytes()))


@pytest.mark.parametrize("version", [1, 3, "2"])
def test_a_report_of_an_unknown_version_is_refused_with_the_file_and_both_versions(
    root: Path, tmp_path: Path, version: Any
) -> None:
    attempt(root, Outside())
    path = tmp_path / "other.json"
    path.write_text(json.dumps({**report_of(root), "schema_version": version}))
    with pytest.raises(UnknownSchemaVersion, match=rf"{path}.*schema_version {version!r}.*reads 2"):
        read_run_report(path)


@pytest.mark.parametrize("change", ["missing", "extra", "not-json"])
def test_a_damaged_report_is_refused_as_corrupt(root: Path, tmp_path: Path, change: str) -> None:
    attempt(root, Outside())
    data = report_of(root)
    if change == "missing":
        del data["gate"]
    if change == "extra":
        data["pull_request"] = "https://example.org/1"
    path = tmp_path / "damaged.json"
    path.write_text("{" if change == "not-json" else json.dumps(data))
    with pytest.raises(CorruptRecord, match=str(path)):
        read_run_report(path)


def test_a_missing_report_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RunReportSourceMissing):
        read_run_report(tmp_path / REPORT_FILE)


def test_the_checked_in_schema_is_the_one_the_model_makes() -> None:
    assert json.loads(SCHEMA.read_text()) == RunReport.model_json_schema(), (
        "docs/run-report.schema.json is stale: "
        "run `uv run python -m webench.api.run_report > docs/run-report.schema.json`"
    )


def test_a_rerun_of_a_finished_run_that_cant_build_its_report_leaves_none(root: Path) -> None:
    attempt(root, Outside())
    (root / "out" / "validation" / "stages" / "pilot" / "report.json").unlink()
    with pytest.raises(RunReportSourceMissing, match="validation/stages/pilot/report.json"):
        attempt(root, Outside())
    assert not (root / "out" / REPORT_FILE).exists()
