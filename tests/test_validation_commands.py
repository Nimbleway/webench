"""``validate``: run, judge, report and gate in one call, against fake workers and a fake judge."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.fixtures import FakeClock
from tests.judge_fakes import FakeJudge, scorer
from tests.storage_fakes import MemoryStore
from tests.validation_fakes import (
    ROWS,
    SHIPPED,
    FakeBaseline,
    FakeWheels,
    Workers,
    candidate_folder,
    checkout,
    data_sets,
    git,
    ports,
)
from webench.api import validation as validation_api
from webench.cli.__main__ import run as run_cli
from webench.cli.settings import Webench
from webench.errors import (
    BaseNotPinned,
    CandidateBuildFailed,
    CandidateCheckoutMismatch,
    CandidateSourceAmbiguous,
    IdenticalCandidate,
    InvalidAgentConfigs,
    InvalidEvidencePolicy,
    InvalidLocation,
    SpendCapMissing,
    UnreadableRelease,
    UploadOntoItself,
)
from webench.hashing import sha256_hex
from webench.models import Response, Verdict
from webench.rules import final_responses
from webench.scoring.policy import EvidencePolicy
from webench.storage import upload_folder
from webench.store import RunFolder, read_jsonl
from webench.validation.commands import ValidateOutcome, ValidatePlan, ValidationRuntime, plan_validation, validate
from webench.validation.environments import CandidateInstall
from webench.validation.gate import GateResult
from webench.validation.manifest import read_validation
from webench.validation.setup import ValidateRequest
from webench.validation.stage_spend import StageSpend
from webench.validation.thresholds import Thresholds

SETTINGS = """
requirements = ["anthropic==2.18.0"]

[[model]]
name = "claude-sonnet-5-5"
budget_usd = 0.36
price_in_per_m = 2.0
price_out_per_m = 10.0

[[model]]
name = "gpt-6.1-sol"
budget_usd = 0.083
price_in_per_m = 2.0
price_out_per_m = 10.0
"""
FOUR_PER_TOOL = [{**row, "id": f"{row['id'][0]}{n}"} for n in range(1, 5) for row in ROWS]  # s1 e1 b1 r1 s2 ...
PICKS = [{**row, "id": f"p{row['id']}", "split": "pick"} for row in ROWS]  # first in the file: never asked


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repo root with the agent settings, a suite of four questions per tool after four pick questions, and a
    WebRouter checkout for the candidate."""
    data_sets(tmp_path, [*PICKS, *FOUR_PER_TOOL])
    (tmp_path / "agent_configs.toml").write_text(SETTINGS)
    (tmp_path / "release.toml").write_text(CAPS)
    checkout(tmp_path / "webrouter")
    return tmp_path


CAPS = "[validation.max_usd]\npilot = 15.0\nhalf = 80.0\nfull = 260.0\n"


def request(root: Path, stage: str = "pilot", **over: Any) -> ValidateRequest:
    fields: dict[str, Any] = {"stage": stage, "suite": "fresh", "baseline": "0.18.0", "cache": root / ".cache"}
    fields |= {"candidate_checkout": root / "webrouter", "candidate_release": "0.2.0"}
    return ValidateRequest.model_validate({**fields, **over})


def runtime_of(workers: Workers | None = None, judging: FakeJudge | None = None, **over: Any) -> ValidationRuntime:
    fields: dict[str, Any] = {
        "start": lambda *_: workers or Workers(),
        "scorer": lambda env, policy: scorer(judging or FakeJudge(), policy=policy),
        "clock": FakeClock(),
        "versions": lambda: {"webench": "0.1.0"},
        "builds": ports(),
    }
    return ValidationRuntime(**{**fields, **over})


def plan_of(root: Path, req: ValidateRequest) -> ValidatePlan:
    return plan_validation(root, req, runtime_of())


def run(root: Path, workers: Workers | None = None, judging: FakeJudge | None = None, **over: Any) -> ValidateOutcome:
    return validate(root, request(root, **over), {}, runtime_of(workers, judging))


def report_of(outcome: ValidateOutcome) -> dict[str, Any]:
    return json.loads((outcome.run_dir / "stages" / outcome.gate.stage / "report.json").read_text())  # type: ignore[no-any-return]


def test_the_plan_says_what_would_be_asked_and_spends_nothing(root: Path) -> None:
    plan = plan_of(root, request(root))
    assert plan.run_dir.parent == root / "runs" / "validation" and not plan.run_dir.exists()
    assert (plan.questions, plan.answers_to_make) == (8, 48)  # two test questions per tool, two models, three sides
    assert plan.agent_configs == [
        f"{m}@{s}" for m in ("claude-sonnet-5-5", "gpt-6.1-sol") for s in ("base", "candidate", "alone")
    ]
    assert plan.budget_bound_usd == pytest.approx(8 * 3 * (0.36 + 0.083))
    assert plan_of(root, request(root, models=["gpt-6.1-sol"])).agent_configs == [
        "gpt-6.1-sol@base",
        "gpt-6.1-sol@candidate",
        "gpt-6.1-sol@alone",
    ]
    with pytest.raises(InvalidAgentConfigs, match="gpt-9"):
        plan_of(root, request(root, models=["gpt-9"]))


def test_a_pilot_asks_the_test_questions_judges_reports_and_gates(root: Path) -> None:
    workers = Workers()
    outcome = run(root, workers)
    assert (outcome.answered, outcome.lost, outcome.not_asked, outcome.scored, outcome.unscored) == (48, 0, 0, 48, 0)
    assert len(workers.asked()) == 8 and not any(asked.startswith("p") for asked in workers.asked())
    assert (
        outcome.gate.passed
        and outcome.exit_code == 0
        and (outcome.run_dir / "stages" / outcome.gate.stage / "gate.json").exists()
    )
    assert report_of(outcome)["questions"] == 8
    candidate = next(
        c for c in read_validation(RunFolder(outcome.run_dir)).agent_configs.values() if c.side == "candidate"
    )
    assert (candidate.webrouter, candidate.release) == (
        "git:" + git(root / "webrouter", "rev-parse", "HEAD")[:12],
        "0.2.0",
    )


def test_a_stage_explains_its_candidate_and_the_agent_alone_against_the_base(root: Path) -> None:
    run(root)
    git(root / "webrouter", "commit", "-q", "--allow-empty", "-m", "two")
    outcome = run(root)
    stage = outcome.run_dir / "stages" / "pilot"
    assert outcome.explained.files == [stage / "explain.json", stage / "explain.md"]
    contrasts = json.loads((stage / "explain.json").read_text())["contrasts"]
    assert {(c["contrast"]["later"], c["contrast"]["reference"], c["pairs"]) for c in contrasts} == {
        ("candidate", "base", 16),
        ("alone", "base", 16),
    }


def test_a_stage_that_judged_nothing_is_not_explained_on_earlier_verdicts(root: Path) -> None:
    run(root)
    outcome = run(root, judge=False)
    assert (outcome.explained.files, outcome.explained.skipped) == ([], "this run judged no answer")


def test_the_same_command_again_asks_nothing_and_half_keeps_the_pilots_answers(root: Path) -> None:
    run(root)
    again = Workers()
    assert run(root, again).scored == 48 and again.sessions == {}
    assert plan_of(root, request(root, "half")).answers_to_make == 48  # the pilot's 48 are done
    outcome = run(root, stage="half")
    assert (
        outcome.answered == 48
        and len(final_responses(read_jsonl(RunFolder(outcome.run_dir).responses, Response))) == 96
    )


def test_the_folder_is_the_suite_and_requirements_and_name(root: Path) -> None:
    first = plan_of(root, request(root)).run_dir
    assert plan_of(root, request(root, name="again")).run_dir.name == first.name + "-again"
    (root / "agent_configs.toml").write_text(SETTINGS.replace("anthropic==2.18.0", "anthropic==3.0.0"))
    assert plan_of(root, request(root)).run_dir != first


def test_a_new_candidate_commit_is_compared_on_its_own(root: Path) -> None:
    """The folder is the suite's, so it outlives a candidate: the next commit is compared with the base alone."""
    run(root)
    git(root / "webrouter", "commit", "-q", "--allow-empty", "-m", "two")
    outcome = run(root)
    assert outcome.answered == 16 and outcome.gate.passed  # the new candidate's answers; the base's are kept
    assert {m["candidate_config"]["webrouter"] for m in report_of(outcome)["models"]} == {
        "git:" + git(root / "webrouter", "rev-parse", "HEAD")[:12]
    }


def test_a_checkout_with_changes_stops_before_any_answer(root: Path) -> None:
    (root / "webrouter" / "pyproject.toml").write_text("changed")
    workers = Workers()
    with pytest.raises(CandidateCheckoutMismatch):
        run(root, workers)
    assert workers.sessions == {} and not (root / "runs").exists()


def test_the_spend_cap_reaches_the_run(root: Path) -> None:
    outcome = run(root, Workers(cost=0.01), max_usd=0.05)
    assert outcome.stopped is not None and "cap" in outcome.stopped and outcome.not_asked and outcome.exit_code == 1


def test_answers_only_after_a_judged_pilot_reports_and_gates_without_quality(root: Path) -> None:
    """Not on the earlier verdicts: they aren't this run's, and under two policies they wouldn't even be one set."""
    run(root)
    run(root, evidence=EvidencePolicy(exclude=("exa",)))
    judge = FakeJudge()
    outcome = run(root, judging=judge, judge=False)
    assert (outcome.scorer_version, report_of(outcome)["scorer_version"], report_of(outcome)["pooled"]) == (
        None,
        None,
        None,
    )
    assert (outcome.scored, outcome.unscored, judge.gathered) == (0, 48, [])
    assert not outcome.gate.passed and outcome.exit_code == 1


def test_the_evidence_policy_reaches_the_scorer_and_own_evidence_never_passes(root: Path) -> None:
    policy = EvidencePolicy(exclude=("exa",), allow_own=True)
    outcome = run(root, evidence=policy)
    assert outcome.scorer_version is not None and outcome.scorer_version.endswith("+no-exa+own-evidence")
    assert report_of(outcome)["evidence"] == {"exclude": ["exa"], "allow_own": True} and outcome.scored == 48
    assert any("own-evidence" in failure for failure in outcome.gate.failures) and outcome.exit_code == 1


def test_an_answer_that_never_came_is_exit_1_even_when_the_gate_passes() -> None:
    fields: dict[str, Any] = {"run_dir": Path("runs"), "answered": 32, "failed": 0, "not_asked": 0, "stopped": None}
    fields |= {"stage": "half", "passed": True}
    fields |= {"spent_usd": 1.0, "scorer_version": "v", "scored": 32, "unscored": 0}
    fields |= {"gate": GateResult(stage="half", passed=True, failures=[], thresholds=Thresholds())}
    fields |= {"estimate_usd": 1.0, "spend": StageSpend(answers_usd=1.0, judging_usd=0.0), "max_usd": 80.0}
    fields |= {"spend_by_config": {}, "baseline": "0.18.0", "candidate_release": "0.1.9"}
    finished = ValidateOutcome(**fields, lost=0, unfinished=False)
    lost_one = ValidateOutcome(**fields, lost=1, unfinished=True)
    assert (finished.exit_code, lost_one.exit_code) == (0, 1)


def test_the_api_builds_the_production_runtime_with_process_workers() -> None:
    from webench import api
    from webench.validation.process import process_workers

    assert api.validation_runtime().start is process_workers


def test_a_run_judges_only_its_own_answers_not_an_earlier_candidates(root: Path) -> None:
    run(root)
    git(root / "webrouter", "commit", "-q", "--allow-empty", "-m", "two")
    outcome = run(root, evidence=EvidencePolicy(exclude=("exa",)))  # a new policy: a new, empty verdict file
    assert outcome.scored == 48  # the base's, alone's and the new candidate's 16, not the earlier candidate's too
    assert len(read_jsonl(RunFolder(outcome.run_dir).verdicts(outcome.scorer_version or ""), Verdict)) == 48


def test_an_unusable_policy_or_cap_is_refused_before_anything_is_asked(root: Path) -> None:
    def refuse(env: Any, policy: EvidencePolicy) -> Any:
        raise InvalidEvidencePolicy("evidence provider 'exaa' is unknown")

    workers = Workers()
    runtime = runtime_of(workers, scorer=refuse)
    with pytest.raises(InvalidEvidencePolicy):
        validate(root, request(root, evidence=EvidencePolicy(exclude=("exaa",))), {}, runtime)
    assert workers.sessions == {} and not (root / "runs").exists()
    for cap in (0, -1):
        with pytest.raises(ValidationError, match="max_usd"):
            request(root, max_usd=cap)


def test_a_run_that_judged_nothing_reports_no_scorer_version(root: Path) -> None:
    outcome = run(root, Workers(ok=False))  # no ok answer: nothing for the judge, so no verdict file
    assert outcome.scorer_version is None and report_of(outcome)["scorer_version"] is None


@pytest.mark.parametrize("baseline", [">=0.18", "webrouter[all]==0.18.0", "~=0.18.0", "0.18/../x"])
def test_a_baseline_that_isnt_one_version_is_refused(root: Path, baseline: str) -> None:
    """The base's build is in its agent config's hash: a range could resolve to another build on resume."""
    with pytest.raises(BaseNotPinned, match="one release"):
        plan_of(root, request(root, baseline=baseline))


def candidate_request(root: Path, **over: Any) -> dict[str, Any]:
    folder = candidate_folder(root / "candidate")
    return {"candidate": str(folder), "candidate_checkout": None, "candidate_release": None, **over}


def test_no_baseline_given_takes_the_latest_release_and_records_it(root: Path) -> None:
    builds = ports(FakeBaseline(latest="0.19.0", release="0.1.4"))
    planned = plan_validation(root, request(root, baseline=None), runtime_of(builds=builds))
    assert (planned.baseline, planned.base_release) == ("0.19.0", "0.1.4")
    outcome = validate(root, request(root, baseline=None), {}, runtime_of(builds=builds))
    base = next(c for c in read_validation(RunFolder(outcome.run_dir)).agent_configs.values() if c.side == "base")
    assert (base.webrouter, base.release) == ("webrouter[all]==0.19.0", "0.1.4")


def dataset(folder: Path, rows: list[dict[str, str]]) -> Path:
    folder.mkdir(parents=True)
    body = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (folder / "questions.jsonl").write_bytes(body)
    tools = json.dumps(sorted({row["tool"] for row in rows}))
    (folder / "manifest.toml").write_text(
        f'[[files]]\nname = "questions.jsonl"\nsha256 = "{sha256_hex(body)}"\nsource = "own"\nlicense = "own"\n'
        f"tools = {tools}\n"
    )
    return folder


def test_a_suite_from_a_dataset_location_asks_its_test_questions(root: Path) -> None:
    folder = dataset(root / "held-out" / "v1", [*PICKS, *FOUR_PER_TOOL])
    workers = Workers()
    outcome = run(root, workers, suite=str(folder))
    assert outcome.run_dir.name.startswith("v1-") and outcome.gate.passed
    assert workers.asked() == {f"{tool}{n}" for tool in "sebr" for n in (1, 2)}
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/validation/v1", store=store)
    from_s3 = validate(
        root, request(root, suite="s3://bucket/validation/v1"), {}, runtime_of(builds=ports(store=store))
    )
    assert from_s3.run_dir == outcome.run_dir  # the same questions: the same folder, nothing asked again


def test_a_dry_run_builds_plans_and_spends_nothing_with_no_keys(root: Path) -> None:
    wheels, workers = FakeWheels(), Workers()
    planned = plan_validation(
        root, request(root, **candidate_request(root)), runtime_of(workers, builds=ports(wheels=wheels))
    )
    assert len(wheels.built) == 1 and workers.sessions == {} and not (root / "runs").exists()
    assert (planned.replaced, planned.kept, planned.identical) == (["tool_table.json"], ["provider_table.json"], False)
    assert planned.candidate.startswith("built:0.18.0+") and planned.candidate_release.startswith("0.1.3+")
    assert (planned.max_usd, planned.answers_to_make) == (15.0, 48)


def test_a_candidate_and_a_checkout_together_are_refused(root: Path) -> None:
    for over in (
        {"candidate": str(candidate_folder(root / "candidate"))},
        {"candidate_checkout": None},
        {**candidate_request(root), "candidate_release": "0.2.0"},
        {"allow_identical": True},
    ):
        with pytest.raises(CandidateSourceAmbiguous):
            plan_of(root, request(root, **over))


def test_no_cap_given_and_none_in_release_toml_is_refused_and_max_usd_overrides_it(root: Path) -> None:
    assert plan_of(root, request(root, stage="half")).max_usd == 80.0
    assert plan_of(root, request(root, max_usd=3.0)).max_usd == 3.0
    (root / "release.toml").unlink()
    with pytest.raises(SpendCapMissing):
        plan_of(root, request(root))


def test_a_pilot_from_a_candidate_folder_judges_reports_gates_and_uploads_with_an_index(root: Path) -> None:
    started: list[CandidateInstall] = []

    def start(root_: Path, env: Any, requirements: Any, install: CandidateInstall, logs: Path) -> Workers:
        started.append(install)
        (logs / "w.log").parent.mkdir(parents=True, exist_ok=True)
        (logs / "w.log").write_text("stderr")
        return Workers()

    results = root / "results"
    outcome = validate(
        root, request(root, **candidate_request(root), results=str(results)), {}, runtime_of(start=start)
    )
    assert outcome.gate.passed and outcome.scored == 48 and not outcome.a_a_check
    assert started[0].wheel is not None and started[0].wheel.is_file() and started[0].checkout is None
    index = {entry["name"] for entry in json.loads((results / "index.json").read_text())["files"]}
    built = next((outcome.run_dir / "candidate").iterdir())
    assert {
        "stages/pilot/report.json",
        "stages/pilot/gate.json",
        "validation.json",
        f"candidate/{built.name}/build.json",
    } <= index
    assert f"candidate/{built.name}/tool_table.json" in index and f"candidate/{built.name}/candidate.json" in index
    assert not any(name.startswith(("logs/", "locks/")) for name in index) and not (results / "logs").exists()
    candidate = next(
        c for c in read_validation(RunFolder(outcome.run_dir)).agent_configs.values() if c.side == "candidate"
    )
    assert candidate.webrouter == f"built:0.18.0+{built.name}" and candidate.release == f"0.1.3+{built.name}"


def test_an_identical_candidate_runs_only_when_allowed_and_the_report_says_its_an_a_a_check(root: Path) -> None:
    folder = candidate_folder(root / "same", {"tool_table.json": (SHIPPED / "tool_table.json").read_bytes()})
    over: dict[str, Any] = {"candidate": str(folder), "candidate_checkout": None, "candidate_release": None}
    with pytest.raises(IdenticalCandidate):
        run(root, **over)
    outcome = run(root, **over, allow_identical=True)
    assert outcome.a_a_check and report_of(outcome)["a_a_check"] is True


def test_a_crashed_run_uploads_what_it_has_without_an_index(root: Path) -> None:
    def crash(*_: Any) -> Workers:
        raise RuntimeError("the worker pool fell over")

    results = root / "results"
    with pytest.raises(RuntimeError):
        validate(root, request(root, **candidate_request(root), results=str(results)), {}, runtime_of(start=crash))
    assert (results / "validation.json").is_file() and not (results / "index.json").exists()


def test_settings_with_no_model_on_the_webrouter_arm_are_refused_before_the_candidate_is_built(root: Path) -> None:
    (root / "agent_configs.toml").write_text(
        SETTINGS.replace("price_out_per_m = 10.0", 'arms = ["alone"]\nprice_out_per_m = 10.0')
    )
    folder = candidate_folder(root / "same", {"tool_table.json": (SHIPPED / "tool_table.json").read_bytes()})
    over: dict[str, Any] = {"candidate": str(folder), "candidate_checkout": None, "candidate_release": None}
    with pytest.raises(InvalidAgentConfigs, match="webrouter arm"):
        plan_of(root, request(root, **over))


def test_a_build_that_fails_its_smoke_check_asks_nothing(root: Path) -> None:
    workers = Workers()
    runtime = runtime_of(workers, builds=ports(wheels=FakeWheels(reports="0.1.3")))
    with pytest.raises(CandidateBuildFailed):
        validate(root, request(root, **candidate_request(root)), {}, runtime)
    assert workers.sessions == {} and not (root / "runs").exists()


def test_the_gate_fails_when_the_candidate_side_logged_the_baselines_release(root: Path) -> None:
    workers = Workers(by_side={"base": {"router": "data-driven 0.1.3"}, "candidate": {"router": "data-driven 0.1.3"}})
    outcome = validate(root, request(root, **candidate_request(root)), {}, runtime_of(workers))
    candidate_release = next(
        c.release for c in read_validation(RunFolder(outcome.run_dir)).agent_configs.values() if c.side == "candidate"
    )
    assert not outcome.gate.passed and outcome.exit_code == 1
    assert candidate_release is not None
    assert all("@candidate" in failure and candidate_release in failure for failure in outcome.gate.failures)
    assert len(outcome.gate.failures) == 2  # one per model; the base logged its own release


def test_reordered_suite_never_gates_new_failed_answers_on_an_earlier_pilot(root: Path) -> None:
    folder = dataset(root / "held-out", FOUR_PER_TOOL[:8])
    second = dataset(root / "second", FOUR_PER_TOOL[8:])
    (second / "questions.jsonl").rename(folder / "more.jsonl")
    manifest = folder / "manifest.toml"
    a, b = manifest.read_text(), (second / "manifest.toml").read_text().replace("questions.jsonl", "more.jsonl")
    manifest.write_text(a + b)
    first = run(root, suite=str(folder))
    assert first.gate.passed
    manifest.write_text(b + a)
    workers = Workers(ok=False)
    second_run = run(root, workers, suite=str(folder))
    assert workers.asked() == {f"{tool}{n}" for tool in "sebr" for n in (3, 4)}
    assert second_run.failed and not second_run.gate.passed and second_run.exit_code == 1
    assert second_run.run_dir != first.run_dir


@pytest.mark.parametrize("mode", ["plan", "run"])
@pytest.mark.parametrize("target", ["file", "under-file", "inside-run", "run-itself", "bad-scheme"])
def test_results_destination_is_checked_before_planning_or_spending(root: Path, target: str, mode: str) -> None:
    run_dir = plan_of(root, request(root)).run_dir
    dest = {
        "file": str(root / "release.toml"),
        "under-file": str(root / "release.toml" / "more" / "results"),
        "inside-run": str(run_dir / "nested"),
        "run-itself": str(run_dir),
        "bad-scheme": "s3:/invalid",
    }[target]
    workers = Workers()
    req = request(root, results=dest)
    with pytest.raises((InvalidLocation, UploadOntoItself)):
        if mode == "plan":
            plan_validation(root, req, runtime_of(workers))
        else:
            validate(root, req, {}, runtime_of(workers))
    assert workers.sessions == {} and not run_dir.exists()


@pytest.mark.parametrize("cap", ["inf", "-inf", "nan", "0", "-1"])
def test_overrides_require_a_positive_finite_spend_cap(root: Path, cap: str) -> None:
    with pytest.raises(ValidationError, match="max_usd"):
        request(root, max_usd=float(cap))
    with pytest.raises(ValidationError, match="max_usd"):
        Webench(_cli_parse_args=["validate", "pilot", "--suite", "fresh", f"--max-usd={cap}"])


@pytest.mark.parametrize("stage", ["pilot", "half", "full"])
@pytest.mark.parametrize("cap", ["inf", "-inf", "nan", "0", "-1"])
def test_stage_defaults_require_a_positive_finite_spend_cap(root: Path, stage: str, cap: str) -> None:
    settings = {"pilot": "15", "half": "80", "full": "260", stage: cap}
    (root / "release.toml").write_text("[validation.max_usd]\n" + "\n".join(f"{k} = {v}" for k, v in settings.items()))
    with pytest.raises(UnreadableRelease, match=stage):
        plan_of(root, request(root, stage))


def test_results_need_a_writable_directory_ancestor(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = root / "read-only"
    parent.mkdir()
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: path != parent and access(path, mode))
    with pytest.raises(InvalidLocation, match="writable"):
        plan_of(root, request(root, results=str(parent / "new" / "results")))


@pytest.mark.parametrize("other", ["ft:o4-mini-2025-04-16:org:task:id", "deepseek-chat", "nova-pro"])
def test_validate_cli_schedules_only_webrouter_for_astra_with_mixed_arms(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], other: str
) -> None:
    path = root / "agent_configs.toml"
    path.write_text(
        SETTINGS.replace("claude-sonnet-5-5", other).replace(
            'name = "gpt-6.1-sol"', 'name = "gpt-6.3-astra"\narms = ["native", "webrouter"]'
        )
    )
    monkeypatch.setattr(validation_api, "validation_runtime", runtime_of)
    args = [
        "validate",
        "pilot",
        "--suite",
        "fresh",
        "--candidate-checkout",
        "webrouter",
        "--candidate-release",
        "0.2.0",
    ]
    assert run_cli([*args, "--models", "gpt-6.3-astra", "--dry-run"], root) == 0
    out = capsys.readouterr().out
    assert "3 agent configs" in out and "gpt-6.3-astra@base" in out and "gpt-6.3-astra@candidate" in out


@pytest.mark.parametrize("arm", ["alone", "native", "webrouter"])
def test_unknown_provider_settings_are_refused_before_build(root: Path, arm: str) -> None:
    (root / "agent_configs.toml").write_text(
        SETTINGS.replace('name = "gpt-6.1-sol"', f'name = "deepseek-chat"\narms = ["{arm}"]')
    )
    baseline = FakeBaseline()
    with pytest.raises(InvalidAgentConfigs, match=rf"deepseek-chat.*{arm}"):
        plan_validation(root, request(root), runtime_of(builds=ports(baseline)))
    assert baseline.fetched == []


def test_the_judge_never_fact_checks_an_agent_answer_with_a_vendor_it_was_written_from(root: Path) -> None:
    judge = FakeJudge()
    outcome = run(root, Workers(router="data-driven 0.1.3", served_by="search:exa"), judge)
    evidence_vendors = [vendor for _, vendor in judge.gathered]
    assert outcome.scored == 48 and evidence_vendors and "exa" not in evidence_vendors
    assert report_of(outcome)["self_judged"] == 0
