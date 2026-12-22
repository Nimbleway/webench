"""``webench release run``: its flags, output and exit codes, over a fake ``webench.api``."""

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from webench import api as real_api
from webench.api import ReleaseResult, ReleaseRunOutcome, ReleaseRunPlan, ReleaseRunRequest, ValidatePlan
from webench.cli import __main__ as cli
from webench.cli import commands
from webench.cli.settings import Webench
from webench.validation.stage_spend import StageSpend
from webench.validation.thresholds import Thresholds

SECRET = "exa-secret-value-123456"
ENV = {"EXA_API_KEY": SECRET}
REQUIRED = {"--datasets": "data", "--suite": "fresh", "--out": "out"}


class ReleaseApi:
    """``webench.api`` whose release run and plan record what they were given, then return or raise as told."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.requests: list[ReleaseRunRequest] = []
        self.envs: list[dict[str, str]] = []
        self.result = ReleaseResult(result="passed", baseline="0.18.0")
        self.pilot: ValidatePlan | None = None
        self.later: list[ValidatePlan] = []
        self.error: Exception | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(real_api, name)

    def _record(self, call: str, request: ReleaseRunRequest) -> None:
        self.calls.append(call)
        self.requests.append(request)
        if self.error:
            raise self.error

    def release_run(
        self, root: Path, request: ReleaseRunRequest, env: dict[str, str], runtime: Any = None
    ) -> ReleaseRunOutcome:
        self.envs.append(env)
        self._record("release_run", request)
        return ReleaseRunOutcome(out=request.out, result=self.result)

    def plan_release_run(self, root: Path, request: ReleaseRunRequest, runtime: Any = None) -> ReleaseRunPlan:
        self._record("plan_release_run", request)
        return ReleaseRunPlan(out=request.out, baseline="0.18.0", pilot=self.pilot, later=self.later)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root that isn't the current folder."""
    for name in ("repo", "elsewhere"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    return (tmp_path / "repo").resolve()


@pytest.fixture
def fake() -> ReleaseApi:
    return ReleaseApi()


def release_run(fake: ReleaseApi, root: Path, *argv: str, **required: str) -> int:
    given = REQUIRED | {f"--{name}": value for name, value in required.items()}
    flags = [part for pair in given.items() for part in pair]
    settings = Webench(_cli_parse_args=cli.join_lists(["release", "run", *flags, *argv]))
    return commands.dispatch(get_subcommand(settings), root, dict(ENV), api=fake)


def test_every_flag_reaches_the_request_with_its_paths_resolved_against_the_root(fake: ReleaseApi, root: Path) -> None:
    argv = ["--datasets-manifest-sha256", "ab" * 32, "--depth", "--baseline", "0.17.0", "--max-usd", "7.5"]
    argv += ["--boards", "boards/a.json", "s3://bucket/b.json", "--models", "claude-sonnet-5-5", "gpt-6.1-sol"]
    argv += ["--release", "conf/release.toml", "--results", "results/r1", "--cache", "kept"]
    assert release_run(fake, root, *argv) == 0
    assert fake.calls == ["release_run"] and fake.envs == [ENV]
    assert fake.requests == [
        ReleaseRunRequest(
            datasets=str(root / "data"),
            datasets_manifest_sha256="ab" * 32,
            suite="fresh",
            out=root / "out",
            depth=True,
            boards=(str(root / "boards" / "a.json"), "s3://bucket/b.json"),
            baseline="0.17.0",
            models=["claude-sonnet-5-5", "gpt-6.1-sol"],
            release=root / "conf" / "release.toml",
            max_usd=7.5,
            results=str(root / "results" / "r1"),
            cache=root / "kept",
        )
    ]


def test_object_store_locations_are_kept_and_a_suite_folder_is_resolved(fake: ReleaseApi, root: Path) -> None:
    (root / "held-out").mkdir()
    assert release_run(fake, root, "--results", "s3://bucket/r1", datasets="s3://bucket/data", suite="held-out") == 0
    assert release_run(fake, root, suite="s3://bucket/suite") == 0
    first, second = fake.requests
    assert (first.datasets, first.results) == ("s3://bucket/data", "s3://bucket/r1")
    assert (first.suite, second.suite) == (str(root / "held-out"), "s3://bucket/suite")


def test_flags_left_out_ask_for_nothing_extra(fake: ReleaseApi, root: Path) -> None:
    assert release_run(fake, root) == 0
    (request,) = fake.requests
    assert (request.depth, request.boards) == (False, ())
    assert (request.results, request.baseline, request.models, request.max_usd) == (None, None, None, None)
    assert request.datasets_manifest_sha256 is None and request.release in (None, root / "release.toml")


@pytest.mark.parametrize(
    ("result", "code", "says"),
    [
        (ReleaseResult(result="passed", baseline="0.18.0"), 0, "passed"),
        (ReleaseResult(result="unchanged", baseline="0.18.0"), 0, "unchanged"),
        (
            ReleaseResult(result="gate_failed", failures=["answered 87.5%", "web spend 1.3x"], baseline="0.18.0"),
            1,
            "gate failed",
        ),
        (ReleaseResult(result="incomplete", failures=["judged 40%"], not_asked=7, baseline="0.18.0"), 1, "incomplete"),
    ],
    ids=["passed", "unchanged", "gate_failed", "incomplete"],
)
def test_the_exit_code_and_output_say_how_the_run_ended(
    fake: ReleaseApi, root: Path, capsys: pytest.CaptureFixture[str], result: ReleaseResult, code: int, says: str
) -> None:
    fake.result = result
    assert release_run(fake, root) == code
    printed = capsys.readouterr().out.replace(str(root), "")
    assert says in printed.replace("_", " ").lower()
    assert [failure for failure in result.failures if failure not in printed] == []


def pilot_plan(root: Path) -> ValidatePlan:
    return ValidatePlan(
        run_dir=root / "out" / "validation",
        questions=37,
        agent_configs=["claude-sonnet-5-5@base", "claude-sonnet-5-5@candidate"],
        answers_to_make=74,
        budget_bound_usd=41.25,
        judge_bound_usd=2.96,
        spent=StageSpend(answers_usd=0.0, judging_usd=0.0),
        max_usd=53.5,
        thresholds=Thresholds(),
        baseline="0.18.0",
        base_release="0.1.3",
        candidate="built:0.18.0+ab",
        candidate_release="0.1.3+ab",
    )


def test_a_dry_run_prints_the_pilots_questions_cost_bound_and_cap_and_runs_nothing(
    fake: ReleaseApi, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.pilot = pilot_plan(root)
    assert release_run(fake, root, "--dry-run") == 0
    assert fake.calls == ["plan_release_run"]
    printed = capsys.readouterr().out.replace(str(root), "")
    assert [number for number in ("37", "41.25", "53.5") if number not in printed] == []


def test_a_dry_run_of_an_unchanged_candidate_says_so(
    fake: ReleaseApi, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert release_run(fake, root, "--dry-run") == 0
    assert fake.calls == ["plan_release_run"]
    assert re.search("unchanged|nothing|no change", capsys.readouterr().out.replace(str(root), "").lower())


@pytest.mark.parametrize("missing", ["--datasets", "--suite", "--out"])
def test_a_location_left_out_exits_2_naming_it(root: Path, capsys: pytest.CaptureFixture[str], missing: str) -> None:
    flags = [part for pair in REQUIRED.items() if pair[0] != missing for part in pair]
    assert cli.run(["release", "run", *flags], root) == 2
    assert missing.removeprefix("--") in capsys.readouterr().err.replace(str(root), "")


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_an_out_in_the_object_store_exits_2_before_the_api_is_called(
    fake: ReleaseApi, root: Path, capsys: pytest.CaptureFixture[str], dry_run: tuple[str, ...]
) -> None:
    assert release_run(fake, root, *dry_run, out="s3://bucket/x") == 2
    assert fake.calls == [] and "--out" in capsys.readouterr().err


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_an_error_exits_2_with_a_key_in_it_redacted(
    fake: ReleaseApi, root: Path, capsys: pytest.CaptureFixture[str], dry_run: tuple[str, ...]
) -> None:
    fake.error = real_api.WebenchError(f"exa answered 401 for key {SECRET}")
    assert release_run(fake, root, *dry_run) == 2
    printed = capsys.readouterr()
    assert "exa answered 401" in printed.err and SECRET not in printed.out + printed.err


def test_release_report_reads_the_runs_folder_and_exits_on_its_result(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    given: list[tuple[Path, str | None]] = []
    failed = ReleaseResult(result="gate_failed", baseline="0.18.0", failures=["half: wholly below 0"], stages=["pilot"])

    def report(out: Path, *, results: str | None = None) -> ReleaseRunOutcome:
        given.append((out, results))
        return ReleaseRunOutcome(out=out, result=failed)

    fake = ReleaseApi()
    monkeypatch.setattr(fake, "release_report", report, raising=False)
    settings = Webench(_cli_parse_args=["release", "report", "--out", "out"])
    assert commands.dispatch(get_subcommand(settings), root, dict(ENV), api=fake) == 1
    assert given == [(root / "out", None)] and "half: wholly below 0" in capsys.readouterr().out


def test_a_dry_run_prints_half_and_full_after_the_pilot(
    fake: ReleaseApi, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.pilot = pilot_plan(root)
    fake.later = [pilot_plan(root).model_copy(update={"max_usd": cap}) for cap in (60.0, 350.0)]
    assert release_run(fake, root, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "then half, planned as if run now" in out and "then full, planned as if run now" in out
    assert "cap $60.00" in out and "cap $350.00" in out and "candidate minus alone not checked" in out
