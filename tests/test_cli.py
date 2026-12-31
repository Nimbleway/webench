"""`webench`: dispatch, flags and exit codes, over a fake ``webench.api``. No network, no keys; the rules (exit codes,
redaction) are webench.api's own."""

from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env
from webench.cli.settings import Run, Webench
from webench.errors import ScorerVersionRequired
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.validation.stage_spend import StageSpend
from webench.validation.thresholds import Thresholds

ROOT = Path(__file__).resolve().parents[1]
SECRET = "exa-secret-value-123456"
ENV = {"EXA_API_KEY": SECRET, "VALAR_API_KEY": "valar-secret-value-123456"}
RUN_DIR = ROOT / "runs" / "v3" / "v2-research-0123abcd"


class FakeApi:
    """Records every command call and returns canned outcomes; rules, models and errors are the real api's."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.requests: list[real_api.RunRequest] = []
        self.judge_policies: list[EvidencePolicy] = []
        self.judge_repeats: list[real_api.Repeat | None] = []
        self.judge_caps: list[float | None] = []
        self.check_results = [real_api.Check(name="vendor keys", ok=True, detail="exa.search@high")]
        self.run_counts = real_api.StatusCounts(ok=2)
        self.run_not_run = 0
        self.run_needs_retry_failed = 0
        self.run_rows: list[real_api.VendorConfigOutcome] = []
        self.named_folder: str | None = None
        self.judge_outcome = real_api.JudgeOutcome(run_dir=RUN_DIR, scorer_version="v@1", scored=2, unscored=0)
        self.board_error: Exception | None = None
        self.board_labels: list[list[str] | None] = []
        self.run_error: Exception | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(real_api, name)

    def suites(self, root: Path) -> list[real_api.SuiteInfo]:
        self.calls.append("suites")
        return [real_api.SuiteInfo(name="v2-research", tools=["research"], rows_by_split={"test": 3}, sha256_ok=True)]

    def plan(self, root: Path, req: real_api.RunRequest, env: Any = None) -> real_api.Plan:
        self.calls.append("plan")
        self.requests.append(req)
        row = real_api.VendorConfigPlan(
            vendor_config="exa.search@high",
            calls=3,
            estimated_cost_usd=0.03,
            estimated_seconds=60,
            estimated_cost_source="webrouter prices",
        )
        return real_api.Plan(
            run_dir=RUN_DIR,
            rows=[row],
            already_done=real_api.StatusCounts(),
            answer_writer="anthropic/claude-sonnet-5-5",
            answer_writer_calls=3,
            answer_writer_estimated_cost_usd=None,
            total_estimated_cost_usd=0.03,
            named_folder=self.named_folder,
        )

    def checks(self, root: Path, req: real_api.RunRequest, env: Any) -> list[real_api.Check]:
        self.calls.append("checks")
        return self.check_results

    def run(self, root: Path, req: real_api.RunRequest, env: Any) -> real_api.RunOutcome:
        self.calls.append("run")
        self.requests.append(req)
        if self.run_error:
            raise self.run_error
        return real_api.RunOutcome(
            run_dir=RUN_DIR,
            counts=self.run_counts,
            rows=self.run_rows,
            cost_usd=None,
            not_run=self.run_not_run,
            needs_retry_failed=self.run_needs_retry_failed,
            named_folder=self.named_folder,
        )

    def judge(
        self,
        run_dir: Path,
        env: Any,
        workers: int = 16,
        evidence: EvidencePolicy = DEFAULT_POLICY,
        repeat: real_api.Repeat | None = None,
        max_usd: float | None = None,
    ) -> real_api.JudgeOutcome:
        self.calls.append("judge")
        self.judge_policies.append(evidence)
        self.judge_repeats.append(repeat)
        self.judge_caps.append(max_usd)
        return self.judge_outcome

    def plan_judge(
        self, run_dir: Path, env: Any, evidence: EvidencePolicy = DEFAULT_POLICY, repeat: real_api.Repeat | None = None
    ) -> real_api.JudgePlan:
        self.calls.append("plan_judge")
        self.judge_repeats.append(repeat)
        return real_api.JudgePlan(
            run_dir=run_dir,
            scorer_version="v@1",
            judge_pass="repeat" if repeat else "first",
            calls=4,
            estimated_cost_usd=1.0,
            estimated_cost_source="each answer's first verdict",
        )

    def board(
        self, run_dir: Path, scorer_version: str | None = None, *, labels: Any = None, data_sets: Any = None
    ) -> real_api.BoardOutcome:
        self.calls.append("board")
        self.board_labels.append(labels)
        if self.board_error:
            raise self.board_error
        return real_api.BoardOutcome(
            run_dir=run_dir, scorer_version=scorer_version, board_json=run_dir / "b.json", summary_md=run_dir / "s.md"
        )

    def summary(self, run_dir: Path) -> real_api.BoardOutcome:
        self.calls.append("summary")
        return self.board(run_dir)

    def reconcile_costs(
        self, run_dir: Path, env: Any, *, firecrawl_credits_used: float | None = None
    ) -> real_api.ReconcileOutcome:
        self.calls.append(f"reconcile {run_dir.name} {firecrawl_credits_used}")
        row = real_api.ReconciledConfig(vendor_config="tavily.research@high", reconciled=2, unmeasured=1, note="x")
        return real_api.ReconcileOutcome(run_dir=run_dir, rows=[row], no_rule={"parallel.research@low": 3})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return api


def v3(*argv: str) -> int:
    return cli.run(list(argv), root=ROOT)


# --- run --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lists", [["a", "b"], ["a,b"]])
def test_run_flags_parse(fake: FakeApi, lists: list[str]) -> None:
    argv = ["run", "research", "--suite", "s", "--vendor-configs", *lists, "--limit", "5", "--ids", "x.csv"]
    argv += ["--labels", "finance,gtm", "--tier-hint"]
    argv += ["--split", "pick", "--retry-failed", "--name", "try1", "--dry-run"]
    assert v3(*argv) == 0
    (req,) = fake.requests
    assert req == real_api.RunRequest(
        tool="research",
        suite="s",
        vendor_configs=["a", "b"],
        limit=5,
        ids=ROOT / "x.csv",
        labels=["finance", "gtm"],
        tier_hint=True,
        split="pick",
        name="try1",
        retry_failed=True,
    )


def test_labels_take_space_separated_values(fake: FakeApi) -> None:
    assert v3("run", "research", "--suite", "s", "--labels", "finance", "gtm", "--dry-run") == 0
    (req,) = fake.requests
    assert req.labels == ["finance", "gtm"]


@pytest.mark.parametrize("lists", [["finance", "gtm"], ["finance,gtm"]])
def test_board_takes_labels(fake: FakeApi, lists: list[str]) -> None:
    assert v3("board", "--run", "r", "--labels", *lists) == 0
    assert fake.board_labels == [["finance", "gtm"]]
    assert v3("board", "--run", "r") == 0
    assert fake.board_labels[-1] is None
    assert v3("board", "--run", "r", "--labels", ",") == 0
    assert fake.board_labels[-1] == []  # given but empty: passed on, so the api refuses it


def test_new_run_needs_a_suite(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3("run", "research") == 2
    assert "--suite" in capsys.readouterr().err and "run" not in fake.calls


def test_dry_run_calls_plan_not_run(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3("run", "search", "--suite", "v2-search", "--dry-run") == 0
    assert fake.calls == ["checks", "plan"]
    out = capsys.readouterr().out
    assert str(RUN_DIR) in out and "exa.search@high" in out and "ok  vendor keys" in out
    assert "$0.03 (webrouter prices)" in out
    assert "answer writer" in out and "anthropic/claude-sonnet-5-5" in out
    assert "Total: 3 calls, about $0.03 (at least: some costs unknown)" in out


def test_dry_run_exit_1_on_failed_check(fake: FakeApi) -> None:
    fake.check_results = [real_api.Check(name="judge keys", ok=False, detail="VALAR_API_KEY missing")]
    assert v3("run", "search", "--suite", "v2-search", "--dry-run") == 1
    assert v3("run", "search", "--suite", "v2-search") == 0  # judge keys missing still allows run
    assert fake.calls[-1] == "run"


def test_a_blocking_check_stops_run(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    fake.check_results = [real_api.Check(name="answer writer", ok=False, detail="ANTHROPIC_API_KEY missing")]
    assert v3("run", "search", "--suite", "v2-search") == 2
    assert "run" not in fake.calls and "ANTHROPIC_API_KEY missing" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("counts", "code"),
    [({"ok": 4}, 0), ({"ok": 3, "vendor_error": 1}, 0), ({"ok": 3, "our_error": 1}, 1), ({"ok": 3, "pending": 1}, 1)],
)
def test_run_exit_codes(fake: FakeApi, counts: dict[str, int], code: int) -> None:
    fake.run_counts = real_api.StatusCounts(**counts)
    assert v3("run", "research", "--suite", "v2-research") == code


def test_run_says_how_many_calls_never_ran(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    fake.run_counts = real_api.StatusCounts(ok=3)
    fake.run_not_run = 2
    assert v3("run", "research", "--suite", "v2-research") == 1
    out = capsys.readouterr().out
    assert "2 not run" in out and "--run <folder> to resume" in out


def test_run_prints_each_failing_configs_first_error_and_says_to_fix_it_before_resuming(
    fake: FakeApi, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.run_counts = real_api.StatusCounts(ok=3, our_error=3)
    fake.run_rows = [
        real_api.VendorConfigOutcome(
            vendor_config="exa.search@high",
            counts=real_api.StatusCounts(our_error=3),
            cost_usd=None,
            first_our_error="auth: HTTP 401:\n  invalid API key " + "x" * 1000,
        ),
        real_api.VendorConfigOutcome(
            vendor_config="parallel.search@low", counts=real_api.StatusCounts(ok=3), cost_usd=0.1
        ),
    ]
    assert v3("run", "search", "--suite", "v2-search") == 1
    out = capsys.readouterr().out
    (line,) = [line for line in out.splitlines() if "first our_error" in line]
    assert "auth: HTTP 401: invalid API key xxx" in line and len(line) < 400
    assert out.index("exa.search@high") < out.index("first our_error") < out.index("parallel.search@low")
    assert out.index("Fix the cause") < out.index("--run <folder> to resume") and "--retry-failed" not in out

    fake.run_needs_retry_failed = 2
    assert v3("run", "search", "--suite", "v2-search") == 1
    out = capsys.readouterr().out
    assert "--run <folder> to resume" in out and "2 blank answer-writer replies" in out and "--retry-failed" in out


def test_run_never_says_to_resume_after_raising_max_tokens(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    """max_tokens is in the run's hash: --run on the old folder would be refused."""
    fake.run_counts = real_api.StatusCounts(ok=1, our_error=2)
    fake.run_needs_retry_failed = 2
    assert v3("run", "search", "--suite", "v2-search") == 1
    out = capsys.readouterr().out
    assert "--run <folder> to resume" not in out
    assert "raise it in vendor_configs.toml and start a new run" in out and "--run <folder> --retry-failed" in out

    fake.run_not_run = 3
    assert v3("run", "search", "--suite", "v2-search") == 1
    assert "never ran: run the same command with --run <folder> to resume" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [(), ("--dry-run",)])
def test_run_says_when_it_uses_another_folder_than_the_one_named(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...]
) -> None:
    assert v3("run", "search", "--suite", "v2-search", "--name", "try2", *flags) == 0
    assert "note:" not in capsys.readouterr().out
    fake.named_folder = "v2-research-0123abcd-try2"
    assert v3("run", "search", "--suite", "v2-search", "--name", "try2", *flags) == 0
    (note,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("note:")]
    assert "v2-research-0123abcd-try2" in note and RUN_DIR.name in note


def test_resume_needs_no_suite(fake: FakeApi) -> None:
    assert v3("run", "research", "--run", str(RUN_DIR)) == 0
    assert fake.requests[0].run == RUN_DIR and fake.requests[0].suite is None


# --- judge, board, summary --------------------------------------------------------------------------------------------


def test_judge_exit_1_when_unscored(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3("judge", "--run", str(RUN_DIR)) == 0
    fake.judge_outcome = fake.judge_outcome.model_copy(update={"unscored": 1, "first_error": "Parallel 402"})
    assert v3("judge", "--run", str(RUN_DIR)) == 1
    assert "first reason: Parallel 402" in capsys.readouterr().out


def test_judge_names_the_option_that_goes_on_without_a_refused_evidence_vendor(
    fake: FakeApi, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {"unscored": 1, "first_error": "Exa rejected the request (401): invalid API key"}
    fake.judge_outcome = fake.judge_outcome.model_copy(update=failed)
    assert v3("judge", "--run", str(RUN_DIR)) == 1
    assert "--exclude-evidence" not in capsys.readouterr().out

    def advice(**without: Any) -> str:
        option = real_api.JudgeWithout(exclude_evidence=["exa", "nimble"], answers=5, **without)
        fake.judge_outcome = fake.judge_outcome.model_copy(update={"without_refused": option})
        assert v3("judge", "--run", str(RUN_DIR)) == 1
        return capsys.readouterr().out.partition("Or judge without ")[2]

    plain = advice()
    assert "--exclude-evidence exa nimble" in plain and "5 answers" in plain
    assert not any(words in plain for words in ("paid for again", "stay unscored", "--scorer-version"))

    full = advice(scored_again=3, no_neutral=2, other_scorer_versions=["v@1"])
    assert "3 of them" in full and "paid for again" in full
    assert "2 more answers stay unscored" in full
    assert "v@1" in full and "`webench board` then needs --scorer-version" in full


def test_judge_repeat_sample_passes_size_seed_and_cap(fake: FakeApi) -> None:
    assert v3("judge", "--run", str(RUN_DIR), "--repeat-sample", "50", "--seed", "7", "--max-usd", "3") == 0
    assert (fake.judge_repeats, fake.judge_caps) == ([real_api.Repeat(size=50, seed=7)], [3.0])
    assert v3("judge", "--run", str(RUN_DIR)) == 0
    assert (fake.judge_repeats[-1], fake.judge_caps[-1]) == (None, None)


def test_judge_dry_run_prints_the_repeat_calls_and_cost_without_judging(
    fake: FakeApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert v3("judge", "--run", str(RUN_DIR), "--repeat-sample", "4", "--dry-run") == 0
    assert fake.calls == ["plan_judge"]
    assert "repeat pass: 4 answers to judge, $1.00 (each answer's first verdict)" in capsys.readouterr().out


def test_judge_refuses_a_repeat_sample_of_zero(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3("judge", "--run", str(RUN_DIR), "--repeat-sample", "0") == 2
    assert "greater than 0" in capsys.readouterr().err
    assert fake.calls == []


def test_judge_dry_run_says_where_the_cap_would_stop_it(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3("judge", "--run", str(RUN_DIR), "--repeat-sample", "4", "--dry-run", "--max-usd", "0.5") == 0
    assert "--max-usd stops starting answers at $0.50 of known spend" in capsys.readouterr().out


def test_results_needs_scorer_version_when_several(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    fake.board_error = ScorerVersionRequired("several verdict files: a@1, b@2; pass --scorer-version")
    assert v3("board", "--run", str(RUN_DIR)) == 2
    assert "a@1, b@2" in capsys.readouterr().err


def test_summary_is_results(fake: FakeApi) -> None:
    assert v3("summary", "--run", str(RUN_DIR)) == 0
    assert fake.calls == ["summary", "board"]


# --- costs ---------------------------------------------------------------------------------------------------------


def test_costs_reconcile_reports_each_config(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3("costs", "reconcile", "--run", str(RUN_DIR), "--firecrawl-credits-used", "120") == 1
    assert fake.calls == [f"reconcile {RUN_DIR.name} 120.0"]
    out = capsys.readouterr().out
    assert "tavily.research@high" in out and "2 reconciled, 1 not measured (x)" in out
    assert "parallel.research@low: 3 estimated or unknown, no after-the-fact source" in out


# --- secrets ---------------------------------------------------------------------------------------


def test_no_key_values_printed(fake: FakeApi, capsys: pytest.CaptureFixture[str]) -> None:
    fake.run_error = real_api.WebenchError(f"exa answered 401 for key {SECRET}")
    assert v3("run", "search", "--suite", "v2-search") == 2
    assert v3("run", "search", "--suite", "v2-search", "--dry-run") == 0
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err and "***" in out.err


def test_errors_redact_every_vendor_credential(
    fake: FakeApi, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A credential not named *_API_KEY (Oxylabs' username) is masked too."""
    user = "oxylabs-user-name-42"
    monkeypatch.setattr(env, "run_env", lambda root: {**ENV, "OXYLABS_USERNAME": user})
    fake.run_error = real_api.WebenchError(f"oxylabs refused {user}")
    assert v3("run", "search", "--suite", "v2-search") == 2
    err = capsys.readouterr().err
    assert user not in err and "refused ***" in err


def test_unknown_flags_are_rejected() -> None:
    with pytest.raises(SystemExit):
        Webench(_cli_parse_args=["run", "research", "--dataset", "scale_r21"])


def test_run_defaults() -> None:
    sub = get_subcommand(Webench(_cli_parse_args=["run", "research", "--suite", "v2-research"]))
    assert isinstance(sub, Run) and (sub.suite, sub.split, sub.limit) == ("v2-research", "test", 0)


# --- validate ---------------------------------------------------------------------------------------------------------

VALIDATE = ["validate", "pilot", "--suite", "fresh", "--baseline", "0.18.0"]
VALIDATE += ["--candidate-checkout", "../webrouter", "--candidate-release", "0.2.0"]


class ValidateApi(FakeApi):
    """``FakeApi`` with canned ``plan_validation`` and ``validate``; ``passed`` and ``not_asked`` set the outcome."""

    def __init__(self) -> None:
        super().__init__()
        self.validate_requests: list[real_api.ValidateRequest] = []
        self.failures: list[str] = []
        self.not_asked = 0

    def plan_validation(self, root: Path, req: real_api.ValidateRequest) -> real_api.ValidatePlan:
        self.calls.append("plan_validation")
        self.validate_requests.append(req)
        return real_api.ValidatePlan(
            run_dir=RUN_DIR,
            questions=8,
            agent_configs=["m@base", "m@candidate"],
            answers_to_make=16,
            budget_bound_usd=5.76,
            judge_bound_usd=0.64,
            spent=StageSpend(answers_usd=0.0, judging_usd=0.0),
            max_usd=15.0,
            baseline="0.18.0",
            base_release="0.1.3",
            candidate="built:0.18.0+3fa9c1d2e4b7",
            candidate_release="0.1.3+3fa9c1d2e4b7",
            replaced=["tool_table.json"],
            kept=["provider_table.json"],
            thresholds=Thresholds(),
        )

    def validate(self, root: Path, req: real_api.ValidateRequest, env: Any) -> real_api.ValidateOutcome:
        from webench.validation.gate import GateResult

        self.calls.append("validate")
        self.validate_requests.append(req)
        return real_api.ValidateOutcome(
            stage="pilot",
            passed=not self.failures,
            unfinished=bool(self.not_asked),
            run_dir=RUN_DIR,
            answered=16 - self.not_asked,
            failed=0,
            lost=0,
            not_asked=self.not_asked,
            stopped=None,
            spent_usd=1.5,
            scorer_version="v@1",
            scored=16 - self.not_asked,
            unscored=0,
            gate=GateResult(stage="pilot", passed=not self.failures, failures=self.failures, thresholds=Thresholds()),
            estimate_usd=6.4,
            spend=StageSpend(answers_usd=1.5, judging_usd=0.0),
            spend_by_config={},
            baseline="0.18.0",
            candidate_release="0.1.9",
            max_usd=15.0,
        )


@pytest.fixture
def validating(monkeypatch: pytest.MonkeyPatch) -> ValidateApi:
    api = ValidateApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))
    return api


def test_validate_flags_parse(validating: ValidateApi) -> None:
    argv = [*VALIDATE, "--models", "a", "b", "--out", "runs/release/r1/validation", "--max-usd", "20", "--answers-only"]
    assert v3(*argv) == 0
    assert validating.validate_requests == [
        real_api.ValidateRequest(
            stage="pilot",
            suite="fresh",
            baseline="0.18.0",
            candidate_checkout=(ROOT / "../webrouter").resolve(),
            candidate_release="0.2.0",
            cache=(ROOT / ".cache").resolve(),
            models=["a", "b"],
            out=(ROOT / "runs/release/r1/validation").resolve(),
            max_usd=20.0,
            judge=False,
        )
    ]


def test_validate_dry_run_plans_and_runs_nothing(validating: ValidateApi, capsys: pytest.CaptureFixture[str]) -> None:
    assert v3(*VALIDATE, "--dry-run") == 0
    assert validating.calls == ["plan_validation"]
    out = capsys.readouterr().out
    assert "8 questions for each of 2 agent configs" in out and "16 answers to make, about $5.76" in out
    assert "baseline: webrouter 0.18.0, release 0.1.3" in out and "candidate: built:0.18.0+3fa9c1d2e4b7" in out
    assert "replaced: tool_table.json" in out and "kept from baseline: provider_table.json" in out
    assert "cap $15.00 on this stage's own questions" in out


@pytest.mark.parametrize(
    "flag",
    [
        ["--results", "s3://bucket/runs/r"],
        ["--max-usd", "5"],
        ["--answers-only"],
        ["--dry-run"],
        ["--suite", "fresh"],
        ["--own-evidence"],
        ["--exclude-evidence", "exa"],
    ],
)
def test_validate_replay_refuses_a_paid_stages_flag(
    validating: ValidateApi, capsys: pytest.CaptureFixture[str], flag: list[str]
) -> None:
    argv = ["validate", "replay", "--calls", "runs/validation/x", "--candidate-checkout", "../webrouter"]
    assert v3(*argv, *flag) == 2
    assert validating.calls == [] and "are for the paid stages" in capsys.readouterr().err


def test_validate_takes_a_candidate_folder_and_a_results_location(validating: ValidateApi) -> None:
    argv = ["validate", "pilot", "--suite", "s3://bucket/validation/v1", "--candidate", "s3://bucket/candidates/r"]
    assert v3(*argv, "--results", "s3://bucket/runs/r", "--allow-identical", "--dry-run") == 0
    (req,) = validating.validate_requests
    assert (req.suite, req.candidate, req.results) == (
        "s3://bucket/validation/v1",
        "s3://bucket/candidates/r",
        "s3://bucket/runs/r",
    )
    assert req.candidate_checkout is None and req.baseline is None and req.allow_identical


@pytest.mark.parametrize(
    ("failures", "not_asked", "code", "printed"),
    [
        (
            [],
            0,
            0,
            ["16 answered, 0 failed, 0 lost, 0 not asked; spent $1.50", "v@1: 16 scored", "gate (pilot): passed"],
        ),
        (
            ["m@candidate: 75% answered, under 95%"],
            0,
            1,
            ["gate (pilot): FAILED", "  m@candidate: 75% answered, under 95%"],
        ),
        ([], 4, 1, ["run the same command again"]),
    ],
    ids=["passed", "gate failed", "questions left"],
)
def test_validate_prints_the_outcome_and_exits_on_the_gate_and_whats_left(
    validating: ValidateApi,
    capsys: pytest.CaptureFixture[str],
    failures: list[str],
    not_asked: int,
    code: int,
    printed: list[str],
) -> None:
    validating.failures, validating.not_asked = failures, not_asked
    assert v3(*VALIDATE) == code
    out = capsys.readouterr().out
    assert all(line in out for line in printed)


def test_judge_and_validate_build_one_evidence_policy_from_the_same_flags(validating: ValidateApi) -> None:
    flags = [[], ["--exclude-evidence", "exa", "nimble"], ["--exclude-evidence", "parallel,exa", "--own-evidence"]]
    policies = [
        EvidencePolicy(),
        EvidencePolicy(exclude=("exa", "nimble")),
        EvidencePolicy(exclude=("exa", "parallel"), allow_own=True),
    ]
    for extra in flags:
        assert v3("judge", "--run", "runs/x", *extra) == 0
        assert v3(*VALIDATE, *extra) == 0
    assert validating.judge_policies == policies
    assert [request.evidence for request in validating.validate_requests] == policies
