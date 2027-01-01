"""The facade the ``webench`` CLI calls: the only package the CLI imports from.

Each command wraps the records, configs, runner and scoring and returns a pydantic model, so the CLI only formats
output and picks an exit code.
The exit-code rules live here too, so the CLI stays thin.
"""

from webench.api.check import RunHealthOutcome, check, check_harness
from webench.api.checks import checks
from webench.api.commands import board, judge, plan, plan_judge, run, suites, summary
from webench.api.costs import ReconciledConfig, ReconcileOutcome, reconcile_costs
from webench.api.exit_codes import (
    blocks_run,
    exit_code_for_check,
    exit_code_for_dry_run,
    exit_code_for_judge,
    exit_code_for_run,
)
from webench.api.harness_dry_run import BUDGET_ERRORS, harness_bound, harness_checks
from webench.api.harness_run import HARNESS_EVIDENCE, ask_harness, plan_harness
from webench.api.judge_checks import (
    ClosedBookRequest,
    PairwiseRequest,
    PlantedErrorsRequest,
    judge_check,
    plan_judge_check,
)
from webench.api.key_probe import Search, Searcher
from webench.api.layout import VENDOR_CONFIGS_FILE, data_sets_dir, runs_dir, suites_dir
from webench.api.models import (
    BoardOutcome,
    Check,
    CheckName,
    CheckOutcome,
    CheckPlan,
    Env,
    ExitCode,
    JudgeOutcome,
    JudgePlan,
    Plan,
    RunOutcome,
    RunRequest,
    StatusCounts,
    SuiteInfo,
    VendorConfigOutcome,
    VendorConfigPlan,
)
from webench.api.one_arm import OneArmPlan, ask_one_arm, judge_one_arm, judge_ready, plan_one_arm
from webench.api.questions import (
    QuestionSelection,
    check_questions,
    exit_code_for_questions,
    questions_ready,
    record_questions,
)
from webench.api.release_benchmark import BenchmarkRequest, benchmark, exit_code_for_benchmark, plan_benchmark
from webench.api.release_models import ReleaseResult, ReleaseRunOutcome, ReleaseRunPlan, ReleaseRunRequest
from webench.api.release_report import release_report
from webench.api.release_run import plan_release_run, release_run
from webench.api.router_build import (
    BuildOutcome,
    BuildToolTableRequest,
    build_stage2,
    build_tool_table,
    web_router_version,
)
from webench.api.router_build_providers import BuildMethodTableRequest, MethodTableOutcome, build_method_table
from webench.api.runtime import Runtime, ToolsFactory
from webench.api.runtime import _export as export_env
from webench.api.setup import read_ids, validate_request
from webench.api.site_export import SiteExportOutcome, SiteExportRequest, export_site
from webench.api.validation import plan_validation, replay, validate, validation_runtime
from webench.errors import WebenchError
from webench.harness.arms import HarnessArm
from webench.harness.build_check import CHECKED_SERVERS
from webench.harness.environment import UvEnvironment
from webench.questions.register import read_register
from webench.router.assistant_choices import AssistantChoicesOutcome, AssistantChoicesRequest, assistant_choices
from webench.router.e2e import RouterE2EOutcome, RouterE2ERequest, router_e2e
from webench.router.eval import RouterEvalOutcome, RouterEvalRequest, evaluate_router
from webench.router.freeze_labels import FreezeLabelsOutcome, FreezeLabelsRequest, freeze_labels
from webench.router.tool_choice import RouterToolChoiceOutcome, RouterToolChoiceRequest, router_tool_choice
from webench.scoring.repeat import Repeat
from webench.secrets import redactor
from webench.validation.commands import ValidateOutcome, ValidatePlan
from webench.validation.replay import summary as replay_summary
from webench.validation.replay_command import ReplayOutcome, ReplayRequest
from webench.validation.setup import ValidateRequest
from webench.vendors.keys import missing_judge_keys, secret_values

__all__ = [
    "VENDOR_CONFIGS_FILE",
    "BoardOutcome",
    "AssistantChoicesOutcome",
    "AssistantChoicesRequest",
    "BuildMethodTableRequest",
    "BuildOutcome",
    "BuildToolTableRequest",
    "Check",
    "CheckName",
    "CheckOutcome",
    "CheckPlan",
    "ClosedBookRequest",
    "Env",
    "ExitCode",
    "FreezeLabelsOutcome",
    "FreezeLabelsRequest",
    "JudgeOutcome",
    "JudgePlan",
    "MethodTableOutcome",
    "PairwiseRequest",
    "PlantedErrorsRequest",
    "QuestionSelection",
    "Repeat",
    "Plan",
    "ReconcileOutcome",
    "ReconciledConfig",
    "ReleaseResult",
    "ReleaseRunOutcome",
    "ReleaseRunPlan",
    "ReleaseRunRequest",
    "ReplayOutcome",
    "ReplayRequest",
    "RunHealthOutcome",
    "RunOutcome",
    "RunRequest",
    "RouterE2EOutcome",
    "RouterE2ERequest",
    "RouterEvalOutcome",
    "RouterEvalRequest",
    "RouterToolChoiceOutcome",
    "RouterToolChoiceRequest",
    "Runtime",
    "Search",
    "Searcher",
    "SiteExportOutcome",
    "SiteExportRequest",
    "StatusCounts",
    "SuiteInfo",
    "ToolsFactory",
    "OneArmPlan",
    "ValidateOutcome",
    "ValidatePlan",
    "ValidateRequest",
    "VendorConfigOutcome",
    "VendorConfigPlan",
    "WebenchError",
    "blocks_run",
    "board",
    "build_method_table",
    "build_stage2",
    "build_tool_table",
    "check",
    "check_harness",
    "check_questions",
    "checks",
    "data_sets_dir",
    "exit_code_for_check",
    "exit_code_for_dry_run",
    "exit_code_for_judge",
    "exit_code_for_questions",
    "evaluate_router",
    "export_env",
    "export_site",
    "exit_code_for_run",
    "judge",
    "judge_one_arm",
    "judge_ready",
    "judge_check",
    "plan",
    "router_e2e",
    "freeze_labels",
    "router_tool_choice",
    "plan_judge",
    "plan_judge_check",
    "ask_one_arm",
    "ask_harness",
    "assistant_choices",
    "harness_bound",
    "UvEnvironment",
    "harness_checks",
    "plan_harness",
    "CHECKED_SERVERS",
    "BUDGET_ERRORS",
    "HARNESS_EVIDENCE",
    "HarnessArm",
    "plan_one_arm",
    "plan_release_run",
    "BenchmarkRequest",
    "benchmark",
    "exit_code_for_benchmark",
    "plan_benchmark",
    "plan_validation",
    "read_ids",
    "read_register",
    "reconcile_costs",
    "questions_ready",
    "record_questions",
    "redactor",
    "release_report",
    "release_run",
    "replay",
    "replay_summary",
    "run",
    "runs_dir",
    "missing_judge_keys",
    "secret_values",
    "suites",
    "suites_dir",
    "summary",
    "validate",
    "validate_request",
    "validation_runtime",
    "web_router_version",
]
