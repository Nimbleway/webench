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
from webench.api.router_compare_providers import CompareProvidersRequest, ProviderChoice, compare_providers
from webench.api.router_provider_final import (
    ProviderFinal,
    ProviderFinalRequest,
    exit_code_for_final,
    read_provider_final,
)
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainPlan,
    RetrainProvidersRequest,
    RetrainResult,
    exit_code_for_retrain,
    finished_retrain,
    plan_retrain_providers,
    retrain_providers,
)
from webench.api.runtime import Runtime, ToolsFactory
from webench.api.setup import read_ids, validate_request
from webench.api.site_export import SiteExportOutcome, SiteExportRequest, export_site
from webench.api.validation import plan_validation, replay, validate, validation_runtime
from webench.errors import WebenchError
from webench.harness.arms import HarnessArm
from webench.harness.build_check import CHECKED_SERVERS
from webench.harness.environment import UvEnvironment
from webench.router.e2e import RouterE2EOutcome, RouterE2ERequest, router_e2e
from webench.router.eval import RouterEvalOutcome, RouterEvalRequest, evaluate_router
from webench.router.sent_requests import sent_requests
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
    "JudgeOutcome",
    "JudgePlan",
    "MethodTableOutcome",
    "PairwiseRequest",
    "PlantedErrorsRequest",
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
    "CompareProvidersRequest",
    "ProviderChoice",
    "ProviderFinal",
    "ProviderFinalRequest",
    "RetrainOutcome",
    "RetrainPlan",
    "RetrainProvidersRequest",
    "RetrainResult",
    "RouterE2EOutcome",
    "RouterE2ERequest",
    "RouterEvalOutcome",
    "RouterEvalRequest",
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
    "checks",
    "data_sets_dir",
    "exit_code_for_check",
    "exit_code_for_dry_run",
    "exit_code_for_final",
    "exit_code_for_judge",
    "evaluate_router",
    "export_site",
    "exit_code_for_run",
    "exit_code_for_retrain",
    "finished_retrain",
    "judge",
    "judge_one_arm",
    "judge_ready",
    "judge_check",
    "plan",
    "compare_providers",
    "router_e2e",
    "plan_judge",
    "plan_judge_check",
    "ask_one_arm",
    "ask_harness",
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
    "plan_retrain_providers",
    "BenchmarkRequest",
    "benchmark",
    "exit_code_for_benchmark",
    "plan_benchmark",
    "plan_validation",
    "read_ids",
    "read_provider_final",
    "reconcile_costs",
    "redactor",
    "release_report",
    "release_run",
    "replay",
    "retrain_providers",
    "replay_summary",
    "run",
    "runs_dir",
    "missing_judge_keys",
    "secret_values",
    "sent_requests",
    "suites",
    "suites_dir",
    "summary",
    "validate",
    "validate_request",
    "validation_runtime",
    "web_router_version",
]
