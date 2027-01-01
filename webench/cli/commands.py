"""The command handlers: thin, every rule lives in ``webench.api``."""

import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel
from pydantic_settings import get_subcommand

from webench import api as real_api
from webench.api.harness_run import HarnessRunPlan
from webench.api.one_arm import AnsweredPlan
from webench.cli.harness_report import print_harness_check
from webench.cli.questions_report import print_check, print_ready, print_use
from webench.cli.settings import (
    AgentRun,
    Board,
    Check,
    CheckFlags,
    ClosedBook,
    Costs,
    CostsReconcile,
    DatasetBuild,
    Datasets,
    Judge,
    JudgeCheck,
    Pairwise,
    PlanDepth,
    PlanProviders,
    PlantedErrors,
    Questions,
    QuestionsCheck,
    QuestionSource,
    QuestionsReady,
    QuestionsRecord,
    QuestionsUses,
    ReleaseBenchmark,
    ReleaseGroup,
    ReleaseReport,
    ReleaseRun,
    Router,
    RouterAssistantChoices,
    RouterBuild,
    RouterE2E,
    RouterEval,
    RouterFreezeLabels,
    RouterToolChoice,
    Run,
    Site,
    SiteExport,
    Summary,
    Validate,
)
from webench.errors import (
    HarnessCliMissing,
    InvalidAgentConfigs,
    NotALocalFile,
    NotARunFolder,
    SiteExportRefused,
    StageNeedsInput,
)
from webench.harness.arms import HarnessArm
from webench.models import Vertical
from webench.release import RELEASE_FILE
from webench.router.candidate import CANDIDATE_FILE
from webench.scoring.protocol import Scorer
from webench.storage.locations import S3Location, parse_location
from webench.validation.config import SideBuild
from webench.validation.gate import POINTS, decimal, percent
from webench.validation.run import ValidationTally
from webench.validation.stages import FULL, ORDER, PILOT, REPLAY


def resolve(root: Path, path: Path) -> Path:
    """A path the user typed, relative to where they are, or the repo root when it isn't there."""
    return path.resolve() if os.path.exists(path) or path.is_absolute() else (root / path).resolve()


def resolve_location(root: Path, uri: str) -> str:
    """An ``s3://`` location as given; a local one resolved like ``resolve``."""
    location = parse_location(uri)
    return uri if isinstance(location, S3Location) else str(resolve(root, location))


def subcommand[T: BaseModel](parent: BaseModel, kind: type[T]) -> T:
    """``parent``'s subcommand, which is a ``kind``; pydantic-settings exits with the usage when none was given."""
    sub = get_subcommand(parent, is_required=True)
    if not isinstance(sub, kind):
        raise TypeError(f"{type(parent).__name__}'s subcommand is a {type(sub).__name__}, not a {kind.__name__}")
    return sub


def estimate(cost_usd: float | None, source: str) -> str:
    """``$0.12 (webrouter prices)``, or ``unknown`` when no source has a price."""
    return "unknown" if cost_usd is None else f"${cost_usd:.2f} ({source})"


def total_estimate(plan: Any) -> str:
    """The plan's estimated total, said to be a lower bound when any of its parts is unknown."""
    parts = [row.estimated_cost_usd for row in plan.rows]
    parts += [plan.answer_writer_estimated_cost_usd] if plan.answer_writer_calls else []
    if plan.total_estimated_cost_usd is None:
        return "cost unknown"
    unknown = " (at least: some costs unknown)" if None in parts else ""
    return f"about ${plan.total_estimated_cost_usd:.2f}{unknown}"


def router_eval_lines(evaluation: Any) -> list[str]:
    """One line per set and router, then its precision and recall per tool."""
    lines = [
        f"{'set':<28} {'router':<9} {'n':>5}  {'macro F1 [95% CI]':<22} {'acc':>5} {'linear':>6} {'soft':>5} "
        f"{'qwk':>5} {'below':>5} {'above':>5}"
    ]
    for result in evaluation.results:
        s, o = result.score, result.score.ordinal
        kappa = "N/A" if o.quadratic_kappa is None else f"{o.quadratic_kappa:.3f}"
        low, high = s.macro_f1_ci95
        lines.append(
            f"{result.set:<28} {result.router:<9} {s.n:>5}  {s.macro_f1:.3f} [{low:.3f}, {high:.3f}]   "
            f"{s.accuracy:>5.3f} {o.linear:>6.3f} {o.soft:>5.3f} {kappa:>5} {o.below:>5.3f} "
            f"{o.above:>5.3f}"
        )
        tools = "  ".join(
            f"{tool} P {t.precision:.2f} R {t.recall:.2f}" for tool, t in s.per_tool.items() if t.support or t.predicted
        )
        lines.append(f"{'':<28} {tools}")
    for fold in evaluation.unavailable:
        lines.append(f"{fold.set:<28} {fold.router:<9} unavailable (held out {fold.source!r}): {fold.reason}")
    return lines


def _diff(diff: Any) -> str:
    low, high = diff.ci95
    return f"{100 * diff.mean_diff:+5.1f} [{100 * low:+5.1f}, {100 * high:+5.1f}]"


def router_e2e_lines(result: Any) -> list[str]:
    """One line per policy (quality and differences on 0-100), then each router against a random split."""
    left = ", ".join(f"{why} {n}" for why, n in result.left_out.items()) or "none"
    costed = result.policies[0].costed
    lines = [
        f"{result.n} questions with {result.search_config} and {result.research_config} both judged "
        f"({result.scorer_version}); left out: {left}"
        + (f"; $/question over the {costed} with both costs known" if costed != result.n else ""),
        f"{'policy':<16} {'quality':>7}  {'vs always-search [95% CI]':<26} {'correct':>7} {'research':>8} "
        f"{'$/question':>10} {'p50 s':>6}",
    ]
    for p in result.policies:
        cost = f"{p.cost_per_question_usd:.3f}" if p.cost_per_question_usd is not None else "unknown"
        lines.append(
            f"{p.name:<16} {100 * p.quality:>7.1f}  {_diff(p.vs_search) if p.vs_search else '':<26} "
            f"{p.fully_correct:>7.0%} {p.research_share:>8.0%} {cost:>10} {p.p50_latency_s:>6.0f}"
        )
    for s in result.random_splits:
        lines.append(
            f"{s.router} vs random at {s.research_share:.0%} research: {_diff(s.vs_random)} "
            f"(random {100 * s.random_quality:.1f})"
        )
    if result.threshold_sweep:
        lines.append("threshold sweep")
        lines.append(
            f"{'threshold':>9} {'quality':>7}  {'vs always-search [95% CI]':<26} {'research':>8} "
            f"{'$/question':>10} {'p50 s':>6} {'vs random [95% CI]':<26}"
        )
        for row in result.threshold_sweep:
            p, s = row.policy, row.random_split
            cost = f"{p.cost_per_question_usd:.3f}" if p.cost_per_question_usd is not None else "unknown"
            lines.append(
                f"{row.threshold:>9.2f} {100 * p.quality:>7.1f}  {_diff(p.vs_search):<26} "
                f"{p.research_share:>8.0%} {cost:>10} {p.p50_latency_s:>6.0f} {_diff(s.vs_random):<26}"
            )
    return lines


def _names(given: list[str] | None) -> list[str] | None:
    """A list option's names, split on commas as well as spaces; None when it wasn't given."""
    if not given:
        return None
    return [name.strip() for part in given for name in part.split(",") if name.strip()]


class Commands:
    """The handlers, over one ``api`` module (the real one, or a test's fake)."""

    def __init__(self, api: Any, root: Path, env: dict[str, str]) -> None:
        self.api = api
        self.root = root
        self.env = env

    def request(self, cmd: Run) -> Any:
        return self.api.RunRequest(
            tool=cmd.tool,
            suite=cmd.suite,
            vendor_configs=_names(cmd.vendor_configs),
            limit=cmd.limit,
            ids=resolve(self.root, cmd.ids) if cmd.ids else None,
            labels=_names(cmd.labels),
            tier_hint=cmd.tier_hint,
            split=cmd.split,
            name=cmd.name,
            run=resolve(self.root, cmd.run) if cmd.run else None,
            retry_failed=cmd.retry_failed,
            max_usd=cmd.max_usd,
        )

    def datasets(self, _: Datasets) -> int:
        suites = self.api.suites(self.root)
        if not suites:
            print("no suites in data_sets/suites/")
        for suite in suites:
            rows = ", ".join(f"{split} {count}" for split, count in sorted(suite.rows_by_split.items()))
            sha256 = "ok" if suite.sha256_ok else "changed"
            print(f"{suite.name:24} {','.join(suite.tools):16} {rows or '-':24} sha256 {sha256}")
        return 0

    def _print_checks(self, checks: list[Any]) -> None:
        for check in checks:
            print(f"{'ok ' if check.ok else 'NO '} {check.name:14} {check.detail}")

    def _dry_run(self, request: Any, checks: list[Any]) -> int:
        plan = self.api.plan(self.root, request, self.env)
        print(plan.run_dir)
        done = plan.already_done
        print(f"already final: {done.ok} ok, {done.vendor_error} vendor_error, {done.our_error} our_error")
        for row in plan.rows:
            minutes = "unknown" if row.estimated_seconds is None else f"{row.estimated_seconds / 60:.0f} min"
            cost = estimate(row.estimated_cost_usd, row.estimated_cost_source)
            print(f"  {row.vendor_config:32} {row.calls:6} calls  {cost:36}  {minutes}")
        if plan.answer_writer_calls:
            cost = estimate(plan.answer_writer_estimated_cost_usd, plan.answer_writer_estimated_cost_source)
            print(f"  {'answer writer':32} {plan.answer_writer_calls:6} calls  {cost:36}  {plan.answer_writer}")
        print(f"Total: {sum(row.calls for row in plan.rows)} calls, {total_estimate(plan)}")
        self._print_checks(checks)
        code: int = self.api.exit_code_for_dry_run(checks)
        return code

    def run(self, cmd: Run) -> int:
        request = self.request(cmd)
        self.api.validate_request(request)
        checks = self.api.checks(self.root, request, self.env)
        if cmd.dry_run:
            return self._dry_run(request, checks)
        failed = [check for check in checks if not check.ok]
        if self.api.blocks_run(failed):
            self._print_checks(failed)
            print(f"nothing ran; see `webench run {cmd.tool} --dry-run`", file=sys.stderr)
            return 2
        for check in failed:  # judge or judge keys: you can run, but not judge
            print(f"note: {check.name}: {check.detail}")
        out = self.api.run(self.root, request, self.env)
        print(out.run_dir)
        counts = out.counts
        print(
            f"{counts.ok} ok, {counts.vendor_error} vendor_error, {counts.our_error} our_error, "
            f"{counts.pending} pending"
        )
        for row in out.rows:
            counts = row.counts
            print(
                f"  {row.vendor_config:28} {counts.ok} ok, {counts.vendor_error} vendor_error, "
                f"{counts.our_error} our_error"
            )
        if out.stopped:
            print(f"stopped: {out.stopped}")
        if out.not_run:
            print(f"{out.not_run} not run (the run was cancelled or stopped at its cap, or their vendor was paused)")
        code: int = self.api.exit_code_for_run(out)
        if code:
            print(
                "Some vendor calls ended our_error or pending, or never ran: run the same command with --run <folder> "
                "to resume."
            )
        return code

    def judge(self, cmd: Judge) -> int:
        run_dir = resolve(self.root, cmd.run)
        repeat = None if cmd.repeat_sample is None else self.api.Repeat(size=cmd.repeat_sample, seed=cmd.seed)
        if cmd.dry_run:
            plan = self.api.plan_judge(run_dir, self.env, evidence=cmd.policy(), repeat=repeat)
            print(plan.run_dir)
            cost = estimate(plan.estimated_cost_usd, plan.estimated_cost_source)
            print(f"{plan.scorer_version} {plan.judge_pass} pass: {plan.calls} answers to judge, {cost}")
            if cmd.max_usd is not None:
                print(f"--max-usd stops starting answers at ${cmd.max_usd:.2f} of known spend")
            return 0
        out = self.api.judge(
            run_dir, self.env, workers=cmd.workers, evidence=cmd.policy(), repeat=repeat, max_usd=cmd.max_usd
        )
        print(out.run_dir)
        print(f"{out.scorer_version} {out.judge_pass} pass: {out.scored} scored, {out.unscored} not scored")
        code: int = self.api.exit_code_for_judge(out)
        if code:
            print(f"first reason: {out.first_error}")
            print("Fix the cause (often a judge or evidence vendor out of credit) and run `webench judge` again.")
        return code

    def _board(self, out: Any) -> int:
        print(out.run_dir)
        print(f"wrote {out.board_json} and {out.summary_md} (scorer {out.scorer_version or 'none'})")
        if out.judge_noise is not None:
            print(f"wrote {out.judge_noise}")
        for path in out.label_files:
            print(f"wrote {path}")
        print(Path(out.summary_md).read_text() if Path(out.summary_md).exists() else "")
        return 0

    def board(self, cmd: Board) -> int:
        out = self.api.board(
            resolve(self.root, cmd.run),
            cmd.scorer_version,
            labels=_names(cmd.labels),
            data_sets=self.api.data_sets_dir(self.root),
        )
        return self._board(out)

    def summary(self, cmd: Summary) -> int:
        return self._board(self.api.summary(resolve(self.root, cmd.run)))

    def check(self, cmd: Check) -> int:
        if cmd.rules is not None:
            return self.check_harness(cmd, cmd.rules)
        out = self.api.check(
            resolve(self.root, cmd.run[0]),
            release=resolve(self.root, cmd.release) if cmd.release is not None else None,
            root=self.root,
            stage=cmd.stage,
            overrides={
                "min_answered_share": cmd.min_answered_share,
                "min_judged_share": cmd.min_judged_share,
                "min_effort_pairs": cmd.min_effort_pairs,
                "effort_alpha": cmd.effort_alpha,
            },
            scorer_version=cmd.scorer_version,
            repeat_verdicts=resolve(self.root, cmd.repeat_verdicts) if cmd.repeat_verdicts else None,
            split=cmd.split,
        )
        print(out.run_dir)
        print(f"wrote {out.check_json} and {out.check_md}")
        if out.in_progress:
            print("in progress: a run is writing to this folder, or some calls are still pending")
        if out.not_asked:
            print(f"not asked yet: {out.not_asked} (a run still going, or one cut short by --limit or --ids)")
        for failure in out.failures:
            print(f"  {failure}")
        print(f"gates: {'PASS' if out.passed else 'FAIL'}")
        return 0 if out.passed else 1

    def check_harness(self, cmd: Check, rules: str) -> int:
        out = self.api.check_harness(
            self.root, rules, [resolve(self.root, run) for run in cmd.run], scorer_version=cmd.scorer_version
        )
        print_harness_check(out)
        return 0 if all(result.passed for result in out.results) else 1

    def costs(self, cmd: Costs) -> int:
        target = subcommand(cmd, CostsReconcile)
        out = self.api.reconcile_costs(
            resolve(self.root, target.run), self.env, firecrawl_credits_used=target.firecrawl_credits_used
        )
        print(out.run_dir)
        changed_or_failed = [row for row in out.rows if row.reconciled or row.unmeasured or row.note]
        for row in changed_or_failed:
            note = f" ({row.note})" if row.note else ""
            print(f"  {row.vendor_config:32} {row.reconciled} reconciled, {row.unmeasured} not measured{note}")
        for name, count in sorted(out.no_rule.items()):
            print(f"  {name}: {count} estimated or unknown, no after-the-fact source")
        for notice in out.notices:
            print(f"  {notice}")
        if not (changed_or_failed or out.no_rule or out.notices):
            print("every ok response's cost is already measured")
        code: int = out.exit_code
        return code

    def question_selection(self, cmd: QuestionSource) -> Any:
        """None when ``cmd`` names no questions."""
        if not (refs := _names(cmd.questions)):
            return None
        return self.api.QuestionSelection(
            refs=tuple(_question_ref(self.root, ref) for ref in refs),
            data_sets=self.api.data_sets_dir(self.root),
            split=cmd.split,
            ids=tuple(resolve(self.root, path) for path in cmd.ids or ()),
        )

    def questions(self, cmd: Questions) -> int:
        sub = get_subcommand(cmd, is_required=True)
        if isinstance(sub, QuestionsUses):
            for use in self.api.read_register(_local_file(self.root, "--register", sub.register_file)).uses:
                print_use(use)
            return 0
        if isinstance(sub, QuestionsRecord):
            recorded = self.api.record_questions(
                _local_file(self.root, "--register", sub.register_file),
                self.question_selection(sub),
                use=sub.use,
                subjects=tuple(sub.subject),
                repo=self.root,
                on=sub.on,
                none_because=sub.none_because,
                note=sub.note,
            )
            print_use(recorded)
            return 0
        if isinstance(sub, QuestionsReady):
            ready = self.api.questions_ready(
                _local_file(self.root, "--register", sub.register_file),
                resolve(self.root, sub.questions),
                resolve(self.root, sub.limits),
                use_on=sub.use_on,
                tests=tuple(sub.tests or ()),
                repo=self.root,
                out=_local_file(self.root, "--out", sub.out) if sub.out else None,
            )
            print_ready(ready)
            return 0 if ready.passed else 1
        check = subcommand(cmd, QuestionsCheck)
        report = self.api.check_questions(
            _local_file(self.root, "--register", check.register_file),
            self.question_selection(check),
            tests=tuple(check.tests or ()),
            repo=self.root,
            out=_local_file(self.root, "--out", check.out) if check.out else None,
        )
        print_check(report)
        code: int = self.api.exit_code_for_questions(report)
        return code

    def router(self, cmd: Router) -> int:
        """Dispatch ``router eval`` or the selected router build target."""
        if cmd.eval is not None:
            return self.router_eval(cmd.eval)
        if cmd.e2e is not None:
            return self.router_e2e(cmd.e2e)
        if cmd.tool_choice is not None:
            return self.router_tool_choice(cmd.tool_choice)
        if cmd.freeze_labels is not None:
            return self.router_freeze_labels(cmd.freeze_labels)
        if cmd.assistant_choices is not None:
            return self.router_assistant_choices(cmd.assistant_choices)
        build = subcommand(cmd, RouterBuild)
        if build.plan_providers is not None:
            return self.plan_providers(build.plan_providers)
        target = subcommand(build, DatasetBuild)
        return self.dataset_build(target)

    def plan_providers(self, cmd: PlanProviders) -> int:
        request = self.api.BuildMethodTableRequest(
            boards=[resolve_location(self.root, uri) for uri in cmd.boards],
            previous=resolve(self.root, cmd.previous) if cmd.previous is not None else None,
            out=resolve(self.root, cmd.out),
            release=resolve(self.root, cmd.release),
            results=resolve_location(self.root, cmd.results) if cmd.results is not None else None,
        )
        result = self.api.build_method_table(self.root, request)
        print(
            f"wrote {result.file} ({result.measured_rows} measured rows, {sum(result.carried.values())} carried, "
            f"sha256 {result.sha256})"
        )
        if result.ignored:
            print(f"ignored unlisted arms: {', '.join(result.ignored)}")
        return 0

    def dataset_build(self, target: DatasetBuild) -> int:
        request = self.api.BuildToolTableRequest(
            datasets=resolve_location(self.root, target.datasets),
            datasets_manifest_sha256=target.datasets_manifest_sha256,
            cache=resolve(self.root, target.cache),
            out=resolve(self.root, target.out),
            release=resolve(self.root, target.release),
            results=None if target.results is None else resolve_location(self.root, target.results),
            trained_at=target.trained_at,
        )
        if isinstance(target, PlanDepth):
            out = self.api.build_stage2(self.root, request)
            counts = f"{out.requests} rows, {out.terms} terms"
        else:
            out = self.api.build_tool_table(self.root, request)
            counts = f"{out.requests} requests from {out.sources} sources"
        print(f"wrote {out.file} ({counts}, sha256 {out.sha256})")
        print(f"recorded in {out.out / CANDIDATE_FILE}")
        if request.results is not None:
            print(f"uploaded {out.out} to {request.results}")
        return 0

    def check_request(self, cmd: CheckFlags) -> Any:
        """The api request for a ``judge-check`` subcommand."""
        caps = {"max_usd": cmd.max_usd, "workers": cmd.workers}
        if isinstance(cmd, Pairwise):
            return self.api.PairwiseRequest(
                run=resolve(self.root, cmd.run),
                model=cmd.model,
                seed=cmd.seed,
                both_orders=cmd.both_orders,
                scorer_version=cmd.scorer_version,
                **caps,
            )
        if isinstance(cmd, PlantedErrors):
            kinds = tuple(cmd.kinds) if cmd.kinds else self.api.PlantedErrorsRequest.model_fields["kinds"].default
            return self.api.PlantedErrorsRequest(
                run=resolve(self.root, cmd.run),
                size=cmd.size,
                seed=cmd.seed,
                kinds=kinds,
                evidence=cmd.policy(),
                **caps,
            )
        if isinstance(cmd, ClosedBook):
            return self.api.ClosedBookRequest(
                suite=cmd.suite,
                model=cmd.model,
                split=cmd.split,
                limit=cmd.limit,
                name=cmd.name,
                evidence=cmd.policy(),
                **caps,
            )
        raise TypeError(f"not a judge check: {type(cmd).__name__}")

    def judge_check(self, cmd: JudgeCheck) -> int:
        sub = subcommand(cmd, CheckFlags)
        request = self.check_request(sub)
        if sub.dry_run:
            plan = self.api.plan_judge_check(self.root, request, self.env)
            print(plan.run_dir)
            model = estimate(plan.model_cost_usd, plan.model_cost_source)
            judge = estimate(plan.judge_cost_usd, plan.judge_cost_source)
            print(
                f"{plan.check}: {plan.model_calls} model calls, {model}; {plan.judge_calls} answers to judge, {judge}"
            )
            if sub.max_usd is not None:
                print(f"--max-usd stops starting calls at ${sub.max_usd:.2f} of known spend")
            return 0
        out = self.api.judge_check(self.root, request, self.env)
        print(out.run_dir)
        print(f"{out.check}: {out.done} done, {out.not_done} not done; model calls ${out.cost_usd:.2f}")
        if out.report_json is not None:
            print(f"wrote {out.report_json} and {out.report_md}")
        if out.stopped:
            print(f"stopped: {out.stopped}")
        if out.first_error:
            print(f"first error: {out.first_error}")
        code: int = self.api.exit_code_for_check(out)
        if code:
            print("Run the same command again to finish it.")
        return code

    def router_eval(self, cmd: RouterEval) -> int:
        request = self.api.RouterEvalRequest(
            candidate=resolve(self.root, cmd.candidate),
            datasets=resolve_location(self.root, cmd.datasets),
            datasets_manifest_sha256=cmd.datasets_manifest_sha256,
            cache=resolve(self.root, cmd.cache),
            release=resolve(self.root, cmd.release),
            tool_table_release=resolve(self.root, cmd.tool_table_release) if cmd.tool_table_release else None,
            stage2_release=resolve(self.root, cmd.stage2_release) if cmd.stage2_release else None,
            eval_release=resolve(self.root, cmd.eval_release) if cmd.eval_release else None,
            sets=tuple(_names(cmd.sets) or ()),
        )
        out = self.api.evaluate_router(request)
        for line in router_eval_lines(out.evaluation):
            print(line)
        print(f"wrote {out.file} (sha256 {out.sha256})")
        print(f"recorded in {request.candidate / CANDIDATE_FILE}")
        return 0

    def router_e2e(self, cmd: RouterE2E) -> int:
        request = self.api.RouterE2ERequest(
            run=resolve(self.root, cmd.run),
            candidate=resolve(self.root, cmd.candidate),
            release=resolve(self.root, cmd.release),
            scorer_version=cmd.scorer_version,
            search_config=cmd.search_config,
            research_config=cmd.research_config,
            threshold_sweep=tuple(cmd.threshold_sweep or ()),
            out=resolve(self.root, cmd.out) if cmd.out is not None else None,
        )
        out = self.api.router_e2e(request)
        for line in router_e2e_lines(out.result):
            print(line)
        print(f"wrote {out.file}")
        return 0

    def router_tool_choice(self, cmd: RouterToolChoice) -> int:
        request = self.api.RouterToolChoiceRequest(
            candidate=resolve(self.root, cmd.candidate),
            labels=resolve(self.root, cmd.labels),
            assistant_choices=resolve(self.root, cmd.assistant_choices) if cmd.assistant_choices else None,
            release=resolve(self.root, cmd.release),
            out=resolve(self.root, cmd.out) if cmd.out is not None else None,
            seed=cmd.seed,
            resamples=cmd.resamples,
        )
        out = self.api.router_tool_choice(request)
        for result in out.result.results:
            s = result.score
            low, high = s.macro_f1_ci95
            print(
                f"{result.policy:<12} n={s.n:<4} accuracy={s.accuracy:.3f} "
                f"macro_f1={s.macro_f1:.3f} [{low:.3f}, {high:.3f}]"
            )
        for comparison in out.result.comparisons:
            low, high = comparison.macro_f1_delta_ci95
            print(
                f"{comparison.policy:<12} vs assistant: "
                f"delta_f1={comparison.macro_f1_delta_vs_assistant:+.3f} "
                f"[{low:+.3f}, {high:+.3f}] {comparison.conclusion}; "
                f"next: {comparison.next_action}"
            )
        if out.result.left_out:
            print(f"left out: {out.result.left_out}")
        print(f"wrote {out.file}")
        return 0

    def router_freeze_labels(self, cmd: RouterFreezeLabels) -> int:
        request = self.api.FreezeLabelsRequest(
            run=resolve(self.root, cmd.run),
            out=resolve(self.root, cmd.out),
            report=resolve(self.root, cmd.report) if cmd.report is not None else None,
            scorer_version=cmd.scorer_version,
            search_config=cmd.search_config,
            research_config=cmd.research_config,
            min_margin=cmd.min_margin,
            seed=cmd.seed,
        )
        out = self.api.freeze_labels(request)
        print(f"{out.labels}: {out.result.rows_written} labels; {out.result.by_label}; left out {out.result.left_out}")
        print(f"wrote {out.report}")
        return 0

    def router_assistant_choices(self, cmd: RouterAssistantChoices) -> int:
        request = self.api.AssistantChoicesRequest(
            run=resolve(self.root, cmd.run),
            out=resolve(self.root, cmd.out),
            report=resolve(self.root, cmd.report) if cmd.report is not None else None,
            config=cmd.config,
        )
        out = self.api.assistant_choices(request)
        print(f"{out.choices}: {out.result.rows_written} choices; {out.result.by_tool}; left out {out.result.left_out}")
        print(f"wrote {out.report}")
        return 0

    def _later_plans(self, later: list[Any]) -> None:
        # None past the pilot when the release file caps no later stage.
        for stage, plan in zip(ORDER[1:], later, strict=False):
            print(f"\nthen {stage}, planned as if run now: it counts the earlier stages' questions too")
            self._validation_plan(plan, stage)

    def _validation_plan(self, plan: Any, stage: str) -> int:
        print(plan.run_dir)
        print(f"baseline: webrouter {plan.baseline}, release {plan.base_release}")
        print(f"candidate: {plan.candidate}, release {plan.candidate_release}")
        for name in plan.replaced:
            print(f"  replaced: {name}")
        for name in plan.kept:
            print(f"  kept from baseline: {name}")
        if plan.identical:
            print("  the candidate's files are the baseline's own: an A/A check")
        print(f"{plan.questions} questions for each of {len(plan.agent_configs)} agent configs:")
        for name in plan.agent_configs:
            print(f"  {name}")
        print(
            f"{plan.answers_to_make} answers to make, about ${plan.budget_bound_usd:.2f} at each model's whole "
            f"budget once, and ${plan.judge_bound_usd:.2f} to judge them: ${plan.remaining_usd:.2f}"
        )
        print(
            f"cap ${plan.max_usd:.2f} on this stage's own questions, answers and judging over every attempt; "
            f"spent so far ${plan.spent.total_usd:.2f}"
        )
        held = plan.thresholds
        if stage == PILOT:
            direction = f", pilot difference at least {decimal(held.pilot_min_diff * POINTS, 1)} points"
        else:
            direction = ", candidate minus base not wholly below 0 (95% interval)"
        if stage == FULL:
            lift = "not checked" if held.min_lift is None else f"at least {decimal(held.min_lift * POINTS, 1)} points"
            direction += f", candidate minus alone {lift}"
        print(
            f"gate: answered and judged at least {percent(held.min_answered)} and {percent(held.min_judged)}, web "
            f"spend at most {decimal(held.max_web_spend_of_budget, 2)}x the budget{direction}"
        )
        return 0

    def _replay(self, cmd: Validate) -> int:
        if cmd.calls is None:
            raise StageNeedsInput("validate replay needs --calls: the validation folder (or s3://) to replay")
        paid_flags = {
            "out",
            "release",
            "results",
            "max_usd",
            "answers_only",
            "dry_run",
            "suite",
            "exclude_evidence",
            "own_evidence",
        }
        if unused := sorted(cmd.model_fields_set & paid_flags):
            names = ", ".join("--" + name.replace("_", "-") for name in unused)
            raise StageNeedsInput(f"{names} are for the paid stages. Replay uses the recorded calls.")
        request = self.api.ReplayRequest(
            calls=resolve_location(self.root, cmd.calls),
            candidate=None if cmd.candidate is None else resolve_location(self.root, cmd.candidate),
            candidate_checkout=None if cmd.candidate_checkout is None else resolve(self.root, cmd.candidate_checkout),
            candidate_release=cmd.candidate_release,
            baseline=cmd.baseline,
            allow_identical=cmd.allow_identical,
            cache=resolve(self.root, cmd.cache),
            models=_names(cmd.models),
            name=cmd.name,
            min_tool_agreement=cmd.min_tool_agreement,
        )
        out = self.api.replay(self.root, request, self.env)
        print(out.report_path)
        print(self.api.replay_summary(out.report), end="")
        code: int = out.exit_code
        return code

    def site(self, cmd: Site) -> int:
        sub = subcommand(cmd, SiteExport)
        boards = _site_boards(sub.board)
        tools = get_args(Vertical)
        if unknown := sorted(set(boards) - set(tools)):
            raise SiteExportRefused(f"--board {', '.join(unknown)}: a board's tool is one of {', '.join(tools)}")
        out = self.api.export_site(
            self.api.SiteExportRequest(
                boards={tool: resolve(self.root, Path(path)) for tool, path in boards.items()},
                base=resolve(self.root, sub.base),
                out=resolve(self.root, sub.out),
                run_date=sub.run_date,
                vendor_configs=self.root / self.api.VENDOR_CONFIGS_FILE,
                ids=resolve(self.root, sub.ids) if sub.ids is not None else None,
            )
        )
        for row in out.left_off:
            print(f"left off {row.tool} {row.vendor_config}: {row.reason}")
        for kept in out.kept:
            print(
                f"kept {kept.tool} {kept.name}: no config in vendor_configs.toml writes it, copied from the base file"
            )
        print(f"{'wrote' if out.changed else 'unchanged'} {out.out}")
        return 0

    def release(self, cmd: ReleaseGroup) -> int:
        if isinstance(get_subcommand(cmd, is_required=True), ReleaseReport):
            return self._release_report(subcommand(cmd, ReleaseReport))
        if isinstance(get_subcommand(cmd, is_required=True), ReleaseBenchmark):
            return self._benchmark(subcommand(cmd, ReleaseBenchmark))
        sub = subcommand(cmd, ReleaseRun)
        request = self.api.ReleaseRunRequest(
            datasets=resolve_location(self.root, sub.datasets),
            datasets_manifest_sha256=sub.datasets_manifest_sha256,
            suite=_suite(self.root, sub.suite),
            out=_local_out(self.root, sub.out),
            depth=sub.depth,
            boards=tuple(resolve_location(self.root, uri) for uri in sub.boards or ()),
            benchmark=None if sub.benchmark is None else _local_out(self.root, sub.benchmark),
            baseline=sub.baseline,
            models=_names(sub.models),
            release=None if sub.release is None else resolve(self.root, sub.release),
            max_usd=sub.max_usd,
            results=None if sub.results is None else resolve_location(self.root, sub.results),
            cache=resolve(self.root, sub.cache),
        )
        if sub.dry_run:
            plan = self.api.plan_release_run(self.root, request)
            if plan.pilot is not None:
                self._validation_plan(plan.pilot, PILOT)
                self._later_plans(plan.later)
                return 0
            print(plan.out)
            print(f"unchanged: the same as webrouter {plan.baseline} but for the training date, so no pilot to run")
            return 0
        out = self.api.release_run(self.root, request, self.env)
        self._release_result(out)
        if request.results is not None:
            print(f"uploaded {out.out} to {request.results}")
        code: int = out.exit_code
        return code

    def _release_report(self, sub: ReleaseReport) -> int:
        results = None if sub.results is None else resolve_location(self.root, sub.results)
        out = self.api.release_report(_local_out(self.root, sub.out), results=results)
        self._release_result(out)
        if results is not None:
            print(f"uploaded {out.out} to {results}")
        code: int = out.exit_code
        return code

    def _benchmark(self, sub: ReleaseBenchmark) -> int:
        request = self.api.BenchmarkRequest(
            out=_local_out(self.root, sub.out),
            max_usd=sub.max_usd,
            reserve_usd=sub.reserve_usd,
            release=resolve(self.root, sub.release) if sub.release else self.root / RELEASE_FILE,
            results=None if sub.results is None else resolve_location(self.root, sub.results),
            workers=sub.workers,
            limit=sub.limit,
            check_keys=sub.check_keys,
            skip_vendors=tuple(_names(sub.skip_vendors) or ()),
            datasets=None if sub.datasets is None else resolve_location(self.root, sub.datasets),
        )
        if sub.limit:
            print(f"a sample: the first {sub.limit} questions of each suite; its boards never train the provider table")
        if sub.dry_run:
            return self._benchmark_plan(self.api.plan_benchmark(self.root, request, self.env))
        out = self.api.benchmark(self.root, request, self.env)
        print(out.out)
        self._benchmark_cost(out.cost)
        print(f"spent ${out.spent_usd:.2f} on answers and judging in this attempt")
        if out.result.stopped:
            print(f"stopped: {out.result.stopped}")
        print(f"result: {out.result.result}")
        if out.result.result == "incomplete":
            print("Some questions have no answer or verdict yet: run the same command again to finish.")
        if request.results is not None:
            print(f"uploaded {out.out} to {request.results}")
        code: int = self.api.exit_code_for_benchmark(out)
        return code

    def _benchmark_cost(self, cost: Any) -> None:
        for tool, spend in cost.tools.items():
            print(f"{tool}: {spend.run}")
            rows = [*spend.vendor_configs, ("answer writer", spend.answer_writer), ("judge", spend.judge)]
            for row in rows:
                name, line = row if isinstance(row, tuple) else (row.vendor_config, row)
                guess = "unknown" if line.estimate_usd is None else f"${line.estimate_usd:.2f}"
                unknown = f", {line.unknown_cost_calls} calls of unknown cost" if line.unknown_cost_calls else ""
                print(f"  {name:32} estimate {guess:>10}  actual ${line.actual_usd:.2f}{unknown}")
        total = "unknown" if cost.estimate_usd is None else f"${cost.estimate_usd:.2f}"
        print(f"Total: estimate {total}, actual ${cost.actual_usd:.2f}")

    def _benchmark_plan(self, plan: Any) -> int:
        print(plan.out)
        self._benchmark_cost(plan.estimate)
        left = "unknown" if plan.remaining_usd is None else f"${plan.remaining_usd:.2f}"
        print(f"still to ask and judge: {left}; reserved: ${plan.reserve_usd:.2f}; --max-usd: ${plan.max_usd:.2f}")
        self._print_checks(list(plan.checks))
        needed = plan.needed_usd
        if needed is None or needed > plan.max_usd:
            need = "a price for every call" if needed is None else f"${needed:.2f}"
            print(f"NO  max-usd        a paid run is refused: it needs {need}")
            return 1
        print("ok  max-usd        covers what is left and the reserve")
        return 0 if all(check.ok for check in plan.checks) else 1

    def _release_result(self, out: Any) -> None:
        result = out.result
        print(out.out)
        print(f"baseline: webrouter {result.baseline}")
        if result.candidate_release is not None:
            print(f"candidate: release {result.candidate_release}, replacing {', '.join(result.replaced)}")
        unanswered = f"{result.failed} failed, {result.lost} lost, {result.not_asked} not asked"
        stages = f" over {', '.join(result.stages)}" if result.stages else ""
        print(f"{unanswered}; spent ${result.spent_usd:.2f}{stages}")
        if result.stopped:
            print(f"stopped: {result.stopped}")
        print(f"result: {result.result}")
        for failure in result.failures:
            print(f"  {failure}")
        if result.result == "incomplete":
            print("Some questions have no answer or verdict yet: run the same command again to finish.")
        elif result.result == "gate_failed" and result.failed:
            print("Some answers failed: run the same command again to ask those questions again.")

    def validate(self, cmd: Validate) -> int:
        if cmd.stage == REPLAY:
            return self._replay(cmd)
        if cmd.suite is None:
            raise StageNeedsInput(f"validate {cmd.stage} needs --suite: the questions both sides answer")
        if cmd.calls is not None or cmd.min_tool_agreement is not None:
            raise StageNeedsInput("--calls and --min-tool-agreement are for validate replay")
        if cmd.name is not None:
            raise StageNeedsInput(
                f"--name is for validate replay; give validate {cmd.stage} --out <folder> instead (a folder an "
                "earlier --name made is runs/validation/<suite>-<hash>-<name>)"
            )
        request = self.api.ValidateRequest(
            stage=cmd.stage,
            suite=_suite(self.root, cmd.suite),
            candidate=None if cmd.candidate is None else resolve_location(self.root, cmd.candidate),
            candidate_checkout=None if cmd.candidate_checkout is None else resolve(self.root, cmd.candidate_checkout),
            candidate_release=cmd.candidate_release,
            baseline=cmd.baseline,
            allow_identical=cmd.allow_identical,
            results=None if cmd.results is None else resolve_location(self.root, cmd.results),
            cache=resolve(self.root, cmd.cache),
            models=_names(cmd.models),
            evidence=cmd.policy(),
            out=None if cmd.out is None else _local_out(self.root, cmd.out),
            release=None if cmd.release is None else resolve(self.root, cmd.release),
            max_usd=cmd.max_usd,
            judge=not cmd.answers_only,
        )
        if cmd.dry_run:
            return self._validation_plan(self.api.plan_validation(self.root, request), cmd.stage)
        out = self.api.validate(self.root, request, self.env)
        print(out.run_dir)
        print(
            f"{out.answered} answered, {out.failed} failed, {out.lost} lost, {out.not_asked} not asked; "
            f"spent ${out.spent_usd:.2f} on answers"
        )
        print(f"{out.scorer_version or 'not judged'}: {out.scored} scored, {out.unscored} not scored")
        if out.stopped:
            print(f"stopped: {out.stopped}")
        if out.a_a_check:
            print("A/A check: the candidate's files are the baseline's own, so any difference is noise")
        print(f"gate ({out.gate.stage}): {'passed' if out.gate.passed else 'FAILED'}")
        for failure in out.gate.failures:
            print(f"  {failure}")
        code: int = out.exit_code
        if code and out.gate.passed:
            print("Some questions have no answer yet: run the same command again to ask them.")
        return code

    def agent(self, cmd: AgentRun) -> int:
        if cmd.harness:
            return self._harness(cmd)
        if cmd.arm == "webrouter" and (not cmd.webrouter or not cmd.release):
            raise InvalidAgentConfigs("the webrouter arm needs --webrouter and --release")
        build = SideBuild(webrouter=cmd.webrouter, release=cmd.release) if cmd.webrouter and cmd.release else None
        try:
            plan = self.api.plan_one_arm(
                self.root, model=cmd.model, arm=cmd.arm, suite=cmd.suite, build=build, limit=cmd.limit
            )
        except ValueError as error:
            raise InvalidAgentConfigs(str(error)) from error
        print(f"{plan.config.name}: {len(plan.prompts)} test questions, ${plan.config.budget_usd:.2f} each")
        if cmd.dry_run:
            if cmd.answers_only:
                return 0
            missing = self.api.missing_judge_keys(self.env)
            print(f"judge keys: missing {', '.join(missing)}" if missing else "judge keys: ok")
            return 1 if missing else 0
        ready = None if cmd.answers_only else self.api.judge_ready(self.env)
        folder, tally = self.api.ask_one_arm(self.root, plan, self.env)
        return self._answered(folder, tally, plan, ready)

    def _harness(self, cmd: AgentRun) -> int:
        """``agent --harness``: a coding-agent CLI answers through one MCP server; the dry run prints its checks."""
        if not cmd.webrouter or not cmd.release:
            raise InvalidAgentConfigs(
                "--harness needs --webrouter and --release: the WebRouter build that runs the server and prices calls"
            )
        arm = self.api.HarnessArm(
            harness=cmd.harness, server=cmd.arm, cost_budget=cmd.cost_budget, time_budget=cmd.time_budget
        )
        codex_auth = resolve(self.root, cmd.codex_auth) if cmd.codex_auth else None
        try:
            plan = self._harness_plan(cmd, arm, SideBuild(webrouter=cmd.webrouter, release=cmd.release))
        except HarnessCliMissing as missing:
            if not cmd.dry_run:
                raise
            print(f"cli: NO {missing}")
            return 1
        except self.api.BUDGET_ERRORS as error:
            if not cmd.dry_run:
                raise
            print(f"budgets: NO {error}")
            return 1
        print(plan.config.name)
        print(plan.folder)
        print(f"{len(plan.prompts)} test questions")
        if cmd.dry_run:
            return self._harness_dry_run(cmd, plan, codex_auth)
        ready = None if cmd.answers_only else self.api.judge_ready(self.env, policy=self.api.HARNESS_EVIDENCE)
        asked = self.api.ask_harness(
            self.root,
            plan,
            self.env,
            max_usd=cmd.max_usd,
            concurrency=cmd.concurrency,
            retry_failed=cmd.retry_failed,
            codex_auth=codex_auth,
            environment=self.api.UvEnvironment(self.root, self.env),
            skip_provider_check=cmd.skip_provider_check,
        )
        return self._answered(asked.folder, asked.tally, asked.plan, ready)

    def _harness_plan(self, cmd: AgentRun, arm: HarnessArm, build: SideBuild) -> HarnessRunPlan:
        """The plan of ``agent --harness``, its budgets set as the run sets them."""

        def path(given: Path | None) -> Path | None:
            return resolve(self.root, given) if given else None

        plan: HarnessRunPlan = self.api.plan_harness(
            self.root,
            model=cmd.model,
            arm=arm,
            suite=cmd.suite,
            build=build,
            limit=cmd.limit,
            ids=_names(cmd.ids),
            name=cmd.name,
            budgets_from=path(cmd.budgets_from),
            time_budgets_from=path(cmd.time_budgets_from),
            budgets_ids=_names(cmd.budgets_ids),
            cost_budgets_file=path(cmd.cost_budgets_file),
            time_budgets_file=path(cmd.time_budgets_file),
        )
        return plan

    def _harness_dry_run(self, cmd: AgentRun, plan: HarnessRunPlan, codex_auth: Path | None) -> int:
        """The checks, the bound on spend and time, whether the provider check runs, and the judge keys; no paid
        call and nothing installed."""
        checks = self.api.harness_checks(plan, self.env, codex_auth=codex_auth)
        for check in checks:
            print(f"{check.name}: {'ok' if check.ok else 'NO'} {check.detail}")
        bound = self.api.harness_bound(plan)
        if bound.web_budget_usd is None:
            print("web spend: unbounded (no cost budget)")
        else:
            print(f"web budgets: ${bound.web_budget_usd:.2f} in all")
        print(f"longest time limit: {bound.longest_time_limit_s:.0f}s")
        if plan.arm.server not in self.api.CHECKED_SERVERS:
            print(f"provider check: not needed ({plan.arm.server})")
        elif cmd.skip_provider_check:
            print("provider check: skipped")
        else:
            print(
                "provider check: runs before asking; paid submissions: unknown until the build is installed (one per "
                "research and browse backend of its method table)"
            )
        code: int = self.api.exit_code_for_dry_run(checks)
        if not cmd.answers_only:
            missing = self.api.missing_judge_keys(self.env)
            print(f"judge keys: missing {', '.join(missing)}" if missing else "judge keys: ok")
            code = code or (1 if missing else 0)
        return code

    def _answered(self, folder: Path, tally: ValidationTally, plan: AnsweredPlan, ready: Scorer | None) -> int:
        """Print the tally, judge the answers unless ``ready`` is None (--answers-only), and the exit code: 1 when
        a question is left unanswered or an answer unjudged."""
        redact = self.api.redactor(self.api.secret_values(self.env))
        print(folder)
        print(f"{tally.answered} answered, {tally.failed} failed, {tally.lost} lost, {tally.not_asked} not asked")
        if tally.stopped:
            print(f"stopped: {tally.stopped}")
        judging_incomplete = False
        if ready is not None:
            judged = self.api.judge_one_arm(folder, plan, self.env, scorer=ready)
            print(f"{judged.scored} scored")
            if judged.stopped:
                print(f"stopped judging: {redact(judged.stopped)}")
            if judged.unscored:
                reason = (
                    redact(judged.first_error)
                    if judged.first_error
                    else "no verdict (a folder an older webench made with --limit: move or delete it and run again)"
                )
                print(f"{judged.unscored} not judged; first: {reason}")
            judging_incomplete = bool(judged.unscored or judged.stopped)
        return 1 if tally.lost or tally.not_asked or tally.stopped or judging_incomplete else 0


def _site_boards(given: list[str]) -> dict[str, str]:
    """``tool=path`` pairs by tool; SiteExportRefused for one without ``=`` or a tool named twice."""
    boards: dict[str, str] = {}
    for pair in given:
        tool, sep, path = pair.partition("=")
        if not sep or not tool or not path:
            raise SiteExportRefused(f"--board {pair}: give tool=path, e.g. search=runs/v3/x/board.json")
        if tool in boards:
            raise SiteExportRefused(f"--board names {tool} twice")
        boards[tool] = path
    return boards


def _question_ref(root: Path, ref: str) -> str:
    """A ``--questions`` that is an ``s3://`` location or a suite's name as given; a file or folder resolved."""
    is_path = not ref.startswith("s3://") and resolve(root, Path(ref)).exists()
    return str(resolve(root, Path(ref))) if is_path else ref


def _suite(root: Path, suite: str) -> str:
    """A ``--suite`` that is a location (s3:// or a folder) resolved; a suite name as given."""
    is_location = suite.startswith("s3://") or resolve(root, Path(suite)).is_dir()
    return resolve_location(root, suite) if is_location else suite


def _local_out(root: Path, uri: str) -> Path:
    """``--out`` resolved; NotARunFolder for an ``s3://`` one."""
    out = parse_location(uri)
    if isinstance(out, S3Location):
        raise NotARunFolder(f"--out {uri} must be a local folder: give --results to upload the finished one")
    return resolve(root, out)


def _local_file(root: Path, flag: str, uri: str) -> Path:
    """The file ``flag`` names, resolved; NotALocalFile for an ``s3://`` one or a folder."""
    file = parse_location(uri)
    if isinstance(file, S3Location):
        raise NotALocalFile(f"{flag} {uri} must be a local file: copy it from or to S3 yourself")
    if (resolved := resolve(root, file)).is_dir():
        raise NotALocalFile(f"{flag} {uri} is a folder: name a file")
    return resolved


def dispatch(sub: object, root: Path, run_env: dict[str, str], api: Any = None) -> int:
    """Run the command; the api's errors print redacted and exit 2, and so does any error of ``release`` and
    ``questions``."""
    api = api or real_api
    redact = api.redactor(api.secret_values(run_env))  # one redaction rule: every vendor credential, longest first
    commands = Commands(api, root, run_env)
    handlers: dict[type[Any], Callable[[Any], int]] = {
        Datasets: commands.datasets,
        Run: commands.run,
        Judge: commands.judge,
        Board: commands.board,
        Check: commands.check,
        Summary: commands.summary,
        Costs: commands.costs,
        Questions: commands.questions,
        Router: commands.router,
        Validate: commands.validate,
        ReleaseGroup: commands.release,
        AgentRun: commands.agent,
        JudgeCheck: commands.judge_check,
        Site: commands.site,
    }
    try:
        return handlers[type(sub)](sub)
    except api.WebenchError as error:
        said = "\n".join([str(error), *getattr(error, "__notes__", ())])
        print(f"webench: {redact(said)}", file=sys.stderr)
        return 2
    except Exception as error:
        if not isinstance(sub, ReleaseGroup | Questions):
            raise
        # Python's own exit code for an uncaught error is 1, which here says the gate failed or the run is incomplete,
        # or that a question is invalid.
        print(f"webench: {redact(''.join(traceback.format_exception(error)))}", file=sys.stderr)
        return 2
