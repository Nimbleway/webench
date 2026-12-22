"""Named rule sets over harness runs: health gates per run, and study rules between runs paired by question id.
A rule set is written before its runs are looked at (``harness_rules.toml``); the code holds only the rule kinds."""

import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from webench import stats
from webench.errors import InvalidHarnessSettings
from webench.harness.answer import ISOLATION
from webench.harness.arms import NIMBLE
from webench.harness.pairs import merged
from webench.harness.rule_kinds import (
    AllAsked,
    AnsweredShare,
    BudgetKept,
    FlaggedShare,
    JudgedShare,
    MaxSpendUsd,
    NoIsolationBreaks,
    NoNimbleEvidence,
    OnlyVendor,
    P50Ratio,
    PairedQuality,
    PairedRule,
    Rule,
    RuleSet,
    ShareRises,
    StoppedShare,
    StoppedVsFirst,
    TimeBudgetTold,
)
from webench.harness.run import HarnessRun, RunPair, distinct, flagged_share, paired_qualities, stopped_share
from webench.models import Record
from webench.stats import TOLERANCE
from webench.toml_files import load_toml_model


class RuleResult(Record):
    """One rule on one run (per-run rules), every run (``all runs``), one pair (``<first> -> <later>``) or every pair
    (``pooled``). A run is named by its folder's name: runs of one config with different builds share a config name."""

    rule: str  # its kind
    subject: str
    passed: bool
    detail: str


HARNESS_RULES = "harness_rules.toml"  # the rule sets' file, at the repo root


class _RuleSets(Record):
    rule_set: list[RuleSet]


def load_rule_sets(path: Path) -> dict[str, RuleSet]:
    """The rule sets in ``path`` by name. InvalidHarnessSettings when missing, not TOML, or not rule sets."""
    loaded = load_toml_model(
        path,
        _RuleSets,
        lambda reason: InvalidHarnessSettings(f"{path}: {reason}; fix those rules, or pass the harness rules file"),
    )
    return {rule_set.name: rule_set for rule_set in loaded.rule_set}


def _result(rule: Rule, subject: str, passed: bool, detail: str) -> RuleResult:
    return RuleResult(rule=rule.kind, subject=subject, passed=passed, detail=detail)


def _answered_share(rule: AnsweredShare, run: HarnessRun) -> RuleResult:
    ok = sum(a.status == "ok" for a in run.answers.values())
    share = ok / len(run.answers) if run.answers else 0.0
    detail = f"{ok}/{len(run.answers)} answered ({share:.1%}), needs {rule.min:.1%}"
    return _result(rule, run.folder.name, share >= rule.min, detail)


def _judged_share(rule: JudgedShare, run: HarnessRun) -> RuleResult:
    ok = [a for a in run.answers.values() if a.status == "ok"]
    judged = sum(a.judged for a in ok)
    share = judged / len(ok) if ok else 0.0
    detail = f"{judged}/{len(ok)} ok answers judged ({share:.1%}), needs {rule.min:.1%}"
    return _result(rule, run.folder.name, bool(ok) and share >= rule.min, detail)


def _no_isolation_breaks(rule: NoIsolationBreaks, run: HarnessRun) -> RuleResult:
    broken = [a.prompt_id for a in run.answers.values() if (a.error or "").startswith(ISOLATION)]
    detail = f"{len(broken)} isolation breaks" + (f": {', '.join(broken)}" if broken else "")
    return _result(rule, run.folder.name, not broken, detail)


def _no_nimble_evidence(rule: NoNimbleEvidence, run: HarnessRun) -> RuleResult:
    checked = [a.prompt_id for a in run.answers.values() if a.evidence_vendor == NIMBLE]
    detail = f"{len(checked)} answers fact-checked by {NIMBLE}" + (f": {', '.join(checked)}" if checked else "")
    return _result(rule, run.folder.name, not checked, detail)


def _budget_kept(rule: BudgetKept, run: HarnessRun) -> RuleResult | None:
    setup = run.config.harness
    if setup is None or setup.server != rule.server or setup.cost_budget == "none":
        return None
    kept = sum(
        a.budget_usd is not None and a.web_cost_usd <= rule.slack * a.budget_usd + TOLERANCE
        for a in run.answers.values()
    )
    share = kept / len(run.answers) if run.answers else 0.0
    detail = f"{kept}/{len(run.answers)} within {rule.slack}x their budget ({share:.1%}), needs {rule.min_share:.1%}"
    return _result(rule, run.folder.name, share >= rule.min_share, detail)


def _flagged_share(rule: FlaggedShare, run: HarnessRun) -> RuleResult:
    """A flagged call of unknown cost (may be billed, or unpriced) can't be weighed by cost: any such call fails the
    rule unless it allows every share."""
    web = sum(call.cost_usd or 0.0 for call in run.calls)
    share = flagged_share(run)
    unknown = sum(call.flagged and call.cost_usd is None for call in run.calls)
    detail = (
        f"${share * web:.4f} of ${web:.4f} web cost at flagged stand-in prices ({share:.1%}), allows {rule.max:.1%}"
        + (f"; {unknown} flagged call{'s' * (unknown != 1)} of unknown cost, may be billed" if unknown else "")
    )
    passed = share <= rule.max + TOLERANCE and (not unknown or rule.max >= 1.0)
    return _result(rule, run.folder.name, passed, detail)


def _stopped_share(rule: StoppedShare, run: HarnessRun) -> RuleResult:
    share = stopped_share(run.answers.values())
    detail = f"{share:.1%} of {len(run.answers)} answers stopped at their time limit, allows {rule.max:.1%}"
    return _result(rule, run.folder.name, share <= rule.max + TOLERANCE, detail)


def _only_vendor(rule: OnlyVendor, run: HarnessRun) -> RuleResult:
    others = sorted({c.served_by for c in run.calls if c.served_by is not None and c.served_by != rule.vendor})
    leaked = sum(c.served_by in others for c in run.calls)
    detail = f"{leaked} web calls served by a vendor other than {rule.vendor}" + (
        f": {', '.join(others)}" if others else ""
    )
    return _result(rule, run.folder.name, not leaked, detail)


def _time_budget_told(rule: TimeBudgetTold, run: HarnessRun) -> RuleResult:
    told = run.config.harness.time_budget if run.config.harness is not None else None
    return _result(rule, run.folder.name, told == "told", f"time budget {told!r}, needs 'told'")


def _all_asked(rule: AllAsked, runs: Sequence[HarnessRun]) -> list[RuleResult]:
    asked: set[str] = set().union(*(run.answers.keys() for run in runs))
    results = []
    for run in runs:
        missing = sorted(asked - run.answers.keys())
        detail = f"{len(missing)} of {len(asked)} questions never asked" + (
            f": {', '.join(missing)}" if missing else ""
        )
        results.append(_result(rule, run.folder.name, not missing, detail))
    return results


def _max_spend_usd(rule: MaxSpendUsd, runs: Sequence[HarnessRun]) -> list[RuleResult]:
    # An unknown model cost (a Codex login) counts 0, as --max-usd counts it; the detail says how many there are.
    models = sum(run.spend.model_usd for run in runs)
    web = sum(run.spend.web_usd for run in runs)
    judge = sum(rule.judge_estimate_usd if cost is None else cost for run in runs for cost in run.spend.verdict_costs)
    checks = sum(run.spend.provider_check_usd for run in runs)
    unknown = sum(run.spend.unknown_model for run in runs)
    unpriced = sum(run.spend.provider_check_unknown for run in runs)
    total = models + web + judge + checks
    detail = (
        f"${total:.2f} spent (models ${models:.2f}, web ${web:.2f}, judge ${judge:.2f}, provider check "
        f"${checks:.2f}), allows ${rule.max:.2f}"
        + (f"; {unknown} answers' model cost unknown, counted 0" if unknown else "")
        + (f"; {unpriced} provider check calls of unknown price, counted 0" if unpriced else "")
    )
    return [_result(rule, "all runs", total <= rule.max + TOLERANCE, detail)]


def _subject(first: HarnessRun, later: HarnessRun) -> str:
    return f"{first.folder.name} -> {later.folder.name}"


def _paired_quality(rule: PairedQuality, first: HarnessRun, later: HarnessRun) -> RuleResult:
    subject = _subject(first, later)
    before = paired_qualities(first, rule.unjudged_as_zero)
    after = paired_qualities(later, rule.unjudged_as_zero)
    shared = before.keys() & after.keys()
    if len(shared) < rule.min_pairs:
        return _result(rule, subject, False, f"{len(shared)} prompts scored in both runs; needs {rule.min_pairs}")
    diff = stats.paired_bootstrap(after, before, resamples=rule.resamples)
    bounds = [
        (name, bound, value)
        for name, bound, value in (
            ("mean", rule.min_mean, diff.mean_diff),
            ("CI lower", rule.min_ci_lower, diff.ci95[0]),
            ("CI upper", rule.min_ci_upper, diff.ci95[1]),
        )
        if bound is not None
    ]
    needs = ", ".join(f"{name} >= {bound:+.3f}" for name, bound, _ in bounds)
    detail = (
        f"quality {diff.mean_diff:+.3f}, 95% CI [{diff.ci95[0]:+.3f}, {diff.ci95[1]:+.3f}] over {diff.n} prompts; "
        f"needs {needs}"
    )
    return _result(rule, subject, all(value >= bound for _, bound, value in bounds), detail)


def _share_rises(rule: ShareRises, first: HarnessRun, later: HarnessRun) -> RuleResult:
    subject = _subject(first, later)
    shared = [
        prompt_id
        for prompt_id, a in first.answers.items()
        if a.status == "ok"
        and a.vertical in rule.verticals
        and prompt_id in later.answers
        and later.answers[prompt_id].status == "ok"
    ]
    if not shared:
        return _result(rule, subject, False, f"0 {'/'.join(rule.verticals)} questions answered in both runs")

    def share(run: HarnessRun) -> float:
        return sum(bool(set(run.answers[p].methods) & set(rule.methods)) for p in shared) / len(shared)

    points = (share(later) - share(first)) * 100
    detail = (
        f"{'/'.join(rule.methods)} used on {share(first):.1%} then {share(later):.1%} of {len(shared)} "
        f"{'/'.join(rule.verticals)} questions ({points:+.1f} points), needs {rule.min_points:+.1f}"
    )
    return _result(rule, subject, points >= rule.min_points, detail)


def _stopped_vs_first(rule: StoppedVsFirst, first: HarnessRun, later: HarnessRun) -> RuleResult:
    before, after = stopped_share(first.answers.values()), stopped_share(later.answers.values())
    points = (after - before) * 100
    detail = (
        f"stopped at the time limit on {before:.1%} then {after:.1%} of answers "
        f"({points:+.1f} points), allows {rule.max_points:+.1f}"
    )
    return _result(rule, _subject(first, later), points <= rule.max_points + TOLERANCE, detail)


def _p50_ratio(rule: P50Ratio, first: HarnessRun, later: HarnessRun) -> RuleResult:
    subject = _subject(first, later)
    if not first.answers or not later.answers:
        return _result(rule, subject, False, f"{len(first.answers)} then {len(later.answers)} answers; needs both")
    before = statistics.median(a.latency_s for a in first.answers.values())
    after = statistics.median(a.latency_s for a in later.answers.values())
    ratio = after / before if before else float("inf")
    detail = f"median latency {before:.1f} s then {after:.1f} s ({ratio:.2f}x), allows {rule.max:.2f}x"
    return _result(rule, subject, ratio <= rule.max + TOLERANCE, detail)


PER_RUN: Mapping[str, Callable[[Any, HarnessRun], RuleResult | None]] = MappingProxyType(
    {
        "answered_share": _answered_share,
        "judged_share": _judged_share,
        "no_isolation_breaks": _no_isolation_breaks,
        "no_nimble_evidence": _no_nimble_evidence,
        "budget_kept": _budget_kept,
        "flagged_share": _flagged_share,
        "stopped_share": _stopped_share,
        "only_vendor": _only_vendor,
        "time_budget_told": _time_budget_told,
    }
)
OVER_ALL_RUNS: Mapping[str, Callable[[Any, Sequence[HarnessRun]], list[RuleResult]]] = MappingProxyType(
    {"all_asked": _all_asked, "max_spend_usd": _max_spend_usd}
)
PAIRED: Mapping[str, Callable[[Any, HarnessRun, HarnessRun], RuleResult]] = MappingProxyType(
    {
        "paired_quality": _paired_quality,
        "share_rises": _share_rises,
        "stopped_vs_first": _stopped_vs_first,
        "p50_ratio": _p50_ratio,
    }
)


def _paired_results(rule: PairedRule, pairs: Sequence[RunPair]) -> list[RuleResult]:
    check = PAIRED[rule.kind]
    if not rule.pooled:
        return [check(rule, pair.first, pair.later) for pair in pairs]
    pooled = check(rule, merged([p.first for p in pairs]), merged([p.later for p in pairs]))
    return [pooled.model_copy(update={"subject": "pooled"})]


def _per_run_results(rule: Rule, folders: Sequence[HarnessRun]) -> list[RuleResult]:
    check = PER_RUN[rule.kind]
    return [result for run in folders if (result := check(rule, run)) is not None]


def _rule_results(rule: Rule, folders: Sequence[HarnessRun], pairs: Sequence[RunPair]) -> list[RuleResult]:
    if rule.kind in PER_RUN:
        return _per_run_results(rule, folders)
    if rule.kind in OVER_ALL_RUNS:
        return OVER_ALL_RUNS[rule.kind](rule, folders)
    if isinstance(rule, PairedRule):
        return _paired_results(rule, pairs)
    raise NotImplementedError(f"rule kind {rule.kind!r} is in no table of checks")


def check_rules(rule_set: RuleSet, runs: Sequence[HarnessRun], pairs: Sequence[RunPair]) -> list[RuleResult]:
    """Every rule of the set: per-run rules on each run folder, spend and question rules over every run folder (each
    folder once, though it serves two pairs), and paired rules on each of ``pairs`` (``pairs.run_pairs``) or pooled over
    them."""
    folders = distinct(runs)
    return [result for rule in rule_set.rules for result in _rule_results(rule, folders, pairs)]
