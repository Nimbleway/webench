"""What ``check --rules`` prints: each rule's verdict, then the paired report of the harness runs, every line labelled
by its run folder's name."""

from collections.abc import Mapping

from webench.api.check import HarnessCheckOutcome
from webench.harness.report import RunSummary, VsFirst
from webench.stats import PairedDiff


def number(value: float | None, spec: str) -> str:
    """``value`` in ``spec``, or ``n/a`` when there is none."""
    return "n/a" if value is None else format(value, spec)


def paired(diff: PairedDiff, spec: str) -> str:
    """``+0.100 [+0.050, +0.150] over 12 prompts``."""
    return f"{diff.mean_diff:{spec}} [{diff.ci95[0]:{spec}}, {diff.ci95[1]:{spec}}] over {diff.n} prompts"


def shares(values: Mapping[str, float]) -> str:
    """``search 43%, extract 57%``, or ``none``."""
    return ", ".join(f"{name} {share:.0%}" for name, share in values.items()) or "none"


def print_run_summary(summary: RunSummary) -> None:
    """A harness run's lines, each starting with its folder's name; the first names its config."""
    run = summary.run
    print(
        f"{run}: {summary.config}, {summary.asked} asked, quality (unjudged left out) "
        f"{number(summary.quality, '.3f')}, ${number(summary.cost_usd, '.4f')} per answer ({summary.unknown_cost} of "
        f"unknown cost), p50 latency {number(summary.latency_p50_s, '.1f')}s"
    )
    print(
        f"{run}: {summary.answered} answered, {summary.judged} judged, quality (unjudged as 0) "
        f"{number(summary.quality_unjudged_zero, '.3f')}; per 1K tasks web ${number(summary.web_per_1k_usd, '.2f')}, "
        f"model ${number(summary.model_per_1k_usd, '.2f')}; {number(summary.web_calls_per_task, '.1f')} web calls "
        f"per task, {summary.refusals} refused, {summary.flagged_share:.0%} of web cost flagged; p50 latency over "
        f"all answers {number(summary.latency_p50_all_s, '.1f')}s"
    )
    print(f"{run} dimensions: " + (", ".join(f"{k} {v:.3f}" for k, v in summary.dims.items()) or "none"))
    print(
        f"{run} web calls: methods {shares(summary.method_shares)}; providers {shares(summary.provider_shares)}; "
        f"nimble {summary.nimble_share:.0%}"
    )
    for prompt_id, why in summary.failed.items():
        print(f"{run} failed {prompt_id}: {why}")
    for band in summary.time_bands:
        print(
            f"{run} time budget {band.band}: {band.answers} answers, quality {number(band.quality, '.3f')}, "
            f"{band.stopped_share:.0%} stopped"
        )


def print_vs_first(name: str, first: str, pair: VsFirst) -> None:
    """A later harness run's lines against the first."""
    print(
        f"{name} vs {first}: {pair.label}, quality (unjudged as 0) {paired(pair.quality, '+.3f')}; "
        f"cost per 1K tasks {pair.cost_change}, p50 latency {pair.p50_change}; "
        f"win/tie/loss {pair.win}/{pair.tie}/{pair.loss}"
    )
    for vertical, gap in pair.by_vertical.items():
        share = "n/a" if gap.share_of_gap is None else f"{gap.share_of_gap:.0%}"
        print(
            f"{name} vs {first} {vertical}: {gap.n} questions, quality {gap.first:.3f} -> {gap.later:.3f} "
            f"({gap.delta:+.3f}), {share} of the gap"
        )


def print_harness_check(out: HarnessCheckOutcome) -> None:
    """Each rule's verdict, each run's summary, each later run against its first, each run's cost per call by method,
    and where each pair's explanation was written."""
    for result in out.results:
        print(f"{result.rule} {result.subject}: {'PASS' if result.passed else 'FAIL'} {result.detail}")
    report = out.report
    for summary in report.runs:
        print_run_summary(summary)
    for name, quality in report.quality_vs_first.items():
        print(f"{name} vs {report.firsts[name]}: quality (unjudged left out) {paired(quality, '+.3f')}")
    for name, cost in report.cost_vs_first.items():
        print(f"{name} vs {report.firsts[name]}: cost per answer (USD) {paired(cost, '+.4f')}")
    for name, pair in report.vs_first.items():
        print_vs_first(name, report.firsts[name], pair)
    for method in report.methods:
        print(
            f"{method.run} {method.method}: {method.calls} calls, mean {method.mean_latency_s:.1f}s, "
            f"${method.mean_cost_usd:.4f}"
        )
    for path in out.explained:
        print(f"wrote {path}")
