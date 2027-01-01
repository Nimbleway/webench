"""The report's last section: how it counts, versions, prices, and what was left out or missing."""

from webench.explain.report import ExplainReport
from webench.explain.text import bullets, heading


def record_text(report: ExplainReport) -> str:
    manifest, method = report.manifest, report.manifest.methodology
    scoring = [
        f"{m.label}: a failed answer counts {'nothing (left out)' if m.failed_score is None else f'{m.failed_score:g}'}"
        f"; an unscored one is {'left out' if m.unscored == 'leave_out' else 'counted 0'}."
        for m in manifest.metrics
    ]
    counting = [
        f"Intervals: 95% bootstrap over questions, {method.resamples} resamples, seed {method.seed}; every answer to "
        "one question is drawn together.",
        "Each verdict reads its own interval; none is adjusted for how many measures there are.",
        f"Percentiles: {method.percentiles}. Fewer than {method.min_pairs} questions get no interval and no verdict.",
    ]
    gaps = [f"{heading(gap.arm, gap.condition)}: {gap.missing} of {gap.of} {gap.what}" for gap in report.gaps]
    gaps += [f"Not recorded by any call: {what}" for what in report.not_recorded]
    pricing = [f"{p.what}: {p.basis}" + (f" (as of {p.as_of})" if p.as_of else "") for p in manifest.pricing]
    failed = [check.what for check in report.checks if not check.passed]
    checks = f"{len(report.checks) - len(failed)} of {len(report.checks)} splits add up to what they split."
    return "\n\n".join(
        [
            f"**How it counts**\n\n{bullets([*scoring, *counting, *method.notes])}",
            f"**Arms**\n\n{bullets(f'{arm}: {what}' for arm, what in manifest.arms.items())}",
            f"**Versions**\n\n{bullets(f'{name}: {version}' for name, version in manifest.versions.items())}",
            f"**Prices**\n\n{bullets(pricing)}",
            f"**Left out**\n\n{bullets(f'{x.count} {x.what}: {x.reason}' for x in manifest.exclusions)}",
            f"**Not compared**\n\n{bullets(report.not_compared)}",
            f"**Missing from the traces**\n\n{bullets(gaps)}",
            f"**Known limits**\n\n{bullets(manifest.limits)}",
            f"**Arithmetic check**\n\n{bullets([checks, *(f'DOES NOT ADD UP: {what}' for what in failed)])}",
        ]
    )
