"""CHECK.md: the check for people. Scores are shown as points (0-100)."""

from html import escape

from webench.check.effort import EffortCheck, LadderOrder
from webench.check.health import ConfigHealth, config_labels
from webench.check.quality import FRIEDMAN_MIN_PROVIDERS, FRIEDMAN_MIN_QUESTIONS, NOISE_MIN_PAIRS, ToolQuality
from webench.check.report import CheckReport

DASH = "–"


def _text(value: str) -> str:
    """Keep imported names on one line and inside one Markdown table cell."""
    return escape(" ".join(value.splitlines()), quote=False).replace("\\", "\\\\").replace("|", "\\|")


def _pct(share: float | None, digits: int = 1) -> str:
    return DASH if share is None else f"{100 * share:.{digits}f}%"


def _pts(score: float | None) -> str:
    return DASH if score is None else f"{100 * score:.1f}"


def _header(report: CheckReport) -> list[str]:
    t = report.thresholds
    where = [f"Run {report.run_hash}", f"scorer {report.scorer_version or 'none (not judged)'}"]
    where += [f"stage {report.stage}"] if report.stage else []
    where += [f"split {report.split}"] if report.split else []
    lines = ["# Run check", "", f"{', '.join(where)}. Gates: **{'PASS' if report.passed else 'FAIL'}**.", ""]
    if report.in_progress:
        calls = "call" if report.pending == 1 else "calls"
        run = "a run is writing to this folder, " if report.running else ""
        lines += [f"In progress: {run}{report.pending} {calls} pending; the numbers cover what is settled.", ""]
    if report.not_asked:
        calls = "call" if report.not_asked == 1 else "calls"
        lines += [
            f"Not asked yet: {report.not_asked} {calls} (a run still going, or one cut short by --limit or --ids).",
            "",
        ]
    lines += [
        f"Thresholds: answered ≥ {_pct(t.min_answered_share)}, judged ≥ {_pct(t.min_judged_share)}; "
        f"the effort verdict needs ≥ {t.min_effort_pairs} pairs and p < {t.effort_alpha}.",
        "",
    ]
    failures = [f"- {gate.name}: {_text(failure)}" for gate in report.gates for failure in gate.failures]
    return lines + ([*failures, ""] if failures else [])


def _health(rows: list[ConfigHealth], labels: dict[str, str]) -> list[str]:
    out = [
        "## Health",
        "",
        "| Vendor config | Asked | Answered | Failed | Pending | Judged | Judge errors | Answered share | Judged share "
        "| Score | Fully correct |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {_text(labels[r.vendor_config_hash])} | {r.settled + r.pending} | {r.answered} | {r.failed} "
            f"| {r.pending} | {r.judged} | {r.judge_errors} | {_pct(r.answered_share)} | {_pct(r.judged_share)} "
            f"| {_pts(r.mean_score)} | {_pct(r.fully_correct_share, 0)} |"
        )
    return [*out, ""]


def _effort(effort: list[EffortCheck], ladders: list[LadderOrder], labels: dict[str, str]) -> list[str]:
    out = ["## Does effort pay?", ""]
    if not effort:
        out += ["No vendor has two tiers with a question both scored.", ""]
    else:
        out += ["| Higher | Lower | Pairs | Gain (pts) | Wins–losses | p | Verdict |", "|---|---|---|---|---|---|---|"]
        out += [
            f"| {_text(labels.get(e.higher_hash, e.higher))} | {_text(labels.get(e.lower_hash, e.lower))} | {e.pairs} "
            f"| {100 * e.gain:+.1f} | {e.wins}–{e.losses} | {round(e.sign_test_p, 4)} | {e.verdict} |"
            for e in effort
        ]
        out.append("")
    if not ladders:
        return out
    out += ["| Ladder | Score by tier | Tiers ordered |", "|---|---|---|"]
    for ladder in ladders:
        representatives = {
            tier: labels.get(ladder.config_hashes.get(tier, ""), ladder.configs.get(tier, tier))
            for tier in ladder.scores
        }
        scores = ", ".join(f"{representatives[tier]} {_pts(score)}" for tier, score in ladder.scores.items())
        for tier, names in ladder.variants.items():
            if tier in ladder.variant_hashes:
                names = [labels[h] for h in ladder.variant_hashes[tier]]
            scores += ", " + ", ".join(f"{name} ({tier} is scored by {representatives[tier]})" for name in names)
        ordered = {True: "yes", False: "no", None: DASH}[ladder.ordered]
        out.append(f"| {_text(ladder.vendor)} {_text(ladder.tool)} | {_text(scores)} | {ordered} |")
    out.append("")
    return out


def _providers(providers: dict[str, list[str]]) -> str:
    return ", ".join(f"{_text(vendor)} ({', '.join(map(_text, names))})" for vendor, names in providers.items())


def _quality(q: ToolQuality, labels: dict[str, str]) -> list[str]:
    s = q.saturation
    out = [
        f"## Question quality: {_text(q.tool)}",
        "",
        f"Saturated: {s.saturated} of {s.checked} questions"
        + (f" ({_pct(s.share, 0)}; lower is better)" if s.share is not None else " (lower is better)")
        + ": fully correct at each scored vendor's lowest eligible tier, or of all but one of four or more.",
    ]
    out.append(
        "Gap between two vendors: not measured (needs two vendors on two questions)."
        if q.gap_margin is None
        else f"Gap between two vendors: may be off by {_pts(q.gap_margin.margin)} pts (half the 95% range, the middle "
        f"of {q.gap_margin.pairs} pairs, on {q.gap_margin.questions} questions, each vendor at its lowest tier)."
    )
    out.append(
        "Vendor spread: none (needs two vendors on a question)."
        if q.spread is None
        else f"Vendor spread: {_pts(q.spread.mean)} pts on average over {q.spread.n} questions (best minus worst "
        "vendor, each at its best tier)."
    )
    if q.spread and q.spread.best_config_hashes:
        best = {v: [labels[h] for h in hashes] for v, hashes in q.spread.best_config_hashes.items()}
        out.append(f"Best configs used in vendor spread (ties included): {_providers(best)}.")
    if q.providers:
        providers = {v: [labels[h] for h in hashes] for v, hashes in q.provider_hashes.items()} or q.providers
        out.append(f"Lowest-tier representatives: {_providers(providers)}.")
    f = q.friedman
    out.append(
        f"Friedman test: not run (needs {FRIEDMAN_MIN_PROVIDERS} vendors on {FRIEDMAN_MIN_QUESTIONS} questions)."
        if f is None
        else f"Friedman test over {f.n} questions and {len(f.providers)} vendors gives χ² = {f.statistic:.2f}. "
        f"The chi-square approximation gives p ≈ {f.p:.4g} and can be inaccurate for small samples. "
        "Mean rank " + ", ".join(f"{_text(p)} {r:.2f}" for p, r in f.mean_rank.items()) + "."
    )
    n = q.noise
    out.append(
        f"Judge noise: no baseline (needs {NOISE_MIN_PAIRS} repeat pairs on this tool's questions and two vendors)."
        if n is None
        else f"Judge noise: {n.repeat_pairs} repeat pairs, one judging's SD {_pts(n.per_answer_sd)} pts; noise alone "
        f"spreads {n.providers} vendors by {_pts(n.noise_only_spread)} pts, observed {_pts(n.observed_spread)}."
    )
    return [*out, ""]


def render_check(report: CheckReport) -> str:
    labels = config_labels(report.health)
    lines = _header(report) + _health(report.health, labels) + _effort(report.effort, report.ladders, labels)
    for quality in report.quality:
        lines += _quality(quality, labels)
    return "\n".join(lines).rstrip("\n") + "\n"
