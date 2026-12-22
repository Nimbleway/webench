"""A run's self-contained HTML page (``render_html``): what it was asked with, its aggregates and every answer,
written beside the scores by ``store.write_report``. Every text from the run is escaped."""

from __future__ import annotations

import html
from collections.abc import Sequence

from web_evals.harness.records import Manifest, ScoreRecord
from web_evals.harness.summary_models import Interval, Percentile, Summary

_STYLE = """
:root{--bg:#fff;--fg:#1b1f24;--muted:#5b6470;--line:#d8dee4;--bad:#b42318;--chip:#f3f5f7}
@media (prefers-color-scheme:dark){:root{--bg:#0f1216;--fg:#e6e9ee;--muted:#9aa4b0;--line:#2a3038;
  --bad:#f97066;--chip:#1a1f26}}
body{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;
  padding:24px 16px}
main{max-width:1100px;margin:auto}h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.muted{color:var(--muted)}table{border-collapse:collapse;width:100%;margin:8px 0}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums}.bad{color:var(--bad)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.tile{background:var(--chip);border-radius:8px;padding:10px}.tile b{display:block;font-size:20px}
details{margin:2px 0}summary{cursor:pointer}
pre{white-space:pre-wrap;word-break:break-word;background:var(--chip);padding:8px;border-radius:6px}
.wrap{overflow-x:auto}
""".replace("\n", "")

_e = html.escape


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _time(entry: Percentile | None) -> str:
    if entry is None:
        return "—"
    return f"{'≥' if entry.at_least else ''}{entry.seconds:.1f}"


def _ci(entry: Interval | None, spec: str = ".2f") -> str:
    return "—" if entry is None else f"{entry.low:{spec}}–{entry.high:{spec}}"


def _rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _usd(value: float | None) -> str:
    return "unknown" if value is None else f"${value:,.4f}"


def render_html(records: Sequence[ScoreRecord], summary: Summary, manifest: Manifest | None = None) -> str:
    """One self-contained page (no scripts, no outside files). Every text from the run is escaped: questions,
    answers and judge texts are data, never markup."""
    out = [
        "<!doctype html><html lang=en><head><meta charset=utf-8>",
        '<meta name=viewport content="width=device-width,initial-scale=1">',
        f"<title>web-evals run</title><style>{_STYLE}</style></head><body><main>",
        "<h1>web-evals run</h1>",
        *_overview(records, summary, manifest),
        *_dimension_table(summary),
        *_evidence_table(summary),
        *_spread_table(summary),
        *_answer_table(records, list(summary.dimensions)),
        f"<h2>Summary JSON</h2><pre>{_e(summary.to_json())}</pre>",
        "</main></body></html>\n",
    ]
    return "\n".join(out)


def _overview(records: Sequence[ScoreRecord], summary: Summary, manifest: Manifest | None) -> list[str]:
    """What the run was asked with, its headline numbers as tiles, and notes on cut-short and unpriced answers."""
    # A judgement's settings, else the manifest's: an answer that failed before scoring has none.
    asked = next((r.judgement.settings for r in records if r.judgement), None) or manifest
    meta = {
        "Judge version": ", ".join(summary.judge_versions) or (manifest.judge_version if manifest else None),
        "Version SHA-256": asked.version_sha256[:16] if asked else None,
        "web-evals": asked.web_evals if asked else None,
        "Models": ", ".join(f"{k}: {v}" for k, v in asked.models.items()) if asked else None,
        "Evidence": asked.evidence if asked else None,
        "Input": manifest.input if manifest else None,
        "Started": manifest.started_at.isoformat() if manifest else None,
    }
    cost = summary.cost
    tiles = [
        ("Answers", summary.answers),
        ("Scored", summary.scored),
        ("Failed", summary.failed),
        ("Overall (scored)", f"{_fmt(summary.overall_mean)}  [{_ci(summary.overall_ci95)}]"),
        (
            "Overall (failed = 0)",
            f"{_fmt(summary.overall_mean_failed_as_zero)}  [{_ci(summary.overall_ci95_failed_as_zero)}]",
        ),
        ("Total cost", _usd(cost.total_usd)),
        ("Web calls", summary.web_calls),
        ("Seconds p50 / p95", f"{_time(summary.seconds_p50)} / {_time(summary.seconds_p95)}"),
    ]
    out = [
        "<p class=muted>" + " · ".join(f"{_e(k)}: {_e(str(v))}" for k, v in meta.items() if v) + "</p>",
        "<div class=tiles>"
        + "".join(f"<div class=tile><span class=muted>{_e(k)}</span><b>{_e(str(v))}</b></div>" for k, v in tiles)
        + "</div>",
    ]
    return out + _overview_notes(summary)


def _overview_notes(summary: Summary) -> list[str]:
    """What the interval means, and notes on cut-short and unpriced answers."""
    out = [
        "<p class=muted>[low–high]: the mean's 95% bootstrap interval, how far it could move with other questions of "
        "the same kind. It doesn't measure whether the judge is right.</p>"
    ]
    if summary.hit_time_budget:
        out.append(
            f"<p class=muted>{summary.hit_time_budget} answer(s) hit the verifier's time budget and were cut short. "
            "A time marked ≥ includes some of them: a full check would take longer.</p>"
        )
    if summary.cost.unpriced:
        out.append(
            f"<p class=muted>No price for: {_e(', '.join(summary.cost.unpriced))}. "
            "Totals that need them are unknown, not 0.</p>"
        )
    return out


def _dimension_table(summary: Summary) -> list[str]:
    """Each dimension's mean, spread and status counts."""
    out = [
        "<h2>Dimensions</h2><div class=wrap><table><tr><th>Dimension</th><th>Mean</th><th>95% interval</th>"
        "<th>SD</th><th>Scored</th><th>Not applicable</th><th>Error</th></tr>"
    ]
    for name, d in summary.dimensions.items():
        bad = " bad" if d.error else ""
        out.append(
            f"<tr><td>{_e(name)}</td><td class=n>{_fmt(d.mean)}</td><td class=n>{_ci(d.ci95)}</td>"
            f"<td class=n>{_fmt(d.sd)}</td><td class=n>{d.scored}</td>"
            f"<td class=n>{d.not_applicable}</td><td class='n{bad}'>{d.error}</td></tr>"
        )
    return [*out, "</table></div>"]


def _evidence_table(summary: Summary) -> list[str]:
    """The rates counted from the fact-checks, if any answer has one."""
    if (metrics := summary.evidence_metrics) is None:
        return []
    out = [
        "<h2>From the fact-checks</h2><p class=muted>Counted from each answer's fact-check, no model "
        "call.</p><div class=wrap><table><tr><th>Rate</th><th>Mean</th><th>95% interval</th><th>Answers</th></tr>"
    ]
    for label, m in (
        ("Citation precision: cited pages that support their claim", metrics.citation_precision),
        ("Claim support: claims the evidence supports", metrics.claim_support_rate),
    ):
        out.append(
            f"<tr><td>{_e(label)}</td><td class=n>{_rate(m.mean)}</td><td class=n>{_ci(m.ci95, '.0%')}</td>"
            f"<td class=n>{m.answers}</td></tr>"
        )
    return [*out, "</table></div>"]


def _spread_table(summary: Summary) -> list[str]:
    """With repeats, how much the judge moved on the same evidence."""
    if not summary.judge_spread:
        return []
    out = [
        f"<h2>Judge spread over {summary.repeats} repeats</h2><p class=muted>The judge scored the "
        "same evidence each time; the means above use the first.</p><div class=wrap><table><tr><th>Dimension</th>"
        "<th>Mean SD</th><th>Mean range</th><th>Answers that moved</th></tr>"
    ]
    for name, spread in summary.judge_spread.items():
        out.append(
            f"<tr><td>{_e(name)}</td><td class=n>{_fmt(spread.sd_mean)}</td><td class=n>{_fmt(spread.range_mean)}"
            f"</td><td class=n>{spread.differed} of {spread.answers}</td></tr>"
        )
    return [*out, "</table></div>"]


def _answer_table(records: Sequence[ScoreRecord], names: list[str]) -> list[str]:
    """One row per answer: its scores, cost and time, and its errors and judge texts behind a toggle."""
    header = (
        "<h2>Answers</h2><div class=wrap><table><tr><th>Line</th><th>Id</th><th>Overall</th>"
        + "".join(f"<th>{_e(n)}</th>" for n in names)
        + "<th>Cost</th><th>Seconds</th><th>Details</th></tr>"
    )
    return [header, *(_answer_row(r, names) for r in records), "</table></div>"]


def _answer_row(r: ScoreRecord, names: list[str]) -> str:
    dims = r.judgement.dimensions if r.judgement else {}
    cells = []
    for name in names:
        d = dims.get(name)
        if d is not None and d.status == "error":
            cells.append("<td class='n bad'>error</td>")
        else:
            cells.append(f"<td class='n'>{_e(_fmt(d.score if d else None))}</td>")
    overall = r.judgement.overall if r.judgement else None
    return (
        f"<tr><td class=n>{r.line}</td><td>{_e(r.id or '')}</td>"
        f"<td class='n{'' if overall is not None else ' bad'}'>{_fmt(overall)}</td>{''.join(cells)}"
        f"<td class=n>{_e(_usd(r.cost.total_usd if r.cost else None))}</td>"
        f"<td class=n>{_fmt(r.seconds, 1)}</td>"
        f"<td><details><summary>open</summary>{''.join(_answer_details(r, names)) or '—'}</details></td></tr>"
    )


def _answer_details(r: ScoreRecord, names: list[str]) -> list[str]:
    """An answer's error, its fact-check's error and summary, and each dimension's text."""
    detail = [f"<pre>{_e(r.error)}</pre>"] if r.error else []
    evidence = r.evidence
    if evidence and evidence.error:
        detail.append(f"<p class=bad>Fact-check failed: {_e(evidence.error)}</p>")
    if evidence and evidence.report and evidence.report.verification.summary:
        detail.append(f"<p><b>Fact-check:</b> {_e(evidence.report.verification.summary)}</p>")
    if evidence and evidence.report:
        detail.append(
            f"<p class=muted>Citation precision {_rate(evidence.report.citation_precision())} · claim support "
            f"{_rate(evidence.report.claim_support_rate())}</p>"
        )
    dims = r.judgement.dimensions if r.judgement else {}
    for name in names:
        d = dims.get(name)
        if d and (text := d.error or d.text):
            detail.append(f"<p><b>{_e(name)}</b> ({_e(d.status)}): {_e(text)}</p>")
    return detail
