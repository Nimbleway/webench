"""``marks.json`` and ``marks.md``: which of the judge's marks a quality gap comes from.

Each vendor config is set against one of its tool, on the questions both were scored on: the gap in quality, then the
gap in each mark behind it."""

import itertools
import statistics
from collections.abc import Mapping
from pathlib import Path

from webench.errors import NoVerdictsFromScorer, UnknownVendorConfig
from webench.models import Record, Split, Vertical
from webench.report.board import RunData
from webench.rules import response_quality, scored_dimensions, select_prompts
from webench.stats import PairedDiff, paired_bootstrap
from webench.store import RunFolder, atomic_write

QUALITY = "quality"
Scores = Mapping[str, Mapping[str, float]]
"""Per mark (and QUALITY): prompt id -> score, 0 to 1."""


class MarkGaps(Record):
    """One vendor config less its reference, 0 to 1."""

    tool: Vertical
    vendor_config: str
    reference: str
    quality: PairedDiff
    marks: dict[str, PairedDiff]


class MarkReport(Record):
    run_hash: str
    scorer_version: str
    split: Split
    gaps: list[MarkGaps]


def _scores(run: RunData, config_hash: str, tool: Vertical, split: Split) -> Scores:
    scores: dict[str, dict[str, float]] = {QUALITY: {}}
    for prompt in select_prompts(run.prompts, vertical=tool, split=split):
        response = run.finals.get((prompt.id, config_hash))
        verdict = run.verdicts.get(response.response_id) if response else None
        if verdict is None or (quality := response_quality(verdict)) is None:
            continue
        scores[QUALITY][prompt.id] = quality
        for mark, value in scored_dimensions(verdict).items():
            scores.setdefault(mark, {})[prompt.id] = value / 10
    return scores


def _set_against(own: Scores, base: Scores, seed: int) -> dict[str, PairedDiff]:
    """The gap in each mark both have on a shared question."""
    return {
        mark: paired_bootstrap(own[mark], base[mark], seed=seed)
        for mark in sorted(own.keys() & base.keys())
        if own[mark].keys() & base[mark].keys()
    }


def _tool_gaps(run: RunData, tool: Vertical, reference: str | None, split: Split, seed: int) -> list[MarkGaps]:
    """Every scored config of the tool against ``reference`` (the best mean quality when None), the highest first."""
    names = {key: entry.name for key, entry in run.manifest.vendor_configs.items() if entry.tool == tool}
    every = {key: _scores(run, key, tool, split) for key in names}
    scored = {key: scores for key, scores in every.items() if scores[QUALITY]}
    candidates = [key for key in scored if reference in (None, names[key])]
    if not candidates:
        return []
    base = max(candidates, key=lambda key: (statistics.fmean(scored[key][QUALITY].values()), names[key]))
    gaps = []
    for key, scores in scored.items():
        diffs = _set_against(scores, scored[base], seed) if key != base else {}
        if quality := diffs.pop(QUALITY, None):
            gaps.append(
                MarkGaps(tool=tool, vendor_config=names[key], reference=names[base], quality=quality, marks=diffs)
            )
    return sorted(gaps, key=lambda gap: -gap.quality.mean_diff)


def mark_report(run: RunData, *, split: Split = "test", reference: str | None = None, seed: int = 0) -> MarkReport:
    """The gaps of every tool, or of ``reference``'s tool only. NoVerdictsFromScorer when nothing is judged;
    UnknownVendorConfig when the run has no such ``reference``."""
    if run.scorer_version is None:
        raise NoVerdictsFromScorer("no verdicts in this run: run `webench judge` first")
    configs = run.manifest.vendor_configs.values()
    tools = dict.fromkeys(entry.tool for entry in configs if reference in (None, entry.name))
    if not tools:
        raise UnknownVendorConfig(f"{reference} is not in this run; it has {', '.join(e.name for e in configs)}")
    return MarkReport(
        run_hash=run.manifest.run_hash,
        scorer_version=run.scorer_version,
        split=split,
        gaps=[gap for tool in tools for gap in _tool_gaps(run, tool, reference, split, seed)],
    )


def _points(diff: PairedDiff) -> str:
    low, high = diff.ci95
    text = f"{diff.mean_diff * 100:+.1f} ({low * 100:+.1f} to {high * 100:+.1f})"
    return f"**{text}**" if diff.significant else text


def render_marks(report: MarkReport) -> str:
    """A table per tool: a row per config, a column per mark."""
    lines = [
        "# Which marks the quality gaps come from",
        "",
        f"Scorer {report.scorer_version}, {report.split} split. Points of 100, each vendor config less the reference, "
        "on the questions both were scored on, with a 95% interval. Bold: the interval leaves out 0. With this many "
        "marks some leave it out by chance, so read a bold mark as a lead to check.",
    ]
    for tool, group in itertools.groupby(report.gaps, key=lambda gap: gap.tool):
        gaps = list(group)
        marks = sorted({mark for gap in gaps for mark in gap.marks})
        lines += ["", f"## {tool}, against {gaps[0].reference}", ""]
        lines.append(
            f"| vendor config | questions | quality | {' | '.join(mark.replace('_', ' ') for mark in marks)} |"
        )
        lines.append("|---" * (len(marks) + 3) + "|")
        for gap in gaps:
            cells = [_points(gap.marks[mark]) if mark in gap.marks else "-" for mark in marks]
            lines.append(f"| {gap.vendor_config} | {gap.quality.n} | {_points(gap.quality)} | {' | '.join(cells)} |")
    return "\n".join([*lines, ""])


def write_marks(folder: RunFolder, report: MarkReport) -> Path:
    """Writes ``marks.json`` and ``marks.md``, and returns the Markdown's path."""
    atomic_write(folder.root / "marks.json", (report.model_dump_json(indent=2) + "\n").encode("utf-8"))
    path = folder.root / "marks.md"
    atomic_write(path, render_marks(report).encode("utf-8"))
    return path
