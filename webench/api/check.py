"""``webench check``: read a run folder, write check.json and CHECK.md, say whether its gates passed."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from webench.api.explain import explain_pair
from webench.check import CheckOverrides, check_of, load_check, render_check, write_check
from webench.check.report import CHECK_JSON, CHECK_MD
from webench.errors import InvalidHarnessSettings, RepeatVerdictsMissing
from webench.harness.pairs import run_pairs
from webench.harness.report import HarnessReport, paired_report
from webench.harness.rules import HARNESS_RULES, RuleResult, check_rules, load_rule_sets
from webench.harness.run import load_run
from webench.models import Record, Split, Verdict
from webench.release import read_check_release
from webench.store import RunFolder, read_jsonl


class RunHealthOutcome(Record):
    run_dir: Path
    check_json: Path
    check_md: Path
    passed: bool
    in_progress: bool
    not_asked: int
    failures: list[str]


def check(
    run_dir: Path,
    *,
    release: Path | None = None,
    root: Path | None = None,
    stage: str | None = None,
    overrides: Mapping[str, float | int | None] | None = None,
    scorer_version: str | None = None,
    repeat_verdicts: Path | None = None,
    split: Split | None = None,
) -> RunHealthOutcome:
    """Thresholds from ``release``'s ``[check]`` (its ``stage`` table over it), then ``overrides`` (the flags).
    With no explicit release, use release.toml in the checkout (or explicit ``root``) if present.
    An explicit release must exist.
    RepeatVerdictsMissing for a ``repeat_verdicts`` file that isn't there."""
    thresholds = CheckOverrides.model_validate(dict(overrides or {})).apply(
        read_check_release(release, root=root).for_stage(stage)
    )
    if repeat_verdicts is not None and not repeat_verdicts.is_file():
        raise RepeatVerdictsMissing(str(repeat_verdicts))
    folder = RunFolder(run_dir)
    repeat = read_jsonl(repeat_verdicts, Verdict) if repeat_verdicts else []
    data = load_check(folder, scorer_version, repeat_verdicts=repeat)
    report = check_of(data, thresholds, created_at=datetime.now(UTC), split=split, stage=stage)
    write_check(folder, report, render_check(report))
    return RunHealthOutcome(
        run_dir=run_dir,
        check_json=run_dir / CHECK_JSON,
        check_md=run_dir / CHECK_MD,
        passed=report.passed,
        in_progress=report.in_progress,
        not_asked=report.not_asked,
        failures=[f"{gate.name}: {failure}" for gate in report.gates for failure in gate.failures],
    )


class HarnessCheckOutcome(Record):
    results: list[RuleResult]
    report: HarnessReport
    explained: list[Path]  # each later run's explanation against its first, in the later run's folder


def check_harness(
    root: Path, rule_set: str, run_dirs: Sequence[Path], *, scorer_version: str | None = None
) -> HarnessCheckOutcome:
    """The rule set named ``rule_set`` in ``<root>/harness_rules.toml`` over the harness runs (the first, then each
    later one, or pairs of them), their paired report over the same pairs, and each pair's explanation, written to the
    later run's folder. InvalidHarnessSettings when the file
    has no such set."""
    path = root / HARNESS_RULES
    sets = load_rule_sets(path)
    if rule_set not in sets:
        raise InvalidHarnessSettings(f"{path} has no rule set {rule_set!r}; it has {', '.join(sorted(sets))}")
    runs = [load_run(run_dir, scorer_version) for run_dir in run_dirs]
    pairs = run_pairs(sets[rule_set], runs)
    return HarnessCheckOutcome(
        results=check_rules(sets[rule_set], runs, pairs),
        report=paired_report(runs, pairs),
        explained=[
            path for pair in pairs for path in explain_pair(pair.first.folder, pair.later.folder, scorer_version)
        ],
    )
