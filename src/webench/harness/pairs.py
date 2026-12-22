"""How ``webench check --rules`` pairs harness runs: the first run and each later one, or (first, later) pairs in
order, each pair of one suite, harness, model and scorer version; and pooled pairs merged into one run."""

from collections.abc import Sequence
from pathlib import Path

from webench.errors import MismatchedRuns
from webench.harness.rule_kinds import PairedRule, RuleSet
from webench.harness.run import HarnessRun, RunPair
from webench.store import RunFolder
from webench.validation.manifest import read_validation

PAIRING_KEYS = ("suite", "harness", "model", "scorer version")  # the two runs of a pair share these
ACROSS_PAIRS = ("suite", "scorer version")  # with pairs, only these must hold across every run


def _pairing(run: HarnessRun) -> dict[str, str | None]:
    return {
        "suite": read_validation(RunFolder(run.folder)).suite,
        "harness": run.config.harness.harness if run.config.harness is not None else None,
        "model": run.config.model,
        "scorer version": run.scorer_version,
    }


def _refuse_mismatch(first: HarnessRun, run: HarnessRun, keys: Sequence[str]) -> None:
    expected, found = _pairing(first), _pairing(run)
    if differ := [key for key in keys if found[key] != expected[key]]:
        raise MismatchedRuns(
            f"{run.folder} differs from {first.folder} in {', '.join(differ)}: compare runs of one {', '.join(keys)}"
        )


def _refuse_shared_names(runs: Sequence[HarnessRun]) -> None:
    folders: dict[str, Path] = {}
    for run in runs:
        folder = folders.setdefault(run.folder.name, run.folder.resolve())
        if folder != run.folder.resolve():
            raise MismatchedRuns(
                f"{folder} and {run.folder.resolve()} share the name {run.folder.name}, which the results name a run "
                "by: rename one of the folders"
            )


def _refuse_self_pairs(pairs: Sequence[RunPair]) -> None:
    folders = [
        pair.first.folder.resolve() for pair in pairs if pair.first.folder.resolve() == pair.later.folder.resolve()
    ]
    if same := sorted({str(folder) for folder in folders}):
        raise MismatchedRuns(
            f"{', '.join(same)} is paired with itself, so every difference would be 0: pass another later run"
        )


def _refuse_later_twice(pairs: Sequence[RunPair]) -> None:
    laters = [pair.later.folder.resolve() for pair in pairs]
    if twice := sorted({str(later) for later in laters if laters.count(later) > 1}):
        raise MismatchedRuns(
            f"{', '.join(twice)} is the later run of two pairs; each later run is compared with one first: pass it once"
        )


def _against_first(rule_set: RuleSet, runs: Sequence[HarnessRun]) -> list[RunPair]:
    first, *later = runs
    if not later and any(isinstance(rule, PairedRule) for rule in rule_set.rules):
        raise MismatchedRuns(
            f"rule set {rule_set.name} has paired rules: pass at least 2 runs, the first and a later one"
        )
    for run in later:
        _refuse_mismatch(first, run, PAIRING_KEYS)
    return [RunPair(first=first, later=run) for run in later]


def _in_pairs(rule_set: RuleSet, runs: Sequence[HarnessRun]) -> list[RunPair]:
    if len(runs) % 2:
        raise MismatchedRuns(f"rule set {rule_set.name} reads runs as (first, later) pairs; got {len(runs)} runs")
    pairs = [RunPair(first=runs[i], later=runs[i + 1]) for i in range(0, len(runs), 2)]
    for pair in pairs:
        _refuse_mismatch(pair.first, pair.later, PAIRING_KEYS)
    for run in runs[1:]:
        _refuse_mismatch(runs[0], run, ACROSS_PAIRS)
    return pairs


def run_pairs(rule_set: RuleSet, runs: Sequence[HarnessRun]) -> list[RunPair]:
    """The (first, later) pairs the paired rules compare and the paired report reports. Without ``pairs`` they are
    the first run and each later one, and every run shares the PAIRING_KEYS; with it, runs pair up in order, each pair
    shares the PAIRING_KEYS and every run the ACROSS_PAIRS. MismatchedRuns when the runs don't pair, when the set
    has a paired rule and there is no pair, when two folders share a name, when a run is paired with itself, or when a
    folder is the later run of two pairs: results name a run by its folder's name, and a later run by itself."""
    _refuse_shared_names(runs)
    pairs = _in_pairs(rule_set, runs) if rule_set.pairs else _against_first(rule_set, runs)
    _refuse_self_pairs(pairs)
    _refuse_later_twice(pairs)
    return pairs


def merged(runs: Sequence[HarnessRun]) -> HarnessRun:
    """The runs as one, each run's prompts keyed apart (``<index>/<prompt id>``), so pooled pairs never pair across
    setups."""
    return HarnessRun(
        folder=runs[0].folder,
        config=runs[0].config,
        scorer_version=runs[0].scorer_version,
        answers={f"{i}/{prompt_id}": a for i, run in enumerate(runs) for prompt_id, a in run.answers.items()},
        calls=[call for run in runs for call in run.calls],
        dims={f"{i}/{prompt_id}": dims for i, run in enumerate(runs) for prompt_id, dims in run.dims.items()},
        time_budgets={
            f"{i}/{prompt_id}": budget for i, run in enumerate(runs) for prompt_id, budget in run.time_budgets.items()
        },
    )
