"""A stage's ``report.json``: what a validation found, per model on each side, the candidate against the base, and
the lift of each over the agent alone.

Every number comes from the folder's stored responses and verdicts, so the report can be rebuilt at any time. A
difference is one side minus another over the questions that count on both, on the 0-1 quality scale (a "point"
elsewhere is 0.01 of it), with a seeded bootstrap interval. A judged answer counts as its quality and a failed one
(``vendor_error``) as 0. An unjudged, lost or missing answer leaves its question out. The lift of a side is that side
minus ``alone``: what the web tool adds over the model answering from what it knows.
"""

import contextlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal

from webench.compare import Scored, compare, compare_pooled, side_pairs
from webench.metrics import AgentConfigResult, agent_config_result
from webench.models import AgentConfig, Prompt, Record, Response, Verdict
from webench.ports import Clock
from webench.rules import counted_verdicts, final_responses, with_every_try
from webench.scoring.policy import EvidencePolicy
from webench.scoring.used import vendors_used
from webench.stats import PairedDiff
from webench.store import RunFolder, atomic_write, read_json_record, read_jsonl
from webench.validation.changes import Change, UnknownCost, cost_change, time_change, unknown_cost
from webench.validation.manifest import read_validation
from webench.validation.stages import ORDER, Stage, stage_folder, stage_prompts

RESAMPLES = 4000  # as the comparisons this continues were bootstrapped
PAIRING: Literal["all_asked"] = "all_asked"


VALIDATION_REPORT_FILE = "report.json"


class Lift(Record):
    """Each build side minus the agent alone; None where no question counts on both."""

    base: PairedDiff | None
    candidate: PairedDiff | None


class ModelReport(Record):
    """One model on both sides, and alone. ``diff`` is None when no question counts on both sides."""

    model: str
    base_config: AgentConfig
    candidate_config: AgentConfig
    base: AgentConfigResult
    candidate: AgentConfigResult
    diff: PairedDiff | None
    alone_config: AgentConfig | None = None  # None in a report from before the alone arm
    alone: AgentConfigResult | None = None
    lift: Lift | None = None


class Group(Record):
    """Candidate against base on a part of the stage: one model's answers, or every model's to one kind of question."""

    kind: Literal["model", "tool"]
    name: str
    questions: int  # the stage's questions of this kind; for a model, all of them
    quality: PairedDiff | None
    cost: Change | None
    time: Change | None
    unknown_cost: UnknownCost | None = None  # why ``cost`` is None, when some of it isn't known


class ValidationReport(Record):
    schema_version: Literal[1] = 1
    run_hash: str
    suite: str
    stage: Stage
    questions: int  # the stage's questions (test split only): what every pass rate is over
    scorer_version: str | None
    # Who fact-checked the answers; None when nothing was judged. Recorded so a smoke run under --own-evidence can
    # never be read as a gated result.
    evidence: EvidencePolicy | None
    models: list[ModelReport]
    pooled: PairedDiff | None  # over every model's pairs at once
    pooled_lift: Lift | None = None  # each build side minus alone, over every model at once
    cost: Change | None = None  # of an answer, model and web, over every model at once
    time: Change | None = None  # of an answer, without our own waits, over every model at once
    groups: list[Group] = []  # each model, then each kind of question; empty in a report from before the limits
    n_scored: int  # ok answers judged, over every model and side
    n_unscored: int  # ok answers not judged
    self_judged: int  # answers fact-checked by a vendor they were written from: there should be none
    # The candidate's files are the baseline's own (``--allow-identical``): the run checks the pipeline, and any
    # difference is noise.
    a_a_check: bool = False
    seed: int
    resamples: int
    created_at: datetime


def _self_judged(response: Response, verdict: Verdict | None) -> bool:
    """A verdict whose evidence came from a vendor the answer was written from: not an independent check."""
    return verdict is not None and verdict.evidence_vendor in vendors_used(response)


def _diff(a_hash: str, b_hash: str, scored: Scored, seed: int, resamples: int) -> PairedDiff | None:
    """``a`` minus ``b``; None when no question counts on both: nothing to compare yet."""
    with contextlib.suppress(ValueError):
        return compare(a_hash, b_hash, scored, pairing=PAIRING, seed=seed, resamples=resamples).diff
    return None


def _pooled(pairs: list[tuple[str, str]], scored: Scored, seed: int, resamples: int) -> PairedDiff | None:
    """The first of each pair minus the second, over every pair at once; None when no question counts on both of any
    pair."""
    with contextlib.suppress(ValueError):
        return compare_pooled(pairs, scored, pairing=PAIRING, seed=seed, resamples=resamples).diff
    return None


def _model_report(
    candidate_hash: str,
    base_hash: str,
    alone_hash: str | None,
    configs: Mapping[str, AgentConfig],
    results: Mapping[str, AgentConfigResult],
    scored: Scored,
    seed: int,
    resamples: int,
) -> ModelReport:
    lift = None
    if alone_hash is not None:
        lift = Lift(
            base=_diff(base_hash, alone_hash, scored, seed, resamples),
            candidate=_diff(candidate_hash, alone_hash, scored, seed, resamples),
        )
    return ModelReport(
        model=configs[base_hash].model,
        base_config=configs[base_hash],
        candidate_config=configs[candidate_hash],
        base=results[base_hash],
        candidate=results[candidate_hash],
        diff=_diff(candidate_hash, base_hash, scored, seed, resamples),
        alone_config=configs[alone_hash] if alone_hash is not None else None,
        alone=results[alone_hash] if alone_hash is not None else None,
        lift=lift,
    )


def _scored(folder: RunFolder, responses: Sequence[Response], stage: Stage, scorer_version: str | None) -> Scored:
    """The stage's questions, the final responses, and the verdicts that count: none for no scorer version."""
    finals = final_responses(responses)
    verdicts = (
        counted_verdicts(read_jsonl(folder.verdicts(scorer_version), Verdict), finals, scorer_version)
        if scorer_version
        else {}
    )
    return Scored(stage_prompts(read_jsonl(folder.prompts, Prompt), stage), finals, verdicts)


def _group(
    kind: Literal["model", "tool"],
    name: str,
    pairs: list[tuple[str, str]],
    scored: Scored,
    *,
    budgets: Mapping[str, float],
    judged: bool,
    seed: int,
    resamples: int,
) -> Group:
    """The (candidate, base) ``pairs`` compared on the questions of ``scored`` alone."""
    cost = cost_change(pairs, scored, budgets=budgets, seed=seed, resamples=resamples)
    return Group(
        kind=kind,
        name=name,
        questions=len(scored.prompts),
        quality=_pooled(pairs, scored, seed, resamples) if judged else None,
        cost=cost,
        time=time_change(pairs, scored, seed=seed, resamples=resamples),
        unknown_cost=unknown_cost(pairs, scored) if cost is None else None,
    )


def _groups(
    pairs: list[tuple[str, str]],
    configs: Mapping[str, AgentConfig],
    scored: Scored,
    *,
    budgets: Mapping[str, float],
    judged: bool,
    seed: int,
    resamples: int,
) -> list[Group]:
    """Each model on every question, in the order of ``pairs``, then every model on each kind of question, by name."""
    compared = partial(_group, budgets=budgets, judged=judged, seed=seed, resamples=resamples)
    models = [compared("model", configs[base].model, [(candidate, base)], scored) for candidate, base in pairs]
    by_tool = {
        tool: Scored([prompt for prompt in scored.prompts if prompt.vertical == tool], scored.finals, scored.verdicts)
        for tool in sorted({prompt.vertical for prompt in scored.prompts})
    }
    return models + [compared("tool", tool, pairs, part) for tool, part in by_tool.items()]


def build_report(
    folder: RunFolder,
    *,
    stage: Stage,
    scorer_version: str | None,
    evidence: EvidencePolicy | None,
    clock: Clock,
    config_hashes: Collection[str] | None = None,
    a_a_check: bool = False,
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> ValidationReport:
    """The report over the stage's questions (``stage_prompts``), for the agent configs in ``config_hashes`` (every
    one the folder has, for None). A folder outlives a candidate, so it keeps earlier candidates' agent configs: a
    run names its own, or they would all be paired at once.

    ``scorer_version`` is taken as given: None is a report with no quality and no quality differences, even when the
    folder holds verdicts. A run that judged nothing this time must not be gated on what an earlier run judged.
    ``evidence`` is the policy those verdicts were judged under, recorded as given."""
    manifest = read_validation(folder)
    responses = read_jsonl(folder.responses, Response)
    scored = _scored(folder, responses, stage, scorer_version)
    whole = replace(scored, finals=with_every_try(responses))
    configs = {
        config_hash: config
        for config_hash, config in manifest.agent_configs.items()
        if config_hashes is None or config_hash in config_hashes
    }
    results = {
        config_hash: agent_config_result(
            scored.prompts, scored.finals, verdicts=scored.verdicts, config=config, config_hash=config_hash
        )
        for config_hash, config in configs.items()
    }
    # With nothing judged, only failed answers would count, and two failures would read as equal quality.
    quality = scored if scorer_version else Scored(prompts=[], finals={}, verdicts={})
    pairs = side_pairs(configs)
    budgets = {config_hash: config.budget_usd for config_hash, config in configs.items()}
    base_lift, candidate_lift = side_pairs(configs, "base", "alone"), side_pairs(configs, "candidate", "alone")
    alone_of = dict(base_lift)
    pooled_lift = None
    if base_lift or candidate_lift:
        pooled_lift = Lift(
            base=_pooled(base_lift, quality, seed, resamples),
            candidate=_pooled(candidate_lift, quality, seed, resamples),
        )
    asked = {prompt.id for prompt in scored.prompts}
    return ValidationReport(
        run_hash=manifest.run_hash,
        suite=manifest.suite,
        stage=stage,
        questions=len(scored.prompts),
        scorer_version=scorer_version,
        evidence=evidence,
        models=[_model_report(c, b, alone_of.get(b), configs, results, quality, seed, resamples) for c, b in pairs],
        pooled=_pooled(pairs, quality, seed, resamples),
        pooled_lift=pooled_lift,
        cost=cost_change(pairs, whole, budgets=budgets, seed=seed, resamples=resamples),
        time=time_change(pairs, whole, seed=seed, resamples=resamples),
        groups=_groups(
            pairs, configs, whole, budgets=budgets, judged=bool(scorer_version), seed=seed, resamples=resamples
        ),
        n_scored=sum(result.n_answered - result.n_unscored for result in results.values()),
        n_unscored=sum(result.n_unscored for result in results.values()),
        self_judged=sum(
            _self_judged(response, scored.verdicts.get(response.response_id))
            for (prompt_id, config_hash), response in scored.finals.items()
            if prompt_id in asked and config_hash in configs
        ),
        a_a_check=a_a_check,
        seed=seed,
        resamples=resamples,
        created_at=clock.now(),
    )


def write_report(folder: RunFolder, report: ValidationReport) -> None:
    """Write the stage's ``report.json`` atomically, in its own folder (``stage_folder``)."""
    path = stage_folder(folder.root, report.stage) / VALIDATION_REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, (report.model_dump_json(indent=2) + "\n").encode("utf-8"))


def latest_report(root: Path) -> ValidationReport | None:
    """The stage report the validation folder at ``root`` wrote last, of any candidate; None when it has none."""
    found = (read_json_record(stage_folder(root, stage) / VALIDATION_REPORT_FILE, ValidationReport) for stage in ORDER)
    return max((report for report in found if report is not None), key=lambda report: report.created_at, default=None)
