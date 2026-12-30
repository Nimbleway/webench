"""A stage's ``report.json``: what a validation found, per model on each side, the candidate against the base, and
the lift of each over the agent alone.

Every number comes from the folder's stored responses and verdicts, so the report can be rebuilt at any time. A
difference is one side minus another over the questions judged on both, on the 0-1 quality scale (a "point"
elsewhere is 0.01 of it), with a seeded bootstrap interval. The lift of a side is that side minus ``alone``: what the
web tool adds over the model answering from what it knows.
"""

import contextlib
from collections.abc import Collection, Mapping
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Literal

from webench.compare import Scored, compare, compare_pooled, side_pairs
from webench.metrics import AgentConfigResult, agent_config_result
from webench.models import AgentConfig, Prompt, Record, Response, Verdict
from webench.ports import Clock
from webench.rules import counted_verdicts, final_responses, settled_response
from webench.scoring.policy import EvidencePolicy
from webench.scoring.used import vendors_used
from webench.stats import PairedDiff, paired_bootstrap
from webench.store import RunFolder, atomic_write, read_json_record, read_jsonl
from webench.validation.manifest import read_validation
from webench.validation.stages import ORDER, Stage, stage_folder, stage_prompts

RESAMPLES = 4000  # as the comparisons this continues were bootstrapped
PAIRING: Literal["both_scored"] = "both_scored"


VALIDATION_REPORT_FILE = "report.json"


class Lift(Record):
    """Each build side minus the agent alone; None where no question was judged on both."""

    base: PairedDiff | None
    candidate: PairedDiff | None


class WebCost(Record):
    """What the web calls of an answer cost on each build side, over the questions asked on both, failed answers
    included: their calls were paid for too."""

    base_usd: float
    candidate_usd: float
    diff: PairedDiff  # candidate minus base, in dollars
    unpriced_calls: int  # calls with no known price, counted as free


class ModelReport(Record):
    """One model on both sides, and alone. ``diff`` is None when no question was judged on both sides."""

    model: str
    base_config: AgentConfig
    candidate_config: AgentConfig
    base: AgentConfigResult
    candidate: AgentConfigResult
    diff: PairedDiff | None
    alone_config: AgentConfig | None = None  # None in a report from before the alone arm
    alone: AgentConfigResult | None = None
    lift: Lift | None = None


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
    web_cost: WebCost | None = None  # over every model at once; None when no question was asked on both sides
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
    """``a`` minus ``b``; None when no question was judged on both: nothing to compare yet."""
    with contextlib.suppress(ValueError):
        return compare(a_hash, b_hash, scored, pairing=PAIRING, seed=seed, resamples=resamples).diff
    return None


def _pooled(pairs: list[tuple[str, str]], scored: Scored, seed: int, resamples: int) -> PairedDiff | None:
    """The first of each pair minus the second, over every pair at once; None when no pair shares a judged question."""
    with contextlib.suppress(ValueError):
        return compare_pooled(pairs, scored, pairing=PAIRING, seed=seed, resamples=resamples).diff
    return None


def _web_cost(pairs: list[tuple[str, str]], scored: Scored, seed: int, resamples: int) -> WebCost | None:
    """The first of each pair (the candidate) against the second, over every pair at once."""
    candidate: dict[str, float] = {}
    base: dict[str, float] = {}
    unpriced = 0
    for candidate_hash, base_hash in pairs:
        for prompt in scored.prompts:
            both = [settled_response(scored.finals, prompt.id, side) for side in (candidate_hash, base_hash)]
            asked = [answer for answer in both if answer is not None and answer.status in ("ok", "vendor_error")]
            if len(asked) < len(both):
                continue
            for costs, answer in zip((candidate, base), asked, strict=True):
                fees = [step.cost_usd for step in answer.steps if step.kind == "web_call"]
                costs[f"{candidate_hash}/{base_hash}/{prompt.id}"] = sum(fee for fee in fees if fee is not None)
                unpriced += fees.count(None)
    if not base:
        return None
    return WebCost(
        base_usd=fmean(base.values()),
        candidate_usd=fmean(candidate.values()),
        diff=paired_bootstrap(candidate, base, seed=seed, resamples=resamples),
        unpriced_calls=unpriced,
    )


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


def _scored(folder: RunFolder, stage: Stage, scorer_version: str | None) -> Scored:
    """The stage's questions, the final responses, and the verdicts that count: none for no scorer version."""
    finals = final_responses(read_jsonl(folder.responses, Response))
    verdicts = (
        counted_verdicts(read_jsonl(folder.verdicts(scorer_version), Verdict), finals, scorer_version)
        if scorer_version
        else {}
    )
    return Scored(stage_prompts(read_jsonl(folder.prompts, Prompt), stage), finals, verdicts)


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

    ``scorer_version`` is taken as given: None is a report with no quality and no differences, even when the folder
    holds verdicts. A run that judged nothing this time must not be gated on what an earlier run judged. ``evidence``
    is the policy those verdicts were judged under, recorded as given."""
    manifest = read_validation(folder)
    scored = _scored(folder, stage, scorer_version)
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
    pairs = side_pairs(configs)
    base_lift, candidate_lift = side_pairs(configs, "base", "alone"), side_pairs(configs, "candidate", "alone")
    alone_of = dict(base_lift)
    pooled_lift = None
    if base_lift or candidate_lift:
        pooled_lift = Lift(
            base=_pooled(base_lift, scored, seed, resamples), candidate=_pooled(candidate_lift, scored, seed, resamples)
        )
    asked = {prompt.id for prompt in scored.prompts}
    return ValidationReport(
        run_hash=manifest.run_hash,
        suite=manifest.suite,
        stage=stage,
        questions=len(scored.prompts),
        scorer_version=scorer_version,
        evidence=evidence,
        models=[_model_report(c, b, alone_of.get(b), configs, results, scored, seed, resamples) for c, b in pairs],
        pooled=_pooled(pairs, scored, seed, resamples),
        pooled_lift=pooled_lift,
        web_cost=_web_cost(pairs, scored, seed, resamples),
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
