"""``webench judge`` and its dry run: scoring a run's answers, and what to do when the judge couldn't."""

import functools
from collections.abc import Collection
from pathlib import Path

from webench.api.models import Env, JudgeOutcome, JudgePlan, JudgeWithout
from webench.api.runtime import Runtime
from webench.errors import ScoringStopped
from webench.models import Response, RunManifest, Verdict
from webench.ports import Clock
from webench.rules import counted_verdicts, final_responses, unjudged
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.protocol import Scorer
from webench.scoring.repeat import Repeat, fixed_sample, planned_sample, score_repeat
from webench.scoring.run import DEFAULT_WORKERS, ScoreSummary, responses_to_score, score_run
from webench.scoring.store import JudgePass, first_pass, repeat_pass
from webench.secrets import redactor
from webench.store import RunFolder, read_jsonl, read_manifest
from webench.store.locks import JUDGE_OWNER, FileLock
from webench.vendors.errors import refused_evidence_vendor
from webench.vendors.keys import secret_values, vendor_key_missing


def _judging_without_refused(
    first_error: str | None,
    folder: RunFolder,
    manifest: RunManifest,
    env: Env,
    *,
    evidence: EvidencePolicy,
    evidence_vendors: Collection[str],
    unscored: Collection[str],
    runtime: Runtime,
) -> JudgeWithout | None:
    """When ``first_error`` says one of the ``evidence_vendors`` refused: what judging without it takes, and without
    any that has no key, since that one would stop the next judge too, after it paid for some answers. None for
    another error, or when no unscored answer could be judged that way."""
    refused = refused_evidence_vendor(first_error or "", evidence_vendors)
    if refused is None:
        return None
    unusable = {refused, *(vendor for vendor in evidence_vendors if vendor_key_missing(vendor, env))}
    if unusable.issuperset(evidence_vendors):
        return None
    policy = EvidencePolicy(exclude=(*evidence.exclude, *unusable), allow_own=evidence.allow_own)
    scorer = runtime.scorer(env, policy)
    version = scorer.scorer_version
    todo = responses_to_score(folder, version, first_pass(folder, version))
    judged = [
        response
        for response in todo
        if policy.lets_any_check(scorer.evidence_vendors, [manifest.vendor_configs[response.vendor_config_hash].vendor])
    ]
    if not any(response.response_id in unscored for response in judged):
        return None
    return JudgeWithout(
        exclude_evidence=list(policy.exclude),
        answers=len(judged),
        scored_again=sum(response.response_id not in unscored for response in judged),
        no_neutral=len(todo) - len(judged),
        other_scorer_versions=[other for other in folder.scorer_versions() if other != version],
    )


def _scored_pass(
    judge_pass: JudgePass,
    folder: RunFolder,
    manifest: RunManifest,
    scorer: Scorer,
    repeat: Repeat | None,
    *,
    workers: int,
    max_usd: float | None,
    clock: Clock,
) -> ScoreSummary:
    """Scores what the pass still lacks, under its lock; the summary says why when it stopped early."""

    def vendor_of(vendor_config_hash: str) -> str:
        return manifest.vendor_configs[vendor_config_hash].vendor

    score = (
        functools.partial(score_run, folder, scorer)
        if repeat is None
        else functools.partial(score_repeat, folder, scorer, repeat, clock=clock)
    )
    judge_pass.verdict_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(judge_pass.verdict_file, owner=JUDGE_OWNER, clock=clock):  # a second judge is refused
            return score(vendor_of=vendor_of, workers=workers, max_usd=max_usd)
    except ScoringStopped as error:
        return error.summary


def judge(
    run_dir: Path,
    env: Env,
    *,
    workers: int = DEFAULT_WORKERS,
    evidence: EvidencePolicy = DEFAULT_POLICY,
    repeat: Repeat | None = None,
    max_usd: float | None = None,
    runtime: Runtime | None = None,
) -> JudgeOutcome:
    """Scores every final ok response with no verdict from the current web-evals version, under the ``evidence``
    policy: its verdicts go to a file named for it, so scores under different policies never mix. With ``repeat``,
    instead judges a seeded sample of the answers already scored again, into the repeat pass the board never counts
    (``scoring.repeat``). ``max_usd`` stops starting answers once that much known judge spend is reached."""
    runtime = runtime or Runtime()
    folder = RunFolder(run_dir)
    manifest = read_manifest(folder)
    scorer = runtime.scorer(env, evidence)
    version = scorer.scorer_version

    judge_pass = first_pass(folder, version) if repeat is None else repeat_pass(folder, version)
    summary = _scored_pass(
        judge_pass, folder, manifest, scorer, repeat, workers=workers, max_usd=max_usd, clock=runtime.clock
    )
    finals = final_responses(read_jsonl(folder.responses, Response))
    ok = {response.response_id for response in finals.values() if response.status == "ok"}
    if repeat is not None:
        # The sample this pass fixed, not one drawn again now: a first pass scoring meanwhile changes what a new
        # draw would take, and none of that was ever this pass's to judge.
        ok &= set(fixed_sample(folder, version))
    left = unjudged(read_jsonl(judge_pass.verdict_file, Verdict), finals, version, ok)  # the board's rule
    first_error = summary.stopped or left.first_error
    redact = redactor(secret_values(env))
    return JudgeOutcome(
        run_dir=run_dir,
        scorer_version=version,
        scored=len(ok) - len(left.response_ids),
        unscored=len(left.response_ids),
        without_refused=None
        if repeat is not None
        else _judging_without_refused(
            first_error,
            folder,
            manifest,
            env,
            evidence=evidence,
            evidence_vendors=scorer.evidence_vendors,
            unscored=left.response_ids,
            runtime=runtime,
        ),
        first_error=redact(first_error) if first_error else None,
        judge_pass="first" if repeat is None else "repeat",
        spent_usd=summary.known_usd,
    )


def plan_judge(
    run_dir: Path,
    env: Env,
    *,
    evidence: EvidencePolicy = DEFAULT_POLICY,
    repeat: Repeat | None = None,
    runtime: Runtime | None = None,
) -> JudgePlan:
    """``judge --dry-run``: the answers ``judge`` would score in that pass and their estimated cost, with no call and
    nothing written. A repeat answer is estimated at its own first verdict's cost, which leaves out the evidence
    that verdict reused (the repeat pass gathers its own); a first-pass answer at the mean known cost of the verdicts
    so far. None when any needed cost is unknown."""
    runtime = runtime or Runtime()
    folder = RunFolder(run_dir)
    read_manifest(folder)  # NotARunFolder before anything else
    version = runtime.scorer(env, evidence).scorer_version
    finals = final_responses(read_jsonl(folder.responses, Response))
    first = counted_verdicts(read_jsonl(first_pass(folder, version).verdict_file, Verdict), finals, version)
    costs: list[float | None]
    if repeat is None:
        todo = responses_to_score(folder, version, first_pass(folder, version))
        known = [verdict.cost_usd for verdict in first.values() if verdict.cost_usd is not None]
        mean = sum(known) / len(known) if known else None
        costs = [mean] * len(todo)
        source = "mean judge cost of this run's verdicts so far"
    else:
        sample = planned_sample(folder, version, repeat)
        todo = responses_to_score(folder, version, repeat_pass(folder, version), response_ids=frozenset(sample))
        costs = [first[response.response_id].cost_usd if response.response_id in first else None for response in todo]
        source = "each answer's first verdict, less any evidence that one reused"
    return JudgePlan(
        run_dir=run_dir,
        scorer_version=version,
        judge_pass="first" if repeat is None else "repeat",
        calls=len(todo),
        estimated_cost_usd=None if any(cost is None for cost in costs) else sum(c for c in costs if c is not None),
        estimated_cost_source=source,
    )
