"""``webench router e2e``: does routing beat always-search and always-research on answer quality and cost?

Label accuracy (``router eval``) is not the goal of the tool router: the answer is. A run of a ``[pair_tools]``
suite holds, for every question, a Search answer and a Research answer from one vendor, both judged. Each routing
policy is then scored offline on the questions where both are judged, with no extra call:

- ``always_search`` and ``always_research``;
- ``table`` and, when the candidate has a depth model, ``two_stage``: the candidate's routers (``router eval``'s,
  with browse held back, WebRouter's default) pick per question; a pick other than research (extract) falls back to
  search, since these are open-web questions;
- ``best``: whichever answer scored higher, search on a tie (the ceiling).

Per policy: mean quality (0-1, the board's rule), the paired difference against always-search with a seeded
bootstrap 95% interval, the share fully correct (the board's dims rule), the research share, cost per question
(over the questions both of whose answers have a known cost) and median latency. Each router is also set against a
random split at its own research share, averaged over every such split: in each of the seeded resamples the questions
are drawn with replacement and the average split sends as many of them to research as the router, so the interval says
whether the router's picks carry signal or only its share does.
"""

import random
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from webench.errors import NotAPairedRun, ReportOverwritesInput, ThresholdSweepUnavailable
from webench.hashing import sha256_hex
from webench.metrics import total_cost_usd
from webench.models import ManifestVendorConfig, Response, asked
from webench.paths import is_within
from webench.release import parse_release, read_release_bytes
from webench.report.board import RunData, load_run
from webench.router.candidate import CANDIDATE_FILE, candidate_lock, read_candidate, write_atomically
from webench.router.e2e_models import (
    Answer,
    Pair,
    Policy,
    RandomSplit,
    RouterE2E,
    RouterE2EOutcome,
    RouterE2ERequest,
    Side,
    ThresholdSweep,
)
from webench.router.eval import ROUTER_EVAL_FILE, RouterName, Routers, load_routers
from webench.rules import fully_correct, response_quality
from webench.stats import PairedDiff, paired_bootstrap
from webench.store import RunFolder
from webench.vendors.research_request import research_request

__all__ = [
    "ROUTER_E2E_FILE",
    "Side",
    "Answer",
    "Pair",
    "Policy",
    "RandomSplit",
    "RouterE2E",
    "RouterE2EOutcome",
    "RouterE2ERequest",
    "load_routers",
    "paired_answers",
    "random_split",
    "router_e2e",
    "score_policies",
    "side",
    "threshold_sweep",
]

ROUTER_E2E_FILE = "router_e2e.json"


def side(tool: str) -> Side:
    """The answer a routed tool reads: research's for research, search's for anything else."""
    return "research" if tool == "research" else "search"


# --- the pairs --------------------------------------------------------------------------------------------------------


def _answer(response: Response, run: RunData) -> Answer | None:
    verdict = run.verdicts.get(response.response_id)
    quality = response_quality(verdict) if verdict is not None else None
    if verdict is None or quality is None:
        return None
    return Answer(
        quality=quality,
        fully_correct=fully_correct(verdict),
        cost_usd=total_cost_usd([response]) if all(step.cost_usd is not None for step in response.steps) else None,
        latency_s=sum(step.latency_s for step in response.steps),
    )


def paired_answers(run: RunData, search: str, research: str) -> tuple[list[Pair], dict[str, int]]:
    """Pair judged answers to the same rendered question, in prompt order. Count exclusions by reason, skipping
    prompts neither config has a record of (not even a pending one)."""
    hashes = {entry.name: config_hash for config_hash, entry in run.manifest.vendor_configs.items()}
    research_config = run.manifest.vendor_configs[hashes[research]]
    pairs, left_out = [], Counter[str]()
    for prompt in run.prompts:
        search_response = run.finals.get((prompt.id, hashes[search]))
        research_response = run.finals.get((prompt.id, hashes[research]))
        if search_response is None and research_response is None:
            continue
        if search_response is None or search_response.status != "ok":
            left_out["no_search_answer"] += 1
            continue
        if research_response is None or research_response.status != "ok":
            left_out["no_research_answer"] += 1
            continue
        search_prompt = asked(prompt, search_response.asked_on())
        research_prompt = asked(prompt, research_response.asked_on())
        # Search sends the text. Research may also send the job's instructions and task as vendor-specific fields.
        search_day_request = research_request(research_config, search_prompt)
        research_day_request = research_request(research_config, research_prompt)
        if search_prompt.text != research_prompt.text or search_day_request != research_day_request:
            left_out["different_questions"] += 1
            continue
        s, r = _answer(search_response, run), _answer(research_response, run)
        if s is None or r is None:
            left_out["unscored"] += 1
        else:
            pairs.append(Pair(prompt_id=prompt.id, query=search_prompt.text, search=s, research=r))
    return pairs, dict(sorted(left_out.items()))


# --- the policies -----------------------------------------------------------------------------------------------------


def _policy(name: str, pairs: Sequence[Pair], picks: Mapping[str, Side], *, seed: int, resamples: int) -> Policy:
    picked = [p.answer(picks[p.prompt_id]) for p in pairs]
    # A cost over the questions this policy's own picks have one for would be another set of questions per policy.
    costs = [
        cost
        for p, a in zip(pairs, picked, strict=True)
        if (cost := a.cost_usd) is not None and p.search.cost_usd is not None and p.research.cost_usd is not None
    ]
    vs_search = None
    if name != "always_search":
        quality = {p.prompt_id: a.quality for p, a in zip(pairs, picked, strict=True)}
        search = {p.prompt_id: p.search.quality for p in pairs}
        vs_search = paired_bootstrap(quality, search, seed=seed, resamples=resamples)
    return Policy(
        name=name,
        n=len(pairs),
        quality=statistics.fmean(a.quality for a in picked),
        vs_search=vs_search,
        fully_correct=statistics.fmean(a.fully_correct for a in picked),
        research_share=statistics.fmean(picks[p.prompt_id] == "research" for p in pairs),
        cost_per_question_usd=statistics.fmean(costs) if costs else None,
        costed=len(costs),
        p50_latency_s=statistics.median(a.latency_s for a in picked),
    )


def score_policies(
    pairs: Sequence[Pair], routed: Mapping[str, Mapping[str, Side]], *, seed: int, resamples: int
) -> list[Policy]:
    """always_search, each of ``routed``'s routers (its pick per prompt id), always_research and best, in that
    order. ValueError with no pairs."""
    if not pairs:
        raise ValueError("no question has both answers judged")
    every: dict[str, Mapping[str, Side]] = {"always_search": {p.prompt_id: "search" for p in pairs}}
    every |= routed
    every["always_research"] = {p.prompt_id: "research" for p in pairs}
    every["best"] = {p.prompt_id: "research" if p.research.quality > p.search.quality else "search" for p in pairs}
    return [_policy(name, pairs, picks, seed=seed, resamples=resamples) for name, picks in every.items()]


def _against_random(pairs: Sequence[Pair], picks: Mapping[str, Side]) -> tuple[float, float]:
    """The router's mean quality on ``pairs``, and that of the average random split sending as many to research."""
    share = statistics.fmean(picks[p.prompt_id] == "research" for p in pairs)
    routed = statistics.fmean(p.answer(picks[p.prompt_id]).quality for p in pairs)
    search = statistics.fmean(p.search.quality for p in pairs)
    return routed, search + share * (statistics.fmean(p.research.quality for p in pairs) - search)


def _sweep_picks(pairs: Sequence[Pair], routers: Routers, threshold: float) -> dict[str, Side]:
    """Route each pair after changing only the depth model's research threshold."""
    if routers.depth is None:
        raise ThresholdSweepUnavailable("threshold sweep needs a candidate with stage2.json")
    swept = Routers(table=routers.table, depth=replace(routers.depth, threshold=threshold))
    return {p.prompt_id: side(swept.route(p.query)["two_stage"]) for p in pairs}


def threshold_sweep(
    pairs: Sequence[Pair], routers: Routers, thresholds: Sequence[float], *, seed: int, resamples: int
) -> tuple[ThresholdSweep, ...]:
    """Score Router 1 over alternate research thresholds, without changing the candidate or making calls."""
    rows = []
    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ThresholdSweepUnavailable(f"threshold sweep value {threshold:g} is outside 0 < threshold < 1")
        name = f"two_stage@{threshold:g}"
        picks = _sweep_picks(pairs, routers, threshold)
        rows.append(
            ThresholdSweep(
                router="two_stage",
                threshold=threshold,
                policy=_policy(name, pairs, picks, seed=seed, resamples=resamples),
                random_split=random_split(pairs, picks, router=name, seed=seed, resamples=resamples),
            )
        )
    return tuple(rows)


def random_split(
    pairs: Sequence[Pair], picks: Mapping[str, Side], *, router: str, seed: int, resamples: int
) -> RandomSplit:
    """The router against research picked at random for as many questions, averaged over every such split: a single
    split drawn per resample would add its own luck to the interval. Per seeded resample, the questions drawn with
    replacement, the router's mean quality on them minus the average split's."""
    n = len(pairs)
    routed, at_random = _against_random(pairs, picks)
    rng = random.Random(seed)
    redrawn = (_against_random(rng.choices(pairs, k=n), picks) for _ in range(resamples))
    ordered = sorted(router_quality - split_quality for router_quality, split_quality in redrawn)
    ci95 = (ordered[int(0.025 * resamples)], ordered[max(0, int(0.975 * resamples) - 1)])
    return RandomSplit(
        router=router,
        research_share=statistics.fmean(picks[p.prompt_id] == "research" for p in pairs),
        random_quality=at_random,
        vs_random=PairedDiff(
            n=n,
            mean_diff=routed - at_random,
            ci95=ci95,
            significant=n > 1 and (ci95[0] > 0 or ci95[1] < 0),
            seed=seed,
            resamples=resamples,
        ),
    )


# --- the command ------------------------------------------------------------------------------------------------------


def _one(entries: Sequence[ManifestVendorConfig], tool: str, named: str | None, run: Path) -> ManifestVendorConfig:
    of_tool = [entry for entry in entries if entry.tool == tool]
    found = [entry for entry in of_tool if named is None or entry.name == named]
    if len(found) > 1 and len({entry.name for entry in found}) == 1:
        # One name under several hashes: no --<tool>-config can pick between them, so don't advise naming one.
        raise NotAPairedRun(
            f"{run}: {found[0].name} was asked under {len(found)} versions (the vendor config changed between runs); "
            "run the pair again in a folder of its own (another --name)"
        )
    if len(found) != 1:
        names = ", ".join(sorted(entry.name for entry in of_tool)) or "none"
        how = f"no {tool} config {named}" if named else f"not one {tool} config"
        raise NotAPairedRun(f"{run}: {how} (it has: {names}); name the pair with --{tool}-config")
    return found[0]


def _pair(run: RunData, request: RouterE2ERequest) -> tuple[str, str]:
    entries = list(run.manifest.vendor_configs.values())
    search = _one(entries, "search", request.search_config, request.run)
    research = _one(entries, "research", request.research_config, request.run)
    if search.vendor != research.vendor:
        raise NotAPairedRun(
            f"{request.run}: {search.name} and {research.name} are two vendors; only the tool may differ"
        )
    return search.name, research.name


def _check_report_path(out: Path, request: RouterE2ERequest, folder: RunFolder) -> None:
    """Check the current candidate and every saved scorer before publishing the report."""
    candidate = read_candidate(request.candidate)
    reserved_dirs = [folder.root / "raw", folder.root / "locks", folder.root / "verdicts"]
    destination = out.resolve()
    if destination.parent.samefile(request.candidate) and destination.name.casefold() == ROUTER_EVAL_FILE.casefold():
        raise ReportOverwritesInput(f"--out {out} is reserved for the candidate's router evaluation")
    for directory in reserved_dirs:
        if is_within(out, directory):
            raise ReportOverwritesInput(f"--out {out} is in the reserved run directory {directory}")
    inputs = [
        folder.manifest,
        folder.prompts,
        folder.responses,
        *(path for directory in reserved_dirs for path in directory.rglob("*") if path.is_file()),
        request.release,
        request.candidate / CANDIDATE_FILE,
        request.candidate / ROUTER_EVAL_FILE,
    ]
    if candidate:
        inputs.extend(request.candidate / name for name in (*candidate.files, *candidate.evaluations))
    for source in inputs:
        if is_within(out, source):
            raise ReportOverwritesInput(
                f"--out {out} refers to the scoring input {source}; choose a separate report file"
            )


def router_e2e(request: RouterE2ERequest) -> RouterE2EOutcome:
    """Score every policy on the run's judged pairs and write router_e2e.json. No call is made."""
    folder = RunFolder(request.run)
    run = load_run(folder, request.scorer_version)
    if run.scorer_version is None:
        raise NotAPairedRun(f"{request.run}: no verdicts; run `webench judge --run {request.run}` first")
    search, research = _pair(run, request)
    pairs, left_out = paired_answers(run, search, research)
    if not pairs:
        reasons = ", ".join(f"{why} {n}" for why, n in left_out.items())
        raise NotAPairedRun(
            f"{request.run}: no matching question has both its {search} and {research} answers judged"
            + (f" (left out: {reasons})" if reasons else "")
        )
    # The release and the candidate are each read once: the report cites the bytes the routers were read from.
    release_bytes = read_release_bytes(request.release)
    release = parse_release(release_bytes, request.release)
    settings = release.router_e2e
    routers, candidate_files = load_routers(request.candidate, release, request.release)
    out = request.out or request.run / ROUTER_E2E_FILE
    routed: dict[str, dict[str, Side]] = {}
    for p in pairs:
        each: Mapping[RouterName, str] = routers.route(p.query)
        for name, tool in each.items():
            routed.setdefault(name, {})[p.prompt_id] = side(tool)
    seed, resamples = settings.seed, settings.resamples
    result = RouterE2E(
        run_hash=run.manifest.run_hash,
        scorer_version=run.scorer_version,
        search_config=search,
        research_config=research,
        candidate_files=candidate_files,
        release_sha256=sha256_hex(release_bytes),
        seed=seed,
        resamples=resamples,
        n=len(pairs),
        left_out=left_out,
        policies=tuple(score_policies(pairs, routed, seed=seed, resamples=resamples)),
        random_splits=tuple(
            random_split(pairs, picks, router=name, seed=seed, resamples=resamples) for name, picks in routed.items()
        ),
        threshold_sweep=threshold_sweep(pairs, routers, request.threshold_sweep, seed=seed, resamples=resamples)
        if request.threshold_sweep
        else (),
    )
    out.parent.mkdir(parents=True, exist_ok=True)  # --out may name a folder that isn't there yet
    with candidate_lock(request.candidate):
        _check_report_path(out, request, folder)
        write_atomically(out, result.to_bytes())
    return RouterE2EOutcome(file=out, result=result)
