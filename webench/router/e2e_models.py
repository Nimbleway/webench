"""Inputs and results for evaluating a router on paired answers."""

from pathlib import Path
from typing import Literal

from webench.models import Record
from webench.stats import PairedDiff

ROUTER_E2E_SCHEMA = 2  # 1: browse not held back, and compared with one random split
Side = Literal["search", "research"]


class RouterE2ERequest(Record):
    run: Path
    """A run folder holding a Search and a Research config of one vendor, judged (a ``[pair_tools]`` suite's run)."""
    candidate: Path
    release: Path
    scorer_version: str | None = None
    """Whose verdicts count; the run's only verdict file when unset."""
    search_config: str | None = None
    """The Search config of the pair; the run's only one when unset."""
    research_config: str | None = None
    """The Research config of the pair; the run's only one when unset."""
    out: Path | None = None
    """Where router_e2e.json is written; the run folder when unset."""
    threshold_sweep: tuple[float, ...] = ()
    """Research thresholds to score offline for the two-stage router, without changing the candidate."""


class Answer(Record):
    quality: float
    fully_correct: bool
    cost_usd: float | None
    latency_s: float


class Pair(Record):
    """One question's judged Search and Research answers."""

    prompt_id: str
    query: str
    search: Answer
    research: Answer

    def answer(self, picked: Side) -> Answer:
        return self.research if picked == "research" else self.search


class Policy(Record):
    name: str
    n: int
    quality: float
    vs_search: PairedDiff | None
    """quality minus always-search's, paired per question; None for always-search itself."""
    fully_correct: float
    research_share: float
    cost_per_question_usd: float | None
    """The picked answers' mean cost over the ``costed`` questions; None when there are none."""
    costed: int
    """The questions whose Search and Research answers both have a known cost: the same ones for every policy, so
    the costs compare."""
    p50_latency_s: float


class RandomSplit(Record):
    router: str
    research_share: float
    random_quality: float
    """The random split's quality, averaged over every split with that share."""
    vs_random: PairedDiff
    """The router's quality minus the random split's; the interval over the same resampled questions."""


class ThresholdSweep(Record):
    router: str
    """The router whose research threshold was varied."""
    threshold: float
    policy: Policy
    random_split: RandomSplit


class RouterE2E(Record):
    schema_version: int = ROUTER_E2E_SCHEMA
    run_hash: str
    scorer_version: str
    search_config: str
    research_config: str
    candidate_files: dict[str, str]
    release_sha256: str
    seed: int
    resamples: int
    n: int
    left_out: dict[str, int]
    """Questions excluded because an answer is missing, the rendered questions differ, or a score is missing."""
    policies: tuple[Policy, ...]
    random_splits: tuple[RandomSplit, ...]
    threshold_sweep: tuple[ThresholdSweep, ...] = ()
    """Offline scores for requested Router 1 research thresholds, when a candidate has a depth model."""

    def to_bytes(self) -> bytes:
        return (self.model_dump_json(indent=2) + "\n").encode()


class RouterE2EOutcome(Record):
    file: Path
    result: RouterE2E
