"""Judging a stage's own answers: which of them still need a verdict, and scoring those."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from webench.errors import ScoringStopped
from webench.models import Prompt
from webench.ports import Clock
from webench.rules import Key
from webench.scoring.protocol import Scorer
from webench.scoring.run import ScoreSummary, responses_to_score, score_run
from webench.scoring.store import first_pass
from webench.scoring.used import vendors_used
from webench.store import JUDGE_OWNER, FileLock, RunFolder
from webench.validation.setup import Setup


def own_keys(prompts: Sequence[Prompt], config_hashes: Collection[str]) -> set[Key]:
    return {(prompt.id, config_hash) for prompt in prompts for config_hash in config_hashes}


def score_owned(
    folder: RunFolder, prompts: Sequence[Prompt], config_hashes: Collection[str], scorer: Scorer, clock: Clock
) -> ScoreSummary:
    """Score the unscored ok answers of these prompts and agent configs. The summary's ``stopped`` names why
    scoring ended early, or is None when it finished."""
    verdict_file = folder.verdicts(scorer.scorer_version)
    verdict_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(verdict_file, owner=JUDGE_OWNER, clock=clock):
            return score_run(
                folder, scorer, vendor_of=lambda _: "", also_used_of=vendors_used, only=own_keys(prompts, config_hashes)
            )
    except ScoringStopped as error:
        return error.summary


@dataclass(frozen=True)
class Judged:
    """What judging did. ``scorer_version`` is the one to report on, None when nothing was judged under this run's
    policy: the report must then show no quality, whatever earlier runs judged."""

    scorer_version: str | None = None
    stopped: str | None = None
    failed: int = 0


def judge(folder: RunFolder, setup: Setup, scorer: Scorer | None, clock: Clock) -> Judged:
    if scorer is None:
        return Judged()
    # The answers a stopped run did get are still judged. The folder outlives a candidate, so it may hold an earlier
    # one's answers: they aren't this run's to pay for.
    summary = score_owned(folder, setup.staged, setup.configs, scorer, clock)
    # A scorer that judged nothing (no ok answer) left no verdict file to report from.
    judged = scorer.scorer_version in folder.scorer_versions()
    return Judged(
        scorer_version=scorer.scorer_version if judged else None,
        stopped=summary.stopped,
        failed=summary.partial + summary.errors + summary.timeouts,
    )


def has_unjudged(folder: RunFolder, setup: Setup, scorer: Scorer) -> bool:
    """Whether an answer of this stage still needs a verdict."""
    version = scorer.scorer_version
    own = own_keys(setup.staged, setup.configs)
    return bool(responses_to_score(folder, version, first_pass(folder, version), own))
