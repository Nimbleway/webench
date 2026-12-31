"""One judge at a time: scoring a pass under the lock on its verdict file."""

from collections.abc import Callable

from webench.errors import ScoringStopped
from webench.ports import Clock
from webench.scoring.run import ScoreSummary
from webench.scoring.store import JudgePass
from webench.store import JUDGE_OWNER, FileLock


def score_under_lock(judge_pass: JudgePass, clock: Clock, score: Callable[[], ScoreSummary]) -> ScoreSummary:
    """``score`` under the pass's judge lock (a second judge is refused). The summary's ``stopped`` says why it ended
    early, or is None when it finished."""
    judge_pass.verdict_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(judge_pass.verdict_file, owner=JUDGE_OWNER, clock=clock):
            return score()
    except ScoringStopped as error:
        return error.summary
