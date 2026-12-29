"""Builders for a trial that may stop after its first questions, and for what judging one costs: an experiment file with
a ``[stop]`` and a price for the judge's own web calls, and the paid run with a judge whose verdicts have a price."""

import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import web_evals

from tests.judge_fakes import scorer
from tests.trial_asking_fakes import change, write_experiment
from tests.trial_command_fakes import run_try
from tests.trial_run_fakes import Paid, PaidApi, Ran, said
from webench import api
from webench.api.runtime import Runtime
from webench.scoring.policy import EvidencePolicy
from webench.scoring.protocol import Scorer

ASH = change("ash", 21, best_gain={"latency_s": -0.5})


def write_trial(root: Path, *, stop: str = "", judge_web_usd: float | None = None, **fields: Any) -> Path:
    """The file of ``write_experiment`` with what ``stop`` holds under ``[stop]``, and with ``judge_web_usd``, written
    as given: also what no experiment takes. Neither stands in the file when it isn't given."""
    path = write_experiment(root, **{"changes": [ASH], "min_keep_chance": 0.0, "max_usd": 50.0, **fields})
    lines = [line for line in path.read_text().splitlines() if not re.match(r"(?:stop|judge_web_usd) = ", line)]
    if judge_web_usd is not None:
        lines.append(f"judge_web_usd = {judge_web_usd}")
    if stop:
        lines += ["[stop]", stop]
    path.write_text("\n".join(lines) + "\n")
    return path


class PricedApi(PaidApi):
    """``webench.api`` for a paid trial whose judge is the installed web-evals' version, under the evidence policy the
    command asks for. ``verdict_usd``: what the tokens of one verdict cost, None when nobody knows."""

    def __init__(self, paid: Paid, verdict_usd: float | None) -> None:
        super().__init__(paid)
        self.verdict_usd = verdict_usd
        self.judge.version = web_evals.JUDGE_VERSION

    def judge_ready(self, env: Mapping[str, str], runtime: object = None, **kwargs: Any) -> Any:
        return api.judge_ready(env, Runtime(scorer=self._scorer), **kwargs)

    def _scorer(self, env: Mapping[str, str], policy: EvidencePolicy) -> Scorer:
        return scorer(self.judge, web_evals.__version__, self._price, policy=policy)

    def _price(self, model: str, *tokens: int) -> float | None:
        return self.verdict_usd if model == "valar:judge" else 0.0


def run_priced(
    paid: Paid,
    root: Path,
    env: dict[str, str],
    capsys: pytest.CaptureFixture[str],
    *args: str,
    verdict_usd: float | None = None,
) -> Ran:
    """``run_paid`` with verdicts whose tokens cost ``verdict_usd``."""
    heard: list[str] = []
    lock = threading.Lock()  # answers are judged side by side

    def listen() -> None:
        with lock:
            printed = capsys.readouterr()
            heard.append(printed.out + printed.err)

    paid.before_each = paid.judge.after_each = listen
    ended = run_try(PricedApi(paid, verdict_usd), root, env, capsys, *args)
    before, *during = heard or [""]
    return Ran(ended.code, before, "".join(during), ended.text)


def block_lines(ran: Ran, blocks: int) -> Sequence[str]:
    """The line after each of the ``blocks`` that ``ran`` asked: the first ones it printed once it asked."""
    lines = [*said(ran.during), *said(ran.after)][:blocks]
    assert len(lines) == blocks, ran.after
    return lines
