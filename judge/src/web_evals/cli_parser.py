"""The ``web-evals`` command line: its arguments (``parser``) and what is wrong with them together
(``score_usage_error``)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from web_evals._version import __version__
from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.scoring.judge_version import JUDGE_VERSION


def parser(description: str) -> argparse.ArgumentParser:
    """The ``web-evals`` arguments: one subcommand each for check, score, report and schema."""
    built = argparse.ArgumentParser(prog="web-evals", description=description)
    built.add_argument("--version", action="version", version=f"web-evals {__version__} (judge {JUDGE_VERSION})")
    commands = built.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="make one live call per key the run needs")
    _judge_options(check)
    _score_command(commands)
    report = commands.add_parser("report", help="summary.json and report.html for a run directory or a scores JSONL")
    report.add_argument("scores", type=Path, help="a run directory, or a scores JSONL file")

    commands.add_parser("schema", help="print the JSON Schema of the input and output lines, and of a run's summary")
    return built


def _judge_options(command: argparse.ArgumentParser) -> None:
    """The options of every command that builds a judge."""
    command.add_argument("--judge-version", help=f"judge version (default: {JUDGE_VERSION})")
    command.add_argument(
        "--model",
        help="required: the model that judges and fact-checks (both roles): valar:<m>, bedrock:<m> or any LiteLLM "
        "model name, such as openrouter/z-ai/glm-5. With --like, the recorded run's",
    )
    command.add_argument(
        "--evidence",
        choices=WebRouterEvidence.KNOWN_PROVIDERS,
        help="search every answer with this provider instead of the version's own pick",
    )
    command.add_argument(
        "--exclude-evidence",
        action="append",
        choices=WebRouterEvidence.KNOWN_PROVIDERS,
        metavar="PROVIDER",
        help="never fact-check with this provider (repeat for more): a question the version picks it for is picked "
        "again among the rest, the same way every run. With --like, the recorded run's",
    )


def _score_command(commands: Any) -> None:
    """``score``'s arguments."""
    score = commands.add_parser("score", help="score each answer in a JSONL file")
    _judge_options(score)
    score.add_argument("answers", type=Path, help="JSONL, one answer per line: see `web-evals schema`")
    score.add_argument("-o", "--output", type=Path, help="JSONL of scores (default: stdout)")
    score.add_argument("--concurrency", type=int, default=4, help="answers scored at once (default: %(default)s)")
    score.add_argument(
        "--run-dir",
        type=Path,
        help="a run directory instead of -o: one file per answer, a manifest, scores.jsonl, summary.json, report.html",
    )
    score.add_argument("--resume", action="store_true", help="finish --run-dir's run: skip what scored, redo the rest")
    score.add_argument("--prices", type=Path, help="JSON prices for models and web calls (README: Cost and time)")
    score.add_argument("--max-cost-usd", type=float, help="start no further answer once this run has spent this much")
    score.add_argument(
        "--dry-run", action="store_true", help="check the input, keys and prices, and estimate the cost; no call"
    )
    _reuse_options(score)
    score.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="score each answer's evidence this many times with the judge: the summary's judge_spread says how much "
        "each dimension moved; means use the first (default: %(default)s)",
    )
    score.add_argument(
        "--trace",
        action="store_true",
        help="with --run-dir, keep every model call and tool call of each answer in traces/NNNNNN.jsonl",
    )
    score.add_argument("--quiet", action="store_true", help="no progress line per answer on stderr")


def _reuse_options(command: Any) -> None:
    """The ``score`` arguments that take a recorded run's settings or evidence."""
    command.add_argument(
        "--like",
        type=Path,
        help="ask as the run in this run directory or scores JSONL did: its judge version, models, evidence and call "
        "settings (README: Reproducing a run)",
    )
    command.add_argument(
        "--allow-release-change",
        action="store_true",
        help="with --like, run on this web-evals release or version file even if the recorded run's differs",
    )
    command.add_argument(
        "--reuse-evidence",
        type=Path,
        help="score each answer with the evidence saved for it in this run directory or scores JSONL (same evidence "
        "key); gather it only for an answer with none, or whose saved fact-check failed",
    )


# What can be wrong with ``score``'s arguments together, and the message that says so, checked in this order.
_SCORE_USAGE: tuple[tuple[Callable[[argparse.Namespace], bool], str], ...] = (
    (lambda a: bool(a.run_dir and a.output), "--run-dir writes its own scores.jsonl: give -o or --run-dir, not both"),
    (lambda a: a.resume and not a.run_dir, "--resume needs --run-dir"),
    (lambda a: a.max_cost_usd is not None and not a.max_cost_usd > 0, "--max-cost-usd must be above 0"),  # nan too
    (lambda a: a.concurrency < 1, "--concurrency must be 1 or more"),
    (lambda a: a.allow_release_change and not a.like, "--allow-release-change needs --like"),
    (lambda a: a.repeats < 1, "--repeats must be 1 or more"),
    (lambda a: a.trace and not a.run_dir, "--trace needs --run-dir: each answer's trace is a file in it"),
)


def score_usage_error(args: argparse.Namespace) -> str | None:
    """What is wrong with ``score``'s arguments together, if anything."""
    return next((message for wrong, message in _SCORE_USAGE if wrong(args)), None)
