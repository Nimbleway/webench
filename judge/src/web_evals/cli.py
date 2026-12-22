"""web-evals: score answers from a JSONL file, check the keys a run needs, print the file formats.

    web-evals check --model openrouter/z-ai/glm-5
    web-evals score answers.jsonl --model openrouter/z-ai/glm-5 -o scores.jsonl
    web-evals score answers.jsonl --model M --run-dir runs/first [--resume] [--prices prices.json] [--max-cost-usd 5]
    web-evals score answers.jsonl --model M --dry-run
    web-evals score answers.jsonl --model M -o scores.jsonl --exclude-evidence nimble
    web-evals score answers.jsonl --run-dir runs/again --like runs/first [--reuse-evidence runs/first]
    web-evals score answers.jsonl --model M --run-dir runs/stable --reuse-evidence runs/first --repeats 3 [--trace]
    web-evals report runs/first
    web-evals schema

``--model`` is required by ``check`` and ``score`` (``--like`` takes it from the recorded run): there is no default
model. Keys come from the environment and are never printed: ``VALAR_API_KEY`` for a ``valar:`` model, AWS
credentials and ``AWS_REGION`` for a ``bedrock:`` one, the LiteLLM provider's own key for any other, and
``NIMBLE_API_KEY``, ``EXA_API_KEY``, ``PARALLEL_API_KEY`` for the evidence providers the judge version uses (less
those ``--exclude-evidence`` leaves out).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Collection, Iterable, Sequence
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import TextIO

from web_evals import cli_parser
from web_evals.cli_print import fail, finish, note, print_dry_run, print_keys, report
from web_evals.errors import EvidenceAuthError, JudgeNotConfigured, describe
from web_evals.harness import plan
from web_evals.harness.costs import load_prices, missing_prices
from web_evals.harness.loop import Run, Sink, StreamSink, score
from web_evals.harness.records import AnswerRecord, Item, Like, ScoreRecord, read_answers
from web_evals.harness.replay import ReplayError, replay, saved_evidence
from web_evals.harness.store import RunDir, RunDirError, run_manifest
from web_evals.harness.summary import Summary
from web_evals.judge import ROLES, Judge, missing_model
from web_evals.scoring.judge_version import JUDGE_VERSION
from web_evals.types import Evidence


def _utf8_streams() -> None:
    """Score lines are JSONL, which is UTF-8: on Windows a piped stdout defaults to the ANSI code page, which writes
    other bytes and fails on characters it lacks. Stderr keeps its encoding but never fails on a character."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_streams()
    parser = cli_parser.parser(__doc__.split("\n\n")[0])
    args = parser.parse_args(argv)
    if args.command == "schema":
        return _schema()
    if args.command == "report":
        return report(args.scores)
    if args.command == "score" and (usage := cli_parser.score_usage_error(args)):
        parser.error(usage)
    try:
        judge, pinned, like = _judge_of(args, parser)
    except ReplayError as exc:
        return fail(exc)
    if args.command == "check":
        return _check(judge, pinned, sys.stdout)
    try:
        run = _run(args, pinned, judge.excluded_evidence_providers)
    except ValueError as exc:
        parser.error(str(exc))
    return _score(
        judge,
        args.answers,
        run,
        output=args.output,
        run_dir=RunDir(args.run_dir) if args.run_dir else None,
        resume=args.resume,
        dry_run=args.dry_run,
        # The run directory records the command line: its arguments only, never the environment.
        command=["web-evals", *(sys.argv[1:] if argv is None else argv)],
        like=like,
    )


def _schema() -> int:
    """The JSON Schema of the input and output lines, and of a run's summary, on stdout."""
    schema = {
        "input": AnswerRecord.model_json_schema(),
        "output": ScoreRecord.model_json_schema(mode="serialization"),
        "summary": Summary.model_json_schema(mode="serialization"),
    }
    print(json.dumps(schema, indent=2))
    return 0


def _judge_of(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[Judge, str | None, Like | None]:
    """The judge the command runs, its evidence pin, and the run it repeats (``--like``); a bad argument is a usage
    error (``parser.error`` exits).

    Raises:
        ReplayError: the ``--like`` run can't be read or repeated as asked.
    """
    if args.command == "score" and args.like:
        return _replayed(args)
    version = args.judge_version or JUDGE_VERSION
    if not args.model:
        parser.error(missing_model(version, ROLES, given_as="--model"))
    if args.evidence and args.evidence in (args.exclude_evidence or []):
        parser.error(f"--evidence {args.evidence} is also excluded (--exclude-evidence): pin another provider")
    try:
        return (
            Judge(version=version, model=args.model, exclude_evidence_providers=args.exclude_evidence or ()),
            args.evidence,
            None,
        )
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace, pinned: str | None, excluded: Collection[str]) -> Run:
    """How ``score`` runs: its prices, cap and concurrency, and the evidence it reuses (said on stderr): none an
    ``excluded`` provider gathered, so that answer is checked fresh.

    Raises:
        ValueError: the prices file or the run to reuse evidence from can't be read.
    """
    prices = load_prices(args.prices)
    saved: dict[str, Evidence] = {}
    if args.reuse_evidence:
        try:
            saved = {
                key: evidence
                for key, evidence in saved_evidence(args.reuse_evidence, on_cut_off=note).items()
                if evidence.evidence_provider not in excluded
            }
        except (OSError, ValueError) as exc:
            raise ValueError(f"--reuse-evidence {args.reuse_evidence}: {describe(exc)}") from exc
        note(
            f"--reuse-evidence {args.reuse_evidence}: {len(saved)} saved fact-check(s) that succeeded; an "
            "answer without one (or whose saved fact-check failed, or was made by an excluded provider) is checked "
            "fresh"
        )
    return Run(
        pinned=pinned,
        concurrency=args.concurrency,
        prices=prices,
        max_cost_usd=args.max_cost_usd,
        saved_evidence=saved,
        evidence_from=str(args.reuse_evidence) if args.reuse_evidence else None,
        repeats=args.repeats,
        trace=args.trace,
        progress=None if args.quiet or args.dry_run else sys.stderr,
        total=_count_answers(args.answers),
    )


def _count_answers(path: Path) -> int | None:
    """The input's non-blank lines, for the progress line; None if it can't be read (``_score`` says why)."""
    try:
        with path.open(encoding="utf-8-sig", errors="surrogateescape") as lines:
            return sum(1 for line in lines if line.strip())
    except OSError:
        return None


def _replayed(args: argparse.Namespace) -> tuple[Judge, str | None, Like]:
    """``--like``'s judge and evidence pin, each setting it applied printed on stderr.

    Raises:
        ReplayError: the recorded run can't be read or repeated as asked.
    """
    try:
        replayed = replay(
            args.like,
            judge_version=args.judge_version,
            model=args.model,
            evidence=args.evidence,
            exclude_evidence=args.exclude_evidence,
            allow_release_change=args.allow_release_change,
            on_cut_off=note,
        )
    except ReplayError:
        raise
    except (OSError, ValueError) as exc:
        raise ReplayError(f"--like {args.like}: {describe(exc)}") from exc
    for line in replayed.applied:
        note(f"like {args.like}: {line}")
    for change in replayed.changed:
        note(f"warning: --allow-release-change: {change}; scores may move")
    return replayed.judge, replayed.pinned, Like(source=str(args.like), changed=replayed.changed)


def _check(judge: Judge, pinned: str | None, out: TextIO) -> int:
    """One call per model and evidence provider the run needs; names and outcomes only, never key values."""
    return 0 if print_keys(plan.check(judge, pinned), out) else 1


def _score(
    judge: Judge,
    answers: Path,
    run: Run,
    *,
    output: Path | None,
    run_dir: RunDir | None,
    resume: bool,
    dry_run: bool,
    command: list[str],
    like: Like | None,
) -> int:
    """Score ``answers`` into ``output`` (stdout without one) or ``run_dir``; with ``dry_run``, only check."""
    providers = plan.evidence_providers(judge, run.pinned)
    unpriced = missing_prices(judge.models.values(), providers, run.prices)
    if run.max_cost_usd is not None and unpriced:
        return fail(f"--max-cost-usd needs a price for {', '.join(unpriced)}: give it in --prices")
    with ExitStack() as files:
        try:
            # The input first: a mistyped input path must not truncate an existing output file.
            # An undecodable byte is kept (surrogateescape) for ``read_answers`` to report as that line's error;
            # a byte order mark (Notepad, PowerShell) is dropped (utf-8-sig), not made part of line 1.
            lines = files.enter_context(answers.open(encoding="utf-8-sig", errors="surrogateescape"))
            if run_dir:
                manifest = run_manifest(
                    judge, answers, run.pinned, command=command, like=like, reuse_evidence=run.evidence_from,
                    repeats=run.repeats,
                )  # fmt: skip
                run_dir.check(manifest, resume=resume or dry_run)  # writes nothing: started once the keys pass
        except OSError as exc:  # an input or output path that can't be read or written
            return fail(f"{exc.strerror or exc}: {exc.filename}")
        except RunDirError as exc:
            return fail(exc)
        items: Iterable[Item] = read_answers(lines)  # read as answers start: at most two per worker ahead
        if dry_run:
            return print_dry_run(
                plan.plan(judge, list(items), providers=providers, run_dir=run_dir, unpriced=unpriced, run=run)
            )
        items, providers = plan.evidence_needed(judge, items, run, run_dir, providers)
        try:
            plan.require_keys(judge, providers)  # a missing key fails the run here, before any answer or output
            if run_dir:
                run_dir.start(manifest, resume=resume)
            sink: Sink = run_dir or StreamSink(
                files.enter_context(output.open("w", encoding="utf-8")) if output else sys.stdout
            )
        except (JudgeNotConfigured, EvidenceAuthError, RunDirError) as exc:
            return fail(exc)
        except OSError as exc:
            return fail(f"{exc.strerror or exc}: {exc.filename}")
        try:
            with run_dir.lock() if run_dir else nullcontext():
                result = score(judge, items, run, sink)
        except (JudgeNotConfigured, RunDirError) as exc:
            return fail(exc)
    return finish(result, run_dir=run_dir.path if run_dir else None, reused_from=run.evidence_from)
