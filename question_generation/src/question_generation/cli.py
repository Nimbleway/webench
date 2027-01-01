"""question-generation: build fresh WebBench questions, filter them by fit and difficulty, and merge builds into a set.

question-generation --mode smoke --out runs/smoke [--v1-data path/to/vertical_dataset/data]
question-generation --reselect runs/pilot runs/pilot_weather --out runs/pilot_merged
question-generation fit --run runs/research
question-generation hard --run runs/research --out runs/research_hard --max-usd 20
question-generation merge --runs runs/search runs/research --per-tool 50 --seed 2025 --out sets/mix --exclude sets/old
"""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv

from question_generation import builds, fit, hard, label_audit, locations, merge, overlap, recipes, request_selection
from question_generation.assistants import Assistants
from question_generation.llm import API_KEYS, LLM, Spend
from question_generation.modes import CATEGORIES, MODES
from question_generation.pages import fetch_pages, urls_of_row, with_feed_text
from question_generation.pipeline import NoEvents, Options, ingest, reselect, run
from question_generation.records import Json
from question_generation.selection import read_jsonl


def positive(text: str) -> int:
    """A count of 1 or more: 0 model calls at once never finishes, and a negative draw takes all but that many."""
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text} is not 1 or more")
    return n


def recipe_file(text: str) -> builds.BuildRecipe:
    """A build recipe read from its file, or what is wrong with it."""
    try:
        return builds.load(Path(text))
    except recipes.RecipeError as ex:
        raise argparse.ArgumentTypeError(str(ex)) from ex


def parser() -> argparse.ArgumentParser:
    """The build command line (no subcommand)."""
    ap = argparse.ArgumentParser(prog="question-generation", description=__doc__.splitlines()[0])
    asks = ap.add_mutually_exclusive_group()
    asks.add_argument("--mode", choices=MODES, default="smoke")
    asks.add_argument("--recipe-file", type=recipe_file, default=None, help="a build recipe (TOML) in place of a mode")
    ap.add_argument("--out", type=Path, required=True, help="folder for events, candidates, kept rows and the report")
    ap.add_argument("--events", type=Path, default=None, help="use the events `feeds` wrote here; read no feed")
    ap.add_argument(
        "--v1-data", type=Path, default=None, help="V1 dataset folder (*.jsonl): dedupe against it, style exemplars"
    )
    ap.add_argument("--per-feed", type=int, default=10, help="events taken per feed")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=positive, default=12, help="model calls at once")
    ap.add_argument(
        "--categories", nargs="*", choices=CATEGORIES, default=None, help="only these categories (a re-run)"
    )
    ap.add_argument("--per-cat", type=int, default=None, help="kept target per category (scale a probe recipe)")
    ap.add_argument(
        "--exclude-runs", nargs="*", type=Path, default=[], help="skip pages these runs' questions came from"
    )
    ap.add_argument("--reselect", nargs="*", type=Path, default=None, help="merge these run folders and select again")
    ap.add_argument("--max-usd", type=float, default=None, help="start no model work once known spend reaches this")
    ap.add_argument(
        "--dry-run", action="store_true", help="read feeds and pages, then print the plan without model calls"
    )
    return ap


def feeds_parser() -> argparse.ArgumentParser:
    """`feeds`: read the feeds and keep their dated events for a later build. No key and no model call."""
    ap = argparse.ArgumentParser(prog="question-generation feeds", description=feeds_parser.__doc__)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path, help="folder for events.jsonl and feed_stats.json")
    what.add_argument("--list", action="store_true", help="name every feed and its category, and read none")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--recipe-file", type=recipe_file, default=None, help="only the feeds this recipe asks for")
    which.add_argument("--only", nargs="+", choices=sorted(builds.every_feed()), default=None, metavar="FEED")
    ap.add_argument("--per-feed", type=positive, default=10, help="events taken per feed")
    ap.add_argument("--seed", type=int, default=7)
    return ap


def fit_parser() -> argparse.ArgumentParser:
    """`fit`: estimate pages per Research question with both families; keep it only if both say 3 or more."""
    ap = argparse.ArgumentParser(prog="question-generation fit", description=fit_parser.__doc__)
    ap.add_argument("--run", required=True, help="build folder (path or s3://) holding kept.jsonl")
    ap.add_argument("--out", type=Path, default=None, help=f"folder for {fit.FIT_FILE} (default: the run folder)")
    ap.add_argument("--concurrency", type=positive, default=16, help="model calls at once")
    return ap


def hard_parser() -> argparse.ArgumentParser:
    """`hard`: keep a question only if two assistants' own web searches each leave part of its answer unfound."""
    ap = argparse.ArgumentParser(prog="question-generation hard", description=hard_parser.__doc__)
    ap.add_argument("--run", type=Path, required=True, help="build folder holding kept.jsonl and events.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="folder for the hard questions; the same one goes on")
    ap.add_argument("--max-usd", type=float, required=True, help="start no question once this command spent this much")
    ap.add_argument("--concurrency", type=positive, default=4, help="questions at once")
    return ap


def merge_parser() -> argparse.ArgumentParser:
    """`merge`: a seeded random N per tool from builds' kept (and fit) rows, checked against earlier sets."""
    ap = argparse.ArgumentParser(prog="question-generation merge", description=merge_parser.__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="build folders (paths or s3://)")
    ap.add_argument("--out", type=Path, required=True, help="folder for questions.jsonl and merge_report.json")
    ap.add_argument("--recipe", choices=sorted(recipes.load()), default=None, help="take the settings of a named set")
    ap.add_argument("--per-tool", type=positive, default=None, help="questions drawn per tool")
    ap.add_argument("--seed", type=int, default=None, help="seed of the draw (default: the recipe's, else 0)")
    ap.add_argument("--split", default=None, help="split name written on each row")
    ap.add_argument(
        "--exclude", nargs="*", default=[], help="earlier sets (files or folders, paths or s3://) to share nothing with"
    )
    ap.add_argument("--drop-overlap", action="store_true", help="leave overlapping rows out before the draw")
    return ap


def rank_requests_parser() -> argparse.ArgumentParser:
    """`rank-requests`: select real-task seeds before any model call. No key and no paid call."""
    ap = argparse.ArgumentParser(prog="question-generation rank-requests", description=rank_requests_parser.__doc__)
    ap.add_argument("--requests", type=Path, required=True, help="JSON Lines with id, query, tool and category")
    ap.add_argument("--out", type=Path, required=True, help="selected request rows, still private")
    ap.add_argument("--report", type=Path, required=True, help="private-safe report with scores and no request text")
    ap.add_argument("--limit", type=positive, default=80, help="maximum selected requests")
    ap.add_argument("--per-tool", type=positive, default=None, help="maximum selected requests per tool")
    ap.add_argument(
        "--profile",
        choices=request_selection.PROFILES,
        default="balanced",
        help="selection idea to test before paid generation",
    )
    ap.add_argument("--seed", type=int, default=41)
    return ap


def audit_labels_parser() -> argparse.ArgumentParser:
    """`audit-labels`: check offline labels before they train or evaluate routers. No key and no paid call."""
    ap = argparse.ArgumentParser(prog="question-generation audit-labels", description=audit_labels_parser.__doc__)
    ap.add_argument("--questions", type=Path, required=True, help="JSON Lines with frozen label_validation blocks")
    ap.add_argument("--report", type=Path, required=True, help="JSON audit report")
    ap.add_argument("--min-margin", type=float, default=0.02, help="minimum absolute quality margin for a clear label")
    return ap


SUBCOMMANDS = {
    "feeds": feeds_parser,
    "fit": fit_parser,
    "hard": hard_parser,
    "merge": merge_parser,
    "rank-requests": rank_requests_parser,
    "audit-labels": audit_labels_parser,
}


def command(argv: list[str]) -> argparse.Namespace:
    """The parsed command line, with `command` set to build or the subcommand."""
    if argv and argv[0] in SUBCOMMANDS:
        args = SUBCOMMANDS[argv[0]]().parse_args(argv[1:])
        args.command = argv[0]
        return args
    args = parser().parse_args(argv)
    args.command = "build"
    return args


def merge_settings(args: argparse.Namespace) -> tuple[int, int, str | None]:
    """(per tool, seed, split): the flags, else the recipe's merge, else an error."""
    step = recipes.get(args.recipe).merge if args.recipe else None
    per_tool = args.per_tool if args.per_tool is not None else step and step.per_tool
    if not per_tool:
        sys.exit("merge needs --per-tool, or a --recipe with a merge step")
    seed = args.seed if args.seed is not None else (step.seed if step else 0)
    split = args.split if args.split is not None else (step.split if step else None)
    return per_tool, seed, split


def require_keys() -> None:
    """Stop with a clear message when a model family's API key is missing."""
    missing = [key for key in API_KEYS.values() if not os.environ.get(key)]
    if missing:
        sys.exit(f"missing {', '.join(missing)}: set them in the environment or in a .env file in the current folder")


def run_fit(args: argparse.Namespace) -> None:
    """Estimate the run's Research rows and write the fit file."""
    if args.out is None and args.run.startswith(locations.SCHEME):
        sys.exit("fit --run s3://... needs --out (a local folder)")
    require_keys()
    spend = Spend()
    with locations.local(args.run) as folder:
        try:
            path = asyncio.run(fit.fit_run(LLM(spend, args.concurrency), folder, args.out or folder))
        except fit.NoResearchRows as ex:
            sys.exit(str(ex))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    kept = sum(r["research_fit"] for r in rows)
    failed = fit.failed(rows)
    failures = f"; {failed} estimates failed after {fit.ATTEMPTS} calls each and count as 0 pages" if failed else ""
    fits = f"{kept} of {len(rows)} Research questions need 3+ pages per both models"
    print(f"{path}: {fits}; ${spend.total():.2f}{failures}")


def run_hard(args: argparse.Namespace) -> None:
    """Try the run's questions and write the hard ones; exit 1 when some have no verdict yet."""
    require_keys()
    rows = hard.to_try(args.run)
    spend = Spend()

    async def go() -> list[hard.HardRow]:
        got = await fetch_pages(sorted({url for r in rows for url in urls_of_row(r)}))
        pages = with_feed_text(got.text, read_jsonl(args.run / "events.jsonl"))  # type: ignore[arg-type]
        return await hard.filter_run(
            Assistants(spend),
            LLM(spend, args.concurrency),
            args.run,
            args.out,
            pages,
            concurrency=args.concurrency,
            may_spend=lambda: spend.total() < args.max_usd,
        )

    try:
        verdicts = asyncio.run(go())
    except FileExistsError as ex:
        sys.exit(str(ex))
    reasons = Counter("hard" if v["hard"] else v["reason"] for v in verdicts)
    by_stage = {stage: round(usd, 2) for stage, usd in spend.usd.items()}
    print(f"{args.out}: {reasons['hard']} of {len(rows)} questions are hard; {dict(reasons)}")
    print(f"${spend.total():.2f}: {by_stage}")
    if left := len(rows) - len(verdicts) + reasons["error"]:
        sys.exit(f"{left} questions have no verdict yet: run the same command again")


def question_rows(stack: ExitStack, uri: str) -> list[Json]:
    """An earlier set's question rows; one without any stops the merge, named as it was given."""
    try:
        return overlap.read_set(stack.enter_context(locations.local(uri)))
    except overlap.NoQuestionRows as ex:
        sys.exit(f"{uri}: {ex}")


def run_merge(args: argparse.Namespace) -> None:
    """Draw the set and write it; exit 1 listing every overlapping id."""
    per_tool, seed, split = merge_settings(args)
    drop = args.drop_overlap or bool(args.recipe and recipes.get(args.recipe).overlap == "drop")
    with ExitStack() as stack:
        builds = []
        for uri in args.runs:
            folder = stack.enter_context(locations.local(uri))
            name = uri.rstrip("/").rsplit("/", 1)[-1] if uri.startswith(locations.SCHEME) else None
            builds.append(merge.load_build(folder, name))
        # A row with no id, text or page cannot be matched, so it is not counted as checked.
        earlier = [r for u in args.exclude for r in question_rows(stack, u) if overlap.keys(r)]
        try:
            rows = merge.merge(
                builds, args.out, per_tool=per_tool, seed=seed, exclude=earlier, split=split, drop_overlap=drop
            )
        except (merge.FitMissing, FileExistsError, overlap.NoQuestionRows) as ex:
            sys.exit(str(ex))
        except merge.OverlapFound as ex:
            print(ex, file=sys.stderr)
            sys.exit(1)
    print(f"{args.out / merge.QUESTIONS_FILE}: {len(rows)} questions; checked against {len(earlier)} earlier rows")


def run_feeds(args: argparse.Namespace) -> None:
    """Read the chosen feeds, or list them."""
    known = builds.every_feed()
    if args.list:
        for feed in known.values():
            print(f"{feed.category:20} {feed.name}{'  (needs SEC_USER_AGENT)' if feed.sec else ''}")
        return
    chosen = args.recipe_file.feeds if args.recipe_file else [known[name] for name in args.only or known]
    events, stats = ingest(args.out, chosen, args.per_feed, args.seed)
    for name, stat in stats.items():
        if not stat["available"]:
            print(f"  {name}: nothing ({stat['error'] or 'no event in its window'})")
    if not events:
        sys.exit(f"{args.out}: no feed gave an event")


def run_rank_requests(args: argparse.Namespace) -> None:
    """Score and select request seeds without keys or model calls."""
    try:
        rows = request_selection.load(args.requests)
    except request_selection.InvalidRequest as ex:
        sys.exit(str(ex))
    scored = [request_selection.score(row, args.profile) for row in rows]
    chosen = request_selection.choose(scored, limit=args.limit, per_tool=args.per_tool, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r.row) + "\n" for r in chosen))
    args.report.write_text(json.dumps(request_selection.report(scored, chosen, args.profile), indent=1))
    print(f"{args.out}: {len(chosen)} of {len(rows)} requests selected; no model calls")


def run_audit_labels(args: argparse.Namespace) -> None:
    """Write the label audit report and fail when labels are unsafe."""
    rows = label_audit.read_jsonl(args.questions)
    result = label_audit.audit(rows, min_margin=args.min_margin)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(label_audit.report(result), indent=1))
    status = "PASS" if result.passed else "FAIL"
    print(f"{args.report}: {status}; {result.rows} rows checked; no model calls")
    if not result.passed:
        sys.exit(1)


def run_build(args: argparse.Namespace) -> None:
    """A build or a re-selection."""
    if not args.v1_data:
        print("note: no --v1-data, so no V1 dedupe and no style exemplars", file=sys.stderr)
    if args.reselect:
        rep = reselect(args.reselect, args.out, args.v1_data)
        print(json.dumps(rep["totals"], indent=1), flush=True)
        return
    if not args.dry_run:
        require_keys()
    opts = Options(
        mode=args.mode,
        out=args.out,
        v1_data=args.v1_data,
        per_feed=args.per_feed,
        seed=args.seed,
        concurrency=args.concurrency,
        categories=args.categories,
        per_cat=args.per_cat,
        exclude_runs=args.exclude_runs,
        recipe=args.recipe_file,
        events=args.events,
        max_usd=args.max_usd,
        dry_run=args.dry_run,
    )
    try:
        rep = asyncio.run(run(opts))
    except NoEvents as ex:
        sys.exit(str(ex))
    if args.dry_run:
        print(json.dumps(rep, indent=1), flush=True)
    else:
        print(
            json.dumps(rep["totals"], indent=1), f"categories go: {rep['categories_go']}/{len(CATEGORIES)}", flush=True
        )


def main() -> None:
    """Parse the command line and run it."""
    load_dotenv(Path.cwd() / ".env")
    args = command(sys.argv[1:])
    {
        "build": run_build,
        "feeds": run_feeds,
        "fit": run_fit,
        "hard": run_hard,
        "merge": run_merge,
        "rank-requests": run_rank_requests,
        "audit-labels": run_audit_labels,
    }[args.command](args)
