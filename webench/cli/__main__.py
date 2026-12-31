"""webench: run and judge the WebBench benchmark. ``python -m webench.cli`` or the ``webench`` script."""

import sys
from itertools import pairwise
from pathlib import Path
from typing import get_args, get_origin
from urllib.parse import quote

from pydantic import BaseModel, ValidationError
from pydantic_settings import get_subcommand

from webench.api import export_env
from webench.cli import commands, env
from webench.cli.paths import NotInRepoError, repo_root
from webench.cli.settings import (
    Board,
    ClosedBook,
    Judge,
    Pairwise,
    PlanProviders,
    PlantedErrors,
    QuestionsCheck,
    QuestionsReady,
    QuestionsRecord,
    ReleaseRun,
    RouterE2E,
    RouterEval,
    Run,
    Validate,
    Webench,
)


def _list_flags(*commands: type[BaseModel]) -> frozenset[str]:
    return frozenset(
        "--" + name.replace("_", "-")
        for command in commands
        for name, field in command.model_fields.items()
        if list in {get_origin(kind) for kind in (field.annotation, *get_args(field.annotation))}
    )


# The options that take a list, e.g. ``--vendor-configs``, ``--labels``, ``--models``, ``--exclude-evidence``,
# ``--kinds``.
LIST_FLAGS = _list_flags(
    Run, Board, Judge, PlanProviders, RouterEval, RouterE2E, Validate, ReleaseRun, Pairwise, ClosedBook, PlantedErrors
)
# Apart, because ``--ids`` takes one value elsewhere, and ``webench run --ids x.csv search`` has its tool after it.
QUESTIONS_LIST_FLAGS = _list_flags(QuestionsRecord, QuestionsCheck, QuestionsReady)
# Lists of names, in which a comma is part of the name. ``settings`` decodes what ``join_lists`` encodes.
SUBJECT_FLAGS = ("--subject", "--tests")


def join_lists(argv: list[str]) -> list[str]:
    """``--labels a b`` -> ``--labels a,b``: the parser takes a list as one comma-joined value, so a comma inside a
    subject is percent-encoded."""
    is_questions = argv[:1] == ["questions"]
    flags = QUESTIONS_LIST_FLAGS if is_questions else LIST_FLAGS
    if is_questions:
        subject_values = tuple(f"{flag}=" for flag in SUBJECT_FLAGS)
        argv = [part for word in argv for part in (word.split("=", 1) if word.startswith(subject_values) else [word])]
    out: list[str] = []
    i = 0
    while i < len(argv):
        out.append(argv[i])
        if (flag := argv[i]) in flags:
            values = []
            while i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                values.append(argv[i])
            if values:
                encoded = is_questions and flag in SUBJECT_FLAGS
                out.append(",".join(quote(value, safe="") if encoded else value for value in values))
        i += 1
    return out


def _empty_flag(argv: list[str]) -> str | None:
    """The first word with an empty value after it, or ``--flag=`` with none."""
    if bare := next((word for word in argv if word.startswith("--") and word.endswith("=")), None):
        return bare.removesuffix("=")
    return next((before for before, value in pairwise(argv) if not value), None)


def run(argv: list[str], root: Path | None = None) -> int:
    """Parse ``argv`` (and WEBENCH_* variables), run the command, and return its exit code."""
    # The parser reads an empty value as a flag left out: ``--split "$UNSET"`` would record every split.
    if argv[:1] == ["questions"] and (flag := _empty_flag(argv)):
        print(f"webench: an empty value after {flag} names nothing; give one, or leave the flag out", file=sys.stderr)
        return 2
    try:
        settings = Webench(_cli_parse_args=join_lists(argv))
    except ValidationError as exc:
        for error in exc.errors():
            field = ".".join(str(part).replace("_", "-") for part in error["loc"])
            print(f"webench: {field}: {error['msg']}", file=sys.stderr)
        return 2
    sub = get_subcommand(settings, is_required=True)
    try:
        root = root or repo_root()
    except NotInRepoError as e:
        print(f"webench: {e}", file=sys.stderr)
        return 2
    run_env = env.run_env(root)
    export_env(run_env)
    return commands.dispatch(sub, root, run_env)


def main() -> None:
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
