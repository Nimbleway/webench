"""webench: run and judge the WebBench benchmark. ``python -m webench.cli`` or the ``webench`` script."""

import sys
from itertools import pairwise
from pathlib import Path
from typing import get_args, get_origin
from urllib.parse import quote

from pydantic import BaseModel, ValidationError
from pydantic_settings import CliPositionalArg, get_subcommand

from webench.api import export_env
from webench.cli import commands, env
from webench.cli.paths import NotInRepoError, repo_root
from webench.cli.settings import Check, SiteExport, Webench

# Their list option is given once per value (``--run a --run b``), as their help says.
ONE_VALUE_PER_FLAG = (Check, SiteExport)
# Lists of names, in which a comma is part of the name. ``settings`` decodes what ``join_lists`` encodes.
SUBJECT_FLAGS = ("--subject", "--tests")

_, POSITIONAL = get_args(CliPositionalArg)  # what pydantic-settings leaves in a positional field's metadata


def subcommands(model: type[BaseModel]) -> dict[str, type[BaseModel]]:
    """The names the CLI accepts after ``model``'s own, each with its settings model; empty for a command."""
    return {
        field.alias or name.replace("_", "-"): kind
        for name, field in model.model_fields.items()
        for kind in get_args(field.annotation)
        if isinstance(kind, type) and issubclass(kind, BaseModel)
    }


def command_model(argv: list[str]) -> type[BaseModel]:
    """The settings model of the command ``argv`` starts with, e.g. ``release benchmark`` -> ``ReleaseBenchmark``."""
    model: type[BaseModel] = Webench
    for word in argv:
        names = subcommands(model)
        if word not in names:
            break
        model = names[word]
    return model


def missing_options(loc: list[str]) -> list[str]:
    """One line per required option missing at ``loc``: a command's words, then the option unless all are missing."""
    model = command_model(loc)
    if command_model(loc[:-1]) is model:
        words, options = loc[:-1], loc[-1:]
    else:  # pydantic-settings reports a bare `check` as missing whole: its name also ends `judge_check`
        words = loc
        options = [name.replace("_", "-") for name, field in model.model_fields.items() if field.is_required()]
    positionals = {name for name, field in model.model_fields.items() if POSITIONAL in field.metadata}
    command = " ".join(words)
    return [
        f"{command} needs {option.upper() if option in positionals else f'--{option}'}; see `webench {command} --help`"
        for option in options
    ]


def missing_subcommand(settings: Webench) -> str | None:
    """The error for a group typed without one of its subcommands; None when a command was given."""
    path = ["webench"]
    model: BaseModel = settings
    while names := subcommands(type(model)):
        chosen = get_subcommand(model, is_required=False)
        if not isinstance(chosen, BaseModel):
            command = " ".join(path)
            return f"{command} needs a subcommand: {', '.join(names)}; see `{command} --help`"
        path += [name for name, kind in names.items() if kind is type(chosen)]
        model = chosen
    return None


def list_flags(command: type[BaseModel]) -> set[str]:
    """``command``'s options that take several values after one flag, e.g. ``--labels a b``."""
    if command in ONE_VALUE_PER_FLAG:
        return set()
    return {
        "--" + name.replace("_", "-")
        for name, field in command.model_fields.items()
        if list in {get_origin(kind) for kind in (field.annotation, *get_args(field.annotation))}
    }


def join_lists(argv: list[str]) -> list[str]:
    """``--labels a b`` -> ``--labels a,b``: the parser takes a list as one comma-joined value, so a comma inside a
    subject is percent-encoded."""
    is_questions = argv[:1] == ["questions"]
    if is_questions:
        subject_values = tuple(f"{flag}=" for flag in SUBJECT_FLAGS)
        argv = [part for word in argv for part in (word.split("=", 1) if word.startswith(subject_values) else [word])]
    flags = list_flags(command_model(argv))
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


def error_lines(exc: ValidationError) -> list[str]:
    """What to print for each rejected or missing option."""
    lines: list[str] = []
    for error in exc.errors():
        loc = [str(part).replace("_", "-") for part in error["loc"]]
        lines += missing_options(loc) if error["type"] == "missing" else [f"{'.'.join(loc)}: {error['msg']}"]
    return lines


def run(argv: list[str], root: Path | None = None) -> int:
    """Parse ``argv`` (and WEBENCH_* variables), run the command, and return its exit code."""
    # The parser reads an empty value as a flag left out: ``--split "$UNSET"`` would record every split.
    if argv[:1] == ["questions"] and (flag := _empty_flag(argv)):
        print(f"webench: an empty value after {flag} names nothing; give one, or leave the flag out", file=sys.stderr)
        return 2
    try:
        settings = Webench(_cli_parse_args=join_lists(argv))
    except ValidationError as exc:
        for line in error_lines(exc):
            print(f"webench: {line}", file=sys.stderr)
        return 2
    if message := missing_subcommand(settings):
        print(message, file=sys.stderr)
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
