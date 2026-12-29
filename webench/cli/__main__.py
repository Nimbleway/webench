"""webench: run and judge the WebBench benchmark. ``python -m webench.cli`` or the ``webench`` script."""

import sys
from pathlib import Path
from typing import get_args, get_origin

from pydantic import BaseModel, ValidationError
from pydantic_settings import get_subcommand

from webench.cli import commands, env
from webench.cli.paths import NotInRepoError, repo_root
from webench.cli.settings import (
    AgentRun,
    Board,
    ClosedBook,
    Judge,
    Pairwise,
    PlanProviders,
    PlantedErrors,
    ReleaseBenchmark,
    ReleaseRun,
    RouterE2E,
    RouterEval,
    Run,
    Validate,
    Webench,
)

# Per command, the options that take a list, e.g. ``--vendor-configs``, ``--labels``, ``--models``,
# ``--exclude-evidence``, ``--kinds``.
LIST_FLAGS: dict[type[BaseModel], set[str]] = {
    command: {
        "--" + name.replace("_", "-")
        for name, field in command.model_fields.items()
        if list in {get_origin(kind) for kind in (field.annotation, *get_args(field.annotation))}
    }
    for command in (
        Run,
        Board,
        Judge,
        PlanProviders,
        RouterEval,
        RouterE2E,
        Validate,
        ReleaseRun,
        Pairwise,
        ClosedBook,
        PlantedErrors,
        AgentRun,
        ReleaseBenchmark,
    )
}


def command_model(argv: list[str]) -> type[BaseModel]:
    """The settings model of the command ``argv`` starts with, e.g. ``release benchmark`` -> ``ReleaseBenchmark``."""
    model: type[BaseModel] = Webench
    for word in argv:
        subcommands = {
            field.alias or name.replace("_", "-"): kind
            for name, field in model.model_fields.items()
            for kind in get_args(field.annotation)
            if isinstance(kind, type) and issubclass(kind, BaseModel)
        }
        if word not in subcommands:
            break
        model = subcommands[word]
    return model


def join_lists(argv: list[str]) -> list[str]:
    """``--labels a b`` -> ``--labels a,b``: the parser takes a list as one comma-joined value."""
    list_flags = LIST_FLAGS.get(command_model(argv), set())
    out: list[str] = []
    i = 0
    while i < len(argv):
        out.append(argv[i])
        if argv[i] in list_flags:
            values = []
            while i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                values.append(argv[i])
            if values:
                out.append(",".join(values))
        i += 1
    return out


def run(argv: list[str], root: Path | None = None) -> int:
    """Parse ``argv`` (and WEBENCH_* variables), run the command, and return its exit code."""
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
    return commands.dispatch(sub, root, env.run_env(root))


def main() -> None:
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()
