"""A component can be changed on its own: the others use only the modules listed here (docs/components.md).

A new use of a component's inside fails, and so does a listed module nobody uses any more: a list grows only when a
module is meant to stay stable for others. Not checked: ``api`` and ``cli``, which put the components together.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import webench

PACKAGE = Path(webench.__file__).parent
ASSEMBLY = {"api", "cli"}
SHARED = {"dry_run", "runner", "storage", "store", "tools", "vendors"}
"""Packages every component builds on, like the single files beside them. Any other package is a component."""

INTERFACES = {
    "agent": {"arms", "loop", "prompt", "web", "wire"},
    "check": {"stats"},
    "report": {"board"},
    "router": {"candidate"},
    "scoring": {"policy", "protocol", "repeat", "run", "store", "used"},
    "validation": {"config", "manifest", "process", "records"},
}
SHARED_CODE_USES = {
    ("errors", "scoring.run"),
    ("models", "agent.arms"),
    ("release", "check.thresholds"),
    ("release", "cli.paths"),
    ("release", "validation.thresholds"),
}
"""Shared code that uses a component, which ties every component to that one. To be removed, never added to."""


def imported(tree: ast.Module, package: Path) -> Iterator[str]:
    """The modules of ``package`` a file imports, as ``component.module``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            folder = package.parent.joinpath(*node.module.split("."))
            names = [
                f"{node.module}.{alias.name}" if (folder / f"{alias.name}.py").exists() else node.module
                for alias in node.names
            ]
        else:
            continue
        for name in names:
            root, _, module = name.partition(".")
            if root == package.name and module:
                yield ".".join(module.split(".")[:2])


def crossings(package: Path) -> set[tuple[str, str]]:
    """Each use of a component from outside it: who uses it (a component or a shared file), and which module."""
    components = {path.parent.name for path in package.glob("*/__init__.py")} - SHARED - ASSEMBLY
    return {
        (user, module)
        for path in package.rglob("*.py")
        if (user := path.relative_to(package).parts[0].removesuffix(".py")) not in ASSEMBLY
        for module in imported(ast.parse(path.read_text()), package)
        if (used := module.split(".")[0]) != user and used in components | ASSEMBLY
    }


def is_component(user: str) -> bool:
    return (PACKAGE / user).is_dir() and user not in SHARED


def test_a_component_is_used_only_through_its_listed_modules() -> None:
    used = {module for user, module in crossings(PACKAGE) if is_component(user)}

    assert used == {f"{name}.{module}" for name, modules in INTERFACES.items() for module in modules}


def test_shared_code_uses_no_component_beyond_the_listed_lines() -> None:
    assert {(user, module) for user, module in crossings(PACKAGE) if not is_component(user)} == SHARED_CODE_USES


def test_every_way_of_importing_a_components_inside_is_seen(tmp_path: Path) -> None:
    package = tmp_path / "webench"
    for name in ("judge", "routing", "store", "cli"):
        (package / name).mkdir(parents=True)
        (package / name / "__init__.py").touch()
    for name in ("claims", "inside", "prompt"):
        (package / "judge" / f"{name}.py").touch()
    (package / "routing" / "train.py").write_text(
        "import webench.judge.claims\n"
        "from webench.judge import inside\n"
        "from webench.routing import train\n"
        "from webench.store import files\n"
        "def later():\n    from webench.judge.prompt import TEXT\n"
    )
    (package / "cli" / "commands.py").write_text("from webench.judge import inside\n")
    (package / "models.py").write_text("from webench.cli.paths import repo_root\n")

    assert crossings(package) == {
        ("routing", "judge.claims"),
        ("routing", "judge.inside"),
        ("routing", "judge.prompt"),
        ("models", "cli.paths"),
    }
