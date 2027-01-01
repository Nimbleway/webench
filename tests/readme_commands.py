"""The main README's sections, and the ``webench`` commands its quick start shows."""

import re
import shlex
from pathlib import Path

from webench.cli.__main__ import join_lists
from webench.cli.settings import Webench

ROOT = Path(__file__).resolve().parents[1]
SH_BLOCK = re.compile(r"^```sh\n(.*?)^```", re.M | re.S)
WEBENCH = "uv run webench "


def section(text: str, heading: str) -> str:
    """The Markdown under ``heading``, subsections included. A ``#`` line inside a code block is no heading."""
    level = len(heading.split()[0])
    found: list[str] = []
    inside = fenced = False
    for line in text.splitlines(keepends=True):
        fenced ^= line.startswith("```")
        marks = None if fenced else re.match(r"(#+) ", line)
        if marks and len(marks[1]) <= level:
            inside = line.strip() == heading
        if inside:
            found.append(line)
    assert found, f"README.md has no section headed {heading!r}"
    return "".join(found)


def quick_start() -> str:
    return section((ROOT / "README.md").read_text(), "## Quick start")


def quick_start_commands() -> list[Webench]:
    """Each ``uv run webench`` line of the quick start's ``sh`` blocks, as the CLI parses it."""
    lines = [line for block in SH_BLOCK.findall(quick_start()) for line in block.splitlines()]
    return [
        Webench(_cli_parse_args=join_lists(shlex.split(line.removeprefix(WEBENCH), comments=True)))
        for line in lines
        if line.startswith(WEBENCH)
    ]
