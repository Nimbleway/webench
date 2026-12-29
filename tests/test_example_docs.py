"""The example dataset's docs: its README's field table, and the main README's quick start and copy steps, as run."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

from pydantic import ValidationError
from pydantic_settings import SettingsError

from webench.cli.settings import Webench
from webench.datasets import load_prompts, load_suite
from webench.models import Prompt

ROOT = Path(__file__).resolve().parents[1]
DATA_SETS = ROOT / "data_sets"
QUICK_START = "## Quick start"
OWN_DATA = "### Use your own data"
REQUIRED = {"id", "tool", "query", "split"}
SOURCE_COLUMNS = {"canary"}  # SealQA's own column, kept in its rows; not a Prompt field
SH_BLOCK = re.compile(r"^```sh\n(.*?)^```", re.M | re.S)
PLACEHOLDER = re.compile(r"<[^<>\n]+>")
OPERATORS = {"&&", "||", ";", "|", "&"}
DEAD_PROXY = "http://127.0.0.1:9"


def _fields() -> dict[str, str]:
    """Each Prompt field by its data-file name: ``required`` or ``optional``."""
    return {
        info.alias or name: "required" if info.is_required() else "optional"
        for name, info in Prompt.model_fields.items()
    }


def _section(text: str, heading: str) -> str:
    """The Markdown under ``heading``, subsections included. A ``#`` line inside a code block is no heading."""
    level = len(heading.split()[0])
    found: list[str] = []
    inside = fenced = False
    for line in text.splitlines(keepends=True):
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and (marks := re.match(r"(#+) ", line)):
            if line.strip() == heading:
                inside = True
            elif len(marks[1]) <= level:
                inside = False
        if inside:
            found.append(line)
    assert found, f"README.md has no section headed {heading!r}"
    return "".join(found)


def _logical_lines(block: str) -> list[str]:
    return block.replace("\\\n", " ").splitlines()


def _webench_commands(markdown: str) -> list[list[str]]:
    """The arguments of every ``uv run webench`` command in the ``sh`` blocks."""
    commands: list[list[str]] = []
    for block in SH_BLOCK.findall(markdown):
        for line in _logical_lines(block):
            if "uv run webench" not in line:
                continue
            command: list[str] = []
            for token in [*shlex.split(PLACEHOLDER.sub("placeholder", line), comments=True), ";"]:
                if token not in OPERATORS:
                    command.append(token)
                    continue
                if command[:3] == ["uv", "run", "webench"]:
                    commands.append(command[3:])
                command = []
    return commands


def _suite_of(command: list[str]) -> str | None:
    for token, following in zip(command, [*command[1:], ""], strict=True):
        if token == "--suite":
            return following
        if token.startswith("--suite="):
            return token.removeprefix("--suite=")
    return None


def _files_outside_the_copy(data_sets: Path) -> dict[str, bytes]:
    files = {path.relative_to(data_sets).as_posix(): path for path in data_sets.rglob("*") if path.is_file()}
    return {
        name: path.read_bytes()
        for name, path in files.items()
        if not name.startswith("mydata/") and name != "suites/mydata.toml"
    }


def _without_checked_webench_lines(block: str) -> str:
    """``block`` less its ``uv run`` lines, each of which must be free: a listing or a dry run."""
    kept: list[str] = []
    for line in _logical_lines(block):
        if not line.strip().startswith("uv run "):
            kept.append(line)
            continue
        tokens = shlex.split(line, comments=True)
        free = tokens == ["uv", "run", "webench", "datasets"] or (
            tokens[:3] == ["uv", "run", "webench"] and "--dry-run" in tokens
        )
        assert free and not OPERATORS & set(tokens), f"the copy steps run more than a listing or a dry run: {line}"
    script = "\n".join(kept) + "\n"
    hidden = {"uv", "uvx", "webench"} & set(shlex.split(script, comments=True))
    assert not hidden, f"the copy steps call {sorted(hidden)} outside a plain `uv run webench` line"
    return script


def _replace_questions(manifest: Path, row: dict[str, str]) -> None:
    """What the user does to one copied manifest: their own rows in its question file, and its new sha256 pin."""
    questions = manifest.parent / tomllib.loads(manifest.read_text())["source"]
    assert questions.is_file(), f"{manifest.name} names {questions.name}, which wasn't copied"
    body = (json.dumps(row) + "\n").encode()
    questions.write_bytes(body)
    pin = f'sha256 = "{hashlib.sha256(body).hexdigest()}"'
    text, pins = re.subn(r'^sha256 = "[0-9a-f]{64}"', pin, manifest.read_text(), flags=re.M)
    assert pins == 1, f"{manifest.name} has {pins} sha256 pins to update"
    manifest.write_text(text)


def test_example_rows_between_them_use_every_prompt_field_by_its_data_file_name() -> None:
    files = load_suite("example", data_sets=DATA_SETS).files
    rows = [json.loads(line) for file in files for line in (DATA_SETS / file.path).read_bytes().splitlines()]
    assert rows, "the example has no rows"
    used = {column for row in rows for column, value in row.items() if value not in (None, "", {}, [])}
    fields = set(_fields())
    assert fields - used == set(), "Prompt fields no example row uses"
    assert used - fields - SOURCE_COLUMNS == set(), "example columns that are no Prompt field"


def test_example_readme_marks_each_prompt_field_required_or_optional_and_nothing_else() -> None:
    fields = _fields()
    assert {name for name, need in fields.items() if need == "required"} == REQUIRED
    readme = DATA_SETS / "example" / "README.md"
    assert readme.is_file(), "data_sets/example/README.md doesn't exist"
    lines = [line.strip() for line in readme.read_text().splitlines()]
    rows = [[cell.strip() for cell in line.split("|")[1:]] for line in lines if line.startswith("|")]
    marked = [(row[0], row[1]) for row in rows if len(row) > 1 and row[1] in ("required", "optional")]
    assert sorted(marked) == sorted((f"`{name}`", need) for name, need in fields.items())


def test_quick_start_commands_parse_and_run_repo_suites_starting_with_a_dry_run_of_example() -> None:
    section = _section((ROOT / "README.md").read_text(), QUICK_START)
    commands = _webench_commands(section)
    assert commands, "the quick start has no `uv run webench` command in an sh block"
    for command in commands:
        try:
            Webench(_cli_parse_args=command)
        except (ValidationError, SettingsError, SystemExit) as error:
            raise AssertionError(f"webench {shlex.join(command)}: doesn't parse: {error}") from error

    with_suite = [(suite, command) for command in commands if (suite := _suite_of(command)) is not None]
    assert with_suite, "no quick start command names a --suite"
    first_suite, first_command = with_suite[0]
    assert first_suite == "example", f"the first suite the quick start runs is {first_suite!r}"
    assert "--dry-run" in first_command, "the quick start's first run of `example` isn't a --dry-run"

    before_the_copy = _webench_commands(section.partition(f"\n{OWN_DATA}\n")[0])
    for suite, command in with_suite:
        if suite == "mydata" and command not in before_the_copy:
            continue
        assert (DATA_SETS / "suites" / f"{suite}.toml").is_file(), f"the repo has no suite {suite!r}"
        assert load_prompts(load_suite(suite, data_sets=DATA_SETS), data_sets=DATA_SETS), f"{suite} has no rows"


def test_a_copy_made_by_the_readme_steps_runs_the_users_rows_under_the_users_name(tmp_path: Path) -> None:
    quick_start = _section((ROOT / "README.md").read_text(), QUICK_START)
    blocks = SH_BLOCK.findall(_section(quick_start, OWN_DATA))
    assert blocks, f"{OWN_DATA!r} has no sh block"
    script = _without_checked_webench_lines(blocks[0])
    data_sets = tmp_path / "data_sets"
    shutil.copytree(DATA_SETS, data_sets)
    before = _files_outside_the_copy(data_sets)
    example_ids = [
        prompt.id for prompt in load_prompts(load_suite("example", data_sets=data_sets), data_sets=data_sets)
    ]

    offline = {"http_proxy": DEAD_PROXY, "https_proxy": DEAD_PROXY, "all_proxy": DEAD_PROXY}
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), **offline}
    subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, timeout=30, check=True)

    assert (data_sets / "suites" / "mydata.toml").is_file(), "the steps made no data_sets/suites/mydata.toml"
    copied = load_prompts(load_suite("mydata", data_sets=data_sets), data_sets=data_sets)
    assert [prompt.id for prompt in copied] == example_ids

    manifests = {tomllib.loads(path.read_text())["tools"][0]: path for path in (data_sets / "mydata").glob("*.toml")}
    assert sorted(manifests) == ["research", "search"], "data_sets/mydata/ lacks a copy of the example's manifests"
    for id_, tool in (("mine-1", "search"), ("mine-2", "research")):
        _replace_questions(manifests[tool], {"id": id_, "tool": tool, "query": f"my question {id_}", "split": "test"})

    mine = load_suite("mydata", data_sets=data_sets)
    assert mine.name == "mydata"
    assert [prompt.id for prompt in load_prompts(mine, data_sets=data_sets)] == ["mine-1", "mine-2"]
    assert _files_outside_the_copy(data_sets) == before, "the steps or the user's edits changed files outside the copy"
