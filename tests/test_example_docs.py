"""The example dataset's docs: its README's field table, and the main README's quick start and copy steps, as run."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

from tests.readme_commands import ROOT, SH_BLOCK, quick_start, quick_start_commands, section
from webench.datasets import load_prompts, load_suite
from webench.models import Prompt

DATA_SETS = ROOT / "data_sets"
OWN_DATA = "### Use your own data"
REQUIRED = {"id", "tool", "query", "split"}
SOURCE_COLUMNS = {"canary"}  # SealQA's own column, kept in its rows; not a Prompt field
DEAD_PROXY = "http://127.0.0.1:9"


def _fields() -> dict[str, str]:
    """Each Prompt field by its data-file name: ``required`` or ``optional``."""
    return {
        info.alias or name: "required" if info.is_required() else "optional"
        for name, info in Prompt.model_fields.items()
    }


def _files_outside_the_copy(data_sets: Path) -> dict[str, bytes]:
    files = {path.relative_to(data_sets).as_posix(): path for path in data_sets.rglob("*") if path.is_file()}
    return {
        name: path.read_bytes()
        for name, path in files.items()
        if not name.startswith("mydata/") and name != "suites/mydata.toml"
    }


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
    commands = [command.run for _, command in quick_start_commands() if command.run]
    runs = [(run.suite, run.dry_run) for run in commands if run.suite]
    assert runs, "no quick start command runs a --suite"
    assert runs[0] == ("example", True), "the first suite the quick start runs isn't a --dry-run of `example`"
    for suite, _ in runs:
        assert load_prompts(load_suite(suite, data_sets=DATA_SETS), data_sets=DATA_SETS), f"{suite} has no rows"


def test_a_copy_made_by_the_readme_steps_runs_the_users_rows_under_the_users_name(tmp_path: Path) -> None:
    blocks = SH_BLOCK.findall(section(quick_start(), OWN_DATA))
    assert blocks, f"{OWN_DATA!r} has no sh block"
    data_sets = tmp_path / "data_sets"
    # A developer who followed the steps has a `mydata` of their own.
    shutil.copytree(DATA_SETS, data_sets, ignore=shutil.ignore_patterns("mydata", "mydata.toml"))
    before = _files_outside_the_copy(data_sets)
    example_ids = [
        prompt.id for prompt in load_prompts(load_suite("example", data_sets=data_sets), data_sets=data_sets)
    ]

    offline = {"http_proxy": DEAD_PROXY, "https_proxy": DEAD_PROXY, "all_proxy": DEAD_PROXY}
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), **offline}
    subprocess.run(["bash", "-c", blocks[0]], cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, timeout=30, check=True)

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
