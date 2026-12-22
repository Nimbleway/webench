"""A validation folder: ``validation.json`` and ``prompts.jsonl``. Its responses, verdicts and evidence are the same
files as a run folder's."""

from collections.abc import Sequence
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import Literal

from webench import hashing
from webench.agent import prompt as agent_prompt
from webench.datasets import Suite
from webench.errors import NotARunFolder, RunHashChanged
from webench.models import AgentConfig, Prompt, Record, SuiteFile
from webench.ports import Clock
from webench.store import (
    RUN_OWNER,
    FileLock,
    RunFolder,
    atomic_write,
    prompts_bytes,
    read_json_record,
    read_jsonl,
    write_prompts,
)
from webench.store.files import why_not_creatable


class ValidationManifest(Record):
    """``validation.json``: what a validation was set up with."""

    schema_version: Literal[1] = 1
    run_hash: str
    suite: str
    files: list[SuiteFile]
    ids_file: SuiteFile | None = None
    agent_configs: dict[str, AgentConfig]  # keyed by agent config hash
    requirements: list[str]  # the pinned packages of every worker environment, beside its WebRouter build
    versions: dict[str, str]
    created_at: datetime


def _check_run_hash(folder: RunFolder, manifest: ValidationManifest, run_hash: str) -> None:
    if manifest.run_hash != run_hash:
        raise RunHashChanged(
            f"{folder.validation} has run_hash {manifest.run_hash}, but its suite, the agent's prompt and loop, and "
            f"the worker requirements now give {run_hash}: start a new run instead of resuming this one"
        )


# What the first two writes of a run, or macOS, may leave behind. Nobody's data: never uploaded.
_LEFTOVERS = (".prompts.jsonl.*.tmp", ".validation.json.*.tmp", ".DS_Store")


def is_leftover(name: str) -> bool:
    return any(fnmatch(name, pattern) for pattern in _LEFTOVERS)


def _holds_others_files(folder: RunFolder, prompts: Sequence[Prompt]) -> bool:
    """Whether a folder without ``validation.json`` holds more than an interrupted first run of these ``prompts``
    leaves: its locks, and a ``prompts.jsonl`` that is empty or holds them."""
    names = {entry.name for entry in folder.root.iterdir() if not is_leftover(entry.name)}
    if names - {"prompts.jsonl", "locks"}:
        return True
    if "prompts.jsonl" not in names or not folder.prompts.stat().st_size:
        return names == {"prompts.jsonl"}
    return folder.prompts.read_bytes() != prompts_bytes(prompts)


def check_validation_folder(folder: RunFolder, run_hash: str, prompts: Sequence[Prompt], *, named: bool) -> None:
    """Refuse, before anything is asked, the folder ``open_validation`` would refuse: a path no folder can be made
    at, or a validation folder set up for other inputs (RunHashChanged). Refuse too a ``webench agent`` run's folder,
    one that records only some of the suite's ``prompts`` (its report would skip the others' paid answers), and one
    ``--out`` names (``named``) that holds other files and no ``validation.json``.
    """
    if (reason := why_not_creatable(folder.root)) is not None:
        raise NotARunFolder(f"{reason}: give a new or empty folder")
    if folder.validation.is_file():
        manifest = read_validation(folder)
        _check_run_hash(folder, manifest, run_hash)
        if any(config.side is None for config in manifest.agent_configs.values()):
            raise NotARunFolder(f"{folder.root} is a webench agent run's folder: give a new or empty folder")
        recorded = {prompt.id for prompt in read_jsonl(folder.prompts, Prompt)}
        if missing := sum(prompt.id not in recorded for prompt in prompts):
            raise NotARunFolder(
                f"{folder.prompts} lacks {missing} of the suite's {len(prompts)} questions: give a new or empty folder"
            )
    elif named and folder.root.is_dir() and _holds_others_files(folder, prompts):
        raise NotARunFolder(f"--out {folder.root} holds files but no validation.json: give a new or empty folder")


def read_validation(folder: RunFolder) -> ValidationManifest:
    """The folder's ``validation.json``; NotARunFolder when there is none."""
    if (manifest := read_json_record(folder.validation, ValidationManifest)) is None:
        raise NotARunFolder(f"{folder.validation} doesn't exist: {folder.root} isn't a validation folder")
    return manifest


def _write(folder: RunFolder, manifest: ValidationManifest, clock: Clock) -> None:
    with FileLock(folder.validation, owner=RUN_OWNER, clock=clock):
        atomic_write(folder.validation, manifest.model_dump_json(indent=2).encode("utf-8") + b"\n")


def open_validation(
    path: Path,
    suite: Suite,
    *,
    prompts: Sequence[Prompt],
    configs: Sequence[AgentConfig],
    requirements: Sequence[str],
    versions: dict[str, str],
    clock: Clock,
    prompt_sha256: str | None = None,
    loop: str = agent_prompt.LOOP_VERSION,
) -> RunFolder:
    """The validation folder at ``path``: created with ``validation.json`` and ``prompts.jsonl`` when it has none,
    else checked, and given the agent configs it doesn't have yet. ``prompt_sha256`` and ``loop`` are the agent's
    prompt and loop, by default the API loop's.

    Raises RunHashChanged when the folder was set up with other questions, another agent prompt or loop, or other
    worker requirements: resuming it would mix answers that can't be compared.
    """
    prompt = agent_prompt.prompt_sha256() if prompt_sha256 is None else prompt_sha256
    run_hash = hashing.validation_run_hash(suite, prompt, loop, requirements)
    entries = {hashing.agent_config_hash(config): config for config in configs}
    folder = RunFolder(path)
    if not folder.validation.exists():
        write_prompts(folder, prompts, clock)
        manifest = ValidationManifest(
            run_hash=run_hash,
            suite=suite.name,
            files=[SuiteFile(path=file.path, sha256=file.sha256) for file in suite.files],
            ids_file=suite.ids_file,
            agent_configs=entries,
            requirements=list(requirements),
            versions=versions,
            created_at=clock.now(),
        )
        _write(folder, manifest, clock)
        return folder
    manifest = read_validation(folder)
    _check_run_hash(folder, manifest, run_hash)
    if added := {
        config_hash: config for config_hash, config in entries.items() if config_hash not in manifest.agent_configs
    }:
        _write(folder, manifest.model_copy(update={"agent_configs": {**manifest.agent_configs, **added}}), clock)
    return folder
