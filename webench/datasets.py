"""Suites: named sets of pinned prompt files spanning several manifests."""

import csv
import json
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, get_args

from pydantic import Field, ValidationError

from webench import models
from webench.errors import (
    DuplicatePrompt,
    EmptySuite,
    IdsFileNotUtf8,
    IdsFileWithoutIdColumn,
    InvalidLabels,
    InvalidManifest,
    InvalidPairTools,
    InvalidPrompt,
    InvalidTierHint,
    MissingSuiteFile,
    PromptWithoutSplit,
    SuiteNotFound,
    UnknownLabel,
    UnreadableSuite,
)
from webench.field_errors import invalid_fields
from webench.hashing import file_sha256, pinned_file
from webench.models import Prompt, Record, Split, Tool, Vertical
from webench.rules import select_prompts
from webench.storage.dataset import MANIFEST, fetch_dataset
from webench.storage.locations import S3Location, parse_location
from webench.storage.objects import ObjectStore

DATA_SETS = Path(__file__).resolve().parents[1] / "data_sets"
DATASET_CACHE = Path.home() / ".cache" / "webench" / "datasets"
"""Where a ``--suite`` that is an ``s3://`` dataset is downloaded to when a command has no ``--cache`` of its own."""


class PromptFile(models.SuiteFile):
    tools: list[Tool]


class Suite(Record):
    name: str
    path: str | None = None  # its TOML, relative to data_sets/ when it's in there (run.json's suite_path)
    files: list[PromptFile]
    ids_file: models.SuiteFile | None = None
    # a dataset suite's folder, where ``files`` are read from instead of ``data_sets/``; never written to run.json
    root: Path | None = Field(default=None, exclude=True)
    dataset_manifest_sha256: str | None = None  # the dataset's manifest.toml, which a resume must still find
    # label -> prompt ids, from the suite's labels file; not pinned, so retagging changes no run folder
    labels: dict[str, frozenset[str]] = Field(default_factory=dict)
    # tier -> the vendor config names that stand for it, from the suite's [tier_hint] table (``run --tier-hint``)
    tier_hint: dict[str, frozenset[str]] = Field(default_factory=dict)
    # tool -> the one vendor config every question is asked of, from the suite's [pair_tools] (``router e2e``)
    pair_tools: dict[str, str] = Field(default_factory=dict)


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise UnreadableSuite(f"{path}: {error}; fix the TOML") from error


def _suite_path(name_or_path: str, data_sets: Path) -> Path:
    path = Path(name_or_path)
    if (
        path.is_dir()
        and not (path / MANIFEST).is_file()
        and not (data_sets / "suites" / f"{name_or_path}.toml").is_file()
    ):
        raise UnreadableSuite(
            f"{path}: a dataset folder needs a {MANIFEST}; add one, or name a suite in data_sets/suites/"
        )
    if path.suffix != ".toml" and not path.is_file():
        path = data_sets / "suites" / f"{name_or_path}.toml"
    if not path.exists():
        raise SuiteNotFound(
            f"{path}: the suite doesn't exist; restore it, or use one that `webench datasets` lists or a dataset folder"
        )
    return path


def _checked(data_sets: Path, file: PromptFile) -> bytes:
    """The suite file's bytes, once its sha256 matches its manifest's."""
    path = data_sets / file.path
    if not path.is_file():
        raise MissingSuiteFile(f"{path}: the suite's file doesn't exist; restore it or fix its manifest")
    return pinned_file(path, sha256=file.sha256, pinned_by="its manifest")


def load_suite(name_or_path: str, data_sets: Path = DATA_SETS, cache: Path = DATASET_CACHE) -> Suite:
    """Read ``data_sets/suites/<name>.toml`` (or a path), resolve its manifests and check every file's sha256. A
    dataset location (``is_dataset_location``) is fetched into ``cache`` and its question files are the suite's."""
    if is_dataset_location(name_or_path):
        return suite_from_dataset(name_or_path, cache=cache)
    path = _suite_path(name_or_path, data_sets)
    spec = _read_toml(path)
    files: list[PromptFile] = []
    for relative_path in spec.get("manifests", []):
        manifest_path = data_sets / relative_path
        manifest = _read_toml(manifest_path)
        try:
            source = str(Path(relative_path).parent / manifest["source"])
            file = PromptFile(path=source, sha256=manifest["sha256"], tools=manifest["tools"])
        except (KeyError, ValidationError) as error:
            raise InvalidManifest(f"{manifest_path}: needs source, sha256 and tools ({error})") from error
        _checked(data_sets, file)
        files.append(file)
    if not files:
        raise EmptySuite(f"{path}: a suite lists at least one manifest; add one under `manifests`")
    ids_file = None
    if ids_path := _named_file(data_sets, spec, "ids", path):
        ids_file = models.SuiteFile(path=spec["ids"], sha256=file_sha256(ids_path))
    labels = _suite_labels(data_sets, spec, path)
    tier_hint = _tier_hint(spec.get("tier_hint", {}), path)
    pair_tools = _pair_tools(spec.get("pair_tools", {}), path)
    return Suite(
        name=spec.get("name") or path.stem,
        path=_relative_to(path, data_sets),
        files=files,
        ids_file=ids_file,
        labels=labels,
        tier_hint=tier_hint,
        pair_tools=pair_tools,
    )


PAIRED_TOOLS = ("search", "research")
"""The tools a suite's ``[pair_tools]`` pairs: the two a router decides between for an open-web question."""


def _pair_tools(table: object, suite_path: Path) -> dict[str, str]:
    """A suite's ``[pair_tools]``: ``search = "<vendor config>"`` and ``research = "<vendor config>"``, or nothing."""
    if table == {}:
        return {}
    if (
        not isinstance(table, dict)
        or set(table) != set(PAIRED_TOOLS)
        or not all(isinstance(name, str) for name in table.values())
    ):
        raise InvalidPairTools(
            f"{suite_path}: [pair_tools] names one search and one research vendor config, nothing else"
        )
    return {tool: table[tool] for tool in PAIRED_TOOLS}


def _relative_to(path: Path, data_sets: Path) -> str:
    """``path`` relative to ``data_sets`` when it's in there, else absolute."""
    resolved, base = path.resolve(), data_sets.resolve()
    return str(resolved.relative_to(base)) if resolved.is_relative_to(base) else str(resolved)


def run_suite_ref(manifest: models.RunManifest, data_sets: Path = DATA_SETS) -> str:
    """What to load a run folder's suite by: run.json's suite_path (``--suite`` may have been a path), else, in
    folders from before it was recorded, the suite's name."""
    if manifest.suite_path and is_dataset_location(manifest.suite_path):
        return manifest.suite_path
    return str(data_sets / manifest.suite_path) if manifest.suite_path else manifest.suite


def _tier_hint(table: object, suite_path: Path) -> dict[str, frozenset[str]]:
    """A suite's ``[tier_hint]`` table: ``tier = ["vendor config name", ...]``, a tier being one of ``models.Tier``."""
    tiers = get_args(models.Tier)
    if not isinstance(table, dict):
        raise InvalidTierHint(f"{suite_path}: [tier_hint] is a table of tier = [vendor config names]")
    if unknown := [tier for tier in table if tier not in tiers]:
        raise InvalidTierHint(f"{suite_path}: [tier_hint] {', '.join(unknown)} isn't a tier; tiers: {', '.join(tiers)}")
    return _string_lists(table, f"{suite_path} [tier_hint]", "vendor config names", InvalidTierHint)


def load_labels(name_or_path: str, data_sets: Path = DATA_SETS) -> dict[str, frozenset[str]]:
    """A suite's labels alone: its labels file, without checking its prompt files (a run folder keeps its own copy of
    the prompts, so labelling an old run needs only the labels)."""
    if is_dataset_location(name_or_path):
        return {}
    path = _suite_path(name_or_path, data_sets)
    return _suite_labels(data_sets, _read_toml(path), path)


def _suite_labels(data_sets: Path, spec: dict[str, Any], suite_path: Path) -> dict[str, frozenset[str]]:
    labels_path = _named_file(data_sets, spec, "labels", suite_path)
    return _labels(labels_path) if labels_path else {}


def _named_file(data_sets: Path, spec: dict[str, Any], key: str, suite_path: Path) -> Path | None:
    """The file a suite's ``key`` (``ids`` or ``labels``) names, None when it names none. MissingSuiteFile when that
    file doesn't exist."""
    if not spec.get(key):
        return None
    path = data_sets / str(spec[key])
    if not path.is_file():
        raise MissingSuiteFile(f"{suite_path}: its {key} file {path} doesn't exist; restore it or fix `{key}`")
    return path


def _string_lists(
    table: Mapping[str, object], where: str, what: str, error: type[Exception]
) -> dict[str, frozenset[str]]:
    """``key = ["...", ...]`` entries as sets; ``error`` naming ``where`` and ``what`` for an entry that isn't one."""
    lists: dict[str, frozenset[str]] = {}
    for key, values in table.items():
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise error(f"{where}: {key} must be a list of {what}")
        lists[key] = frozenset(values)
    return lists


def _labels(labels_path: Path) -> dict[str, frozenset[str]]:
    """A labels file: ``label = ["id", ...]``, many-to-many."""
    return _string_lists(_read_toml(labels_path), str(labels_path), "prompt ids", InvalidLabels)


def _wanted(suite: str, suite_labels: Mapping[str, frozenset[str]], labels: Iterable[str]) -> list[str]:
    """``labels`` once each. UnknownLabel for no label, or one suite ``suite`` doesn't have."""
    wanted = list(dict.fromkeys(labels))
    if not wanted:
        raise UnknownLabel("--labels names no label; name at least one, or leave it out")
    if unknown := [label for label in wanted if label not in suite_labels]:
        known = ", ".join(sorted(suite_labels)) or "none: the suite has no labels file"
        raise UnknownLabel(f"suite {suite} has no label {', '.join(unknown)}; its labels: {known}")
    return wanted


def labelled_ids(
    suite: str, suite_labels: Mapping[str, frozenset[str]], labels: Iterable[str], prompts: Iterable[Prompt]
) -> dict[str, frozenset[str]]:
    """Each of ``labels``' prompt ids, from ``suite_labels`` (suite ``suite``'s). UnknownLabel for no label or one the
    suite doesn't have; InvalidLabels when one of them names an id that isn't among ``prompts`` (the suite's). Checked
    only here, when labels are asked for, so a stale label never stops a run that doesn't use it."""
    wanted = _wanted(suite, suite_labels, labels)
    known_ids = {prompt.id for prompt in prompts}
    for label in wanted:
        if missing := sorted(suite_labels[label] - known_ids):
            raise InvalidLabels(f"suite {suite}: label {label} names ids it doesn't have: {', '.join(missing)}")
    return {label: suite_labels[label] for label in wanted}


def labelled_ids_in_run(
    suite: str, suite_labels: Mapping[str, frozenset[str]], labels: Iterable[str], prompts: Iterable[Prompt]
) -> dict[str, frozenset[str]]:
    """Each of ``labels``' prompt ids among a run's ``prompts``: ids the label gained after the run are left out, not
    an error (``labelled_ids`` checks those). UnknownLabel as ``labelled_ids``."""
    wanted = _wanted(suite, suite_labels, labels)
    known_ids = {prompt.id for prompt in prompts}
    return {label: suite_labels[label] & known_ids for label in wanted}


def ids_in(data: bytes, where: str, *, tool: str | None = None) -> set[str]:
    """The ids in an ids CSV (a suite's ids file, or ``--ids``): its ``id`` column, and with ``tool`` only the rows
    whose ``tool`` column, when it has one, is empty or that tool. Naming ``where``: IdsFileNotUtf8, and
    IdsFileWithoutIdColumn when it has no ``id`` column."""
    try:
        text = data.decode()
    except UnicodeDecodeError as error:
        raise IdsFileNotUtf8(f"{where} is not UTF-8 (byte {error.start}); save it as UTF-8") from error
    # A spreadsheet's "CSV UTF-8" export starts with a byte-order mark, which would read as part of the first
    # column's name.
    reader = csv.DictReader(text.removeprefix("\ufeff").splitlines())
    if not reader.fieldnames or "id" not in reader.fieldnames:
        raise IdsFileWithoutIdColumn(f"{where} has no id column; add one, headed `id`")
    return {row["id"] for row in reader if tool is None or row.get("tool") in (None, "", tool)}


def _ids_from_file(data_sets: Path, file: models.SuiteFile) -> set[str]:
    path = data_sets / file.path
    return ids_in(pinned_file(path, sha256=file.sha256, pinned_by="the suite, as loaded,"), str(path))


def _prompt(line: str, where: str) -> Prompt:
    """One line of a prompt file; InvalidPrompt naming ``where`` when it isn't a valid prompt."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise InvalidPrompt(f"{where}: not valid JSON ({error})") from error
    if not isinstance(row, dict):
        raise InvalidPrompt(f"{where}: not a JSON object")
    if not row.get("split"):
        raise PromptWithoutSplit(f"{where}: prompt {row.get('id')!r} has no split")
    try:
        return Prompt.model_validate(row)
    except ValidationError as error:
        # from None: the cause quotes the row.
        raise InvalidPrompt(f"{where}: {invalid_fields(error)}") from None


def _file_prompts(data_sets: Path, file: PromptFile) -> list[tuple[str, Prompt]]:
    """Every prompt in one checked suite file, with where it is (``path:line``)."""
    # Split on "\n" only: a prompt's text may hold U+2028 or U+0085 unescaped, where ``str.splitlines`` also breaks.
    try:
        lines = enumerate(_checked(data_sets, file).decode().split("\n"), 1)
    except UnicodeDecodeError as error:
        raise InvalidPrompt(f"{file.path}: not UTF-8 ({error.reason})") from error
    places = [(f"{file.path}:{number}", line) for number, line in lines if line.strip()]
    return [(where, _prompt(line, where)) for where, line in places]


def load_prompts(
    suite: Suite,
    *,
    vertical: Vertical | None = None,
    split: Split | None = None,
    ids: set[str] | None = None,
    data_sets: Path = DATA_SETS,
) -> list[Prompt]:
    """The suite's prompts in file order, then line order, kept to its ids file and ``rules.select_prompts``'
    vertical, split and ids. DuplicatePrompt when a prompt id is in two places, selected or not."""
    seen: dict[str, str] = {}
    prompts: list[Prompt] = []
    base = suite.root or data_sets
    for where, prompt in (found for file in suite.files for found in _file_prompts(base, file)):
        if prompt.id in seen:
            raise DuplicatePrompt(f"{where}: prompt {prompt.id} is also in {seen[prompt.id]}")
        seen[prompt.id] = where
        prompts.append(prompt)
    keep_ids = _ids_from_file(data_sets, suite.ids_file) if suite.ids_file else None
    if ids is not None:
        keep_ids = ids if keep_ids is None else keep_ids & ids
    return select_prompts(prompts, vertical=vertical, split=split, ids=keep_ids)


def is_dataset_location(ref: str) -> bool:
    """Whether a ``--suite`` names a dataset (an ``s3://`` location, or a folder with a ``manifest.toml``) rather
    than a suite in ``data_sets/suites/``."""
    location = parse_location(ref)
    return isinstance(location, S3Location) or (location / MANIFEST).is_file()


def suite_from_dataset(ref: str, *, cache: Path, store: ObjectStore | None = None) -> Suite:
    """A suite of a dataset's question files (each manifest entry with ``tools``), read from ``Suite.root``. The
    dataset is fetched (``storage.fetch_dataset``: every file checked by sha256); the suite is named for the
    location's last part, and its ``path`` is the location: absolute for a folder, so a resume from another working
    directory finds it."""
    dataset = fetch_dataset(ref, cache=cache, store=store)
    try:
        files = [
            PromptFile(path=file.name, sha256=file.sha256, tools=list(file.tools))
            for file in dataset.manifest.files
            if file.tools
        ]
    except ValidationError as error:
        raise InvalidManifest(f"{ref}/{MANIFEST}: a file's tools aren't webench tools ({error})") from error
    if not files:
        raise EmptySuite(f"{ref}/{MANIFEST}: no file names its tools; a question file needs `tools`")
    location = parse_location(ref)
    if isinstance(location, S3Location):
        name, where = location.prefix.rsplit("/", 1)[-1] or location.bucket, ref
    else:
        name, where = location.resolve().name, str(location.resolve())
    return Suite(
        name=name,
        path=where,
        files=files,
        root=dataset.root,
        dataset_manifest_sha256=dataset.manifest_sha256,
        pair_tools=_pair_tools(dataset.manifest.pair_tools, Path(where) / MANIFEST),
    )
