"""A run folder: the files in it, its name, and opening it (run.json and prompts.jsonl). The hashes are
``hashing``'s."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from urllib.parse import quote, unquote

from webench import hashing
from webench.config import VendorConfig
from webench.datasets import Suite
from webench.errors import (
    InvalidPairTools,
    NotARunFolder,
    NoVerdictsFromScorer,
    RunHashChanged,
    ScorerVersionRequired,
    TierHintMismatch,
)
from webench.models import AnswerWriterConfig, ManifestVendorConfig, Prompt, RunManifest, SuiteFile
from webench.ports import Clock
from webench.store.files import atomic_write, read_json_record
from webench.store.locks import RUN_OWNER, FileLock


@dataclass(frozen=True)
class RunFolder:
    """One run's folder and the files in it."""

    root: Path

    @property
    def manifest(self) -> Path:
        return self.root / "run.json"

    @property
    def validation(self) -> Path:
        """``validation.json``: the manifest of a validation folder, which has agent configs and no ``run.json``."""
        return self.root / "validation.json"

    @property
    def prompts(self) -> Path:
        return self.root / "prompts.jsonl"

    @property
    def responses(self) -> Path:
        return self.root / "responses.jsonl"

    @property
    def board(self) -> Path:
        return self.root / "board.json"

    @property
    def summary(self) -> Path:
        return self.root / "summary.md"

    def label_board(self, label: str) -> Path:
        """``board-<label>.json``: the board over one label's prompts."""
        return self.root / f"board-{quote(label, safe='')}.json"

    def label_summary(self, label: str) -> Path:
        """``summary-<label>.md``: the summary over one label's prompts."""
        return self.root / f"summary-{quote(label, safe='')}.md"

    def raw(self, vendor_config_hash: str) -> Path:
        """``raw/<vendor config hash>.jsonl``: each response's untouched vendor output, keyed by response_id."""
        return self.root / "raw" / f"{vendor_config_hash}.jsonl"

    def provider_check(self, at: datetime) -> Path:
        """``checks/providers-<time>.json``: the results of the harness provider check made at ``at``, each check in a
        file of its own, since its research and browse submissions may have been billed."""
        return self.root / "checks" / f"providers-{at.astimezone(UTC):%Y%m%dT%H%M%S%fZ}.json"

    def provider_checks(self) -> list[Path]:
        """Every ``provider_check`` file in this folder, oldest first."""
        return sorted((self.root / "checks").glob("providers-*.json"))

    def verdicts(self, scorer_version: str) -> Path:
        """``verdicts/<scorer version, made safe as a file name>.jsonl``."""
        return self.root / "verdicts" / f"{quote(scorer_version, safe='@+=,')}.jsonl"

    def scorer_versions(self) -> list[str]:
        """The scorer versions with a verdict file in this folder."""
        return sorted(unquote(path.name.removesuffix(".jsonl")) for path in (self.root / "verdicts").glob("*.jsonl"))

    def only_scorer_version(self) -> str | None:
        """The one scorer with verdicts in this folder; None when there's none, ScorerVersionRequired for several."""
        present = self.scorer_versions()
        if len(present) > 1:
            raise ScorerVersionRequired(
                f"{self.root / 'verdicts'} has verdicts from several scorers ({', '.join(present)}): name one"
            )
        return present[0] if present else None

    def chosen_scorer_version(self, scorer_version: str | None) -> str | None:
        """``scorer_version``, or with none the only one (``only_scorer_version``). NoVerdictsFromScorer for a
        scorer_version with no verdict file: a mistyped one would otherwise read as a scorer that scored nothing."""
        if scorer_version is None:
            return self.only_scorer_version()
        if scorer_version not in (present := self.scorer_versions()):
            raise NoVerdictsFromScorer(
                f"{self.root / 'verdicts'} has no verdicts from {scorer_version}; "
                + (f"it has: {', '.join(present)}" if present else "run `webench judge` first")
            )
        return scorer_version


def read_manifest(folder: RunFolder) -> RunManifest:
    """The run's ``run.json``; NotARunFolder when there is none."""
    if (manifest := read_json_record(folder.manifest, RunManifest)) is None:
        raise NotARunFolder(f"{folder.manifest} doesn't exist: {folder.root} isn't a run folder")
    return manifest


def folder_name(suite_name: str, run_hash: str, label: str | None = None) -> str:
    """``<suite>-<run_hash[:8]>[-<label>]``."""
    base = f"{suite_name}-{run_hash[:8]}"
    return f"{base}-{label}" if label else base


def check_run_hash(folder: RunFolder, manifest: RunManifest, run_hash: str) -> None:
    """RunHashChanged when the folder's run.json has another run hash than its suite and answer writer give
    now: resuming it would mix responses to different questions or answer writers in one folder."""
    if manifest.run_hash != run_hash:
        raise RunHashChanged(
            f"{folder.manifest} has run_hash {manifest.run_hash}, but its suite and answer writer now give {run_hash}: "
            "start a new run (--name) instead of resuming this one"
        )


def manifest_entries(
    configs: Sequence[VendorConfig], answer_writer: AnswerWriterConfig
) -> dict[str, ManifestVendorConfig]:
    """run.json's ``vendor_configs``: each config under its hash."""
    return {
        hashing.vendor_config_hash(config, answer_writer): ManifestVendorConfig(
            name=config.name, vendor=config.vendor, tool=config.tool, tier=config.tier, params=config.params
        )
        for config in configs
    }


TIER_HINT_LABEL = "tier-hint"
"""The default label of a ``--tier-hint`` run's folder, which never shares a folder with an every-config run."""


def _manifest_mode(path: Path) -> tuple[str, bool, dict[str, str]] | None:
    """A run.json's run hash and its tier and paired selection modes; None when it isn't a manifest."""
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    found = manifest.get("run_hash") if isinstance(manifest, dict) else None
    return (
        (found, bool(manifest.get("tier_hint_table")), manifest.get("pair_tools", {}))
        if isinstance(found, str)
        else None
    )


def run_folder_path(
    root: Path,
    suite_name: str,
    run_hash: str,
    label: str | None = None,
    *,
    tier_hint: bool = False,
    pair_tools: Mapping[str, str] | None = None,
) -> Path:
    """Where a run with this hash lives under ``root``: the folder named for it when it has a run.json, else one
    under another label with the same hash and selection, else
    the new folder's path. An explicit label for a pair selects that folder even if another label exists.
    A ``--tier-hint`` run (``tier_hint``) and an every-config run never share a folder: the
    former's folder is labelled ``tier-hint`` unless named, and each only takes over a folder of its own kind. A
    folder named for it (``label``) is returned whatever its kind: ``api.setup`` refuses one of the other kind."""
    explicit_pair_name = bool(label and pair_tools)
    label = label or (TIER_HINT_LABEL if tier_hint else None)
    named = root / folder_name(suite_name, run_hash, label)
    if explicit_pair_name or RunFolder(named).manifest.exists():
        return named
    candidates = sorted(root.glob(f"{folder_name(suite_name, run_hash)}*"))
    found = (
        candidate
        for candidate in candidates
        if _manifest_mode(candidate / "run.json") == (run_hash, tier_hint, dict(pair_tools or {}))
    )
    return next(found, named)


def prompts_bytes(prompts: Sequence[Prompt]) -> bytes:
    return b"".join(prompt.model_dump_json(by_alias=True).encode("utf-8") + b"\n" for prompt in prompts)


def write_prompts(folder: RunFolder, prompts: Sequence[Prompt], clock: Clock) -> None:
    """``prompts.jsonl``: the questions a new folder is set up with, as they were asked."""
    folder.root.mkdir(parents=True, exist_ok=True)
    with FileLock(folder.prompts, owner=RUN_OWNER, clock=clock):
        atomic_write(folder.prompts, prompts_bytes(prompts))


def _write_manifest(folder: RunFolder, manifest: RunManifest, clock: Clock) -> None:
    with FileLock(folder.manifest, owner=RUN_OWNER, clock=clock):
        atomic_write(folder.manifest, manifest.model_dump_json(indent=2).encode("utf-8") + b"\n")


def _create(
    folder: RunFolder,
    suite: Suite,
    prompts: Sequence[Prompt],
    answer_writer: AnswerWriterConfig,
    entries: dict[str, ManifestVendorConfig],
    versions: dict[str, str],
    run_hash: str,
    clock: Clock,
    tier_hint: Mapping[str, frozenset[str]],
    pair_tools: Mapping[str, str],
) -> None:
    write_prompts(folder, prompts, clock)
    manifest = RunManifest(
        run_hash=run_hash,
        suite=suite.name,
        suite_path=suite.path,
        dataset_manifest_sha256=suite.dataset_manifest_sha256,
        files=[SuiteFile(path=file.path, sha256=file.sha256) for file in suite.files],
        ids_file=suite.ids_file,
        answer_writer=answer_writer,
        vendor_configs=entries,
        versions=versions,
        created_at=clock.now(),
        tier_hint_table=_table(tier_hint),
        pair_tools=dict(pair_tools),
        firecrawl_submissions_logged=True,
    )
    _write_manifest(folder, manifest, clock)


def refuse_changed_pair(root: Path, manifest: RunManifest, entries: Mapping[str, ManifestVendorConfig]) -> None:
    """InvalidPairTools when a paired folder holds one of ``entries``' configs under another hash: its settings
    changed since it was asked here. Run again, it would be paid for a second time and ``router e2e`` could score
    neither version, so the run stops before any call."""
    if not manifest.pair_tools:
        return
    paired_names = set(manifest.pair_tools.values())
    recorded: dict[str, str] = {}
    for config_hash, entry in manifest.vendor_configs.items():
        if entry.name in paired_names and entry.name in recorded:
            raise InvalidPairTools(
                f"{root}: this paired run contains multiple versions of {entry.name}; start a fresh pair with --name"
            )
        recorded[entry.name] = config_hash
    changed = sorted(entry.name for key, entry in entries.items() if recorded.get(entry.name, key) != key)
    if changed:
        raise InvalidPairTools(
            f"{root}: {', '.join(changed)} changed in vendor_configs.toml since this paired run asked it; put it "
            "back, or run the pair in a folder of its own (another --name)"
        )


def _extend(
    folder: RunFolder,
    entries: dict[str, ManifestVendorConfig],
    versions: dict[str, str],
    run_hash: str,
    clock: Clock,
    tier_hint: Mapping[str, frozenset[str]],
    pair_tools: Mapping[str, str],
) -> None:
    """Add the vendor configs run.json doesn't have yet, and the versions when they changed since the last run.
    Its tier table is ``_create``'s alone, so it stays as the folder was made: TierHintMismatch for a ``tier_hint``
    on a folder made without one (``api.setup`` refuses that run first; this keeps every other caller from mixing
    the two kinds in one folder), and a folder made with one keeps its own whatever ``tier_hint`` says now."""
    manifest = read_manifest(folder)
    check_run_hash(folder, manifest, run_hash)
    if tier_hint and not manifest.tier_hint_table:
        raise TierHintMismatch(
            f"{folder.root} was made without --tier-hint: a --tier-hint run gets a folder of its own (another --name)"
        )
    if dict(pair_tools) != manifest.pair_tools:
        raise InvalidPairTools(
            f"{folder.root} was made {'with' if manifest.pair_tools else 'without'} [pair_tools]: a run of the other "
            "kind gets a folder of its own (another --name)"
        )
    refuse_changed_pair(folder.root, manifest, entries)
    added = {config_hash: entry for config_hash, entry in entries.items() if config_hash not in manifest.vendor_configs}
    last_versions = manifest.versions_history[-1] if manifest.versions_history else manifest.versions
    new_versions = versions != last_versions
    if not (added or new_versions):
        return
    history = [*manifest.versions_history, versions] if new_versions else manifest.versions_history
    update = {"vendor_configs": {**manifest.vendor_configs, **added}, "versions_history": history}
    _write_manifest(folder, manifest.model_copy(update=update), clock)


def _table(tier_hint: Mapping[str, frozenset[str]]) -> dict[str, list[str]]:
    return {tier: sorted(names) for tier, names in sorted(tier_hint.items())}


def open_run(
    path: Path,
    suite: Suite,
    *,
    prompts: Sequence[Prompt],
    answer_writer: AnswerWriterConfig,
    configs: Sequence[VendorConfig],
    versions: dict[str, str],
    clock: Clock,
    tier_hint: Mapping[str, frozenset[str]] = MappingProxyType({}),
    pair_tools: Mapping[str, str] = MappingProxyType({}),
) -> RunFolder:
    """The run folder at ``path`` (``run_folder_path``'s, or the one ``--run`` names): created with run.json and
    prompts.jsonl when it has no run.json, else checked and extended. ``tier_hint``: the table this run asks each
    prompt at its tier by (``--tier-hint``), else empty; run.json records it when the folder is made and never
    changes it, and a resume plans by it. ``pair_tools``: the suite's ``[pair_tools]``, recorded the same way; a
    folder made with or without it is never run the other way (InvalidPairTools).

    Raises RunHashChanged when an existing folder's run.json has another run_hash, and TierHintMismatch for a
    ``tier_hint`` on an existing folder made without one.
    """
    run_hash = hashing.run_hash(suite, answer_writer)
    entries = manifest_entries(configs, answer_writer)
    folder = RunFolder(path)
    if not folder.manifest.exists():
        _create(folder, suite, prompts, answer_writer, entries, versions, run_hash, clock, tier_hint, pair_tools)
        return folder
    _extend(folder, entries, versions, run_hash, clock, tier_hint, pair_tools)
    return folder
