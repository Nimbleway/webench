"""What every run command loads first: the request's checks, the vendor configs, the suite and its prompts, where the
run lives, and what it asks (the ``Selection``, worked out once). A resumed folder's run.json is read once, and its
run hash checked by ``store.folder``. This module alone decides whether a run asks by a tier table (``--tier-hint``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from webench import config, datasets
from webench.api.layout import data_sets_dir, load_configs, runs_dir
from webench.api.models import Env, RunRequest
from webench.errors import (
    DatasetChanged,
    IdsFileMissing,
    InvalidPairTools,
    InvalidTierHint,
    NegativeLimit,
    NoTierHint,
    SuiteMismatch,
    SuiteRequired,
    TierHintMismatch,
    UnknownVendorConfig,
    VendorKeysMissing,
)
from webench.hashing import run_hash
from webench.models import Prompt, RunManifest, Tier, Vertical
from webench.rules import select_prompts
from webench.runner.plan import Selection
from webench.store import RunFolder, read_json_record, read_manifest
from webench.store.folder import check_run_hash, folder_name, manifest_entries, refuse_changed_pair, run_folder_path
from webench.vendors.keys import vendor_key_missing

TierTable = Mapping[str, frozenset[str]]


def validate_request(request: RunRequest) -> None:
    """SuiteRequired for a new run (no ``run``) without a ``suite``; NegativeLimit for a ``limit`` below 0."""
    if request.run is None and not request.suite:
        raise SuiteRequired("a new run needs --suite <name> (see `webench datasets`); to resume one, --run <folder>")
    if request.limit < 0:
        raise NegativeLimit(f"--limit must be 0 (all) or more, not {request.limit}")


def read_ids(path: Path, tool: str | None) -> set[str]:
    """The ids in a CSV with an ``id`` column; when it has a ``tool`` column, only that tool's rows (every row,
    without a ``tool``)."""
    if not path.is_file():
        raise IdsFileMissing(f"--ids {path}: no such file")
    return datasets.ids_in(path.read_bytes(), f"--ids {path}", tool=tool)


@dataclass(frozen=True)
class RunSetup:
    """What every run command loads: the configs, the suite and its prompts, where the run lives, and what it asks."""

    request: RunRequest
    configs: config.VendorConfigs
    selected: tuple[config.VendorConfig, ...]
    suite: datasets.Suite
    prompts: tuple[Prompt, ...]
    run_dir: Path  # the folder ``--run`` names, else the one this run's hash and ``--name`` resolve to
    selection: Selection
    named_folder: str | None  # the new folder ``--name`` asks for, when ``run_dir`` is an earlier one instead

    @property
    def tool(self) -> Vertical:
        return self.request.tool


def _suite(request: RunRequest, manifest: RunManifest | None, data_sets: Path) -> datasets.Suite:
    """The suite asked for, else a resumed folder's own. SuiteMismatch when the folder ran another one: by the
    loaded suite's name, since ``--suite`` also takes a path, which is never the name run.json holds."""
    asked = request.suite or (datasets.run_suite_ref(manifest, data_sets) if manifest is not None else None)
    assert asked is not None  # validate_request
    suite = datasets.load_suite(asked, data_sets=data_sets)
    if manifest is not None and suite.name != manifest.suite:
        raise SuiteMismatch(f"{request.run} ran suite {manifest.suite}, not {suite.name}: start a new run instead")
    if manifest is not None and manifest.dataset_manifest_sha256 is None and suite.dataset_manifest_sha256:
        raise SuiteMismatch(
            f"{request.run} ran the repo's suite {manifest.suite}, not a dataset: start a new run instead"
        )
    if manifest is not None and manifest.dataset_manifest_sha256 != suite.dataset_manifest_sha256:
        raise DatasetChanged(
            f"{request.run} started with dataset manifest {manifest.dataset_manifest_sha256}, "
            f"which is now {suite.dataset_manifest_sha256}: start a new run instead"
        )
    return suite


def _ids(
    request: RunRequest, suite: datasets.Suite, prompts: Sequence[Prompt], tool: Vertical | None
) -> frozenset[str] | None:
    """``--ids`` (its rows for ``tool``; every row without one), and of those, the ones with any of ``--labels``;
    None when neither is given."""
    ids = read_ids(request.ids, tool) if request.ids else None
    if request.labels is not None:
        by_label = datasets.labelled_ids(suite.name, suite.labels, request.labels, prompts)
        labelled: set[str] = set().union(*by_label.values())
        ids = labelled if ids is None else ids & labelled
    return frozenset(ids) if ids is not None else None


def _tier_table(
    request: RunRequest, suite: datasets.Suite, manifest: RunManifest | None, run_dir: Path
) -> dict[str, frozenset[str]]:
    """The table this run asks by: the one a resumed folder recorded, else the suite's with ``--tier-hint``, else
    empty. A folder keeps its kind: TierHintMismatch for ``--tier-hint`` on a folder of every config, or for a folder
    once run with ``--tier-hint`` that ``--name`` reaches without it (``--run`` resumes it as it ran). NoTierHint
    when the suite has no table."""
    recorded = manifest.tier_hint_asked() if manifest is not None else {}
    if manifest is not None and request.tier_hint and not recorded:
        raise TierHintMismatch(
            f"{run_dir} is a run of every config: a --tier-hint run gets a folder of its own (--suite with another "
            "--name, or none)"
        )
    if recorded and not request.tier_hint and request.run is None:
        raise TierHintMismatch(
            f"{run_dir} ran with --tier-hint: resume it with --tier-hint or --run {run_dir}, or pick another --name"
        )
    if recorded or not request.tier_hint:
        return recorded
    if not suite.tier_hint:
        raise NoTierHint(f"--tier-hint: suite {suite.name} has no [tier_hint] table; leave the flag out")
    return dict(suite.tier_hint)


def _check_table(table: TierTable, suite: datasets.Suite, configs: config.VendorConfigs, tool: Vertical) -> None:
    """InvalidTierHint when the table names a vendor config that isn't one of ``tool``'s."""
    if unknown := configs.unknown(set().union(*table.values()), tool):
        raise InvalidTierHint(f"suite {suite.name}'s [tier_hint]: {', '.join(unknown)} isn't a {tool} vendor config")


def _check_coverage(table: TierTable, suite: datasets.Suite, tiers: set[Tier], selected: Sequence[str]) -> None:
    """InvalidTierHint when an asked tier has no selected config to answer it: the table lacks it, or the run left
    out (``--vendor-configs``) every config the table names for it. Its prompts would never run."""
    if missing := sorted(tiers - table.keys()):
        raise InvalidTierHint(
            f"suite {suite.name}'s [tier_hint] has no {', '.join(missing)}: its prompts would never run"
        )
    if uncovered := sorted(tier for tier in tiers if not table[tier] & set(selected)):
        names = "; ".join(f"{tier}: {', '.join(sorted(table[tier]))}" for tier in uncovered)
        raise InvalidTierHint(
            f"--tier-hint: no selected vendor config answers {', '.join(uncovered)} ({names}); name one in "
            "--vendor-configs"
        )


def _chosen(
    configs: config.VendorConfigs, request: RunRequest, table: TierTable, asked: Sequence[Prompt]
) -> list[config.VendorConfig]:
    """The configs named, else every one of the tool (an opt-in one only when the table names it). With a table, only
    those it names for the asked tiers, unless an asked prompt has no tier: every config answers that one."""
    names = set().union(*table.values())
    every = configs.select(request.vendor_configs, tool=request.tool, opted_in=names)
    if not table or any(prompt.tier_hint is None for prompt in asked):
        return every
    tiered = set().union(*(table[tier] for prompt in asked if (tier := prompt.tier_hint) is not None and tier in table))
    return [chosen for chosen in every if chosen.name in tiered]


def _pair_tools(
    request: RunRequest, suite: datasets.Suite, manifest: RunManifest | None, configs: config.VendorConfigs
) -> dict[str, str]:
    """The pair this run asks every question of: the one a resumed folder recorded, else the suite's
    ``[pair_tools]``, else none. InvalidPairTools when it isn't a search and a research config of one vendor, when
    the run's tool isn't one of them, or when ``--vendor-configs`` names another config."""
    if manifest is not None and request.run is None and manifest.pair_tools != suite.pair_tools:
        previous = ", ".join(manifest.pair_tools.values())
        current = ", ".join(suite.pair_tools.values())
        mode = "with" if previous else "without"
        raise InvalidPairTools(
            f"This folder was made {mode} [pair_tools] ({previous or 'none'}), but the suite now pairs "
            f"{current or 'none'}: choose another --name or resume the original folder with --run"
        )
    pair = dict(manifest.pair_tools) if manifest is not None else dict(suite.pair_tools)
    if not pair:
        return {}
    where = "run.json's [pair_tools]" if manifest is not None else f"suite {suite.name}'s [pair_tools]"
    try:
        paired = {tool: configs.select([name], tool=tool)[0] for tool, name in pair.items()}  # type: ignore[arg-type]
    except UnknownVendorConfig as error:
        raise InvalidPairTools(f"{where}: {error}") from error
    if len({one.vendor for one in paired.values()}) != 1:
        raise InvalidPairTools(f"{where}: {', '.join(pair.values())} are two vendors; pair one vendor's configs")
    if request.tool not in pair:
        raise InvalidPairTools(f"{where} pairs {' and '.join(pair)}: run one of those")
    if request.vendor_configs and request.vendor_configs != [pair[request.tool]]:
        raise InvalidPairTools(f"{where} asks {request.tool} of {pair[request.tool]} only; leave --vendor-configs out")
    if request.tier_hint:
        raise InvalidPairTools(f"{where} asks every question of one config: leave --tier-hint out")
    return pair


KEYS_ADVICE = "set them, or name the vendor configs to run in --vendor-configs"
"""What to do about a missing vendor key, said by the error and by the dry run's ``vendor keys`` check alike."""


def missing_vendor_keys(selected: Sequence[config.VendorConfig], env: Env) -> str:
    """``<env names> for <configs>`` per vendor of ``selected`` whose key isn't set, joined; empty when all are."""
    by_key: dict[str, list[str]] = {}
    for one in selected:
        if names := vendor_key_missing(one.vendor, env):
            by_key.setdefault(" and ".join(names), []).append(one.name)
    return "; ".join(f"{key} for {', '.join(configs)}" for key, configs in by_key.items())


def _check_keys(selected: Sequence[config.VendorConfig], env: Env) -> None:
    """VendorKeysMissing naming every selected config without its key. A config left out for a missing key would
    make a board that looks complete and isn't, so the run stops here, before any call."""
    if missing := missing_vendor_keys(selected, env):
        raise VendorKeysMissing(f"missing vendor keys: {missing}: {KEYS_ADVICE}")


def run_setup(root: Path, request: RunRequest, env: Env | None = None) -> RunSetup:
    """With ``env``, VendorKeysMissing when a selected vendor config has no key in it; without, keys aren't looked
    at (the dry run's plan: its ``vendor keys`` check says what's missing)."""
    validate_request(request)
    configs = load_configs(root)
    manifest = read_manifest(RunFolder(request.run)) if request.run is not None else None
    suite = _suite(request, manifest, data_sets_dir(root))
    # Every prompt, whatever the tool: prompts.jsonl is the folder's, and the other tool may run in it next.
    prompts = datasets.load_prompts(suite, data_sets=data_sets_dir(root))
    expected_hash = run_hash(suite, configs.answer_writer)
    named_folder = None
    if request.run is not None and manifest is not None:
        check_run_hash(RunFolder(request.run), manifest, expected_hash)
        run_dir = request.run
    else:
        run_dir = run_folder_path(
            request.runs or runs_dir(root),
            suite.name,
            expected_hash,
            request.name,
            tier_hint=request.tier_hint,
            pair_tools=suite.pair_tools,
        )
        if request.name and run_dir.name != (named := folder_name(suite.name, expected_hash, request.name)):
            named_folder = named
        # the same --suite (and --name) again: that folder, resumed
        manifest = read_json_record(RunFolder(run_dir).manifest, RunManifest)
    pair = _pair_tools(request, suite, manifest, configs)
    table = _tier_table(request, suite, manifest, run_dir)
    if table:
        _check_table(table, suite, configs, request.tool)
    # A paired run asks a question of both tools, whichever it was written for: neither the prompts nor an ids
    # file's ``tool`` column narrow it to this run's tool, or the two runs would ask different questions.
    vertical = None if pair else request.tool
    ids, limit = _ids(request, suite, prompts, vertical), request.limit or None
    asked = select_prompts(prompts, vertical=vertical, split=request.split, ids=ids, limit=limit)
    selected = configs.select([pair[request.tool]]) if pair else _chosen(configs, request, table, asked)
    if manifest is not None:
        # here as well as in open_run, so the dry run refuses what the run would
        refuse_changed_pair(run_dir, manifest, manifest_entries(selected, configs.answer_writer))
    if table:
        tiers = {prompt.tier_hint for prompt in asked if prompt.tier_hint}
        _check_coverage(table, suite, tiers, [one.name for one in selected])
    if env is not None:
        _check_keys(selected, env)
    selection = Selection(
        tool=request.tool,
        vendor_configs=[one.name for one in selected],
        split=request.split,
        ids=ids,
        limit=limit,
        retry_failed=request.retry_failed,
        tier_hint=table,
        pair_tools=pair,
    )
    return RunSetup(
        request=request,
        configs=configs,
        selected=tuple(selected),
        suite=suite,
        prompts=tuple(prompts),
        run_dir=run_dir,
        selection=selection,
        named_folder=named_folder,
    )
