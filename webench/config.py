"""Vendor configs and the answer writer, loaded from ``vendor_configs.toml``.

A vendor config's identity is its hash (``hashing.vendor_config_hash``); its name (``exa.search@high``) is a label.
"""

import math
import tomllib
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_args

from pydantic import Field, ValidationError

from webench.errors import InvalidVendorConfigs, UnknownVendorConfig
from webench.hashing import file_sha256, vendor_config_hash
from webench.models import AnswerWriterConfig, Record, Tier, Vertical

STATICS = Path(__file__).parent / "statics"

# The vendors this package searches over HTTP itself (``vendors.direct``), until WebRouter can.
DIRECT_SEARCH: frozenset[str] = frozenset({"firecrawl", "jina", "brightdata", "oxylabs"})
# Research by search: the vendor's search (through WebRouter) returns results but no written answer, so the answer
# writer writes one from them, as for Search. Exa's deep search types are the case: WebRouter serves them as search.
SEARCH_BACKED_RESEARCH: frozenset[str] = frozenset({"exa"})
# Research on a vendor's own agent API, over direct HTTP (``params`` ``api = "agent"``), since WebRouter doesn't serve
# it: the efforts it sells at one price a run (exa.ai/docs/admin/pricing, 2026-12-28).
DIRECT_AGENT_EFFORTS: Mapping[str, frozenset[str]] = MappingProxyType(
    {"exa": frozenset({"minimal", "low", "medium", "high", "xhigh"})}
)


VARIANT_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"  # lowercase, digits, - and _: it goes into names on the command line


class SiteEntry(Record):
    """How a site that shows this config's row names it: ``label`` as the page shows it, ``params`` the tier's
    setting in the vendor's own API. A config with none is left off ``webench site export``. Not hashed."""

    label: str = Field(min_length=1)
    params: str | None = Field(default=None, min_length=1)


class VendorConfig(Record):
    """One vendor x tool x tier, with exactly the params sent. ``variant`` tells apart two configs of one tier (it's
    part of the name, which isn't hashed: their params differ). ``price_usd`` is one call's list price, for params
    WebRouter's price table doesn't price (a vendor tier reached through ``provider_options``). An ``opt_in`` config
    runs only when named, or listed in the ``--tier-hint`` table a run asks by: never by default."""

    vendor: str
    tool: Vertical
    tier: Tier
    variant: str | None = Field(default=None, pattern=VARIANT_PATTERN)
    params: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float | None = None
    price_usd: float | None = Field(default=None, ge=0)
    opt_in: bool = False
    site: SiteEntry | None = None

    @property
    def name(self) -> str:
        """``f"{vendor}.{tool}@{tier}"``, plus ``.{variant}`` when set: ``exa.search@high``,
        ``parallel.research@high.ultra2x``."""
        name = f"{self.vendor}.{self.tool}@{self.tier}"
        return f"{name}.{self.variant}" if self.variant else name

    @property
    def uses_answer_writer(self) -> bool:
        """Whether the answer writer writes this config's response from its vendor's results: every search, and
        research only by search (``searches_for_research``)."""
        return self.tool == "search" or self.searches_for_research

    @property
    def asks_own_agent(self) -> bool:
        """Whether this research goes to the vendor's own agent API over HTTP (``DIRECT_AGENT_EFFORTS``)."""
        return self.tool == "research" and "api" in self.params

    @property
    def searches_for_research(self) -> bool:
        """Whether this research is the vendor's search, its results written up by the answer writer."""
        return self.tool == "research" and self.vendor in SEARCH_BACKED_RESEARCH and not self.asks_own_agent


class VendorConfigs(Record):
    answer_writer: AnswerWriterConfig
    concurrency: dict[str, int]
    configs: dict[str, VendorConfig]  # keyed by vendor config hash

    def by_name(self, name: str) -> VendorConfig:
        return chosen_configs(self.configs.values(), [name])[0]

    def select(
        self, names: Sequence[str] | None, tool: Vertical | None = None, *, opted_in: Collection[str] = ()
    ) -> list[VendorConfig]:
        """``chosen_configs`` of this file's configs."""
        return chosen_configs(self.configs.values(), names, tool=tool, opted_in=opted_in)

    def unknown(self, names: Iterable[str], tool: Vertical) -> list[str]:
        """Those of ``names`` that aren't a ``tool`` vendor config here (none, or another tool's), sorted."""
        known = {config.name for config in self.configs.values() if config.tool == tool}
        return sorted(set(names) - known)


def chosen_configs(
    configs: Iterable[VendorConfig],
    names: Sequence[str] | None,
    *,
    tool: Vertical | None = None,
    opted_in: Collection[str] = (),
) -> list[VendorConfig]:
    """The named configs in the order asked, each once however often it's named: a config named twice would be
    called, and paid, twice per prompt (when ``names`` is None, every config of ``tool`` in file order, but an
    ``opt_in`` one only when ``opted_in`` names it). UnknownVendorConfig for a name that isn't one, or (given
    ``tool``) is another tool's."""
    every = list(configs)
    if names is None:
        return [
            config
            for config in every
            if (tool is None or config.tool == tool) and (not config.opt_in or config.name in opted_in)
        ]
    names = list(dict.fromkeys(names))
    by_name = {config.name: config for config in every}
    if unknown := [name for name in names if name not in by_name]:
        known = ", ".join(sorted(by_name))
        raise UnknownVendorConfig(f"no vendor config named {', '.join(unknown)}; the file has: {known}")
    chosen = [by_name[name] for name in names]
    if tool is not None and (wrong_tool := [config.name for config in chosen if config.tool != tool]):
        raise UnknownVendorConfig(f"{', '.join(wrong_tool)} isn't a {tool} vendor config")
    return chosen


def _webrouter_rules() -> tuple[dict[str, set[str]], dict[str, set[str]], set[str], set[str]]:
    """What WebRouter accepts: vendors per tool, params per tool, efforts and search depths."""
    import web_router

    vendors = {
        "search": {*web_router.available_providers(), *DIRECT_SEARCH} - {"auto"},
        "research": {*web_router.available_research_providers(), *SEARCH_BACKED_RESEARCH} - {"auto"},
    }
    params = {
        "search": set(web_router.SearchRequest.model_fields) - {"query"},
        "research": set(web_router.ResearchRequest.model_fields) - {"query"},
    }
    return vendors, params, set(get_args(web_router.ResearchEffort)), set(get_args(web_router.SearchDepth))


def _validate(config: VendorConfig) -> None:
    """InvalidVendorConfigs when WebRouter (or the direct search) can't run the config as written."""
    if config.asks_own_agent:
        _validate_agent(config)
        return
    vendors, params, efforts, depths = _webrouter_rules()
    if config.vendor not in (known := vendors[config.tool]):
        raise InvalidVendorConfigs(
            f"{config.name}: {config.vendor!r} can't serve {config.tool}; known: {', '.join(sorted(known))}"
        )
    allowed = _allowed_params(config, params)
    if unknown := set(config.params) - allowed:
        raise InvalidVendorConfigs(
            f"{config.name}: unknown params {sorted(unknown)}; {config.vendor} {config.tool} takes {sorted(allowed)}"
        )
    # WebRouter checks its own vendors' params when called; nothing checks a direct vendor's until its results are
    # cut to max_results, where a bad one fails every call as the vendor's error.
    if config.vendor in DIRECT_SEARCH and not _is_count(max_results := config.params.get("max_results", 1)):
        raise InvalidVendorConfigs(f"{config.name}: max_results {max_results!r} isn't a whole number, 1 or more")
    if config.searches_for_research and (limit := config.timeout_s) is not None and not 0 < limit < math.inf:
        raise InvalidVendorConfigs(f"{config.name}: timeout_s must be positive and finite")
    choices = {"effort": efforts, "search_depth": depths}
    if (bad := next((name for name, values in choices.items() if _not_one_of(config, name, values)), None)) is not None:
        raise InvalidVendorConfigs(f"{config.name}: {bad} {config.params[bad]!r} isn't one of {sorted(choices[bad])}")


def _validate_agent(config: VendorConfig) -> None:
    efforts = DIRECT_AGENT_EFFORTS.get(config.vendor, frozenset())
    if config.params not in [{"api": "agent", "effort": effort} for effort in efforts]:
        raise InvalidVendorConfigs(
            f'{config.name}: a vendor\'s own agent takes api = "agent" and an effort, nothing else; {config.vendor} '
            f"has {', '.join(sorted(efforts)) or 'none'}"
        )


def _allowed_params(config: VendorConfig, webrouter_params: dict[str, set[str]]) -> set[str]:
    """The params ``config`` may set: a direct search vendor's own, WebRouter's search params for research by search,
    else WebRouter's for its tool."""
    if config.vendor in DIRECT_SEARCH:
        return {"max_results"}
    if config.searches_for_research:
        return webrouter_params["search"]
    return webrouter_params[config.tool]


def _not_one_of(config: VendorConfig, param: str, values: set[str]) -> bool:
    """Whether the config sets ``param`` to something other than one of ``values`` (a list or table never is)."""
    return param in config.params and not (isinstance(value := config.params[param], str) and value in values)


def _is_count(value: object) -> bool:
    """Whether ``value`` is a whole number, 1 or more (``true`` isn't one)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _concurrency(table: object) -> dict[str, int]:
    """The ``[concurrency]`` table: calls at once, per vendor and for the answer writer. ValueError for a limit that
    isn't a whole number, 1 or more: at 0 the vendor's calls would wait for a turn that never comes."""
    if not isinstance(table, dict):
        raise ValueError("[concurrency] is a table of vendor = limit")
    if bad := [f"{name} = {limit!r}" for name, limit in table.items() if not _is_count(limit)]:
        raise ValueError(f"a [concurrency] limit is a whole number, 1 or more; got {', '.join(bad)}")
    return {str(name): limit for name, limit in table.items()}


def _hashed(config: VendorConfig, writer: AnswerWriterConfig) -> str:
    """The config's hash; InvalidVendorConfigs when a param's value can't be hashed (inf, nan, a TOML date)."""
    try:
        return vendor_config_hash(config, writer)
    except (ValueError, TypeError) as error:
        raise InvalidVendorConfigs(
            f"{config.name}: a param's value can't be hashed ({error}); use a finite number, a string or true/false"
        ) from error


def load_vendor_configs(path: Path, statics: Path = STATICS) -> VendorConfigs:
    """Load and validate the file; fill in the answer writer's ``prompt_sha256`` from the statics file."""
    return parse_vendor_configs(read_vendor_configs_bytes(path), path, statics)


def read_vendor_configs_bytes(path: Path) -> bytes:
    """The file's bytes, for a build that hashes what it parses; InvalidVendorConfigs when it can't be read."""
    try:
        return path.read_bytes()
    except OSError as error:
        raise InvalidVendorConfigs(f"{path}: {error}") from error


def parse_vendor_configs(content: bytes, path: Path, statics: Path = STATICS) -> VendorConfigs:
    """Read the same bytes that a build hashes for its provenance."""
    try:
        data = tomllib.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise InvalidVendorConfigs(f"{path}: {error}") from error
    try:
        writer_raw = dict(data.get("answer_writer") or {})
        prompt_file = statics / str(writer_raw.get("prompt", ""))
        if not prompt_file.is_file():
            raise InvalidVendorConfigs(f"{path}: the answer writer's prompt file {prompt_file} doesn't exist")
        writer_raw["prompt_sha256"] = file_sha256(prompt_file)
        writer = AnswerWriterConfig.model_validate(writer_raw)
        entries = [VendorConfig.model_validate(entry) for entry in data.get("vendor_config", [])]
        concurrency = _concurrency(data.get("concurrency", {}))
    except (ValidationError, ValueError, TypeError) as error:
        raise InvalidVendorConfigs(f"{path}: {error}") from error

    configs: dict[str, VendorConfig] = {}
    names: set[str] = set()
    for config in entries:
        if config.name in names:
            raise InvalidVendorConfigs(f"{path}: two vendor configs are named {config.name}")
        names.add(config.name)
        _validate(config)
        config_hash = _hashed(config, writer)
        if config_hash in configs:
            same = configs[config_hash].name
            raise InvalidVendorConfigs(f"{path}: {config.name} asks exactly what {same} asks (same hash {config_hash})")
        configs[config_hash] = config
    return VendorConfigs(answer_writer=writer, concurrency=concurrency, configs=configs)
