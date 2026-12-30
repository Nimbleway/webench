"""Every outside service's key names: each vendor's (WebRouter's, and the direct-HTTP vendors' own) and the judge's,
and which env values are keys (``secret_values``), for ``secrets`` to redact.
"""

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from webench.errors import MissingKeys
from webench.vendors import direct

KeyGroups = tuple[tuple[str, ...], ...]
"""A vendor's env names: any one group, fully set, is enough."""


_WEBROUTER_KEYS: Mapping[str, KeyGroups] = MappingProxyType(
    {
        "exa": (("EXA_API_KEY",),),
        "parallel": (("PARALLEL_API_KEY",),),
        "linkup": (("LINKUP_API_KEY",),),
        "keenable": (("KEENABLE_API_KEY",),),
        "perplexity": (("PERPLEXITY_API_KEY",),),
        "you": (("YOU_API_KEY",),),
        "brave": (("BRAVE_SEARCH_API_KEY",), ("BRAVE_API_KEY",)),
        "tavily": (("TAVILY_API_KEY",),),
        "nimble": (("NIMBLE_API_KEY",),),
        # WebRouter's hosted MCP providers need no key: an empty group is always set.
        "you-mcp": ((),),
        "exa-mcp": ((),),
        "parallel-mcp": ((),),
    }
)

VENDOR_KEYS: Mapping[str, KeyGroups] = MappingProxyType(
    {**_WEBROUTER_KEYS, **{vendor: (names,) for vendor, names in direct.KEYS.items()}}
)
"""Each vendor's env names, WebRouter's (and the direct-HTTP vendors' own): any one group, fully set, is enough."""

JUDGE_KEYS = ("VALAR_API_KEY", "NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY")
"""The judge model (Valar) and web-evals' evidence vendors."""


def default_key_name(vendor: str) -> str:
    """The env name a vendor's key has when nothing says otherwise: ``you-com`` → ``YOU_COM_API_KEY``."""
    return f"{vendor.upper().replace('-', '_')}_API_KEY"


KeyNeed = str | KeyGroups
"""One key a command needs: an env name, or a vendor's ``KeyGroups`` (any one group, fully set, is enough)."""


def _is_set(groups: KeyGroups, env: Mapping[str, str]) -> bool:
    return any(all(env.get(name, "").strip() for name in group) for group in groups)


def is_set(name: str, env: Mapping[str, str]) -> bool:
    """Whether the env name ``name`` is set (not blank) in ``env``. Never reads a value out."""
    return _is_set(((name,),), env)


def _as_groups(need: KeyNeed) -> KeyGroups:
    return ((need,),) if isinstance(need, str) else need


def _alternatives(groups: KeyGroups) -> str:
    """``BRAVE_SEARCH_API_KEY or BRAVE_API_KEY``; a group of several names as ``A_USER and A_PASS``."""
    return " or ".join(" and ".join(group) for group in groups)


def missing_keys(needs: Iterable[KeyNeed], env: Mapping[str, str]) -> tuple[str, ...]:
    """Each need not set (or blank) in ``env``, as its alternatives (``BRAVE_SEARCH_API_KEY or BRAVE_API_KEY``).
    Never reads a value out."""
    return tuple(_alternatives(groups) for groups in map(_as_groups, needs) if not _is_set(groups, env))


def require_keys(needs: Iterable[KeyNeed], env: Mapping[str, str]) -> None:
    """Passes when every need is set (not blank) in ``env``; else MissingKeys naming each missing one, with its
    alternatives (``VENDOR_KEYS[vendor]`` is a need). Never reads a value out."""
    if missing := missing_keys(needs, env):
        raise MissingKeys(missing)


def vendor_key_missing(vendor: str, env: Mapping[str, str]) -> list[str] | None:
    """None when the vendor's key is set; else the names to set (the first group). Never reads a value out."""
    groups = VENDOR_KEYS.get(vendor, ((default_key_name(vendor),),))
    return None if _is_set(groups, env) else list(groups[0])


def missing_judge_keys(env: Mapping[str, str]) -> list[str]:
    """The ``JUDGE_KEYS`` not set (or blank) in ``env``. Never reads a value out."""
    return [name for name in JUDGE_KEYS if not is_set(name, env)]


SECRET_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_SECRET_ACCESS_KEY", "_PASSWORD")
MIN_SECRET_CHARS = 8  # shorter values are too likely to match ordinary text
SECRET_NAMES = frozenset(
    {name for groups in VENDOR_KEYS.values() for group in groups for name in group} | {*JUDGE_KEYS}
)


def is_secret(name: str) -> bool:
    """Whether an env name holds a key: a vendor's or the judge's, or any ``*_API_KEY``/``_TOKEN``/... name."""
    return name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES)


STORAGE_PREFIXES = ("AWS_", "AGENTCORE_")  # an access key id, a profile, a credentials file


def without_keys(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` with every key (``is_secret``) and storage setting (``STORAGE_PREFIXES``) taken out, for a child process
    that needs none."""
    return {name: value for name, value in env.items() if not is_secret(name) and not name.startswith(STORAGE_PREFIXES)}


def secret_values(env: Mapping[str, str]) -> list[str]:
    """Every key value in ``env`` worth redacting (``MIN_SECRET_CHARS`` or more), longest first: a vendor's every
    credential (``OXYLABS_USERNAME``, ``BRIGHTDATA_ZONE``), the judge's, and any ``*_API_KEY``/``_TOKEN``/... name."""
    values = {
        value.strip() for name, value in env.items() if is_secret(name) and len(value.strip()) >= MIN_SECRET_CHARS
    }
    return sorted(values, key=len, reverse=True)
