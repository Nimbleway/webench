"""``--check-keys``: one search on each vendor a run would call, so a key the vendor no longer takes is found before
any paid call, not halfway through a run. A key is NO only when the vendor refuses it (auth or credit); a timeout or
an outage is noted, not held against the key. Each probe is one paid search, a fraction of a cent."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager
from typing import Any

from webench.api.models import Check, Env
from webench.config import VendorConfig, VendorConfigs
from webench.vendors.errors import VendorFailure, classify_failure
from webench.vendors.keys import secret_values, vendor_key_missing

PROBE_QUERY = "web search benchmark"
REFUSED_KINDS = frozenset({"auth", "credit"})

Search = Callable[[VendorConfig, str], Awaitable[Any]]
"""Exactly one search on a vendor config."""

Searcher = Callable[[Env, VendorConfigs], AbstractAsyncContextManager[Search]]
"""Opens ``Search`` for a probe, and closes what it holds when the probe is done."""


def probe_configs(configs: VendorConfigs, selected: Iterable[VendorConfig], env: Env) -> list[VendorConfig]:
    """One search config for each vendor of ``selected`` whose key is set: a selected one, else the vendor's first in
    the file. A vendor without its key is the vendor keys check's NO; one with no search config can't be probed."""
    chosen = list(selected)
    searches = [config for config in (*chosen, *configs.configs.values()) if config.tool == "search"]
    vendors = dict.fromkeys(config.vendor for config in chosen if vendor_key_missing(config.vendor, env) is None)
    return [
        found
        for vendor in vendors
        if (found := next((config for config in searches if config.vendor == vendor), None)) is not None
    ]


async def _probe(search: Search, config: VendorConfig, secrets: tuple[str, ...]) -> VendorFailure | None:
    try:
        await search(config, PROBE_QUERY)
    except Exception as error:  # every failure is classified: a probe never ends the check
        return classify_failure(error, secrets)
    return None


async def _probe_all(searcher: Searcher, env: Env, configs: VendorConfigs, probes: list[VendorConfig]) -> Check:
    secrets = tuple(secret_values(env))
    async with searcher(env, configs) as search:
        failures = await asyncio.gather(*(_probe(search, config, secrets) for config in probes))
    refused = [
        f"{config.vendor} refused ({failure.kind}, HTTP {failure.status_code}): {failure.message}"
        for config, failure in zip(probes, failures, strict=True)
        if failure is not None and failure.kind in REFUSED_KINDS
    ]
    unsure = [
        f"{config.vendor} not checked ({failure.kind})"
        for config, failure in zip(probes, failures, strict=True)
        if failure is not None and failure.kind not in REFUSED_KINDS
    ]
    answered = [config.vendor for config, failure in zip(probes, failures, strict=True) if failure is None]
    detail = "; ".join([*refused, *unsure, *([f"answered: {', '.join(answered)}"] if answered else [])])
    return Check(name="live keys", ok=not refused, detail=detail or "no vendor to probe")


def probe_keys(searcher: Searcher, env: Env, configs: VendorConfigs, selected: Iterable[VendorConfig]) -> Check:
    """The live keys check: NO naming each vendor that refused its key."""
    return asyncio.run(_probe_all(searcher, env, configs, probe_configs(configs, selected, env)))
