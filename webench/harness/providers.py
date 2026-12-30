"""The provider check: before a WebRouter arm asks anything, one small real call to every backend its build's
router can pick (a search or an extract; a research or browse job submitted, not waited on). A failure not on the
known-fail list stops the run. ``python -m webench.harness.providers`` runs it in the build's environment, and with
``--key-names`` prints the env names of those backends' keys, read from that build's own tables."""

import argparse
import importlib
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import web_router
from pydantic import TypeAdapter
from web_router.constants import (
    BROWSE_ENV_BY_PROVIDER,
    ENV_BY_PROVIDER,
    EXTRACT_ENV_BY_PROVIDER,
    RESEARCH_ENV_BY_PROVIDER,
)
from web_router.constants_live_data import EXTRACT_ALT_ENV_BY_PROVIDER
from web_router.prices import estimate as list_price

from webench.harness.proxy.pricing import Estimate
from webench.harness.settings import ProviderCheckSettings, load_harness_settings
from webench.models import Record
from webench.secrets import redactor
from webench.vendors.keys import secret_values

NOTE_MAX_CHARS = 160
BROWSE_TASK = "Open the page and report its title."
NOT_SERVED = "ProviderNotFoundError"  # WebRouter's error for a provider it serves under no such name for that method
RETRIED = frozenset({"search", "extract"})  # a research or browse submission may be billed: it is never sent again


METHOD_TABLES = ("webrouter_data_driven.methods", "web_router.routing.data_driven.methods")
"""The modules that ship a build's method table: from WebRouter 0.20 a package of its own, before it WebRouter."""


class Backend(Protocol):
    """A row of a build's method table, as far as this check reads it."""

    @property
    def method(self) -> str: ...

    @property
    def provider(self) -> str: ...


def installed_backends() -> Sequence[Backend]:
    """The installed build's method table."""
    newest, before = METHOD_TABLES
    try:
        module = importlib.import_module(newest)
    except ModuleNotFoundError as error:
        if error.name not in (newest, newest.partition(".")[0]):
            raise
        module = importlib.import_module(before)
    rows: Sequence[Backend] = module.shipped_methods().rows
    return rows


_ENV_BY_PROVIDER: tuple[Mapping[str, Sequence[str]], ...] = (
    {provider: (name,) for provider, name in ENV_BY_PROVIDER.items() if name},
    EXTRACT_ENV_BY_PROVIDER,
    EXTRACT_ALT_ENV_BY_PROVIDER,
    RESEARCH_ENV_BY_PROVIDER,
    BROWSE_ENV_BY_PROVIDER,
)
"""WebRouter's own tables of which env names hold each provider's credential, one per method."""


def key_names_of_installed_build() -> list[str]:
    """Every env name the installed WebRouter's credential tables give a backend of its method table, sorted: what
    the WebRouter arm's server and the provider check get, so every backend its router can pick can be called."""
    providers = {row.provider for row in installed_backends()}
    return sorted({name for table in _ENV_BY_PROVIDER for p in providers for name in table.get(p, ())})


class ProviderResult(Record):
    """One attempt at a backend's check: ``ok`` None when the build serves no such backend for that method."""

    method: str
    provider: str
    ok: bool | None
    note: str
    seconds: float
    known: bool = False  # on the known-fail list
    list_price_usd: float | None = None  # WebRouter's list price of the backend's default call; None: not listed
    retry: bool = False  # the second attempt, after the first failed: both were sent, and either may be billed


RESULTS = TypeAdapter(list[ProviderResult])
"""The ``--out`` file: every attempt."""


class _Outcome(Record):
    ok: bool
    note: str


def _search(router: Any, provider: str, settings: ProviderCheckSettings) -> _Outcome:
    found = router.search(settings.query, provider=provider, max_results=1, data_apis=False)
    return _Outcome(ok=bool(found.results), note=f"{len(found.results)} results")


def _extract(router: Any, provider: str, settings: ProviderCheckSettings) -> _Outcome:
    found = router.extract(settings.url, provider=provider, data_apis=False)
    return _Outcome(ok=bool(found.documents), note=f"{len(found.documents)} docs")


def _research(router: Any, provider: str, settings: ProviderCheckSettings) -> _Outcome:
    router.submit_research(settings.query, provider=provider, effort="low")
    return _Outcome(ok=True, note="job accepted")


def _browse(router: Any, provider: str, settings: ProviderCheckSettings) -> _Outcome:
    router.submit_browse(BROWSE_TASK, provider=provider, start_url=settings.url, max_steps=1)
    return _Outcome(ok=True, note="task accepted")


CALLS: Mapping[str, Callable[[Any, str, ProviderCheckSettings], _Outcome]] = MappingProxyType(
    {"search": _search, "extract": _extract, "research": _research, "browse": _browse}
)


def provider_table(
    rows: Iterable[Backend], settings: ProviderCheckSettings, *, only: str | None = None
) -> dict[str, list[str]]:
    """``{method: sorted providers}`` from a router build's method table rows, plus the extra search routes; with
    ``only``, that provider's methods alone."""
    by: dict[str, set[str]] = {}
    for row in rows:
        by.setdefault(row.method, set()).add(row.provider)
    by.setdefault("search", set()).update(settings.extra_search)
    return {
        method: sorted(kept)
        for method, providers in by.items()
        if (kept := providers if only is None else providers & {only})
    }


def _check_one(
    router: Any,
    method: str,
    provider: str,
    settings: ProviderCheckSettings,
    redact: Callable[[str], str],
    estimate: Estimate,
    retry: bool,
) -> ProviderResult:
    known = f"{method}:{provider}" in settings.known_fail
    started = time.monotonic()
    try:
        outcome = CALLS[method](router, provider, settings)
    except Exception as e:  # noqa: BLE001 -- every failure is a row of the report
        if type(e).__name__ == NOT_SERVED:
            note = f"n/a: the build doesn't serve {method} under the name {provider}"
            return ProviderResult(method=method, provider=provider, ok=None, note=note, seconds=0.0, known=known)
        outcome = _Outcome(ok=False, note=f"{type(e).__name__}: {redact(str(e))[:NOTE_MAX_CHARS]}")
    return ProviderResult(
        method=method,
        provider=provider,
        ok=outcome.ok,
        note=outcome.note.replace("\n", " "),
        seconds=time.monotonic() - started,
        known=known,
        list_price_usd=estimate(provider, method, None),
        retry=retry,
    )


def check_providers(
    router: Any,
    table: Mapping[str, Sequence[str]],
    settings: ProviderCheckSettings,
    *,
    redact: Callable[[str], str],
    sleep: Callable[[float], None],
    estimate: Estimate,
) -> list[ProviderResult]:
    """One call per (method, provider) on ``router`` (a ``web_router.WebRouter``), ``settings.workers`` at a time;
    a search or extract failure not on the known-fail list is tried once more after ``retry_wait_s``, its row
    (``retry``) after every first attempt's. Each result carries the backend's list price from ``estimate``. Errors
    are described through ``redact``."""

    def check(job: tuple[str, str], retry: bool = False) -> ProviderResult:
        return _check_one(router, *job, settings, redact, estimate, retry)

    jobs = [(method, provider) for method, providers in table.items() for provider in providers]
    with ThreadPoolExecutor(settings.workers) as pool:
        results = list(pool.map(check, jobs))
        retry = [(r.method, r.provider) for r in failing(results) if r.method in RETRIED]  # a transient blip
        if not retry:
            return results
        sleep(settings.retry_wait_s)
        return results + list(pool.map(lambda job: check(job, retry=True), retry))


def submitted(results: Sequence[ProviderResult]) -> list[ProviderResult]:
    """The attempts whose call was sent (all but the backends the build doesn't serve): each may have been billed."""
    return [r for r in results if r.ok is not None]


def _last_attempts(results: Sequence[ProviderResult]) -> list[ProviderResult]:
    """Each backend's last attempt, in the order of its first."""
    return list({(r.method, r.provider): r for r in results}.values())


def failing(results: Sequence[ProviderResult]) -> list[ProviderResult]:
    """The backends whose last attempt failed and that aren't on the known-fail list: any one stops the run."""
    return [r for r in _last_attempts(results) if r.ok is False and not r.known]


def _tag(result: ProviderResult) -> str:
    if result.ok is None:
        return "N/A"
    if result.ok:
        return "OK"
    return "KNOWN" if result.known else "FAIL"


def main(argv: list[str] | None = None) -> int:
    """``--key-names``: prints ``key_names_of_installed_build``, one per line. ``--settings <harness_configs.toml>
    --out <json>``: checks the installed build (``--only <provider>``: that provider's backends alone), writes every
    result to ``--out``, prints one line per backend and a last ``PROVIDERS_OK`` or ``PROVIDERS_FAIL`` line; exit 1
    on a failure not on the known-fail list."""
    parser = argparse.ArgumentParser(prog="python -m webench.harness.providers")
    parser.add_argument("--key-names", action="store_true", help="print the build's provider key names and exit")
    parser.add_argument("--settings", type=Path, help="the harness settings file")
    parser.add_argument("--out", type=Path, help="where the results are written, as JSON")
    parser.add_argument("--only", help="check only this provider's backends")
    args = parser.parse_args(argv)
    if args.key_names:
        print("\n".join(key_names_of_installed_build()))
        return 0
    if args.settings is None or args.out is None:
        parser.error("--settings and --out are required without --key-names")
    settings = load_harness_settings(args.settings).provider_check
    results = check_providers(
        web_router.WebRouter(),
        provider_table(installed_backends(), settings, only=args.only),
        settings,
        redact=redactor(secret_values(os.environ)),
        sleep=time.sleep,
        estimate=list_price,
    )
    args.out.write_bytes(RESULTS.dump_json(results, indent=1))
    for r in sorted(results, key=lambda r: (r.method, r.provider)):
        print(f"{_tag(r):5} {r.method:8} {r.provider:13} {r.seconds:5.1f}s  {'retry: ' if r.retry else ''}{r.note}")
    last = _last_attempts(results)
    counted = f"({sum(r.ok is True for r in last)}/{sum(r.ok is not None for r in last)} ok)"
    if bad := failing(results):
        print(f"PROVIDERS_FAIL {','.join(f'{r.method}:{r.provider}' for r in bad)} {counted}")
        return 1
    print(f"PROVIDERS_OK {counted}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
