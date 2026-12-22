"""The replay's planner: one side's WebRouter build planning requests offline, run in that build's environment.

Standard library, ``web_router`` and the ``webrouter_data_driven`` it may pin only, since it runs in a throwaway
environment that holds nothing else. Every connection is refused before WebRouter is imported, so no plan can reach
the web.

It is given no key. WebRouter offers a provider only when its credential is set, so each provider of the build's
tables of measured tiers gets ``PLACEHOLDER_KEY`` under the names the build itself reads: both sides plan as if every
measured provider could be called, and no placeholder can leave the process.

Its stdout carries its own lines alone (``reply_stream``): whatever a library prints goes to stderr, so a printed
JSON object is never read as a pick.

The first line it writes names the build: ``web_router.__version__``, a sha256 over the package's files (and over
``webrouter_data_driven``'s when the tables are there, as from WebRouter 0.20), its tables of measured tiers as they are
(the files its release's manifest names) and the providers assumed configured.
Then each line in, ``{"request": ..., "budget_usd": ...}``, gets one pick line out.

    python -m webench.validation.replay_worker
"""

import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, NoReturn, TextIO

WORKER_MODULE = "webench.validation.replay_worker"
DATA = Path("data") / "data_driven"  # in ``web_router``, up to WebRouter 0.19
TABLES_DATA = Path("data")  # in ``webrouter_data_driven``, which ships the tables of a later release
MANIFEST = "manifest.json"  # the release: it names the file of each table the router loads
TABLE_FILES = {"method_table": "method_table.json", "provider_table": "provider_table.json"}  # when it names none
ROUTER = "data-driven"
STATIC_FALLBACK_REASONS = {"router_timeout", "router_error", "router_invalid", "router_empty"}
ERROR_CHARS = 200
SKIPPED = {"__pycache__"}
PLACEHOLDER_KEY = "webench-replay-offline"  # noqa: S105 -- not a key: what each provider's key names are set to
ENV_TABLES = (  # in web_router.constants: per method, each provider's credential names
    "ENV_BY_PROVIDER",
    "EXTRACT_ENV_BY_PROVIDER",
    "RESEARCH_ENV_BY_PROVIDER",
    "ANSWER_ENV_BY_PROVIDER",
    "BROWSE_ENV_BY_PROVIDER",
)


def _refuse(*_: object, **__: object) -> NoReturn:
    raise OSError("no network in a replay: a plan must not reach the web")


def block_network() -> None:
    """Refuse every connection and name lookup this process tries from now on."""
    socket.socket.connect = _refuse  # type: ignore[method-assign]
    socket.socket.connect_ex = _refuse  # type: ignore[method-assign]
    socket.create_connection = _refuse
    socket.getaddrinfo = _refuse


def reply_stream() -> TextIO:
    """Stdout, for this worker's lines only. Everything else written to stdout from here on, by Python or by a C
    library, goes to stderr. As ``agent.worker.answer_stream``, which this file can't import: it runs with the
    standard library alone."""
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return replies


def package_sha256(package: Path) -> str:
    """sha256 over every file of the package (path and content, in path order), compiled files aside: two builds
    with the same code and data have the same digest."""
    digest = hashlib.sha256()
    for path in sorted(
        p for p in package.rglob("*") if p.is_file() and not SKIPPED & set(p.parts) and p.suffix != ".pyc"
    ):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build_sha256(package: Path, plugin: Path | None) -> str:
    """``package_sha256`` of ``web_router``'s package alone; with the ``webrouter_data_driven`` package ``plugin``
    that holds its tables, a sha256 over both digests."""
    if plugin is None:
        return package_sha256(package)
    return hashlib.sha256((package_sha256(package) + package_sha256(plugin)).encode()).hexdigest()


def tables_package(web_router_package: Path) -> Path | None:
    """The installed ``webrouter_data_driven`` package, when ``web_router`` ships no tables of its own and it does;
    else None."""
    if (web_router_package / DATA / MANIFEST).is_file():
        return None
    try:
        import webrouter_data_driven  # noqa: PLC0415 -- only a WebRouter that pins it has it
    except ImportError:
        return None
    # A folder of that name on the path, with no package installed, imports as a namespace with no file
    return None if webrouter_data_driven.__file__ is None else Path(webrouter_data_driven.__file__).parent


def _read(data: Path, name: str) -> Any:
    path = data / name
    return json.loads(path.read_bytes()) if path.is_file() else None


def measured_tables(data: Path) -> tuple[list[Any] | None, dict[str, Any] | None]:
    """(the method table's rows, the provider table) of the release in the folder ``data``, each None when it ships
    none: the files its manifest names, as the router itself loads them, else the usual names."""
    manifest = _read(data, MANIFEST)
    tables = (
        TABLE_FILES
        if manifest is None
        else {entry: manifest[entry]["file"] for entry in TABLE_FILES if manifest.get(entry) is not None}
    )
    loaded = {entry: _read(data, filename) for entry, filename in tables.items()}
    method_table, provider_table = loaded.get("method_table"), loaded.get("provider_table")
    return (method_table or {}).get("rows"), provider_table


def measured_providers(method_rows: list[Any] | None, provider_table: dict[str, Any] | None) -> list[str]:
    """Every provider a table of measured tiers names: a method row's ``provider``, a provider row's id's second part
    (``search:exa:exa-lite+fast``)."""
    named = {str(row["provider"]) for row in method_rows or [] if isinstance(row, dict) and "provider" in row}
    for rows in (provider_table or {}).values():
        if isinstance(rows, list):
            named |= {
                str(row["id"]).split(":")[1] for row in rows if isinstance(row, dict) and ":" in str(row.get("id"))
            }
    return sorted(named)


def assume_configured(providers: set[str], constants: object) -> list[str]:
    """Set ``PLACEHOLDER_KEY`` under every credential name ``constants`` (the build's ``web_router.constants``) gives
    each of ``providers``; the env names set, in order."""
    names = {
        name
        for table in ENV_TABLES
        for provider, env in getattr(constants, table, {}).items()
        if provider in providers and env
        for name in ((env,) if isinstance(env, str) else env)
    }
    for name in names:
        os.environ[name] = PLACEHOLDER_KEY
    return sorted(names)


def _pick(router: Any, budget_type: Any, request: str, budget_usd: float) -> dict[str, Any]:
    try:
        plan = router.plan(request, budget=budget_type(max_cost_usd=budget_usd))
    except Exception as error:  # a refused plan is reported, and the replay goes on
        why = f"{type(error).__name__}: {error}"[:ERROR_CHARS]
    else:
        decision = plan.decision
        if decision.router_timeout:
            why = "router_timeout"
        elif decision.reason in STATIC_FALLBACK_REASONS:
            why = decision.reason
        elif not decision.merged:
            why = f"no runnable backend for {plan.tool}"
        else:
            return {"tool": plan.tool, "backend": decision.merged[0], "effort": plan.params.get("effort")}
    print(f"plan failed: {why}", file=sys.stderr, flush=True)
    return {"error": why}


def main() -> None:
    replies = reply_stream()  # before the imports: a library may print as it loads
    block_network()
    import web_router  # noqa: PLC0415 -- after block_network, so nothing it does on import reaches the web
    from web_router import constants  # noqa: PLC0415
    from web_router.routing.contract import Budget  # noqa: PLC0415

    package = Path(web_router.__file__).parent
    plugin = tables_package(package)
    method_rows, provider_table = measured_tables(package / DATA if plugin is None else plugin / TABLES_DATA)
    providers = measured_providers(method_rows, provider_table)
    assume_configured(set(providers), constants)
    hello = {
        "version": web_router.__version__,
        "sha256": build_sha256(package, plugin),
        "method_table": method_rows,
        "provider_table": provider_table,
        "providers": providers,
    }
    print(json.dumps(hello), file=replies, flush=True)
    with web_router.WebRouter(router=ROUTER) as router:
        for line in sys.stdin:
            job = json.loads(line)
            print(json.dumps(_pick(router, Budget, job["request"], job["budget_usd"])), file=replies, flush=True)


if __name__ == "__main__":
    main()
