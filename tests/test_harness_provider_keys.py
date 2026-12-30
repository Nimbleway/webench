"""The key names of a WebRouter build: every env name its own credential tables give a backend its router can pick,
read inside the build's environment (``python -m webench.harness.providers --key-names``), so the server and the
provider check get the keys of the build that runs them, not of webench's own WebRouter."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from web_router.constants import (
    BROWSE_ENV_BY_PROVIDER,
    ENV_BY_PROVIDER,
    EXTRACT_ENV_BY_PROVIDER,
    RESEARCH_ENV_BY_PROVIDER,
)
from web_router.constants_live_data import EXTRACT_ALT_ENV_BY_PROVIDER
from web_router.routing.data_driven.methods import shipped_methods

from tests.harness_fakes import KEYS, WEBROUTER, FakeAgent, FakeEnvironment, make_root, plan_for
from webench.api.harness_run import ask_harness
from webench.harness.providers import installed_backends, key_names_of_installed_build

KEY_NAMES_TIMEOUT_S = 60.0


def named_keys(provider: str) -> set[str]:
    """Every env name WebRouter's own credential tables give ``provider``, for any method."""
    search = ENV_BY_PROVIDER.get(provider)
    tables = (EXTRACT_ENV_BY_PROVIDER, EXTRACT_ALT_ENV_BY_PROVIDER, RESEARCH_ENV_BY_PROVIDER, BROWSE_ENV_BY_PROVIDER)
    return {*((search,) if search else ()), *(name for table in tables for name in table.get(provider, ()))}


MEASURED_KEYS = {name for row in shipped_methods().rows for name in named_keys(row.provider)}


def test_the_installed_builds_measured_backends_include_the_ones_the_old_key_list_lacked() -> None:
    assert {
        "FIRECRAWL_API_KEY",
        "BRIGHTDATA_API_TOKEN",
        "BRIGHTDATA_ZONE",
        "OXYLABS_USERNAME",
        "OXYLABS_PASSWORD",
        "BROWSERBASE_API_KEY",
        "DEEPSEEK_API_KEY",
        "BROWSER_USE_API_KEY",
    } <= MEASURED_KEYS
    assert key_names_of_installed_build() == sorted(MEASURED_KEYS)


def test_a_build_whose_table_is_a_package_of_its_own_is_read_from_there(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [SimpleNamespace(method="search", provider="exa")]
    package = SimpleNamespace(shipped_methods=lambda: SimpleNamespace(rows=rows))
    monkeypatch.setitem(sys.modules, "webrouter_data_driven.methods", package)
    assert installed_backends() == rows
    assert key_names_of_installed_build() == ["EXA_API_KEY"]


def test_the_key_names_mode_prints_the_installed_builds_names_one_per_line() -> None:
    printed = subprocess.run(
        [sys.executable, "-m", "webench.harness.providers", "--key-names"],
        capture_output=True,
        text=True,
        check=True,
        timeout=KEY_NAMES_TIMEOUT_S,
    )

    assert printed.stdout.splitlines() == sorted(MEASURED_KEYS)


def test_every_measured_backends_key_reaches_the_webrouter_server_when_set(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan_ = plan_for(root, WEBROUTER, limit=1)
    agent = FakeAgent([p.text for p in plan_.prompts], server="webrouter")
    env = {**KEYS, **{name: f"set-{name.lower()}-0000" for name in MEASURED_KEYS}}

    ask_harness(root, plan_, env, run=agent, environment=FakeEnvironment(key_names=sorted(MEASURED_KEYS)))

    assert len(agent.seen) == 1
    assert {name: agent.seen[0].env.get(name) for name in MEASURED_KEYS} == {name: env[name] for name in MEASURED_KEYS}
