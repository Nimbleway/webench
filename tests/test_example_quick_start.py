"""The main README's quick start runs of the ``example`` suite: one dry run per tool, and none that asks nothing."""

import shlex
from pathlib import Path

from tests.test_example_docs import QUICK_START, ROOT, _section, _webench_commands
from webench import api
from webench.api import RunRequest
from webench.cli.settings import Run, Webench


def _example_runs() -> list[tuple[str, Run]]:
    """Each quick start ``webench run`` of ``example``: the command as written, and its parsed settings."""
    runs: list[tuple[str, Run]] = []
    for command in _webench_commands(_section((ROOT / "README.md").read_text(), QUICK_START)):
        run = Webench(_cli_parse_args=command).run
        if run is not None and run.suite == "example":
            runs.append((shlex.join(command), run))
    assert runs, "the quick start never runs `example`"
    return runs


def test_quick_start_dry_runs_example_for_each_tool_it_has() -> None:
    tools = {tool for suite in api.suites(ROOT) if suite.name == "example" for tool in suite.tools}
    assert tools, "the repo lists no suite named example, or it has no tools"
    dry_run_tools = {run.tool for _, run in _example_runs() if run.dry_run}
    assert tools - dry_run_tools == set(), "tools of `example` the quick start shows no --dry-run for"


def test_every_quick_start_run_of_example_asks_each_vendor_config_it_names(tmp_path: Path) -> None:
    for command, run in _example_runs():
        assert run.vendor_configs, f"webench {command}: names no --vendor-configs"
        # An empty runs folder: a plan counts only calls still to run, so a developer's own run would lower it.
        request = RunRequest(
            tool=run.tool, suite=run.suite, vendor_configs=run.vendor_configs, split=run.split, runs=tmp_path
        )
        asked = {row.vendor_config for row in api.plan(ROOT, request, {}).rows if row.calls >= 1}
        assert set(run.vendor_configs) - asked == set(), f"webench {command}: vendor configs asked no question"
