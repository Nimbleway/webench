"""The main README's quick start runs of the ``example`` suite: one dry run per tool, and none that asks nothing."""

from pathlib import Path

from tests.readme_commands import ROOT, quick_start_commands
from webench import api
from webench.api import RunRequest
from webench.cli.settings import Run


def _example_runs() -> list[tuple[str, Run]]:
    """Each quick start ``webench run`` of ``example``: the command as written, and its parsed settings."""
    runs = [(line, command.run) for line, command in quick_start_commands() if command.run]
    runs = [(line, run) for line, run in runs if run.suite == "example"]
    assert runs, "the quick start never runs `example`"
    return runs


def test_quick_start_dry_runs_example_for_each_tool_it_has() -> None:
    tools = {tool for suite in api.suites(ROOT) if suite.name == "example" for tool in suite.tools}
    assert tools, "the repo lists no suite named example, or it has no tools"
    dry_run_tools = {run.tool for _, run in _example_runs() if run.dry_run}
    assert tools - dry_run_tools == set(), "tools of `example` the quick start shows no --dry-run for"


def test_every_quick_start_run_of_example_asks_each_vendor_config_it_names(tmp_path: Path) -> None:
    for command, run in _example_runs():
        assert run.vendor_configs, f"{command}: names no --vendor-configs"
        # An empty runs folder: a plan counts only calls still to run, so a developer's own run would lower it.
        request = RunRequest(
            tool=run.tool, suite=run.suite, vendor_configs=run.vendor_configs, split=run.split, runs=tmp_path
        )
        asked = {row.vendor_config for row in api.plan(ROOT, request, {}).rows if row.calls >= 1}
        assert set(run.vendor_configs) - asked == set(), f"{command}: vendor configs asked no question"
