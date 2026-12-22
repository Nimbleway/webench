"""`webench run --max-usd`: no new vendor call starts once the known spend reaches the cap."""

from pathlib import Path

import pytest

from tests.fixtures import FakeClock, FakeSleeper, config, prompts
from tests.runner_fakes import OK, FakeTool, FakeVendor, MemorySink, identity, plan_for, run_paths
from webench.cli.__main__ import run as cli_run
from webench.runner.limits import Limits
from webench.runner.run import run_calls

EXA = config("exa.search@high")
UNPRICED = OK.model_copy(update={"cost_usd": None, "cost_source": None})


async def _run(tmp_path: Path, vendor: FakeVendor, max_usd: float | None, n: int = 10) -> tuple[MemorySink, str | None]:
    sink = MemorySink()
    plan = plan_for(run_paths(tmp_path), prompts(n), [EXA], sink)
    tally = await run_calls(
        plan,
        {"search": FakeTool("search", {EXA.name: vendor})},
        Limits(global_concurrency=1),
        sink,
        clock=FakeClock(),
        sleeper=FakeSleeper(),
        redact=identity,
        max_usd=max_usd,
    )
    return sink, tally.stopped


async def test_the_run_starts_no_call_once_its_spend_reaches_the_cap(tmp_path: Path) -> None:
    vendor = FakeVendor()
    sink, stopped = await _run(tmp_path, vendor, max_usd=0.05)
    assert vendor.calls == 3
    assert len(sink.done()) == 3
    assert stopped is not None and "$0.06 of the $0.05 cap" in stopped


async def test_without_a_cap_every_call_runs(tmp_path: Path) -> None:
    vendor = FakeVendor()
    sink, stopped = await _run(tmp_path, vendor, max_usd=None)
    assert (vendor.calls, stopped) == (10, None)


async def test_a_call_with_no_known_cost_is_named_in_the_stop_message(tmp_path: Path) -> None:
    vendor = FakeVendor([UNPRICED])
    _, stopped = await _run(tmp_path, vendor, max_usd=0.03)
    assert stopped is not None and "1 more call has no known cost" in stopped


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_the_cli_refuses_a_cap_that_would_never_stop(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parents[1]
    assert cli_run(["run", "search", "--suite", "v2-search", "--max-usd", value, "--dry-run"], root) == 2
    assert "max-usd" in capsys.readouterr().err
