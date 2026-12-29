"""What `run --dry-run` says with nothing to ask. No network, no keys."""

import re
from pathlib import Path
from typing import Any

import pytest

from tests.test_cli import ENV, ROOT, RUN_DIR, FakeApi
from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env

NOTHING_LEFT = "Total: 0 calls, nothing left to run"


class PlanApi(FakeApi):
    """``FakeApi`` with a plan and a check the test sets."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[real_api.VendorConfigPlan] = []
        self.already_done = real_api.StatusCounts()
        self.answer_writer_calls = 0
        self.total_usd: float | None = None

    def plan(self, root: Path, req: real_api.RunRequest, env: Any = None) -> real_api.Plan:
        return real_api.Plan(
            run_dir=RUN_DIR,
            rows=self.rows,
            already_done=self.already_done,
            answer_writer="anthropic/claude-sonnet-5-5",
            answer_writer_calls=self.answer_writer_calls,
            total_estimated_cost_usd=self.total_usd,
        )

    def judge_keys(self, ok: bool) -> None:
        self.check_results = [real_api.Check(name="judge keys", ok=ok, detail="VALAR_API_KEY looked up")]


@pytest.fixture
def planning(monkeypatch: pytest.MonkeyPatch) -> PlanApi:
    api = PlanApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return api


def dry_run(capsys: pytest.CaptureFixture[str], tool: str = "search", split: str = "test") -> tuple[int, str]:
    code = cli.run(["run", tool, "--suite", "s", "--split", split, "--dry-run"], root=ROOT)
    return code, capsys.readouterr().out


@pytest.mark.parametrize(("check_ok", "code"), [(True, 0), (False, 1)])
@pytest.mark.parametrize(
    ("tool", "split", "message"),
    [
        (
            "search",
            "test",
            "no search question in this suite matches --split test (and any --labels, --ids, --tier-hint)",
        ),
        (
            "research",
            "pick",
            "no research question in this suite matches --split pick (and any --labels, --ids, --tier-hint)",
        ),
    ],
)
def test_a_dry_run_that_matches_no_question_names_the_tool_and_split(
    planning: PlanApi,
    capsys: pytest.CaptureFixture[str],
    tool: str,
    split: str,
    message: str,
    check_ok: bool,
    code: int,
) -> None:
    planning.judge_keys(check_ok)
    exit_code, out = dry_run(capsys, tool, split)
    assert message in out
    assert "cost unknown" not in out and "nothing left to run" not in out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code and "run" not in planning.calls


@pytest.mark.parametrize(("check_ok", "code"), [(True, 0), (False, 1)])
@pytest.mark.parametrize("final", [{"ok": 3, "vendor_error": 1}, {"ok": 4}, {"vendor_error": 2}])
def test_a_dry_run_says_nothing_is_left_only_when_no_call_of_any_kind_is(
    planning: PlanApi, capsys: pytest.CaptureFixture[str], final: dict[str, int], check_ok: bool, code: int
) -> None:
    planning.judge_keys(check_ok)
    planning.already_done = real_api.StatusCounts(**final)
    exit_code, out = dry_run(capsys)
    assert NOTHING_LEFT in out
    assert "question in this suite matches" not in out and "cost unknown" not in out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code and "run" not in planning.calls

    # The same folder with the vendor's answers saved and three still to be written up.
    planning.rows = [
        real_api.VendorConfigPlan(vendor_config="exa.search@high", calls=0, estimated_cost_usd=0, estimated_seconds=0)
    ]
    planning.answer_writer_calls = 3
    planning.total_usd = 0.25
    exit_code, out = dry_run(capsys)
    assert "nothing left" not in out and "question in this suite matches" not in out
    assert re.search(r"^Total: .*\$0\.25", out, flags=re.MULTILINE), out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code and "run" not in planning.calls
