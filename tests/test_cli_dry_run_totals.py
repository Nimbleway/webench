"""What `run --dry-run` says with nothing to ask. No network, no keys."""

import re
from pathlib import Path
from typing import Any

import pytest

from tests.test_cli import ENV, ROOT, RUN_DIR, FakeApi
from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env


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


@pytest.mark.parametrize(
    ("tool", "split", "check_ok", "code"), [("search", "test", True, 0), ("research", "pick", False, 1)]
)
def test_a_dry_run_that_matches_no_question_names_the_tool_and_split(
    planning: PlanApi, capsys: pytest.CaptureFixture[str], tool: str, split: str, check_ok: bool, code: int
) -> None:
    planning.judge_keys(check_ok)
    exit_code, out = dry_run(capsys, tool, split)
    filters = "(and any --labels, --ids, --tier-hint)"
    assert f"Total: 0 calls, no {tool} question in this suite matches --split {split} {filters}\n" in out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code and "run" not in planning.calls


@pytest.mark.parametrize(
    ("final", "total"),
    [
        ({"ok": 4}, "nothing left to run"),
        (
            {"ok": 9, "vendor_error": 2, "our_error": 1},
            "nothing left to run; --retry-failed asks the failed calls again (3)",
        ),
    ],
)
def test_a_dry_run_with_every_answer_final_says_what_retry_failed_would_ask(
    planning: PlanApi, capsys: pytest.CaptureFixture[str], final: dict[str, int], total: str
) -> None:
    planning.already_done = real_api.StatusCounts(**final)
    exit_code, out = dry_run(capsys)
    assert f"Total: 0 calls, {total}\n" in out
    assert exit_code == 0 and "run" not in planning.calls


def test_a_dry_run_with_only_answers_to_write_gives_their_cost(
    planning: PlanApi, capsys: pytest.CaptureFixture[str]
) -> None:
    planning.already_done = real_api.StatusCounts(ok=3)
    planning.rows = [
        real_api.VendorConfigPlan(vendor_config="exa.search@high", calls=0, estimated_cost_usd=0, estimated_seconds=0)
    ]
    planning.answer_writer_calls = 3
    planning.total_usd = 0.25
    _, out = dry_run(capsys)
    assert re.search(r"^Total: 0 calls, .*\$0\.25", out, flags=re.MULTILINE), out
