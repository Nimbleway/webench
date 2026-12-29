"""What judging a trial costs, with the web calls the judge makes itself: in the estimate, in the printed plan, in the
line after each block and at the stop price."""

import re
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import Asking, change, numbered
from tests.trial_command_fakes import ALL_KEYS, amounts, trial_project
from tests.trial_fakes import SONNET, TODAY, rule
from tests.trial_run_fakes import Made, Paid, folder_of, said
from tests.trial_stop_fakes import block_lines, run_priced, write_trial
from webench.errors import InvalidExperiment
from webench.store import RunFolder
from webench.trial.estimate import price_trial
from webench.trial.experiment import load_experiment
from webench.trial.plan import plan_trial

WEB_CALLS = r"(?i)\bweb calls\b"
NOT_COUNTED = (
    r"(?i)web calls[^.,;\n]{0,30}(?:n't|\bnot\b)[^.,;\n]{0,20}\b(?:count|includ)"
    r"|(?:n't|\bnot\b)[^.,;\n]{0,20}\b(?:count|includ)[^.,;\n]{0,40}web calls"
)
PROVIDERS_CHECK = r"(?i)\bcheck.*\bproviders\b|\bproviders\b.*\bcheck"
ON_TOP = r"(?i)\bon top\b|\bextra\b|\bin addition\b|\bbesides\b|\bnot (?:in|counted)|n't (?:in|counted)"
JUDGE_VERSION = r"[\w.-]+@\d+(?:\.\d+)*(?:\+[\w-]+)*"


def dearer_than_expected(asking: Asking) -> Made:
    """$0.28 an answer, where $0.10 is expected."""
    return Made(seconds=60.0 if asking.side == TODAY else 36.0, model_usd=0.26, web_usd=0.02)


@dataclass(frozen=True)
class Try:
    """One ``webench try`` at a stop price, and what the line after each block it asks says was spent by then."""

    max_usd: float
    spent: tuple[float, ...] = ()


@dataclass(frozen=True)
class Money:
    """Two blocks of two questions on two sides. Judging an answer is expected to cost $0.04 for tokens and ``web_usd``
    for web calls, None when the file states none. ``verdict_usd``: what the tokens do cost, None when nobody knows."""

    tries: tuple[Try, ...] = ()
    web_usd: float | None = 0.03
    verdict_usd: float | None = None
    fails_first: bool = False  # the first verdict on one answer of the first block
    servers: tuple[str, str] = ("webrouter-mcp", "webrouter-mcp")
    flags: tuple[str, ...] = ()
    checks_providers: bool = True

    def written(self, root: Path, max_usd: float = 50.0) -> Path:
        today, ash = self.servers
        return write_trial(
            root,
            judge_web_usd=self.web_usd,
            today={"name": TODAY, "webrouter": "webrouter[all]==0.20.0", "release": "0.20.0", "server": today},
            changes=[change("ash", 21, server=ash, best_gain={"latency_s": -0.5})],
            max_usd=max_usd,
        )

    def assert_planned(self, printed: str, judge_version: str) -> None:
        """The printed plan gives the amounts, the judge they are for, and what they hold and what they don't."""
        amount, web_calls = (0.32, None) if self.web_usd is None else (0.56, 0.24)
        assert amounts(printed) >= {0.80, amount, round(0.80 + amount, 2)}, printed
        assert set(re.findall(JUDGE_VERSION, printed)) == {judge_version}, printed
        lines = said(printed)
        of_web_calls = [line for line in lines if re.search(WEB_CALLS, line)]
        assert of_web_calls, printed
        assert any(web_calls in amounts(line) for line in of_web_calls) == (web_calls is not None), printed
        assert any(re.search(NOT_COUNTED, line) for line in of_web_calls) == (web_calls is None), printed
        checks = [line for line in lines if re.search(PROVIDERS_CHECK, line)]
        assert bool(checks) == self.checks_providers, printed
        assert all(re.search(ON_TOP, line) for line in checks), printed


@pytest.mark.parametrize(
    "money",
    [
        # The first stop price would just do without the judge's web calls, $0.24 in all. The last one does with them.
        pytest.param(
            Money((Try(1.84, (1.40,)), Try(2.07), Try(2.08, (2.80,)))),
            id="verdicts of unknown cost, up to a cent short and exactly",
        ),
        pytest.param(
            Money((Try(1.76, (1.32,)), Try(1.99), Try(2.00, (2.64,))), verdict_usd=0.02),
            id="verdicts of known cost, up to a cent short and exactly",
        ),
        pytest.param(
            # The failed one's tokens count as $0.04, and its web calls as anybody's.
            Money((Try(1.84, (1.34,)), Try(50.0, (2.71,))), verdict_usd=0.02, fails_first=True),
            id="a verdict that was made again",
        ),
        pytest.param(Money(web_usd=None), id="the file states no web calls"),
        pytest.param(Money(web_usd=-0.01), id="below 0"),
        pytest.param(Money(servers=("nimble-mcp", "webrouter-nimble-only")), id="one WebRouter side"),
        pytest.param(Money(servers=("nimble-mcp", "nimble-mcp"), checks_providers=False), id="no WebRouter side"),
        pytest.param(Money(flags=("--skip-provider-check",), checks_providers=False), id="no check of the providers"),
    ],
)
def test_the_judges_web_calls_count_wherever_a_trial_counts_money(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, money: Money
) -> None:
    for name in ALL_KEYS:
        monkeypatch.delenv(name, raising=False)
    root = trial_project(tmp_path, numbered(4), bars=rule(swaps=12_000))
    path = money.written(root)
    if money.web_usd is not None and money.web_usd < 0:
        with pytest.raises(InvalidExperiment, match="judge_web_usd"):
            load_experiment(path)
        assert load_experiment(replace(money, web_usd=0.0).written(root)).judge_web_usd == 0
        return

    plan = plan_trial(root, path, version=fake_version)
    estimate = price_trial(root, plan)
    each, web_calls, judging, total = (0.04, 0.0, 0.32, 1.12) if money.web_usd is None else (0.07, 0.03, 0.56, 1.36)
    assert (estimate.answers, round(estimate.answers_usd, 6)) == (8, 0.80)
    assert (round(estimate.judge_usd, 6), estimate.judge_web_usd) == (each, web_calls)
    assert (round(estimate.judging_usd, 6), round(estimate.total_usd, 6)) == (judging, total)

    paid = Paid(dearer_than_expected)
    without_keys = run_priced(paid, root, {}, capsys, str(path), "--dry-run", *money.flags)
    money.assert_planned(without_keys.after, estimate.judge_version)

    judged_badly = Asking("ash", SONNET, plan.blocks[0][0].id, 1).answer()
    paid.judge.raises = {judged_badly: "the judge's model gave no scores"} if money.fails_first else {}
    for one in money.tries:
        paid.asked.clear()
        path = money.written(root, one.max_usd)
        ran = run_priced(paid, root, ALL_KEYS, capsys, str(path), *money.flags, verdict_usd=money.verdict_usd)
        assert len(paid.asked) == 4 * len(one.spent), ran.after
        for line, spent in zip(block_lines(ran, len(one.spent)), one.spent, strict=True):
            assert spent in amounts(line), line
        assert RunFolder(folder_of(root, path) / "pass-1").scorer_versions() == [estimate.judge_version]
        paid.judge.raises = {}


@pytest.mark.parametrize(
    ("verdict_usd", "spent"),
    [pytest.param(None, (1.33, 2.73), id="unknown cost"), pytest.param(0.02, (1.27, 2.59), id="known cost")],
)
def test_nothing_is_counted_for_judging_an_answer_that_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], verdict_usd: float | None, spent: tuple[float, float]
) -> None:
    """Two blocks of four answers at $0.28. One of the first block fails, so three of it are judged."""
    root = trial_project(tmp_path, numbered(4), bars=rule(swaps=12_000))
    path = write_trial(root, judge_web_usd=0.03)
    failed = Asking("ash", SONNET, plan_trial(root, path, version=fake_version).blocks[0][0].id, 1)

    def made(asking: Asking) -> Made:
        return replace(dearer_than_expected(asking), ended="failed" if asking == failed else "ok")

    paid = Paid(made)
    ran = run_priced(paid, root, ALL_KEYS, capsys, str(path), verdict_usd=verdict_usd)

    assert ran.code in (0, 1), ran.after
    assert (len(paid.asked), len(paid.judge.scored)) == (8, 7)
    lines = block_lines(ran, 2)
    assert [usd in amounts(line) for usd, line in zip(spent, lines, strict=True)] == [True, True], lines
