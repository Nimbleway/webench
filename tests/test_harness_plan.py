"""Setting up a harness run: its agent config, the per-question budgets drawn once from a reference run and kept in the
run folder, which failed answers a resume asks again, and the agent CLI's version."""

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock, agent_response, model_turn, prompt, response, web_call
from tests.harness_fakes import (
    BOTH,
    COST_TOLD,
    COUNTED,
    QUESTIONS,
    TIME_TOLD,
    harness_agent,
    harness_settings,
    ok_answer,
    pairs_of,
    question_budgets,
    stored_budgets,
    typical_of,
)
from tests.validation_fakes import data_sets
from webench.errors import BudgetsChanged, HarnessCliMissing, InvalidAgentConfigs, NoReferenceAnswers
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.budgets import BUDGETS_FILE, BudgetSources, Typical, draw
from webench.harness.plan import CLI_VERSION_TIMEOUT_S, answer_settings_sha256, cli_version, harness_config, redo
from webench.harness.settings import HarnessSettings
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, Harness, HarnessSetup, Response
from webench.store import append_jsonl
from webench.validation.config import SideBuild
from webench.validation.manifest import open_validation

ROOT = Path(__file__).resolve().parents[1]
HARNESS_FILE = ROOT / "harness_configs.toml"
BUILD = SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0")


def _failed(prompt_id: str, config: AgentConfig) -> Response:
    """A failed answer that still spent a lot and took long."""
    return agent_response(
        prompt_id, config, steps=[model_turn(0.5, latency_s=400.0), web_call(cost=3.0)], status="vendor_error"
    )


def _reference(path: Path, *, counted: bool = True) -> Path:
    """A reference validation folder at ``path``. With ``counted``, its no-budget nimble-mcp config answered A
    (web 0.01 + 0.02, turns 12 + 18 s), B (web 0.03 and an unpriced call, turn 10 s), C (ok, then a final failure)
    and D (a failure, then a final ok: web 0.06, turn 20 s). Its other configs answer with large costs and times."""
    counted_config = harness_agent(COUNTED)
    told = harness_agent(COST_TOLD)
    webrouter = harness_agent(HarnessArm(harness="claude-code", server="webrouter-mcp"))
    configs = [counted_config, told, webrouter] if counted else [told, webrouter]
    root, suite = data_sets(path.parent / f"{path.name}-data")
    folder = open_validation(
        path,
        suite,
        prompts=[prompt(prompt_id) for prompt_id in "ABCD"],
        configs=configs,
        requirements=["anthropic==2.18.0"],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    lines: list[Response] = []
    if counted:
        lines += [
            ok_answer("A", counted_config, [12.0, 18.0], [0.01, 0.02]),
            ok_answer("B", counted_config, [10.0], [0.03, None]),
            ok_answer("C", counted_config, [50.0], [0.0]),
            _failed("D", counted_config),
        ]
    for prompt_id in "ABCD":
        lines.append(ok_answer(prompt_id, told, [900.0], [5.0]))
        lines.append(ok_answer(prompt_id, webrouter, [700.0], [7.0]))
    if counted:
        lines += [_failed("C", counted_config), ok_answer("D", counted_config, [20.0], [0.06])]
    for line in lines:
        append_jsonl(folder.responses, line)
    return path


def _with_seed(settings: HarnessSettings, kind: str, seed: int) -> HarnessSettings:
    draws = settings.budgets.model_copy(
        update={kind: getattr(settings.budgets, kind).model_copy(update={"seed": seed})}
    )
    return settings.model_copy(update={"budgets": draws})


def test_harness_config_names_and_prices_the_config_from_both_settings_files() -> None:
    settings = harness_settings()
    prompt_sha256 = hashlib.sha256(settings.wording.prompt.encode()).hexdigest()

    plain = harness_config(settings, "claude-sonnet-5-5", COUNTED, BUILD, "2.1.341 (Claude Code)")
    assert plain == AgentConfig(
        name="claude-sonnet-5-5.claude-code.nimble-mcp",
        model="claude-sonnet-5-5",
        side=None,
        budget_usd=1.0,
        price_in_per_m=2.0,
        price_out_per_m=10.0,
        webrouter="webrouter[all]==0.18.0",
        router="data-driven",
        release="0.18.0",
        max_calls=10,
        max_turns=14,
        prompt_sha256=prompt_sha256,
        loop="harness-1",
        arm="webrouter",
        search_fee_usd=0.0,
        harness=HarnessSetup(
            harness="claude-code",
            server="nimble-mcp",
            cost_budget="none",
            time_budget="none",
            cli_version="2.1.341 (Claude Code)",
            settings_sha256=answer_settings_sha256(settings, COUNTED, "claude-sonnet-5-5"),
        ),
    )

    # The router comes from the harness settings' webrouter server; the call and turn limits no CLI obeys are fixed.
    learned = settings.model_copy(update={"webrouter": settings.webrouter.model_copy(update={"router": "learned"})})
    build = SideBuild(webrouter="built:0.18.0+cd", release="0.2.1")
    both = harness_config(learned, "gpt-6.2-astra", BOTH, build, "codex-cli 0.98.0")
    assert both == AgentConfig(
        name="gpt-6.2-astra.codex.webrouter-mcp.cost-enforced.time-told",
        model="gpt-6.2-astra",
        side=None,
        budget_usd=1.0,
        price_in_per_m=10.0,
        price_out_per_m=50.0,
        webrouter="built:0.18.0+cd",
        router="learned",
        release="0.2.1",
        max_calls=10,
        max_turns=14,
        prompt_sha256=prompt_sha256,
        loop="harness-1",
        arm="webrouter",
        search_fee_usd=0.0,
        harness=HarnessSetup(
            harness="codex",
            server="webrouter-mcp",
            cost_budget="enforced",
            time_budget="told",
            cli_version="codex-cli 0.98.0",
            settings_sha256=answer_settings_sha256(learned, BOTH, "gpt-6.2-astra"),
        ),
    )
    cost_only = harness_config(settings, "claude-sonnet-5-5", COST_TOLD, BUILD, "2.1.341")
    assert cost_only.name == "claude-sonnet-5-5.claude-code.nimble-mcp.cost-told"
    time_only = harness_config(settings, "claude-sonnet-5-5", TIME_TOLD, BUILD, "2.1.341")
    assert time_only.name == "claude-sonnet-5-5.claude-code.nimble-mcp.time-told"

    with pytest.raises(InvalidAgentConfigs, match="no-such-model"):
        harness_config(settings, "no-such-model", COUNTED, BUILD, "2.1.341")


def test_harness_configs_differ_in_hash_by_cli_version_server_budget_and_settings() -> None:
    settings = harness_settings()

    def config(arm: HarnessArm = COUNTED, version: str = "2.1.341", edited: HarnessSettings = settings) -> AgentConfig:
        return harness_config(edited, "claude-sonnet-5-5", arm, BUILD, version)

    base = agent_config_hash(config())
    assert agent_config_hash(config()) == base
    variants = [
        config(version="2.1.342"),
        config(arm=HarnessArm(harness="claude-code", server="webrouter-mcp")),
        config(arm=COST_TOLD),
        config(arm=HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="enforced")),
        config(arm=TIME_TOLD),
        config(edited=settings.model_copy(update={"timeout_s": settings.timeout_s + 1})),
    ]
    hashes = [agent_config_hash(variant) for variant in variants]
    assert hashes
    assert base not in hashes
    assert len(set(hashes)) == len(variants)


def test_the_typical_values_take_the_no_budget_nimble_answers_of_the_reference_run(tmp_path: Path) -> None:
    reference = _reference(tmp_path / "ref")
    typical = typical_of(reference, tmp_path / "run")
    assert typical.answers == 3
    assert typical.cost_usd == pytest.approx(0.04)
    assert typical.time_s == pytest.approx(900.0)  # every final answer of the cost-told nimble config
    assert isinstance(typical, Typical)

    budgets_only = _reference(tmp_path / "budgets-only", counted=False)
    with pytest.raises(NoReferenceAnswers) as raised:
        typical_of(budgets_only, tmp_path / "budgets-only-run")
    assert str(budgets_only) in str(raised.value)


def test_question_budgets_draws_once_from_the_reference_and_keeps_the_draw(tmp_path: Path) -> None:
    settings = harness_settings()
    reference = _reference(tmp_path / "ref")
    folder = tmp_path / "run" / "nested"

    assert question_budgets(folder, QUESTIONS, COUNTED, BudgetSources(reference=tmp_path / "missing"), settings) == {}
    assert not (folder / BUDGETS_FILE).exists()

    # The reference given through a detour: the file names the folder itself.
    detour = tmp_path / "ref" / ".." / "ref"
    both = question_budgets(folder, QUESTIONS, BOTH, BudgetSources(reference=detour), settings)
    stored = stored_budgets(folder)
    assert stored.source == str(reference.resolve())
    assert (stored.cost_seed, stored.time_seed) == (settings.budgets.cost.seed, settings.budgets.time.seed)
    assert stored.typical.answers == 3
    assert stored.typical.cost_usd == pytest.approx(0.04) and stored.typical.time_s == pytest.approx(900.0)
    typical = stored.typical
    assert typical.cost_usd is not None and typical.time_s is not None
    drawn_cost = draw(pairs_of(QUESTIONS), typical.cost_usd, settings.budgets.cost)
    drawn_time = draw(pairs_of(QUESTIONS), typical.time_s, settings.budgets.time)
    assert stored.budgets == {
        p.id: QuestionBudget(cost_usd=drawn_cost[p.id], time_s=drawn_time[p.id]) for p in QUESTIONS
    }
    assert both == stored.budgets
    assert len(set(drawn_cost.values())) > 1  # each question its own budget, not the typical one

    cost = question_budgets(folder, QUESTIONS, COST_TOLD, BudgetSources(reference=reference), settings)
    assert cost == {p.id: QuestionBudget(cost_usd=drawn_cost[p.id], time_s=None) for p in QUESTIONS}
    timed = question_budgets(folder, QUESTIONS, TIME_TOLD, BudgetSources(reference=reference), settings)
    assert timed == {p.id: QuestionBudget(cost_usd=None, time_s=drawn_time[p.id]) for p in QUESTIONS}
    assert stored_budgets(folder) == stored


def test_question_budgets_refuses_a_changed_reference_seed_or_question_set(tmp_path: Path) -> None:
    settings = harness_settings()
    reference = _reference(tmp_path / "ref")
    folder = tmp_path / "run"
    first = question_budgets(folder, QUESTIONS, BOTH, BudgetSources(reference=reference), settings)
    assert first

    # A resume reads the file back rather than drawing again.
    stored = stored_budgets(folder)
    edited: dict[str, Any] = {
        question_id: QuestionBudget(cost_usd=(budget.cost_usd or 0) * 10, time_s=(budget.time_s or 0) * 10)
        for question_id, budget in stored.budgets.items()
    }
    (folder / BUDGETS_FILE).write_text(stored.model_copy(update={"budgets": edited}).model_dump_json())
    assert question_budgets(folder, QUESTIONS, BOTH, BudgetSources(), settings) == edited
    assert question_budgets(folder, QUESTIONS, BOTH, BudgetSources(reference=reference), settings) == edited
    assert question_budgets(folder, QUESTIONS[:2], COST_TOLD, BudgetSources(), settings) == {
        p.id: QuestionBudget(cost_usd=edited[p.id].cost_usd, time_s=None) for p in QUESTIONS[:2]
    }

    other = _reference(tmp_path / "other-ref")
    with pytest.raises(BudgetsChanged):
        question_budgets(folder, QUESTIONS, BOTH, BudgetSources(reference=other), settings)
    with pytest.raises(BudgetsChanged):
        question_budgets(
            folder,
            QUESTIONS,
            BOTH,
            BudgetSources(reference=reference),
            _with_seed(settings, "cost", settings.budgets.cost.seed + 1),
        )
    with pytest.raises(BudgetsChanged):
        question_budgets(
            folder,
            QUESTIONS,
            BOTH,
            BudgetSources(reference=reference),
            _with_seed(settings, "time", settings.budgets.time.seed + 1),
        )
    with pytest.raises(BudgetsChanged):
        question_budgets(folder, [*QUESTIONS, prompt("p6", "search")], BOTH, BudgetSources(), settings)

    with pytest.raises(NoReferenceAnswers, match="--budgets-from"):
        question_budgets(tmp_path / "fresh", QUESTIONS, COST_TOLD, BudgetSources(), settings)
    assert not (tmp_path / "fresh" / BUDGETS_FILE).exists()


def test_redo_asks_again_only_lost_answers_and_retryable_failures() -> None:
    failed = response("q1", status="vendor_error", error="HTTP 500 from the proxy")
    cases = [
        (response("q1", status="ok"), False, False),
        (response("q1", status="our_error", error="worker crashed"), True, True),
        (response("q1", status="pending"), True, True),
        (failed, False, True),
        (failed.model_copy(update={"error": "the run hit a timeout"}), False, True),
        (failed.model_copy(update={"error": None}), False, True),
        (failed.model_copy(update={"error": "timeout: stopped at its time limit after 1800 seconds"}), False, False),
        (failed.model_copy(update={"error": "isolation: called WebSearch"}), False, False),
    ]
    assert cases
    for line, without_retry, with_retry in cases:
        assert redo(line, retry_failed=False) is without_retry, (line.status, line.error)
        assert redo(line, retry_failed=True) is with_retry, (line.status, line.error)


class _Run:
    """A stand-in for subprocess.run: records each call, then answers or raises as told."""

    def __init__(self, stdout: str = "", returncode: int = 0, raises: Exception | None = None) -> None:
        self.stdout, self.returncode, self.raises = stdout, returncode, raises
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def __call__(self, args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(args, self.returncode, stdout=self.stdout, stderr="")


def test_cli_version_reads_the_installed_cli_or_says_it_is_missing() -> None:
    expected_kwargs = {"capture_output": True, "text": True, "timeout": CLI_VERSION_TIMEOUT_S, "check": False}
    claude = _Run("2.1.341 (Claude Code)\n")
    assert cli_version("claude-code", run=claude) == "2.1.341 (Claude Code)"
    assert claude.calls == [(["claude", "--version"], expected_kwargs)]
    codex = _Run("  codex-cli 0.98.0  \nsome notice\n")
    assert cli_version("codex", run=codex) == "codex-cli 0.98.0"
    assert codex.calls == [(["codex", "--version"], expected_kwargs)]

    missing: list[tuple[Harness, str, _Run]] = [
        ("claude-code", "claude", _Run(raises=FileNotFoundError("claude"))),
        ("codex", "codex", _Run(raises=subprocess.TimeoutExpired(["codex", "--version"], CLI_VERSION_TIMEOUT_S))),
        ("claude-code", "claude", _Run("2.1.341 (Claude Code)\n", returncode=1)),
        ("codex", "codex", _Run(" \n\n")),
    ]
    assert missing
    for harness, cli, run in missing:
        with pytest.raises(HarnessCliMissing, match=cli):
            cli_version(harness, run=run)
        assert len(run.calls) == 1
