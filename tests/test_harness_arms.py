"""A harness arm's budgets, the prompt its agent is asked, and when its run is stopped."""

from pathlib import Path

import pytest

from webench.errors import InvalidHarnessSettings
from webench.harness.arms import HarnessArm, QuestionBudget, harness_prompt, time_limit_s
from webench.harness.settings import load_harness_settings

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = ROOT / "harness_configs.toml"

PROMPT_HEAD = (
    "Answer the question. Use your web tools to find current facts. Be specific, give the exact facts asked for, "
    "and cite the URLs you rely on.\n\nQuestion:\n"
)
SAFETY = (
    "Read only: do not log in, create accounts, buy, book, submit or send any form or message, upload or download "
    "files, or change anything on any site."
)


def test_load_harness_settings_reads_the_file_and_refuses_a_missing_broken_or_unknown_setting(tmp_path: Path) -> None:
    loaded = load_harness_settings(SETTINGS_FILE)
    assert loaded.timeout_s == 1800
    assert loaded.time_cap_x == 2.0
    assert loaded.nimble.url == "https://mcp.nimbleway.com/mcp"
    assert (loaded.webrouter.served, loaded.webrouter.hidden, loaded.webrouter.strip) == ([], [], {})
    assert loaded.webrouter_setups["planned-methods"].strip == {"web_run": ["max_cost_usd", "time_limit_s"]}
    assert loaded.nimble_only.strip["web_run"] == ["max_cost_usd", "time_limit_s", "provider"]

    shipped = SETTINGS_FILE.read_text()
    assert "[nimble]\n" in shipped
    bad_files = {
        "missing.toml": None,
        "not-toml.toml": "timeout_s = = 1\n",
        "unknown-top.toml": shipped + "\nfoo = 1\n",
        "unknown-nested.toml": shipped.replace("[nimble]\n", "[nimble]\nextra = 1\n", 1),
    }
    assert bad_files
    for name, text in bad_files.items():
        path = tmp_path / name
        if text is not None:
            path.write_text(text)
        with pytest.raises(InvalidHarnessSettings) as raised:
            load_harness_settings(path)
        assert str(path) in str(raised.value), name


@pytest.mark.parametrize(
    ("arm", "question", "budget", "expected"),
    [
        (
            HarnessArm(harness="claude-code", server="nimble-mcp"),
            "Who won?",
            QuestionBudget(),
            PROMPT_HEAD + "Who won?\n\n" + SAFETY,
        ),
        (
            HarnessArm(harness="codex", server="webrouter-mcp", cost_budget="enforced"),
            "What is the capital of Peru?",
            QuestionBudget(cost_usd=0.08),
            PROMPT_HEAD + "What is the capital of Peru?\n\n" + SAFETY,
        ),
        (
            HarnessArm(harness="codex", server="webrouter-mcp", cost_budget="told"),
            "Who won?",
            QuestionBudget(cost_usd=0.08),
            PROMPT_HEAD
            + "Who won?\n\n"
            + SAFETY
            + "\n\nYou have a web budget of $0.080 for this question. Your web tool calls are billed at list prices, "
            "and a call that would go over the budget is refused.",
        ),
        (
            HarnessArm(harness="claude-code", server="nimble-mcp", time_budget="told"),
            "Who won?",
            QuestionBudget(time_s=95.0),
            PROMPT_HEAD
            + "Who won?\n\n"
            + SAFETY
            + " You have a time budget of 95 seconds for this question. Answer within it: a run that takes more "
            "than 190 seconds is stopped and counts as no answer.",
        ),
        (
            HarnessArm(harness="codex", server="webrouter-nimble-only", cost_budget="told", time_budget="told"),
            "Which team leads?",
            QuestionBudget(cost_usd=0.25, time_s=40.0),
            PROMPT_HEAD
            + "Which team leads?\n\n"
            + SAFETY
            + "\n\nYou have a web budget of $0.250 for this question. Your web tool calls are billed at list prices, "
            "and a call that would go over the budget is refused."
            + " You have a time budget of 40 seconds for this question. Answer within it: a run that takes more "
            "than 80 seconds is stopped and counts as no answer.",
        ),
    ],
    ids=["no-budget", "enforced-cost", "told-cost", "told-time", "told-cost-and-time"],
)
def test_harness_prompt_adds_only_the_budgets_the_arm_tells(
    arm: HarnessArm, question: str, budget: QuestionBudget, expected: str
) -> None:
    settings = load_harness_settings(SETTINGS_FILE)
    assert harness_prompt(arm, question, budget, settings) == expected


def test_time_limit_s_is_the_cap_multiple_of_the_time_budget_else_the_timeout() -> None:
    settings = load_harness_settings(SETTINGS_FILE)
    assert time_limit_s(QuestionBudget(), settings) == 1800
    assert time_limit_s(QuestionBudget(cost_usd=0.08), settings) == 1800
    assert time_limit_s(QuestionBudget(time_s=95.0), settings) == 190.0
    assert time_limit_s(QuestionBudget(time_s=40.0), settings) == 80.0
    changed = settings.model_copy(update={"time_cap_x": 3.0, "timeout_s": 600.0})
    assert time_limit_s(QuestionBudget(time_s=95.0), changed) == 285.0
    assert time_limit_s(QuestionBudget(), changed) == 600.0
