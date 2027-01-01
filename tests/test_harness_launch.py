"""How a harness run starts: the arm's MCP server behind our proxy, and the Claude Code or Codex command around it."""

import json
import tomllib
from pathlib import Path

import pytest

from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.launch import Programs, ServerLaunch, claude_code_launch, codex_launch, server_launch
from webench.harness.settings import NimblePrices, load_harness_settings

ROOT = Path(__file__).resolve().parents[1]

PROGRAMS = Programs(
    proxy=("uv", "run", "--project", "/b", "python", "-m", "webench.harness.proxy"),
    webrouter_mcp=("uv", "run", "--project", "/b", "web-router-mcp"),
    nimble_only=("uv", "run", "--project", "/b", "python", "-m", "webench.harness.nimble_only"),
)
PROXY = ("uv", "run", "--project", "/b", "python", "-m", "webench.harness.proxy")
LOG = Path("/runs/x/calls.jsonl")
NIMBLE_UPSTREAM = (
    "--upstream-url",
    "https://mcp.nimbleway.com/mcp",
    "--bearer-env",
    "NIMBLE_API_KEY",
    "--max-reply-bytes",
    "8000000",
    "--price",
    "nimble",
    "--nimble-prices",
    load_harness_settings(ROOT / "harness_configs.toml").nimble.prices.model_dump_json(),
    "--hide-tools",
    "nimble_agents_delete,nimble_agents_update,nimble_crawl_terminate,nimble_extract_templates_update_from_template",
)
WEBROUTER_ENV = {
    "WEB_ROUTER_MCP_ROUTER": "data-driven",
    "WEB_ROUTER_MCP_TOOLS": "web_run,search,extract,research,research_status,browse,browse_status",
    "WEB_ROUTER_MCP_ROUTER_CONFIG": '{"browse": true}',
}
CODEX_FEATURES = (
    "apps = false\nbrowser_use = false\nbrowser_use_external = false\nbrowser_use_full_cdp_access = false\n"
    "computer_use = false\nin_app_browser = false\nplugins = false\nremote_plugin = false\nskill_search = false\n"
    "tool_suggest = false\nimage_generation = false\ngoals = false\nshell_tool = false\nunified_exec = false\n"
    "hooks = false\n"
)


def test_claude_code_launch_runs_claude_with_only_the_one_server(tmp_path: Path) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    nimble = ServerLaunch(
        name="nimble", command=("proxy", "--log", "/l", "--price", "nimble"), env={}, key_names=("NIMBLE_API_KEY",)
    )
    launch = claude_code_launch("claude-opus-5-5", "Who won?", nimble, tmp_path, settings)
    assert launch.argv == (
        "claude",
        "-p",
        "--bare",
        "--model",
        "claude-opus-5-5",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(tmp_path / "mcp.json"),
        "--allowedTools",
        "mcp__nimble",
        "--disallowedTools",
        "WebSearch,WebFetch,Bash",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
    )
    assert launch.env == {"CLAUDE_CONFIG_DIR": str(tmp_path)}
    assert launch.stdin == "Who won?"
    assert set(launch.files) == {"mcp.json"}
    assert json.loads(launch.files["mcp.json"]) == {
        "mcpServers": {
            "nimble": {
                "type": "stdio",
                "command": "proxy",
                "args": ["--log", "/l", "--price", "nimble"],
                "env": {"NIMBLE_API_KEY": "${NIMBLE_API_KEY}"},
            }
        }
    }

    home = Path("/runs/y/home")
    webrouter = ServerLaunch(
        name="webrouter",
        command=("uv", "run", "proxy", "--price", "webrouter"),
        env={"WEB_ROUTER_MCP_ROUTER": "data-driven", "WEB_ROUTER_MCP_MAX_COST_USD": "0.080000"},
        key_names=("TAVILY_API_KEY", "EXA_API_KEY"),
    )
    narrowed = settings.model_copy(
        update={"claude_code": settings.claude_code.model_copy(update={"native_off": ["WebFetch"]})}
    )
    launch = claude_code_launch("claude-sonnet-5", "Which team leads?", webrouter, home, narrowed)
    assert launch.argv == (
        "claude",
        "-p",
        "--bare",
        "--model",
        "claude-sonnet-5",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        "/runs/y/home/mcp.json",
        "--allowedTools",
        "mcp__webrouter",
        "--disallowedTools",
        "WebFetch",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
    )
    assert launch.env == {"CLAUDE_CONFIG_DIR": "/runs/y/home"}
    assert launch.stdin == "Which team leads?"
    assert set(launch.files) == {"mcp.json"}
    assert json.loads(launch.files["mcp.json"]) == {
        "mcpServers": {
            "webrouter": {
                "type": "stdio",
                "command": "uv",
                "args": ["run", "proxy", "--price", "webrouter"],
                "env": {
                    "WEB_ROUTER_MCP_ROUTER": "data-driven",
                    "WEB_ROUTER_MCP_MAX_COST_USD": "0.080000",
                    "TAVILY_API_KEY": "${TAVILY_API_KEY}",
                    "EXA_API_KEY": "${EXA_API_KEY}",
                },
            }
        }
    }


def test_codex_launch_writes_a_config_with_only_the_one_server_and_no_native_tools(tmp_path: Path) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    home = Path("/runs/x/home")
    webrouter = ServerLaunch(
        name="webrouter",
        command=(*PROXY, "--log", "/runs/x/calls.jsonl"),
        env={"WEB_ROUTER_MCP_ROUTER": "data-driven", "WEB_ROUTER_MCP_ROUTER_CONFIG": '{"browse": true}'},
        key_names=("TAVILY_API_KEY", "EXA_API_KEY"),
    )
    launch = codex_launch("gpt-5.6-sol", "Who won?", webrouter, home, settings)
    assert launch.argv == (
        "codex",
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--model",
        "gpt-5.6-sol",
        "-C",
        "/runs/x/home",
        "-",
    )
    assert launch.env == {"CODEX_HOME": "/runs/x/home"}
    assert launch.stdin == "Who won?"
    assert set(launch.files) == {"config.toml"}
    assert launch.files["config.toml"] == (
        'web_search = "disabled"\n'
        'approval_policy = "never"\n'
        'sandbox_mode = "read-only"\n'
        "[agents]\n"
        "enabled = false\n"
        "[features]\n" + CODEX_FEATURES + "[mcp_servers.webrouter]\n"
        'command = "uv"\n'
        'args = ["run", "--project", "/b", "python", "-m", "webench.harness.proxy", "--log", "/runs/x/calls.jsonl"]\n'
        "startup_timeout_sec = 120\n"
        "tool_timeout_sec = 1800\n"
        'default_tools_approval_mode = "approve"\n'
        'env_vars = ["EXA_API_KEY", "TAVILY_API_KEY"]\n'
        "[mcp_servers.webrouter.env]\n"
        'WEB_ROUTER_MCP_ROUTER = "data-driven"\n'
        'WEB_ROUTER_MCP_ROUTER_CONFIG = "{\\"browse\\": true}"\n'
    )

    nimble = ServerLaunch(
        name="nimble",
        command=("proxy", "--log", "/l", "--price", "nimble"),
        env={"EXTRA_SETTING": "on"},
        key_names=("NIMBLE_API_KEY",),
    )
    changed = settings.model_copy(
        update={
            "codex": settings.codex.model_copy(
                update={"features_off": ["plugins", "hooks"], "startup_timeout_s": 30, "tool_timeout_s": 95}
            )
        }
    )
    launch = codex_launch("gpt-5.6", "Which team leads?", nimble, tmp_path, changed)
    assert launch.argv[-4:] == ("gpt-5.6", "-C", str(tmp_path), "-")
    assert launch.env == {"CODEX_HOME": str(tmp_path)}
    assert launch.stdin == "Which team leads?"
    config = tomllib.loads(launch.files["config.toml"])
    assert config["web_search"] == "disabled"
    assert config["approval_policy"] == "never"
    assert config["sandbox_mode"] == "read-only"
    assert config["agents"] == {"enabled": False}
    assert config["features"] == {"plugins": False, "hooks": False}
    assert config["mcp_servers"] == {
        "nimble": {
            "command": "proxy",
            "args": ["--log", "/l", "--price", "nimble"],
            "startup_timeout_sec": 30,
            "tool_timeout_sec": 95,
            "default_tools_approval_mode": "approve",
            "env_vars": ["NIMBLE_API_KEY"],
            "env": {"EXTRA_SETTING": "on"},
        }
    }


def passing(command: tuple[str, ...], setting: str) -> tuple[str, ...]:
    """``command`` with ``setting`` added to its ``--pass-env`` names."""
    at = command.index("--pass-env") + 1
    names = ",".join(sorted([*command[at].split(","), setting]))
    return (*command[:at], names, *command[at + 1 :])


@pytest.mark.parametrize(
    ("cost_budget", "budget", "budget_flag"),
    [
        ("none", QuestionBudget(), ()),
        ("none", QuestionBudget(time_s=95.0), ()),
        ("told", QuestionBudget(cost_usd=0.08), ("--budget", "0.080000")),
        ("enforced", QuestionBudget(cost_usd=0.0123456, time_s=95.0), ("--budget", "0.012346")),
    ],
)
def test_server_launch_nimble_passes_a_cost_budget_only_when_the_arm_has_one(
    cost_budget: str, budget: QuestionBudget, budget_flag: tuple[str, ...]
) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    time_budget = "none" if budget.time_s is None else "told"
    arm = HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget=cost_budget, time_budget=time_budget)
    server = server_launch(arm, budget, settings, PROGRAMS, LOG, ["NIMBLE_API_KEY"])
    assert server.name == "nimble"
    assert server.command == (*PROXY, "--log", "/runs/x/calls.jsonl", *NIMBLE_UPSTREAM, *budget_flag)
    assert server.env == {}


def test_server_launch_webrouter_passes_budgets_as_settings_not_flags() -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    command = (
        *PROXY,
        "--log",
        "/runs/q7/calls.jsonl",
        "--upstream-cmd",
        '["uv", "run", "--project", "/b", "web-router-mcp"]',
        "--pass-env",
        "EXA_API_KEY,PYTHONPATH,TAVILY_API_KEY,UV_CACHE_DIR,UV_PYTHON_INSTALL_DIR," + ",".join(sorted(WEBROUTER_ENV)),
        "--price",
        "webrouter",
        "--hide-tools",
        "search,extract,research,browse",
        "--strip-args",
        "web_run:max_cost_usd,time_limit_s",
    )
    log = Path("/runs/q7/calls.jsonl")
    keys = ["TAVILY_API_KEY", "EXA_API_KEY"]

    plain = server_launch(
        HarnessArm(harness="codex", server="webrouter-mcp"), QuestionBudget(), settings, PROGRAMS, log, keys
    )
    assert plain.name == "webrouter"
    assert plain.command == command
    assert plain.env == WEBROUTER_ENV

    enforced = server_launch(
        HarnessArm(harness="codex", server="webrouter-mcp", cost_budget="enforced"),
        QuestionBudget(cost_usd=0.0123456),
        settings,
        PROGRAMS,
        log,
        keys,
    )
    assert enforced.name == "webrouter"
    assert enforced.command == passing(command, "WEB_ROUTER_MCP_MAX_COST_USD")
    assert enforced.env == {**WEBROUTER_ENV, "WEB_ROUTER_MCP_MAX_COST_USD": "0.012346"}

    timed = server_launch(
        HarnessArm(harness="claude-code", server="webrouter-mcp", time_budget="told"),
        QuestionBudget(time_s=95),
        settings,
        PROGRAMS,
        log,
        keys,
    )
    assert timed.command == passing(command, "WEB_ROUTER_MCP_TIME_LIMIT_S")
    assert timed.env == {**WEBROUTER_ENV, "WEB_ROUTER_MCP_TIME_LIMIT_S": "95.0"}

    two_strips = settings.model_copy(
        update={
            "webrouter": settings.webrouter.model_copy(
                update={"strip": {"web_run": ["max_cost_usd"], "browse": ["timeout", "session"]}}
            )
        }
    )
    sorted_strips = server_launch(
        HarnessArm(harness="codex", server="webrouter-mcp"), QuestionBudget(), two_strips, PROGRAMS, log, keys
    )
    assert sorted_strips.command == (
        *command[:-2],
        "--strip-args",
        "browse:timeout,session",
        "--strip-args",
        "web_run:max_cost_usd",
    )


def test_server_launch_webrouter_passes_a_reply_limit_only_when_one_is_set() -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    longer = settings.model_copy(update={"webrouter": settings.webrouter.model_copy(update={"max_chars": 14000})})
    arm = HarnessArm(harness="codex", server="webrouter-mcp")
    unset, limited = (server_launch(arm, QuestionBudget(), each, PROGRAMS, LOG, []) for each in (settings, longer))
    assert unset.env == WEBROUTER_ENV
    assert limited.env == {**WEBROUTER_ENV, "WEB_ROUTER_MCP_MAX_CHARS": "14000"}


def test_an_unset_reply_limit_is_left_out_of_what_a_config_hashes() -> None:
    """Runs made before the setting existed keep their hash."""
    server = load_harness_settings(ROOT / "harness_configs.toml").webrouter
    assert server.max_chars is None and "max_chars" not in server.model_dump()


def test_server_launch_nimble_only_and_no_launch_holds_a_key_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    arm = HarnessArm(harness="codex", server="webrouter-nimble-only", cost_budget="told", time_budget="told")
    server = server_launch(arm, QuestionBudget(cost_usd=0.25, time_s=40.0), settings, PROGRAMS, LOG, ["NIMBLE_API_KEY"])
    assert server.name == "webrouter"
    assert server.command == (
        *PROXY,
        "--log",
        "/runs/x/calls.jsonl",
        "--upstream-cmd",
        '["uv", "run", "--project", "/b", "python", "-m", "webench.harness.nimble_only"]',
        "--pass-env",
        "NIMBLE_API_KEY,PYTHONPATH,UV_CACHE_DIR,UV_PYTHON_INSTALL_DIR,WEB_ROUTER_MCP_MAX_COST_USD,"
        "WEB_ROUTER_MCP_ROUTER,WEB_ROUTER_MCP_ROUTER_CONFIG,WEB_ROUTER_MCP_TIME_LIMIT_S,WEB_ROUTER_MCP_TOOLS",
        "--price",
        "webrouter",
        "--hide-tools",
        "search,extract,research,browse",
        "--strip-args",
        "web_run:max_cost_usd,time_limit_s,provider",
    )
    assert server.env == {
        "WEB_ROUTER_MCP_ROUTER": "data-driven",
        "WEB_ROUTER_MCP_TOOLS": "web_run,search,extract,research,research_status,browse,browse_status",
        "WEB_ROUTER_MCP_ROUTER_CONFIG": '{"browse": false}',
        "WEB_ROUTER_MCP_MAX_COST_USD": "0.250000",
        "WEB_ROUTER_MCP_TIME_LIMIT_S": "40.0",
    }

    secret = "nimble-secret-value-123"
    monkeypatch.setenv("NIMBLE_API_KEY", secret)
    nimble_arm = HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="enforced")
    nimble = server_launch(nimble_arm, QuestionBudget(cost_usd=0.08), settings, PROGRAMS, LOG, ["NIMBLE_API_KEY"])
    claude = claude_code_launch("claude-opus-5-5", "Who won?", nimble, tmp_path, settings)
    codex = codex_launch("gpt-5.6-sol", "Who won?", nimble, tmp_path, settings)
    launches = [claude, codex]
    assert launches
    for launch in launches:
        everything = json.dumps([launch.argv, launch.env, launch.files, launch.stdin])
        assert secret not in everything

    mcp = json.loads(claude.files["mcp.json"])["mcpServers"]["nimble"]
    assert mcp["env"] == {"NIMBLE_API_KEY": "${NIMBLE_API_KEY}"}

    text = codex.files["config.toml"]
    config = tomllib.loads(text)["mcp_servers"]["nimble"]
    assert config["env_vars"] == ["NIMBLE_API_KEY"]
    assert config.get("env", {}) == {}
    assert config["args"].count("NIMBLE_API_KEY") == 1  # the --bearer-env name
    assert text.count("NIMBLE_API_KEY") == 2  # that name and env_vars


def test_the_nimble_proxy_is_launched_with_the_run_settings_prices() -> None:
    settings = load_harness_settings(ROOT / "harness_configs.toml")
    programs = Programs(proxy=("proxy",), webrouter_mcp=("wr",), nimble_only=("no",))
    arm = HarnessArm(harness="claude-code", server="nimble-mcp")

    command = server_launch(arm, QuestionBudget(), settings, programs, Path("/l"), ["NIMBLE_API_KEY"]).command

    flag = command.index("--nimble-prices")
    assert NimblePrices.model_validate_json(command[flag + 1]) == settings.nimble.prices
