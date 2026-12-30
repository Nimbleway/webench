"""The agent settings file (``agent_configs.toml``) and the agent configs a validation runs.

The file holds what stays the same from one release to the next: the models, what each may spend on a question, the
token prices that budget is counted with, the arms each model answers on, the router the tool asks, and the pinned
packages of the worker's environment. The two builds compared (``SideBuild``) change with every release, so the
command names them. Validation runs each model's ``webrouter`` arm on both builds, and its ``alone`` arm (no web
tool) that both are measured against; ``arm_config`` makes the config of any arm.
"""

import re
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from webench.agent import arms, prompt
from webench.errors import InvalidAgentConfigs
from webench.models import AgentConfig, Record, Side, ToolSource
from webench.toml_files import load_toml_model

BEDROCK_PACKAGE = "boto3"  # what a worker calls Bedrock models with; no package of webench's own
PACKAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # leading a requirement: "boto3==1.40.0", "boto3[crt]>=1"


class ModelSettings(Record):
    """One model, its budget per question, and the token prices that budget is counted with (USD per 1M tokens)."""

    name: str
    budget_usd: float = Field(gt=0)
    price_in_per_m: float = Field(ge=0)
    price_out_per_m: float = Field(ge=0)
    # The arms it answers on (webench.agent.arms). A string list, so an unknown arm is refused naming the model.
    arms: list[str] = Field(default_factory=lambda: [str(arms.DEFAULT_ARM)], min_length=1)
    # USD per built-in web search on the native arm; None is its vendor's published fee.
    search_fee_usd: float | None = Field(default=None, ge=0)


class ServerSettings(Record):
    """The webrouter arm on the build's own MCP server."""

    # Stops for a runaway answer: a user's agent has none, so no usual answer should reach one.
    max_calls: int = Field(default=60, ge=1)
    max_turns: int = Field(default=60, ge=1)
    budget_usd: float = Field(default=5.0, gt=0)
    settings: dict[str, str] = Field(default_factory=dict)  # its variables; none is a default installation


class AgentSettings(Record):
    web_tool: ToolSource = "mcp"
    server: ServerSettings = ServerSettings()
    router: str = "data-driven"
    max_calls: int = Field(default=10, ge=1)
    max_turns: int = Field(default=14, ge=1)
    # The pinned packages every worker environment gets beside its WebRouter build.
    requirements: list[str] = Field(default_factory=list)
    models: list[ModelSettings] = Field(alias="model", min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _has_a_model(cls, data: Any) -> Any:
        if isinstance(data, dict) and "model" not in data:
            raise ValueError("it needs at least one [[model]]")
        return data


class SideBuild(Record):
    """One side of the comparison: the WebRouter build behind the tool, and the router release it must log."""

    webrouter: str
    release: str


def load_agent_settings(path: Path, *, models: list[str] | None = None, data: bytes | None = None) -> AgentSettings:
    """The settings in ``path``. InvalidAgentConfigs when the file is missing, isn't TOML, has a setting webench
    doesn't know, or names a model twice. Check the selected models' providers, arms and worker requirements
    before building their workers. ``data`` is the file's bytes when the caller has read them already."""
    settings = load_toml_model(
        path,
        AgentSettings,
        lambda reason: InvalidAgentConfigs(f"{path}: {reason}; fix those settings, or pass the agent settings file"),
        data=data,
    )
    names = [model.name for model in settings.models]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise InvalidAgentConfigs(f"{path}: {', '.join(twice)} is listed twice; a model has one budget")
    if models is not None:
        if unknown := sorted(set(models) - set(names)):
            raise InvalidAgentConfigs(f"{path} has no model {', '.join(unknown)}; it has {', '.join(sorted(names))}")
        settings = settings.model_copy(update={"models": [model for model in settings.models if model.name in models]})
    _check_capabilities(settings, path)
    return settings


def _check_capabilities(settings: AgentSettings, path: Path) -> None:
    try:
        for model in settings.models:
            for arm in model.arms:
                arms.check_arm(model.name, arm)
    except ValueError as error:
        raise InvalidAgentConfigs(f"{path}: {error}") from error
    on_bedrock = [model.name for model in settings.models if arms.model_vendor(model.name) == "bedrock"]
    if on_bedrock and BEDROCK_PACKAGE not in map(_package, settings.requirements):
        raise InvalidAgentConfigs(
            f"{path}: {', '.join(on_bedrock)} is called through Bedrock, which needs {BEDROCK_PACKAGE} in the "
            f"worker's environment: add a pinned {BEDROCK_PACKAGE} to requirements"
        )


def _package(requirement: str) -> str:
    """The package a requirement installs, in lower case; empty when it names none."""
    found = PACKAGE_NAME.match(requirement.strip())
    return found.group(0).lower() if found else ""


def one_config(settings: AgentSettings, model_name: str, arm: str, *, build: SideBuild | None = None) -> AgentConfig:
    """``model_name`` on ``arm``, and no other model: what one harness run asks. The webrouter arm needs ``build``."""
    found = [model for model in settings.models if model.name == model_name]
    if not found:
        names = ", ".join(sorted(model.name for model in settings.models))
        raise InvalidAgentConfigs(f"no model {model_name}; the settings have {names}")
    if arm == "webrouter" and build is None:
        raise InvalidAgentConfigs(
            f"{model_name} on the webrouter arm needs the build behind its tool: pass it, or use webench validate"
        )
    return arm_config(settings, found[0], arm, build=build)


def arm_config(
    settings: AgentSettings, model: ModelSettings, arm: str, *, side: Side | None = None, build: SideBuild | None = None
) -> AgentConfig:
    """``model`` on ``arm``: its prices, the file's limits (the server's on its tools), that arm's prompt and
    search fee, and on the webrouter arm ``build`` behind its tool. Named ``<model>@<side>`` on a side,
    else ``<model>.<arm>``."""
    checked = arms.check_arm(model.name, arm)
    fee = model.search_fee_usd if model.search_fee_usd is not None else arms.search_fee_usd(model.name, checked)
    on_webrouter = checked == "webrouter"
    on_server = on_webrouter and settings.web_tool == "mcp"
    return AgentConfig(
        name=f"{model.name}@{side}" if side is not None else f"{model.name}.{checked}",
        model=model.name,
        side=side,
        budget_usd=settings.server.budget_usd if on_server else model.budget_usd,
        expected_usd=model.budget_usd,
        price_in_per_m=model.price_in_per_m,
        price_out_per_m=model.price_out_per_m,
        webrouter=build.webrouter if build is not None and on_webrouter else None,
        router=settings.router if on_webrouter else None,
        release=build.release if build is not None and on_webrouter else None,
        max_calls=settings.server.max_calls if on_server else settings.max_calls,
        max_turns=settings.server.max_turns if on_server else settings.max_turns,
        prompt_sha256=prompt.prompt_sha256(checked, server_tools=on_server),
        loop=prompt.LOOP_VERSION,
        arm=checked,
        search_fee_usd=fee if checked == "native" else 0.0,
        tool_source="mcp" if on_server else "direct",
        server_settings=tuple(sorted(settings.server.settings.items())) if on_server else (),
    )


def webrouter_models(settings: AgentSettings) -> list[ModelSettings]:
    """The models that answer on the webrouter arm: those validate runs. InvalidAgentConfigs when there are none,
    which a validation checks before it builds or asks anything, rather than leave it to a gate that found no
    model to compare."""
    models = [model for model in settings.models if "webrouter" in model.arms]
    if not models:
        raise InvalidAgentConfigs(
            "no model lists the webrouter arm, so validate has nothing to run: add it to a model's arms"
        )
    return models


def agent_configs(settings: AgentSettings, *, base: SideBuild, candidate: SideBuild) -> list[AgentConfig]:
    """Each of ``webrouter_models`` on each side, base first, then alone: the same model, budget, prices and limits;
    each build side with its build and the webrouter arm's prompt, the alone side with no tool and its own prompt.
    InvalidAgentConfigs when no model answers on the webrouter arm."""
    sides: tuple[tuple[Side, SideBuild], ...] = (("base", base), ("candidate", candidate))
    return [
        config
        for model in webrouter_models(settings)
        for config in (
            *(arm_config(settings, model, "webrouter", side=side, build=build) for side, build in sides),
            arm_config(settings, model, "alone", side="alone"),
        )
    ]
