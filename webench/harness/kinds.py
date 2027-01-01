"""What differs between the coding-agent CLIs a harness run drives: one row per harness."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from webench.harness.events import AgentRun, parse_claude_code, parse_codex
from webench.harness.launch import Launch, ServerLaunch, claude_code_launch, codex_launch
from webench.harness.settings import HarnessSettings
from webench.models import Harness


@dataclass(frozen=True)
class HarnessKind:
    """One CLI: its program, its ``harness_configs.toml`` section, its model key, how it is launched and how its
    event stream is read."""

    cli: str
    settings_section: str
    model_key: str
    cli_key: str  # the variable the CLI itself reads that key from
    launch: Callable[[str, str, ServerLaunch, Path, HarnessSettings], Launch]
    parse: Callable[[Iterable[str]], AgentRun]


HARNESSES: Mapping[Harness, HarnessKind] = MappingProxyType(
    {
        "claude-code": HarnessKind(
            cli="claude",
            settings_section="claude_code",
            model_key="ANTHROPIC_API_KEY",
            cli_key="ANTHROPIC_API_KEY",
            launch=claude_code_launch,
            parse=parse_claude_code,
        ),
        "codex": HarnessKind(
            cli="codex",
            settings_section="codex",
            model_key="OPENAI_API_KEY",
            cli_key="CODEX_API_KEY",  # ``codex exec`` doesn't read OPENAI_API_KEY
            launch=codex_launch,
            parse=parse_codex,
        ),
    }
)
