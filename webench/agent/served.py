"""The tools a model is given and what it is told about them, whoever serves them: our own ``web`` tool, or the tools
WebRouter's MCP server lists. Standard library only, as the worker's other modules."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from webench.agent.prompt import TOOL_DESCRIPTION, TOOL_NAME, TOOL_SCHEMA


@dataclass(frozen=True)
class ServedTool:
    """One tool as its server lists it: nothing in it is reworded."""

    name: str
    description: str
    schema: Mapping[str, Any]


@dataclass(frozen=True)
class Served:
    """A server's tools, and the instructions it sends its client, which go to the model as system text."""

    tools: tuple[ServedTool, ...]
    instructions: str = ""


DIRECT = Served((ServedTool(TOOL_NAME, TOOL_DESCRIPTION, TOOL_SCHEMA),))
"""Our own ``web`` tool over the WebRouter library (``web.py``)."""


def is_follow_up(tool: str) -> bool:
    """Whether a tool only reads what an earlier call already bought: such a call is free, so it needs no budget
    left."""
    return tool == "fetch_raw" or tool.endswith("_status")
