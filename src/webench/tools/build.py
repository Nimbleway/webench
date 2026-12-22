"""Every tool, built over one call context."""

from webench.models import Vertical
from webench.tools.base import CallContext, ToolAdapter
from webench.tools.research import ResearchTool
from webench.tools.search import SearchTool


def build_tools(context: CallContext) -> dict[Vertical, ToolAdapter]:
    """Every tool, calling through ``context``."""
    return {"search": SearchTool(context), "research": ResearchTool(context)}
