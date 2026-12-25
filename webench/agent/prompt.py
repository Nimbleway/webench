"""What the model is told: the prompt, its one tool, and the caps on what the tool returns.

These are the texts and numbers of the runs the published router comparisons were made with. Changing any of them
changes every answer: it takes a new ``LOOP_VERSION``, and new pins below.
"""

import hashlib
import json

from webench.agent.arms import DEFAULT_ARM, Arm

LOOP_VERSION = "6"
"""The agent loop's version, in every agent config's hash. It covers this file and the model-call settings of every
arm (``models.py``). The ``alone`` and ``native`` arms came at version 1, leaving the ``webrouter`` requests as
they were. Version 2 records the corrected Bedrock limits, native search accounting, and retry behaviour.
Version 3 prefers reported GPT search usage and shows the failed URLs of a partial extract.
Version 4 bounds that list so extracted evidence reaches the model.
Version 5 sends low reasoning effort only on models that support it.
Version 6 also selects low effort for the gpt-5.6 alias."""

AGENT_PROMPT = (
    "Answer the question. Use your web tool to find current facts. Be specific, give the exact facts asked "
    "for, and cite the URLs you rely on.\n\nQuestion:\n{q}"
)
TOOL_NAME = "web"
TOOL_DESCRIPTION = (
    "Get information from the web. Write what you need in plain words. To read or work on a specific page or site, "
    "include its URL. The tool picks how to get it (a web search, a research run, reading the page, or browsing the "
    "site) and returns the result as text."
)
TOOL_ARGUMENT = "request"  # the web tool's one argument: what the model asks the web for
TOOL_SCHEMA = {
    "type": "object",
    "properties": {TOOL_ARGUMENT: {"type": "string", "description": "What you need from the web"}},
    "required": [TOOL_ARGUMENT],
}
RESULT_CHARS = 30_000  # of one tool result the model is shown
HIT_CHARS = 2_500  # of one search hit's content inside a result

ALONE_PROMPT = (
    "Answer the question as well as you can from what you know. You have no web access. Be specific and give the "
    "exact facts asked for; if you are unsure, give your best answer and say how sure you are.\n\nQuestion:\n{q}"
)
"""The ``alone`` arm's prompt: the model has no tool."""
NATIVE_PROMPT = (
    "Answer the question. Use your web search tool to find current facts. Be specific, give the exact facts asked "
    "for, and cite the URLs you rely on.\n\nQuestion:\n{q}"
)
"""The ``native`` arm's prompt: the model has its vendor's built-in web search (``models.py`` sets the tools)."""

TOOL_DESCRIPTION_SHA256 = "78a30a1be791ed3c1819ec4eec77a0b884f1aeea0e20bccc6b25386d6f4feda4"
PROMPT_SHA256 = "70e0811d5043e83610177b8490a9103e7a6c8d0d6ffc58c78b1c85a126bac396"
ALONE_PROMPT_SHA256 = "e3d61d7bc67cdd0a02b6a086519e747e0897fa8c6f3b6186a3fc1138a38878de"
NATIVE_PROMPT_SHA256 = "db187f17499780f911b3417740d5626ed56f768bd014084ea4399810b34ba8aa"


def arm_prompt(arm: Arm) -> str:
    """The prompt a question is asked in on ``arm``; ``{q}`` is the question."""
    return {"alone": ALONE_PROMPT, "native": NATIVE_PROMPT, "webrouter": AGENT_PROMPT}[arm]


def prompt_sha256(arm: Arm = DEFAULT_ARM, *, server_tools: bool = False) -> str:
    """An agent config's ``prompt_sha256``: one hash over what the model is told on ``arm``. On ``webrouter`` that is
    the prompt, the tool and its schema; on the others, the prompt (their tools are the vendor's, set in
    ``models.py`` and covered by ``LOOP_VERSION``). ``server_tools``: the build's own MCP server words the tools, so
    only the prompt is ours, and the config names the build and its settings."""
    told: list[object] = [AGENT_PROMPT, TOOL_NAME, TOOL_DESCRIPTION, TOOL_SCHEMA]
    if server_tools:
        told = ["mcp", AGENT_PROMPT]
    elif arm != "webrouter":
        told = [arm, arm_prompt(arm)]
    body = json.dumps(told, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
