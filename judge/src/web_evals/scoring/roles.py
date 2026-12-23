"""How the judge's roles call their models: a role's ``RoleCall``, and a one-turn call whose reply is a JSON object
(``converse_json``), held to a reply shape and asked again once when it doesn't fit (``converse_shaped``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, NamedTuple

from pydantic import BaseModel

from web_evals.clients.models.base import ModelClient
from web_evals.clients.models.calls import converse_text
from web_evals.errors import ErrorType, JudgeError
from web_evals.scoring.judge_version import Effort, RoleParams
from web_evals.scoring.replies import SCHEMAS


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse the JSON object a model reply holds (tolerant of fences, leading prose and trailing junk: the object is
    read from the first ``{``). A reply with more than one non-empty top-level object is an error, not a choice: one of
    them may be quoted from the answer it judges, before or after the verdict, and which is the verdict can't be told.

    Raises:
        ValueError: no object, a broken one (``json.JSONDecodeError``), or several.
    """
    # The object starts at the first "{" (after any leading prose). A reply whose object doesn't decode is an error:
    # an inner object of it (one claim of a broken report) must not pass for the whole reply.
    decoder = json.JSONDecoder(strict=False)  # models leave raw newlines and tabs inside strings
    start = text.find("{")
    if start < 0:
        raise json.JSONDecodeError("no JSON object found", text, 0)
    parsed, end = decoder.raw_decode(text, start)
    while (start := text.find("{", end)) >= 0:
        try:
            later, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            break  # trailing prose with a brace in it, not another object
        if isinstance(later, dict) and later:  # an empty "{}" in trailing prose is not a verdict
            raise ValueError("the reply holds more than one JSON object: give only the one asked for")
    if not isinstance(parsed, dict):
        raise ValueError(f"expected JSON object, got {type(parsed).__name__}")
    return parsed


class RoleCall(NamedTuple):
    """How a role's model is called: its client, its model id, the version's params for the role, and the thinking
    budget and effort of the stage or dimension it is called for (``with_thinking``; None: the host's default). Its
    model is sent the one of them it takes (``ModelClient.thinking_control``)."""

    client: ModelClient
    model_id: str
    params: RoleParams
    thinking_budget: int | None = None
    effort: Effort | None = None

    def with_thinking(self, thinking_budget: int, effort: Effort) -> RoleCall:
        """This role's calls with a stage's ``thinking_budget`` (``judge_version.ThinkingBudget``) and ``effort``
        (``judge_version.ThinkingEffort``)."""
        return self._replace(thinking_budget=thinking_budget, effort=effort)

    def sent(self) -> dict[str, Any]:
        """The arguments of ``calls.converse`` (and ``converse_text``) every call of the role sends."""
        return {
            "client": self.client,
            "model_id": self.model_id,
            "max_tokens": self.params.max_tokens,
            "temperature": self.params.temperature,
            "thinking_budget": self.thinking_budget,
            "effort": self.effort,
        }


class NotAJSONObject(ValueError):
    """A reply that isn't one JSON object (``extract_json_object`` refused it, ``detail`` says why), as opposed to one
    of the wrong shape."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"not a JSON object: {detail}")
        self.detail = detail


def read_reply[T](text: str, read: Callable[[dict[str, Any]], T]) -> T:
    """What ``read`` makes of the JSON object a reply holds: the parse every reply held to a shape goes through, before
    its caller asks again (``converse_shaped`` with a new call, the verifier with a repair turn).

    Raises:
        NotAJSONObject: the reply holds no single JSON object.
        ValueError: ``read`` refused the object (what is wrong with it).
    """
    try:
        reply = extract_json_object(text)
    except ValueError as e:  # json.JSONDecodeError is one
        raise NotAJSONObject(str(e)) from e
    return read(reply)


def converse_json(prompt: str, **call: Any) -> dict[str, Any]:
    """A one-turn call (``calls.converse_text``'s arguments) whose reply's JSON object is returned (held to
    ``output_schema`` where the host can)."""
    return extract_json_object(converse_text(prompt, **call))


def converse_shaped[T](
    role: RoleCall,
    prompt: str,
    *,
    again: Callable[[str], str],
    read: Callable[[dict[str, Any]], T],
    shape: type[BaseModel],
    unusable: str,
) -> T:
    """A one-turn call of ``role`` whose reply's JSON object ``read`` turns into what the caller wants (held to
    ``shape``'s reply schema, ``replies.SCHEMAS``, where the host can). A reply that is not a JSON object, or that
    ``read`` refuses (``ValueError``: what is wrong), is asked once more with ``again(problem)``; a second bad reply is
    a parse error, ``unusable: problem``. Each caller words its own re-ask, so its requests stay as its version wrote
    them."""
    problem = ""
    last: ValueError | None = None
    for attempt in (1, 2):
        # The call outside the ``try``: only the reply's parse and ``read`` are this function's to re-ask.
        text = converse_text(
            prompt if attempt == 1 else again(problem), **role.sent(), output_schema=SCHEMAS.get(shape)
        )
        try:
            return read_reply(text, read)
        except ValueError as e:  # NotAJSONObject is one
            problem, last = str(e), e
    raise JudgeError(f"{unusable}: {problem}", error_type=ErrorType.PARSE, attempts=2) from last
