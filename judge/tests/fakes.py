"""The tests' stand-ins, one of each: Converse replies, a Bedrock runtime, a model client that answers the judge's
calls by what each asks for, evidence tools, LiteLLM's completion, and the HTTP posts Valar and the page readers send;
and the helpers tests share: ``V1`` (the default version), ``gather`` (the evidence stages on a fake verifier),
``judge_call``, ``RecordingJudge`` / ``dimension_of``, ``refusing``, ``saved_evidence``, ``read_rows``, ``prices_file``.

``conftest.py`` installs the ones a test asks for by fixture (``fake_judge``, ``http``, ``fake_litellm``,
``router_evidence``, ``ship_version``, ``no_backoff`` / ``backoff_waits``, ``golden``).
"""

from __future__ import annotations

import copy
import difflib
import io
import json
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx
import litellm
import pytest
import requests

from web_evals import JUDGE_VERSION, Dimension, Evidence, Judge, JudgeInput, Judgement, ScoreRecord, Settings
from web_evals.clients.models.base import CallSettings, ModelClient, ProviderCallError
from web_evals.clients.models.bedrock_client import BedrockClient
from web_evals.clients.models.payloads import ConverseReply
from web_evals.scoring.evidence import fact_check
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.judge_version import JudgeVersion, RoleParams, ToolSpec, load_version
from web_evals.scoring.replies import DimensionGrade
from web_evals.scoring.roles import RoleCall

V1 = load_version(JUDGE_VERSION)
# The model the tests judge with: v1.0's reference model, named as a user must name it (there is no default).
JUDGE_MODEL = V1.reference_models.judge
MODEL_ARGS = ("--model", JUDGE_MODEL)


def with_evidence(version: JudgeVersion, *, budgets: dict[str, Any] | None = None, **settings: Any) -> JudgeVersion:
    """``version`` with other ``evidence`` settings, and other ``budgets`` among them."""
    evidence = version.evidence
    changed = {"budgets": evidence.budgets.model_copy(update=budgets or {}), **settings}
    return version.model_copy(update={"evidence": evidence.model_copy(update=changed)})


FIND_IN_PAGE = ToolSpec(
    name="find_in_page",
    description="Search a whole web page.",
    input_schema={
        "type": "object",
        "properties": {"url": {"type": "string"}, "text": {"type": "string"}},
        "required": ["url", "text"],
    },
)
# v1.0 with whole pages and the search in them, neither of which it has itself.
WHOLE_PAGES = with_evidence(V1, budgets={"whole_page_chars": 1_000_000}, tools=[*V1.evidence.tools, FIND_IN_PAGE])
# v1.0 with a claim list, a stage it doesn't have itself.
CLAIM_LIST = with_evidence(
    V1,
    budgets={"max_claims": 12},
    claim_list_prompt="""List up to {max_claims} claims of the answer to check.
<question>
{question}
</question>
<requirements>
{requirements}
</requirements>
<answer>
{answer}
</answer>""",
)

# --------------------------------------------------------------------------- Converse replies

USAGE = {"inputTokens": 10, "outputTokens": 5}


def text_reply(text: str, *, usage: dict[str, int] | None = None, stop: str | None = None) -> dict[str, Any]:
    """A Converse reply holding ``text``."""
    reply: dict[str, Any] = {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "usage": {**(usage or USAGE)},
    }
    if stop:
        reply["stopReason"] = stop
    return reply


def tool_reply(name: str, args: dict[str, Any], tid: str = "t1", *, usage: dict[str, int] | None = None) -> dict:
    """A Converse reply asking for one tool call."""
    content = [{"toolUse": {"toolUseId": tid, "name": name, "input": args}}]
    return {"output": {"message": {"role": "assistant", "content": content}}, "usage": {**(usage or USAGE)}}


def converse_events(resp: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The ``ConverseStream`` events a ``Converse`` response arrives as: each block in two deltas, a tool call's
    input as JSON text split in two, then the stop reason and usage."""
    yield {"messageStart": {"role": "assistant"}}
    for index, block in enumerate(resp["output"]["message"]["content"]):
        if "toolUse" in block:
            tool = block["toolUse"]
            start = {"toolUse": {"toolUseId": tool["toolUseId"], "name": tool["name"]}}
            yield {"contentBlockStart": {"start": start, "contentBlockIndex": index}}
            text, key, inner = json.dumps(tool["input"]), "toolUse", "input"
        elif "reasoningContent" in block:
            text, key, inner = block["reasoningContent"]["reasoningText"]["text"], "reasoningContent", "text"
        else:
            text, key, inner = block["text"], "text", None
        for part in (text[: len(text) // 2], text[len(text) // 2 :]):
            delta = {key: {inner: part}} if inner else {key: part}
            yield {"contentBlockDelta": {"delta": delta, "contentBlockIndex": index}}
        yield {"contentBlockStop": {"contentBlockIndex": index}}
    yield {"messageStop": {"stopReason": resp.get("stopReason") or "end_turn"}}
    yield {"metadata": {"usage": resp.get("usage") or {"inputTokens": 0, "outputTokens": 0}}}


def as_reply(reply: Any) -> dict[str, Any]:
    """A Converse reply from shorthand: a reply as it is, text, or an object sent back as its JSON text."""
    if isinstance(reply, str):
        return text_reply(reply)
    if isinstance(reply, dict) and "output" not in reply:
        return text_reply(json.dumps(reply))
    return reply


def first_text(request: dict[str, Any]) -> str:
    """The text of a Converse request's first message: a one-off call's whole prompt."""
    return "".join(block.get("text", "") for block in request["messages"][0]["content"])


# --------------------------------------------------------------------------- the evidence stages' replies

REQ = {
    "set_question": False,
    "requirements": [{"id": "r1", "requirement": "NVIDIA revenue", "critical": True}],
    "derivation": ["look up 10-K"],
}
COMP = {"checks": [{"id": "r1", "status": "covered"}]}
VERIFIED = {
    "claims": [
        {"claim": "NVIDIA FY25 revenue $130.5B", "verdict": "supported", "evidence_url": "https://ir.nvidia.com"}
    ],
    "citation_checks": [{"claim": "margin 75%", "url": "https://x.example", "supports": False}],
    "missed_items": [],
    "hallucinations": [{"what": "invented CFO quote"}],
    "summary": "Mostly right.",
}
SEARCH_ROWS = "- NVIDIA IR | https://ir.nvidia.com\n  revenue $130.5B"
# A provider's answer when a trial's quota has run out.
QUOTA = {"detail": "trial quota finished", "error_code": "trialNoQuota"}


# --------------------------------------------------------------------------- a Bedrock runtime


class BedrockClientError(Exception):
    """botocore's ``ClientError`` (and ``EventStreamError``, an error event mid-stream): the code it carries."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeRuntime:
    """A bedrock-runtime look-alike. ``converse`` answers with ``replies`` in order (a reply, text, or an exception it
    raises) or with ``reply(request)``; ``converse_stream`` serves that reply as Bedrock's events (or
    ``events(request)``), and raises what ``converse`` raises, as Bedrock raises its own. Records a copy of each
    request (callers such as ``fact_check`` keep appending to the messages they sent) and the threads it ran on.
    """

    def __init__(
        self,
        replies: list[Any] | None = None,
        *,
        reply: Callable[[dict[str, Any]], Any] | None = None,
        events: Callable[[dict[str, Any]], Iterator[dict[str, Any]]] | None = None,
    ) -> None:
        self.replies = list(replies or [])
        self.reply = reply
        self.events = events
        self.calls: list[dict[str, Any]] = []
        self.threads: set[str] = set()
        self._lock = threading.Lock()

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self.calls.append(copy.deepcopy(kwargs))
            self.threads.add(threading.current_thread().name)
            answer = self.reply(kwargs) if self.reply else self.replies.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return as_reply(answer)

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        if self.events:
            self.calls.append(copy.deepcopy(kwargs))
            return {"stream": self.events(kwargs)}
        return {"stream": converse_events(self.converse(**kwargs))}

    @property
    def max_tokens(self) -> list[int]:
        """The ``maxTokens`` each request asked for."""
        return [call["inferenceConfig"]["maxTokens"] for call in self.calls]


def fake_bedrock(replies: list[Any] | None = None, **kwargs: Any) -> Any:
    """A Bedrock client over a ``FakeRuntime`` (``.runtime.calls`` holds the requests)."""
    return BedrockClient(FakeRuntime(replies, **kwargs))


# --------------------------------------------------------------------------- a model client for the whole judge


def _version_heads() -> dict[str, str]:
    """The text each prompt of the default version starts with, before its first placeholder, by stage."""
    prompts = {
        "requirements": V1.evidence.requirements_prompt,
        "completeness": V1.evidence.completeness_prompt,
        **{name: dimension.prompt for name, dimension in V1.metrics.items()},
    }
    return {stage: prompt.split("{", 1)[0] for stage, prompt in prompts.items()}


STAGE_HEADS = _version_heads()
DIMENSION_NAMES = tuple(name for name in STAGE_HEADS if name not in ("requirements", "completeness"))
VERIFY_TURNS = [
    tool_reply("web_search", {"query": "nvidia fy25 revenue"}, "s1"),
    tool_reply("fetch_page", {"url": "https://ir.nvidia.com"}, "f1"),
    text_reply(json.dumps(VERIFIED)),
]


def stage_of(request: dict[str, Any]) -> str:
    """What a judge's model call asks for: ``requirements``, ``completeness``, ``verify`` (the tool loop), a
    dimension's name, or ``other`` (such as ``web-evals check``'s probe)."""
    if "toolConfig" in request:
        return "verify"
    text = first_text(request)
    return next((stage for stage, head in STAGE_HEADS.items() if text.startswith(head)), "other")


def dimension_of(prompt: str) -> str:
    """The dimension a grading prompt is for, by the text its version prompt starts with."""
    return next(name for name in DIMENSION_NAMES if prompt.startswith(STAGE_HEADS[name]))


class RecordingJudge:
    """A ``judge`` for ``score_answer``: grades each dimension ``grades[name]`` (raised if it is an exception), by
    default ``score`` and ``text``, and keeps the last prompt each dimension was graded with in ``prompts``."""

    def __init__(self, score: float = 5, text: str = "ok", **grades: DimensionGrade | Exception) -> None:
        self.default = DimensionGrade(score=score, text=text)
        self.grades = grades
        self.prompts: dict[str, str] = {}

    def __call__(self, dimension: str, prompt: str) -> DimensionGrade:
        assert dimension == dimension_of(prompt)
        self.prompts[dimension] = prompt
        grade = self.grades.get(dimension, self.default)
        if isinstance(grade, Exception):
            raise grade
        return grade


def judge_call(client: ModelClient, model: str = "m") -> RoleCall:
    """A judge's ``RoleCall`` on ``client``: temperature 0, 1,024 output tokens."""
    return RoleCall(client, model, RoleParams(temperature=0.0, max_tokens=1024))


def _tag(text: str, tag: str) -> str | None:
    found = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", text, flags=re.S)
    return found.group(1) if found else None


class FakeModel(ModelClient):
    """A model client (what ``calls.converse`` calls) that answers each call of the judge by what it asks for
    (``stage_of``): ``REQ`` and ``COMP`` for the first two evidence stages, ``VERIFY_TURNS`` for the verifier's tool
    loop (a search, a page read, then ``VERIFIED``), ``{"score": 7, "text": "ok"}`` for each dimension, ``OK``
    otherwise.

    ``replies[stage]`` replaces a stage's reply: a reply, text, an object (sent as its JSON), an exception to raise,
    a list of turns (the verify loop), or a callable of the request returning one of those (None keeps the default).
    ``replies["grade"]`` does so for every dimension. ``reply(request)`` instead answers every call. Each reply
    spends ``usage``. Records each call: ``calls`` holds (stage, request), ``clients`` (thread, client) for the
    judge's own clients.
    """

    def __init__(self, reply: Callable[[dict[str, Any]], Any] | None = None, *, usage: dict[str, int] | None = None):
        super().__init__()
        self.reply = reply
        self.usage = usage or USAGE
        self.replies: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.clients: list[tuple[str, Any]] = []
        self._lock = threading.Lock()

    @classmethod
    def create(
        cls, model_id: str, *, api_key: str | None = None, call_settings: CallSettings | None = None
    ) -> FakeModel:
        return cls()

    def converse(self, request: dict[str, Any], *, after_timeout: bool = False) -> ConverseReply:
        stage = stage_of(request)
        with self._lock:
            self.calls.append((stage, copy.deepcopy(request)))
        answer = self.reply(request) if self.reply else self._answer(stage, request)
        if isinstance(answer, BaseException):
            raise answer
        reply = as_reply(answer)
        return ConverseReply.model_validate(reply if self.reply else {**reply, "usage": {**self.usage}})

    def _answer(self, stage: str, request: dict[str, Any]) -> Any:
        default: Any = {
            "requirements": REQ,
            "completeness": COMP,
            "verify": VERIFY_TURNS,
            "other": "OK",
        }.get(stage, {"score": 7, "text": "ok"})
        override = self.replies.get(stage, self.replies.get("grade") if stage in DIMENSION_NAMES else None)
        answer = override(request) if callable(override) else override
        answer = default if answer is None else answer
        if isinstance(answer, list):  # the verify loop's turns, one per assistant turn so far
            turn = sum(1 for message in request["messages"] if message["role"] == "assistant")
            return answer[min(turn, len(answer) - 1)]
        return answer

    def requests(self, stage: str) -> list[dict[str, Any]]:
        """The requests of one stage, in the order sent."""
        return [request for kind, request in self.calls if kind == stage]

    def prompts(self, stage: str) -> list[str]:
        """The prompts of one stage (``requirements``, ``completeness`` or a dimension), in the order sent."""
        return [first_text(request) for request in self.requests(stage)]

    def questions(self) -> list[str]:
        """The question of each answer the verifier fact-checked, in the order asked."""
        return [_tag(prompt, "question") or "" for prompt in self.prompts("requirements")]

    def graded(self) -> dict[str, str]:
        """The last prompt each dimension was graded with."""
        return {stage: first_text(request) for stage, request in self.calls if stage in DIMENSION_NAMES}


class ScriptedModel(FakeModel):
    """A model client answering ``replies`` in order (a reply, text, an object sent as its JSON, or an exception to
    raise), as a host without prompt caching; ``sent`` holds the requests, in order. For tests of the scoring layer,
    which care what is asked, not how a host streams it (``fake_bedrock`` is for the Bedrock client)."""

    def __init__(self, replies: list[Any]) -> None:
        queue = list(replies)
        super().__init__(lambda request: queue.pop(0))

    def takes_cache_points(self, model_id: str) -> bool:
        return False

    @property
    def sent(self) -> list[dict[str, Any]]:
        return [request for _, request in self.calls]


def refusing(feature: str, message: str, answer: str = "done") -> FakeModel:
    """A model client whose host refuses every request carrying ``feature`` (such as ``cachePoint`` or
    ``outputConfig``) with ``message``, and answers ``answer`` otherwise."""

    def reply(request: dict[str, Any]) -> Any:
        if feature in str(request):
            return ProviderCallError(message, error_type="provider_rejected")
        return text_reply(answer)

    return FakeModel(reply)


def question_of(request: dict[str, Any]) -> str:
    """The question a requirements request asks about."""
    return _tag(first_text(request), "question") or ""


# --------------------------------------------------------------------------- evidence tools


class FakeTools:
    """Evidence tools (``EvidenceTools``): every search returns ``results`` and every page read ``page``; either can
    be a callable of the query or URL instead (which may raise). ``fail`` is raised by every search. Records each
    call as (``search`` or ``fetch``, query or URL, options)."""

    def __init__(
        self,
        *,
        results: str | Callable[[str], str] = SEARCH_ROWS,
        page: str | Callable[[str], str] = "page text",
        fail: Exception | None = None,
        provider: str | None = None,
    ) -> None:
        self.results, self.page, self.fail, self.provider = results, page, fail, provider
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def search(self, query: str, *, max_results: int = 8, snippet_chars: int = 600) -> str:
        self.calls.append(("search", query, {"max_results": max_results, "snippet_chars": snippet_chars}))
        if self.fail:
            raise self.fail
        return self.results(query) if callable(self.results) else self.results

    def fetch(self, url: str, *, page_chars: int = 8_000) -> str:
        self.calls.append(("fetch", url, {"page_chars": page_chars}))
        return self.page(url) if callable(self.page) else self.page


def recording(reply: dict[str, Any], sent: list[tuple[str, dict[str, Any]]]) -> Callable[[Any], Any]:
    """An httpx handler answering ``reply`` and recording each request's path and body in ``sent``."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=reply)

    return handler


# --------------------------------------------------------------------------- the evidence stages on a fake verifier


def search_in(page: str, text: str) -> str:
    """What the verifier is told when it looks for ``text`` on ``page``, in a fact-check that does only that."""
    look = tool_reply("find_in_page", {"url": "https://stats.example/table", "text": text})
    final: dict[str, Any] = {"claims": [], "citation_checks": [], "summary": "ok"}
    _, sent = gather([REQ, COMP, look, final], tools=FakeTools(page=page), version=WHOLE_PAGES)
    [block] = sent[-1]["messages"][-1]["content"]
    result: str = block["toolResult"]["content"][0]["text"]
    return result.removeprefix("<tool_result>\n").removesuffix("\n</tool_result>")


def gather(
    replies: list[Any],
    *,
    question: str = "Q?",
    answer: str = "A.",
    schema: Any = None,
    tools: Any = None,
    version: JudgeVersion = V1,
) -> tuple[EvidenceReport, list[dict[str, Any]]]:
    """The evidence stages (``fact_check.fact_check``) with a verifier answering ``replies`` in order and
    ``tools`` (by default ``FakeTools()``) searching: the report, and the requests the verifier was sent."""
    client = ScriptedModel(replies)
    report = fact_check.fact_check(
        question,
        answer,
        schema,
        version_file=version,
        verifier=RoleCall(client, "m", version.params.verifier),
        tools=FakeTools() if tools is None else tools,
    )
    return report, client.sent


@dataclass
class JudgeFakes:
    """What ``fake_judge`` put behind every ``Judge``: the ``model`` answering each model call, the ``web`` tools
    answering each search and page read of the evidence providers, and ``web_calls``, the (provider, tools object) of
    each of those calls."""

    model: FakeModel
    web: FakeTools
    web_calls: list[tuple[str, int]] = field(default_factory=list)

    def providers(self) -> list[str]:
        """The evidence provider of each web call, in order."""
        return [provider for provider, _ in self.web_calls]


# --------------------------------------------------------------------------- LiteLLM


class FakeLiteLLM:
    """LiteLLM's ``completion`` as the LiteLLM client calls it: records each call's arguments (``bodies``) and
    answers with ``reply(body)``, a ``litellm.ModelResponse`` (or an exception it raises); by default a short
    ``{"score": 7, "text": "ok"}``."""

    def __init__(self) -> None:
        self.reply: Callable[[dict[str, Any]], Any] = lambda body: model_response()
        self.bodies: list[dict[str, Any]] = []

    def completion(self, **kwargs: Any) -> list[Any]:
        self.bodies.append(kwargs)
        answer = self.reply(kwargs)
        if isinstance(answer, BaseException):
            raise answer
        return [answer]

    @staticmethod
    def stream_chunk_builder(chunks: list[Any], messages: Any = None) -> Any:
        return chunks[0]

    @property
    def max_tokens(self) -> list[int]:
        return [body["max_tokens"] for body in self.bodies]


def model_response(
    content: str = '{"score": 7, "text": "ok"}', *, finish: str = "stop", output_tokens: int | None = None
) -> Any:
    """A LiteLLM reply; with ``output_tokens``, its usage."""
    usage = {} if output_tokens is None else {"usage": {"prompt_tokens": 1, "completion_tokens": output_tokens,
                                                         "total_tokens": output_tokens + 1}}  # fmt: skip
    return litellm.ModelResponse(choices=[{"finish_reason": finish, "message": {"content": content}}], **usage)


# --------------------------------------------------------------------------- HTTP posts (Valar, page readers)


def sse(*events: dict[str, Any]) -> list[str]:
    """Server-sent event lines, as Valar streams them."""
    lines: list[str] = []
    for event in events:
        lines += [f"event: {event['type']}", f"data: {json.dumps(event)}", ""]
    return lines


def valar_stream(payload: dict[str, Any]) -> list[str]:
    """The SSE lines Valar streams for a reply whose synchronous payload is ``payload``."""
    usage = payload.get("usage") or {}
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {"content": [], "stop_reason": None, "usage": {"input_tokens": 0, "output_tokens": 0}},
        },
        {"type": "ping"},
    ]
    for i, block in enumerate(payload.get("content") or []):
        kind = block["type"]
        if kind == "text":
            events += [
                {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": block["text"]}},
            ]
        elif kind == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            events += [
                {"type": "content_block_start", "index": i, "content_block": start},
                {"type": "content_block_delta", "index": i,
                 "delta": {"type": "thinking_delta", "thinking": block["thinking"]}},
                {"type": "content_block_delta", "index": i,
                 "delta": {"type": "signature_delta", "signature": block.get("signature", "")}},
            ]  # fmt: skip
        elif kind == "tool_use":
            raw = json.dumps(block["input"])
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            events += [
                {"type": "content_block_start", "index": i, "content_block": start},
                {"type": "content_block_delta", "index": i,
                 "delta": {"type": "input_json_delta", "partial_json": raw[:5]}},
                {"type": "content_block_delta", "index": i,
                 "delta": {"type": "input_json_delta", "partial_json": raw[5:]}},
            ]  # fmt: skip
        events.append({"type": "content_block_stop", "index": i})
    events += [
        {"type": "message_delta", "delta": {"stop_reason": payload.get("stop_reason")}, "usage": usage},
        {"type": "message_stop"},
    ]
    return sse(*events)


class FakeResponse:
    """A ``requests`` response: ``status_code``, ``headers``, ``text`` and ``json()`` of ``payload``, and
    ``iter_lines`` over ``lines`` (by default Valar's stream of ``payload``)."""

    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
        *,
        lines: list[str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self._payload = payload or {}
        self.text = "" if payload is None else json.dumps(payload)
        self._lines = lines if lines is not None else valar_stream(self._payload)

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload

    def iter_lines(self, **kwargs: Any) -> Any:
        # The real requests line splitter over the raw bytes the host would send.
        raw = requests.models.Response()
        raw.raw = io.BytesIO("\n".join(self._lines).encode("utf-8"))
        return raw.iter_lines(**kwargs)


def valar_reply(
    *content: dict[str, Any], stop_reason: str = "end_turn", usage: dict[str, int] | None = None
) -> FakeResponse:
    """Valar's streamed reply holding ``content`` blocks."""
    usage = usage or {"input_tokens": 12, "output_tokens": 30}
    return FakeResponse(200, {"content": list(content), "stop_reason": stop_reason, "usage": usage})


class FakeHTTP:
    """``requests.Session.post`` for every client that posts with ``requests`` (Valar, the page readers): answers
    with ``replies`` in order, or ``reply(url, body)``. Records each post: its url, json and headers, and the session
    and thread it went out on."""

    def __init__(self) -> None:
        self.replies: list[FakeResponse] = []
        self.reply: Callable[[str, dict[str, Any]], FakeResponse] | None = None
        self.posts: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def post(self, session: requests.Session, url: str, *, json: Any = None, headers: Any = None, **_: Any) -> Any:
        with self._lock:
            self.posts.append({
                "url": url, "json": json, "headers": headers, "session": id(session),
                "thread": threading.current_thread().name,
            })  # fmt: skip
            return self.reply(url, json) if self.reply else self.replies.pop(0)


# --------------------------------------------------------------------------- versions and inputs


def saved_evidence(judge: Judge, item: JudgeInput, report: dict[str, Any] | None, **changes: Any) -> Evidence:
    """Evidence for ``item`` holding ``report``, as a caller that saved it would load it."""
    fields: dict[str, Any] = {
        "judge_version": judge.version, "key": judge.evidence_key(item), "report": report,
        "gathered_at": datetime.now(UTC), "settings": judge.settings(), "seconds": 1.0, "usage": [],
    }  # fmt: skip
    return Evidence(**{**fields, **changes})


SETTINGS = Settings(
    models={"judge": "valar:m", "verifier": "valar:m"}, version_sha256="0" * 64, evidence="version", web_evals="0.0.0"
)


def score_record(
    line: int = 1, overall: float | None = 7.0, *, dimensions: dict[str, Dimension] | None = None, **fields: Any
) -> ScoreRecord:
    """The score record of input ``line``, its judgement's ``overall`` and ``dimensions`` as given; ``fields`` replace
    the record's own (``judgement=None`` for an answer that failed before scoring)."""
    judgement = Judgement(
        judge_version=JUDGE_VERSION, dimensions=dimensions or {}, overall=overall, scored=len(dimensions or {}),
        evidence_web_calls=0, evidence_web_evals="0.0.0", settings=SETTINGS, seconds=1.0, usage=[],
    )  # fmt: skip
    return ScoreRecord(**{"id": None, "line": line, "judge_version": JUDGE_VERSION, "judgement": judgement, **fields})


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The JSON lines of ``path``."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prices_file(tmp_path: Path, prices: dict[str, Any]) -> Path:
    """A ``--prices`` file holding ``prices``."""
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(prices), encoding="utf-8")
    return path


def answers_file(tmp_path: Path, *rows: dict[str, Any] | str, name: str = "answers.jsonl") -> Path:
    """An answers file of ``rows``, each an object or a line as it is."""
    path = tmp_path / name
    path.write_text(
        "".join((row if isinstance(row, str) else json.dumps(row)) + "\n" for row in rows), encoding="utf-8"
    )
    return path


# --------------------------------------------------------------------------- golden files

GOLDEN_DIR = Path(__file__).parent / "golden"

Golden = Callable[[str, Any, str], None]
# The ``ship_version`` and ``router_evidence`` fixtures (``conftest.py``).
ShipVersion = Callable[..., None]
RouterEvidence = Callable[[str, Callable[[Any], Any]], Any]


def check_golden(name: str, value: Any, message: str, *, regen: bool) -> None:
    """``value`` as JSON must equal ``golden/<name>`` as text; ``regen`` rewrites the file instead. A mismatch shows a
    unified diff with the strings' ``\\n`` escapes expanded, so a changed prompt line reads as a changed line."""
    path = GOLDEN_DIR / name
    got = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if regen:
        path.write_text(got, encoding="utf-8", newline="\n")
        return
    want = path.read_text(encoding="utf-8")
    if got != want:
        diff = difflib.unified_diff(
            want.replace("\\n", "\n").splitlines(),
            got.replace("\\n", "\n").splitlines(),
            f"golden/{name}",
            "rendered now",
            lineterm="",
        )
        raise AssertionError(f"{message}\n" + "\n".join(diff))


def installed_litellm(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    """LiteLLM's installed version as the judge reads it; None: not installed."""
    real = metadata.version

    def found(name: str) -> str:
        if name != "litellm":
            return real(name)
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(metadata, "version", found)
