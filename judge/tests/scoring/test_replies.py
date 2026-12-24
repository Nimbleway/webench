"""Reply schemas (strict structured output): sent in each host's form on calls without tools, never on a tool loop's
turns, and dropped for a model whose host refuses them."""

import json
from typing import Any

import pytest

from fakes import FakeModel, fake_bedrock, refusing, text_reply
from web_evals import JudgeError
from web_evals.clients.models import calls, litellm_client, valar_client
from web_evals.clients.models.base import ProviderCallError
from web_evals.clients.models.shapes import output_config
from web_evals.scoring import replies, roles
from web_evals.scoring.roles import converse_json

SCHEMA = replies.SCHEMAS[replies.DimensionGrade]
GRADE_SCHEMA = SCHEMA[1]
REQUEST = {"messages": [{"role": "user", "content": [{"text": "hi"}]}], "inferenceConfig": {"maxTokens": 10}}


def test_bedrock_gets_the_schema_as_converse_output_config() -> None:
    client = fake_bedrock([text_reply('{"score": 7, "text": "ok"}')])
    converse_json("rate it", client=client, model_id="m", output_schema=SCHEMA)
    sent = client.runtime.calls[0]["outputConfig"]["textFormat"]
    assert sent["type"] == "json_schema"
    assert sent["structure"]["jsonSchema"]["name"] == "grade"
    assert json.loads(sent["structure"]["jsonSchema"]["schema"]) == GRADE_SCHEMA


def test_valar_gets_it_as_anthropic_output_config() -> None:
    body = valar_client.to_messages_request(modelId="m", outputConfig=output_config(*SCHEMA), **REQUEST)
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": GRADE_SCHEMA}}
    assert "output_config" not in valar_client.to_messages_request(modelId="m", **REQUEST)


def test_litellm_sends_a_strict_response_format_only_to_a_model_that_takes_one() -> None:
    body = litellm_client.to_chat_request(modelId="gpt-4.1", outputConfig=output_config(*SCHEMA), **REQUEST)
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "grade", "schema": GRADE_SCHEMA, "strict": True},
    }
    client = litellm_client.LiteLLMClient()
    assert [client.takes_reply_schema(m) for m in ("litellm:gpt-4.1", "litellm:no-such-model")] == [True, False]


def test_a_client_that_takes_no_schema_is_sent_none() -> None:
    class Unstructured(FakeModel):
        def takes_reply_schema(self, model_id: str) -> bool:
            return False

    client = Unstructured(lambda request: text_reply('{"score": 6, "text": "ok"}'))
    converse_json("rate", client=client, model_id="m", output_schema=SCHEMA)
    assert "outputConfig" not in client.calls[0][1]


def test_a_tool_loop_turn_never_carries_a_schema() -> None:
    client = fake_bedrock([text_reply("{}")])
    tools = [{"toolSpec": {"name": "t", "description": "d", "inputSchema": {"json": {"type": "object"}}}}]
    calls.converse(REQUEST["messages"], client=client, model_id="m", tools=tools, output_schema=SCHEMA)
    assert "outputConfig" not in client.runtime.calls[0]


def test_a_host_that_refuses_the_schema_is_asked_without_it_from_then_on() -> None:
    client = refusing("outputConfig", "this model doesn't support outputConfig", '{"score": 6, "text": "ok"}')
    assert converse_json("rate", client=client, model_id="m", output_schema=SCHEMA)["score"] == 6
    assert ["outputConfig" in request for _, request in client.calls] == [True, False]
    converse_json("rate", client=client, model_id="m", output_schema=SCHEMA)
    assert "outputConfig" not in client.calls[-1][1]
    assert (client.refused_reply_schema, client.refused_cache_points) == ({"m"}, set())
    assert not FakeModel().refused_reply_schema  # learned for this client only


def test_a_refusal_for_anything_else_is_not_retried_without_the_schema() -> None:
    client = FakeModel(lambda request: ProviderCallError("input too long", error_type="provider_rejected"))
    with pytest.raises(JudgeError):
        converse_json("rate", client=client, model_id="m", output_schema=SCHEMA)
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("shape", "reply"),
    [
        (
            replies.RequirementsReply,
            {
                "set_question": True,
                "requirements": [{"id": "r1", "requirement": "x", "type": "list", "critical": True}],
                "derivation": [],
            },
        ),
        (replies.CompletenessReply, {"checks": [{"id": "r1", "status": "covered", "answer_value": None}]}),
    ],
)
def test_a_reply_that_fits_the_schema_fits_the_shape(shape: Any, reply: dict[str, Any]) -> None:
    assert replies.shape_error(shape, reply) is None


SHAPES = list(replies.SCHEMAS.items())


def _samples(node: dict[str, Any]) -> list[Any]:
    """Values the schema allows: every enum value and both branches of an optional one."""
    if "anyOf" in node:
        return [v for branch in node["anyOf"] for v in _samples(branch)]
    if "enum" in node:
        return list(node["enum"])
    kind = node["type"]
    if kind == "object":
        props = node["properties"]
        base = {name: _samples(sub)[0] for name, sub in props.items()}
        return [base] + [{**base, name: v} for name, sub in props.items() for v in _samples(sub)[1:]]
    if kind == "array":
        return [[v] for v in _samples(node["items"])]
    return {"string": ["x"], "boolean": [True], "number": [5.0], "integer": [5], "null": [None]}[kind]


@pytest.mark.parametrize(("shape", "named"), SHAPES, ids=[name for _, (name, _) in SHAPES])
def test_every_reply_its_schema_allows_fits_its_model(shape: Any, named: tuple[str, dict[str, Any]]) -> None:
    for reply in _samples(named[1]):
        assert replies.shape_error(shape, reply) is None, reply


# The schemas as hosts are sent them, byte for byte: they are generated from the reply models, so a pydantic release
# or a model edit that changes them shows up here. A deliberate change updates these strings.
SENT = {
    "requirements": '{"type": "object", "properties": {"set_question": {"type": "boolean"}, "requirements": {"type": '
    '"array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "requirement": {"type": "string"}, '
    '"type": {"type": "string", "enum": ["deliverable", "list", "count", "constraint", "format"]}, "critical": '
    '{"type": "boolean"}}, "required": ["id", "requirement", "type", "critical"], "additionalProperties": false}}, '
    '"derivation": {"type": "array", "items": {"type": "string"}}}, "required": ["set_question", "requirements", '
    '"derivation"], "additionalProperties": false}',
    "completeness": '{"type": "object", "properties": {"checks": {"type": "array", "items": {"type": "object", '
    '"properties": {"id": {"type": "string"}, "status": {"type": "string", "enum": ["covered", "partial", '
    '"declared_unknown", "missing"]}, "answer_value": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, '
    '"required": ["id", "status", "answer_value"], "additionalProperties": false}}}, "required": ["checks"], '
    '"additionalProperties": false}',
    "grade": '{"type": "object", "properties": {"text": {"type": "string"}, "score": {"type": "integer"}}, '
    '"required": ["text", "score"], "additionalProperties": false}',
}


@pytest.mark.parametrize("name", sorted(SENT))
def test_each_reply_schema_is_sent_as_it_always_was(name: str) -> None:
    schemas = {named: schema for named, schema in replies.SCHEMAS.values()}
    assert json.dumps(schemas[name]) == SENT[name]


def test_a_raw_control_character_inside_a_string_is_read() -> None:
    assert roles.extract_json_object('{"summary": "a\tb\nc"}') == {"summary": "a\tb\nc"}
