"""web-evals judge on Valar: ``valar:<model>`` pins run the Bedrock Converse paths over Valar Messages."""

from __future__ import annotations

import json
import threading

import pytest

from fakes import COMP, REQ, FakeHTTP, FakeResponse, FakeTools, sse, valar_reply
from web_evals.clients.models import base, refs, valar_client
from web_evals.clients.models import calls as model_calls
from web_evals.clients.models.payloads import ConverseUsage, MessagesReply, MessagesToolUse
from web_evals.clients.models.usage import ModelUsage, llm_usage_meter
from web_evals.errors import ModelCallError
from web_evals.scoring import judge_version
from web_evals.scoring.evidence import fact_check, verifier
from web_evals.scoring.roles import RoleCall, converse_json

GLM_NAME = "zai-org/GLM-5.2"
GLM = f"valar:{GLM_NAME}"


def _valar_client(http: FakeHTTP, responses: list[FakeResponse]) -> valar_client.ValarClient:
    http.replies.extend(responses)
    return valar_client.ValarClient(api_key="test-key", base_url="https://valar.test")


pytestmark = pytest.mark.usefixtures("no_backoff")


def test_converse_request_maps_to_messages_with_the_room_converse_sized() -> None:
    body = valar_client.to_messages_request(
        modelId=GLM_NAME,
        messages=[
            {"role": "user", "content": [{"text": "check this"}]},
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "plan", "signature": "sig"}}},
                    {"toolUse": {"toolUseId": "t1", "name": "web_search", "input": {"query": "q"}}},
                ],
            },
            {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "results"}]}}]},
        ],
        inferenceConfig={"maxTokens": 1024 + model_calls.REASONING_HEADROOM_TOKENS, "temperature": 0},
        system=[{"text": "be strict"}],
        toolConfig={"tools": verifier.verifier_tools(judge_version.load_version("web-evals-v1.0").evidence)},
    )
    assert body["model"] == GLM_NAME
    assert body["max_tokens"] == 1024 + model_calls.REASONING_HEADROOM_TOKENS
    assert body["temperature"] == 0
    assert body["system"] == "be strict"
    assert body["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "plan", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "web_search", "input": {"query": "q"}},
    ]
    assert body["messages"][2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": [{"type": "text", "text": "results"}],
            "is_error": False,
        }
    ]
    assert [t["name"] for t in body["tools"]] == ["web_search", "fetch_page"]
    assert body["tools"][0]["input_schema"]["required"] == ["query"]


def test_json_tool_results_are_sent_as_json() -> None:
    body = valar_client.to_messages_request(
        modelId=GLM_NAME,
        messages=[
            {
                "role": "user",
                "content": [{"toolResult": {"toolUseId": "t1", "content": [{"json": {"ok": True, "v": None}}]}}],
            }
        ],
        inferenceConfig={"maxTokens": 100},
    )
    assert body["messages"][0]["content"][0]["content"] == [{"type": "text", "text": '{"ok": true, "v": null}'}]


def test_every_call_streams_so_long_generations_do_not_hit_the_sync_504(http: FakeHTTP) -> None:
    client = _valar_client(http, [valar_reply({"type": "text", "text": "OK"})])
    client.converse(
        {
            "modelId": GLM,
            "messages": [{"role": "user", "content": [{"text": "x"}]}],
            "inferenceConfig": {"maxTokens": 1024},
        }
    )
    assert http.posts[0]["json"]["stream"] is True


def test_stream_folds_thinking_text_and_tool_input_into_one_payload() -> None:
    lines = sse(
        {"type": "message_start", "message": {"content": [], "model": "zai-org/GLM-5.3", "usage": {"input_tokens": 0}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "look "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "it up"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "c1", "name": "web_search", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"query": "N'},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": 'VIDIA revenue"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"input_tokens": 14, "output_tokens": 169, "cache_read_input_tokens": 8},
        },
        {"type": "message_stop"},
    )
    assert valar_client.collect_stream(lines) == MessagesReply.model_validate(
        {
            "model": "zai-org/GLM-5.3",
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 14, "output_tokens": 169, "cache_read_input_tokens": 8},
            "content": [
                {"type": "thinking", "thinking": "look it up", "signature": "sig"},
                {"type": "tool_use", "id": "c1", "name": "web_search", "input": {"query": "NVIDIA revenue"}},
            ],
        }
    )


def test_unicode_line_separators_inside_the_reply_do_not_split_the_stream(http: FakeHTTP) -> None:
    text = "line one line two para\x85next\x1cend"
    lines = [
        f"data: {json.dumps(event, ensure_ascii=False)}"
        for event in (
            {"type": "message_start", "message": {"content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        )
    ]
    client = _valar_client(http, [FakeResponse(200, lines=lines)])
    resp = client.converse(
        {
            "modelId": GLM,
            "messages": [{"role": "user", "content": [{"text": "x"}]}],
            "inferenceConfig": {"maxTokens": 100},
        }
    )
    assert resp.text == text


def test_tool_call_without_arguments_gets_an_empty_input() -> None:
    lines = sse(
        {"type": "message_start", "message": {"content": []}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "c1", "name": "fetch_page", "input": {}},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    )
    [block] = valar_client.collect_stream(lines).content
    assert isinstance(block, MessagesToolUse)
    assert block.input == {}


def test_reply_cut_off_mid_tool_input_is_asked_again_with_more_room(http: FakeHTTP) -> None:
    cut = FakeResponse(
        200,
        lines=sse(
            {"type": "message_start", "message": {"content": []}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "c1", "name": "web_search", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"query": "NVID'},
            },
            {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}},
            {"type": "message_stop"},
        ),
    )
    client = _valar_client(http, [cut, valar_reply({"type": "text", "text": '{"score": 5}'})])
    assert converse_json("grade it", client=client, model_id=GLM, max_tokens=1024) == {"score": 5}
    assert [r["json"]["max_tokens"] for r in http.posts] == [
        1024 + model_calls.REASONING_HEADROOM_TOKENS,
        1024 + model_calls.ESCALATED_HEADROOM_TOKENS,
    ]


def test_stream_error_event_is_retried_as_transient(http: FakeHTTP) -> None:
    broken = FakeResponse(
        200,
        lines=sse(
            {"type": "message_start", "message": {"content": []}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
        ),
    )
    client = _valar_client(http, [broken, valar_reply({"type": "text", "text": '{"score": 6}'})])
    assert converse_json("grade it", client=client, model_id=GLM) == {"score": 6}
    assert len(http.posts) == 2


def test_stream_cut_off_before_message_stop_is_never_a_score(http: FakeHTTP) -> None:
    partial = sse(
        {"type": "message_start", "message": {"content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": '{"score": 2}'}},
    )
    client = _valar_client(http, [FakeResponse(200, lines=partial) for _ in range(2)])
    with pytest.raises(ModelCallError) as err:
        converse_json("grade it", client=client, model_id=GLM, retries=2)
    assert err.value.error_type == "provider_transient"
    assert "message_stop" in str(err.value)


def test_a_reply_out_of_shape_is_retried_and_its_error_names_no_reply_text(http: FakeHTTP) -> None:
    nameless = sse(
        {"type": "message_start", "message": {"content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "input": {}}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '{"query": "the model words"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    )  # fmt: skip
    client = _valar_client(http, [FakeResponse(200, lines=nameless)])
    with pytest.raises(valar_client.ValarError, match="out of shape: content.0.tool_use.name") as raised:
        client.converse({"modelId": GLM, "messages": [{"role": "user", "content": [{"text": "x"}]}],
                         "inferenceConfig": {"maxTokens": 100}})  # fmt: skip
    assert raised.value.error_type == "provider_transient"
    assert "model words" not in str(raised.value)


def test_omitted_temperature_is_not_sent() -> None:
    body = valar_client.to_messages_request(
        modelId=GLM_NAME, messages=[{"role": "user", "content": [{"text": "hi"}]}], inferenceConfig={"maxTokens": 5}
    )
    assert "temperature" not in body


def test_messages_reply_maps_to_converse_and_text_skips_thinking() -> None:
    resp = valar_client.to_converse_response(
        MessagesReply.model_validate(
            {
                "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": '{"score": 8}'}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 40, "cache_read_input_tokens": 60},
            }
        )
    )
    assert resp.text == '{"score": 8}'
    assert resp.usage == ConverseUsage(input_tokens=100, output_tokens=40, cache_read_tokens=60, cache_write_tokens=0)


def test_a_cache_write_is_metered_apart_from_the_uncached_input() -> None:
    resp = valar_client.to_converse_response(
        MessagesReply.model_validate(
            {
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 3, "cache_creation_input_tokens": 2_048},
            }
        )
    )
    assert (resp.usage.input_tokens, resp.usage.cache_write_tokens) == (12, 2_048)


def test_valar_model_calls_valar_and_meters_under_the_prefixed_id(http: FakeHTTP) -> None:
    client = _valar_client(
        http,
        [
            FakeResponse(429, {"error": "slow down"}),
            valar_reply({"type": "text", "text": '{"score": 7, "text": "ok"}'}),
        ],
    )
    with llm_usage_meter() as meter:
        payload = converse_json("grade it", client=client, model_id=GLM)
    assert payload == {"score": 7, "text": "ok"}
    assert len(http.posts) == 2
    assert http.posts[0]["url"] == "https://valar.test/v1/messages"
    assert http.posts[0]["headers"] == {
        "Authorization": "Bearer test-key",
        "X-Valar-Completion-Window": "standard",
    }
    assert meter.records() == [
        ModelUsage(
            model=GLM,
            calls=1,
            input_tokens=12,
            output_tokens=30,
            cache_read_tokens=0,
            cache_write_tokens=0,
            served_as=(),
        )
    ]


def test_completion_window_comes_from_the_env(monkeypatch: pytest.MonkeyPatch, http: FakeHTTP) -> None:
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "ASAP")
    client = valar_client.ValarClient(api_key="k")
    http.replies.append(valar_reply({"type": "text", "text": "OK"}))
    client.converse(
        {
            "modelId": GLM,
            "messages": [{"role": "user", "content": [{"text": "x"}]}],
            "inferenceConfig": {"maxTokens": 5},
        }
    )
    assert http.posts[0]["headers"]["X-Valar-Completion-Window"] == "asap"


def test_unknown_completion_window_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "overnight")
    with pytest.raises(base.ModelUnavailableError, match="overnight"):
        valar_client.ValarClient(api_key="k")


def test_usage_is_keyed_by_completion_window_because_each_is_priced_differently(http: FakeHTTP) -> None:
    for window, key in (("standard", GLM), ("asap", f"{GLM}@asap"), ("flex", f"{GLM}@flex")):
        client = valar_client.ValarClient(api_key="k", window=window)
        http.replies.append(valar_reply({"type": "text", "text": "OK"}))
        with llm_usage_meter() as meter:
            model_calls.converse([{"role": "user", "content": [{"text": "x"}]}], client=client, model_id=GLM)
        assert [r.model for r in meter.records()] == [key]


def test_valar_auth_failure_is_fatal_and_not_retried(http: FakeHTTP) -> None:
    client = _valar_client(http, [FakeResponse(401, {"error": "bad key"})])
    with pytest.raises(ModelCallError) as err:
        model_calls.converse([{"role": "user", "content": [{"text": "x"}]}], client=client, model_id=GLM)
    assert err.value.error_type == "provider_fatal"
    assert err.value.attempts == 1


def test_missing_valar_key_is_a_provider_outage() -> None:
    with pytest.raises(base.ModelUnavailableError, match="VALAR_API_KEY"):
        refs.client_for_model(GLM)


def test_verifier_tool_loop_round_trips_through_valar(http: FakeHTTP) -> None:
    client = _valar_client(
        http,
        [
            valar_reply({"type": "text", "text": json.dumps(REQ)}),
            valar_reply({"type": "text", "text": json.dumps(COMP)}),
            valar_reply(
                {"type": "thinking", "thinking": "search first", "signature": "s1"},
                {"type": "tool_use", "id": "call_1", "name": "web_search", "input": {"query": "nvidia revenue"}},
                stop_reason="tool_use",
            ),
            valar_reply({"type": "text", "text": '{"claims": [], "summary": "fine"}'}),
        ],
    )
    version_file = judge_version.load_version("web-evals-v1.0")
    with llm_usage_meter() as meter:
        report = fact_check.fact_check(
            "Q?",
            "A.",
            None,
            version_file=version_file,
            verifier=RoleCall(client, GLM, version_file.params.verifier),
            tools=FakeTools(results=lambda query: f"results for {query}"),
        )
    assert report.verification.claims == [] and report.verification.summary == "fine"
    assert report.tool_calls == ['web_search:{"query": "nvidia revenue"}']
    assert report.tool_errors == 0
    first, second = (r["json"] for r in http.posts[2:])
    # Each turn is marked for prompt caching: the system prompt, and the latest message (the next turn's prefix).
    [system] = first["system"]
    assert system["type"] == "text" and system["cache_control"] == {"type": "ephemeral"}
    assert first["messages"][0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in second["messages"][0]["content"][-1]
    assert second["messages"][1]["content"][0] == {"type": "thinking", "thinking": "search first", "signature": "s1"}
    assert second["messages"][2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": [{"type": "text", "text": "<tool_result>\nresults for nvidia revenue\n</tool_result>"}],
            "is_error": False,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert "cache_control" not in str(first["tools"])
    assert [(r.input_tokens, r.output_tokens) for r in meter.records()] == [(4 * 12, 4 * 30)]


def test_threads_share_a_valar_client_but_never_a_session(http: FakeHTTP) -> None:
    http.reply = lambda url, body: valar_reply({"type": "text", "text": "OK"})
    client = valar_client.ValarClient(api_key="test-key", base_url="https://valar.test")
    started, finished = threading.Barrier(3, timeout=10), threading.Barrier(3, timeout=10)

    def call() -> None:
        started.wait()
        for _ in range(2):
            model_calls.converse([{"role": "user", "content": [{"text": "x"}]}], client=client, model_id=GLM)
        finished.wait()  # every thread (and so its session) lives until all have posted

    threads = [threading.Thread(target=call) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    sessions = {(post["thread"], post["session"]) for post in http.posts}
    assert len(sessions) == 3  # one session per thread, kept for its later calls
    assert len({session for _, session in sessions}) == 3


GLM_5_3 = "valar:zai-org/GLM-5.3"
_TIMEOUT_EVENT = {"type": "error", "error": {"type": "timeout_error", "message": "request did not complete in time"}}


def _windows(http: FakeHTTP) -> list[str]:
    return [r["headers"]["X-Valar-Completion-Window"] for r in http.posts]


@pytest.mark.parametrize(
    "timed_out",
    [
        FakeResponse(504, {"type": "error", "error": {"type": "timeout_error"}}),
        FakeResponse(200, lines=sse({"type": "message_start", "message": {"content": []}}, _TIMEOUT_EVENT)),
    ],
    ids=["http_504", "stream_timeout_error"],
)
def test_a_valar_timeout_is_retried_on_asap_and_metered_at_the_asap_price(
    timed_out: FakeResponse, http: FakeHTTP
) -> None:
    client = _valar_client(http, [timed_out, FakeResponse(504), valar_reply({"type": "text", "text": '{"score": 4}'})])
    with llm_usage_meter() as meter:
        assert converse_json("grade it", client=client, model_id=GLM_5_3) == {"score": 4}
    assert _windows(http) == ["standard", "asap", "asap"]
    assert [r.model for r in meter.records()] == [f"{GLM_5_3}@asap"]
    http.replies.append(valar_reply({"type": "text", "text": '{"score": 4}'}))
    converse_json("grade it", client=client, model_id=GLM_5_3)
    assert _windows(http)[-1] == "standard"  # only that call moved; the next one starts on standard again


def test_other_transient_errors_retry_on_the_same_window(http: FakeHTTP) -> None:
    busy = FakeResponse(
        200,
        lines=sse(
            {"type": "message_start", "message": {"content": []}},
            {"type": "error", "error": {"type": "overloaded_error"}},
        ),
    )
    client = _valar_client(http, [FakeResponse(503), busy, valar_reply({"type": "text", "text": '{"score": 4}'})])
    with llm_usage_meter() as meter:
        converse_json("grade it", client=client, model_id=GLM_5_3)
    assert _windows(http) == ["standard", "standard", "standard"]
    assert [r.model for r in meter.records()] == [GLM_5_3]


def test_v1_was_measured_with_glm_5_3_on_valar_for_both_roles() -> None:
    assert judge_version.load_version("web-evals-v1.0").reference_models.model_dump() == {
        "judge": GLM_5_3,
        "verifier": GLM_5_3,
    }


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_request_valar_refuses_for_its_content_is_this_answers_error(status: int, http: FakeHTTP) -> None:
    client = _valar_client(http, [FakeResponse(status, {"error": "prompt is too long"})])
    with pytest.raises(ModelCallError) as err:
        model_calls.converse([{"role": "user", "content": [{"text": "x"}]}], client=client, model_id=GLM)
    assert (err.value.error_type, err.value.attempts) == ("provider_rejected", 1)


def test_call_settings_without_a_valar_host_keep_the_configured_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VALAR_BASE_URL", "https://valar.example")
    client = valar_client.ValarClient(api_key="k", call_settings=base.CallSettings(window="asap"))
    assert client.call_settings.hosts == {"valar": "https://valar.example"}  # what results record, and where calls go


@pytest.mark.parametrize(
    "lines",
    [
        ["data: {not json"],  # a line that isn't JSON
        sse({"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "x"}}),  # no such block
    ],
)
def test_an_unreadable_stream_is_a_transient_valar_error(lines: list[str], http: FakeHTTP) -> None:
    client = _valar_client(http, [FakeResponse(200, lines=lines)])
    with pytest.raises(valar_client.ValarError, match="stream unreadable") as raised:
        client.converse({"modelId": GLM, "messages": [], "inferenceConfig": {"maxTokens": 100}})
    assert raised.value.error_type == "provider_transient"
