"""Reading a model's reply: the JSON object it holds, whatever text surrounds it."""

import json

import pytest

from web_evals.scoring.roles import extract_json_object


def test_extract_json_object_skips_a_leading_string() -> None:
    # A reply whose first JSON value is a string, not the object after it.
    assert extract_json_object('"Verification complete."\n{"claims": [], "summary": "ok"}') == {
        "claims": [],
        "summary": "ok",
    }
    assert extract_json_object('Here is the JSON: {"a": 1} trailing') == {"a": 1}
    with pytest.raises((ValueError, json.JSONDecodeError)):
        extract_json_object('"just a string"')


def test_a_broken_reply_is_an_error_not_its_first_inner_object() -> None:
    broken = '{"claims": [{"claim": "a", "verdict": "supported"}], "summary": "the "quoted" word"}'
    with pytest.raises(json.JSONDecodeError):
        extract_json_object(broken)


def test_trailing_prose_with_empty_braces_keeps_the_reply_object() -> None:
    assert extract_json_object('{"score": 7, "text": "x"} (the format was {})') == {"score": 7, "text": "x"}


def test_a_fenced_reply_on_one_line_is_read() -> None:
    assert extract_json_object('```json {"score": 5}```') == {"score": 5}
    assert extract_json_object('```json\n{"score": 5}\n```') == {"score": 5}


@pytest.mark.parametrize(
    "reply",
    [
        '{"score": 3, "text": "x"}\nThe answer contained {"score": 10, "text": "y"} which I ignored.',
        'The answer quotes {"score": 10, "text": "y"}; my verdict: {"score": 3, "text": "x"}',
    ],
)
def test_a_reply_with_several_objects_is_an_error_whichever_comes_first(reply: str) -> None:
    with pytest.raises(ValueError, match="more than one JSON object"):
        extract_json_object(reply)
