"""Whose failure an error is, by its text: a rate limit is the account's whatever else it says, and a request too large
or refused for what it holds is that request's alone."""

import pytest

from webench.vendors.errors import fails_one_request_only

TPM = "on tokens per min (TPM): Limit 30000, Requested 41000"


@pytest.mark.parametrize(
    "text",
    [
        f"RateLimitError: Error code: 429 - Request too large for gpt-6.1-sol {TPM}",
        f"RateLimitError: Error code: 429 - {{'error': {{'message': 'Request too large for gpt-6.1-sol {TPM}. The "
        "input or output tokens must be reduced in order to run successfully.', 'type': 'tokens', 'param': None, "
        "'code': 'rate_limit_exceeded'}}",
        "Valar HTTP 429: request too large",
        "APIStatusError: Error code: 429 - prompt is too long",
        "BadRequestError: rate limit: the input is too long for what is left of this minute",
        "BadRequestError: Rate limit reached: too many input tokens",
        f"BadRequestError: request too large {TPM}",
        "ServiceUnavailableException: Too many tokens, please wait before trying again.",
        "RateLimitError: Error code: 429 - {'error': {'message': 'Too many requests under your content management "
        "policy', 'code': 'content_filter'}}",
        "RateLimitError: Error code: 429 - {'type': 'error', 'error': {'type': 'request_too_large'}}",
    ],
)
def test_a_rate_limit_is_the_accounts_failure_whatever_else_it_says(text: str) -> None:
    assert not fails_one_request_only(text)


@pytest.mark.parametrize(
    "text",
    [
        "RequestTooLargeError: Error code: 413 - {'type': 'error', 'error': {'type': 'request_too_large', 'message': "
        "'Request exceeds the maximum size'}}",
        "APIStatusError: Error code: 413 - The body is over 32 MB",
        "APIStatusError: Error code: 413",
        "BadRequestError: {'type': 'error', 'error': {'type': 'request_too_large'}}",
        "APIStatusError: Request body too large",
        "BadRequestError: Error code: 400 - {'error': {'message': 'The response was filtered', 'code': "
        "'content_filter'}}",
        "BadRequestError: Error code: 400 - The prompt triggered our content management policy. Please modify it.",
        "BadRequestError: Error code: 400 - Invalid prompt: your prompt was flagged as potentially violating our usage "
        "policy. Please try again with a different prompt.",
        "BadRequestError: Error code: 400 - input length and `max_tokens` exceed context limit: 190000 + 16000 > "
        "200000, decrease input length or `max_tokens` and try again",
        "BadRequestError: input length and max_tokens exceed context limit: 190000 + 16000 > 200000",
        "ValidationException: An error occurred (ValidationException) when calling the Converse operation: The model "
        "returned the following errors: Input Tokens Exceeded: Number of input tokens exceeds maximum length. Please "
        "update the input to try again.",
        "ValidationException: Input Tokens Exceeded",
        "ValidationException: Number of input tokens exceeds maximum length",
        "BadRequestError: Error code: 400 - Invalid 'input[0].output': string too long. Expected a string with maximum "
        "length 1000, but got a string with length 1100 instead.",
        "BadRequestError: Error code: 400 - {'error': {'message': 'Invalid input', 'code': 'string_above_max_length'}}",
    ],
)
def test_a_request_too_large_or_refused_for_what_it_holds_fails_alone(text: str) -> None:
    assert fails_one_request_only(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("ThrottlingException: Too many tokens for this account", False, id="throttling"),
        pytest.param("BadRequestError: the request was throttled: input is too long", False, id="throttled"),
        pytest.param("BadRequestError: prompt is too long: 214290 tokens > 200000 maximum", True, id="429 in a count"),
        pytest.param("InternalServerError: Error code: 500 - failed after 413 tokens", False, id="413 in a count"),
        pytest.param(
            "PermissionDeniedError: Error code: 403 - {'type': 'error', 'error': {'type': 'permission_error', "
            "'message': 'This account is closed for violating our usage policy.'}}",
            False,
            id="an account closed under the usage policy",
        ),
        pytest.param(
            "BadRequestError: Error code: 400 - Your credit balance is too low for a request body too large",
            False,
            id="out of credit",
        ),
        pytest.param("RateLimitError: Error code: 429 - Too many requests", False, id="a plain rate limit"),
        pytest.param("APIConnectionError: Connection error.", False, id="connection"),
    ],
)
def test_other_refusals_stay_whose_they_were(text: str, expected: bool) -> None:
    assert fails_one_request_only(text) is expected
