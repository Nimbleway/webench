"""The HTTP client the proxy reaches a hosted MCP server with."""

from typing import Any

import httpx2  # comes with mcp, whose transport takes this client
from mcp.types import INTERNAL_ERROR, ErrorData, JSONRPCError
from pydantic import ValidationError

HTTP_TIMEOUT = httpx2.Timeout(30.0, read=300.0)
"""Seconds; the timeouts of mcp's own client. A server may hold a response stream open."""


class StatusNamingClient(httpx2.AsyncClient):
    """Says in the reply to a refused request what the server said, with the HTTP status. The MCP client words any
    refusal as "Server returned an error response", unless its body is a JSON-RPC error, whose words it passes on."""

    async def send(self, request: httpx2.Request, **options: Any) -> httpx2.Response:
        response = await super().send(request, **options)
        if request.method != "POST" or not response.is_error:
            return response
        try:
            await response.aread()
        finally:
            await response.aclose()
        given = _json_rpc_error(response)
        if given is None and response.status_code == httpx2.codes.NOT_FOUND:
            return response  # the MCP client reads a plain 404 itself: a session that is over, or an unknown method
        said = given.message if given is not None else response.text
        named = f"HTTP {response.status_code}: {said}" if said else f"HTTP {response.status_code}"
        error = (given or ErrorData(code=INTERNAL_ERROR, message=named)).model_copy(update={"message": named})
        body = JSONRPCError(jsonrpc="2.0", id=None, error=error).model_dump(mode="json", by_alias=True)
        return httpx2.Response(response.status_code, json=body, request=request)


def _json_rpc_error(response: httpx2.Response) -> ErrorData | None:
    try:
        return JSONRPCError.model_validate_json(response.content).error
    except ValidationError:
        return None
