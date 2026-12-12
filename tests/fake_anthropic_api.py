"""A stand-in for Anthropic's Messages API on 127.0.0.1, for the tests.

Standard library only. It serves `POST /v1/messages` and answers it from the list a test gives,
in the shapes Anthropic's documents show (the Messages reference and the errors page, read
2026-11-17): a text, a thinking block, a tool call, a refusal, an answer cut off, the two 400s
Roboglot repairs, the error envelope, and a connection dropped. Like the real API it takes a key
in `x-api-key` or as a bearer token, and a request with neither is a 401.

It proves what Roboglot sends through the real `anthropic` library and what it makes of an answer
of that shape. It proves nothing about Anthropic, and nothing that passes against it has been
answered by a Claude LLM.
"""

from __future__ import annotations

from typing import Any

from tests.vendor_stand_in import Answer, Received, StandIn

REQUEST_ID = "req_stand_in"

ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
    500: "api_error",
    529: "overloaded_error",
}

NO_ADAPTIVE_THINKING = "adaptive thinking is not supported on this model"
NO_FORCED_TOOLS = 'tool_choice: type "tool" and "any" are not supported for this model.'
"""The two refusals Roboglot repairs, word for word from the errors page."""


def text(words: str) -> dict[str, Any]:
    return {"type": "text", "text": words}


def thinking(words: str, signature: str = "c2lnbmVk") -> dict[str, Any]:
    return {"type": "thinking", "thinking": words, "signature": signature}


def redacted(data: str = "cmVkYWN0ZWQ=") -> dict[str, Any]:
    return {"type": "redacted_thinking", "data": data}


def tool_use(name: str, arguments: dict[str, Any], call_id: str = "toolu_01") -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def message(
    *content: dict[str, Any],
    stop_reason: str = "tool_use",
    stop_details: dict[str, Any] | None = None,
    **usage: Any,
) -> Answer:
    """A 200. It names the LLM the request asked for, filled in as it is sent."""
    body = {
        "id": "msg_stand_in",
        "type": "message",
        "role": "assistant",
        "model": None,
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens_details": {"thinking_tokens": 0},
            **usage,
        },
    }
    return Answer(200, body, {"request-id": REQUEST_ID})


def refusal(explanation: str | None) -> Answer:
    details = {"type": "refusal", "category": None, "explanation": explanation}
    return message(stop_reason="refusal", stop_details=details)


def error(status: int, words: str, *, code: str | None = None, **headers: str) -> Answer:
    """An error in Anthropic's envelope. `retry_after="7"` is the `retry-after` header, and `code`
    the cause some errors name, which the library from 2.5.0 raises a class of its own for."""
    said: dict[str, Any] = {"type": ERROR_TYPES[status], "message": words}
    if code is not None:
        said["details"] = {"error_code": code}
    body = {"type": "error", "error": said, "request_id": REQUEST_ID}
    sent = {name.replace("_", "-"): value for name, value in headers.items()}
    return Answer(status, body, {"request-id": REQUEST_ID, **sent})


DROPPED = Answer(dropped=True)


class FakeAnthropicAPI(StandIn):
    def unscripted(self, request: Received) -> Answer | None:
        if (request.method, request.path) != ("POST", "/v1/messages"):
            return error(404, f"the stand-in has no {request.method} {request.path}")
        bearer = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not (request.headers.get("x-api-key") or bearer):
            return error(401, "x-api-key header is required")
        return None

    def ran_out(self) -> Answer:
        return error(500, "the stand-in was given no answer for this request")

    def finished(self, request: Received, body: Any) -> Any:
        if isinstance(body, dict) and body.get("type") == "message" and body["model"] is None:
            return {**body, "model": request.body["model"]}
        return body
