"""A stand-in for Google's Gemini API on 127.0.0.1, for the tests.

Standard library only. It serves `POST /{v1|v1beta}/models/{id}:generateContent` and answers it
from the list a test gives, in the shapes Google's documents show (the generateContent reference
and the thought signatures page, read 2026-11-17): a text, a thought, a signed function call and
an answer cut off. An error has the `google.rpc.Status` shape of https://google.aip.dev/193, which
is what the library parses: no page read shows one generateContent itself gave. The key is read
from `x-goog-api-key`, and a request without one is a 403.

It proves what Roboglot sends through the real `google-genai` library and what it makes of an
answer of that shape. It proves nothing about Google, and nothing that passes against it has been
answered by a Gemini LLM.
"""

from __future__ import annotations

import re
from typing import Any

from tests.vendor_stand_in import Answer, Received, StandIn

ROUTE = re.compile(r"/(v1|v1beta)/models/([^/:]+):generateContent")

STATUSES = {
    400: "INVALID_ARGUMENT",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    503: "UNAVAILABLE",
}

NO_THINKING = "Unable to submit request because thinking is not supported by this model."
"""A 400 that names thinking, which is all Roboglot reads of one. The words are the stand-in's."""

SIGNATURE = "c2lnbmVkIGNhbGw="


def text(words: str) -> dict[str, Any]:
    return {"text": words}


def thought(words: str) -> dict[str, Any]:
    return {"text": words, "thought": True}


def function_call(
    name: str, arguments: dict[str, Any], signature: str = SIGNATURE
) -> dict[str, Any]:
    return {"functionCall": {"name": name, "args": arguments}, "thoughtSignature": signature}


def generated(*parts: dict[str, Any], finish: str = "STOP", **usage: int) -> Answer:
    """A 200 with one candidate."""
    candidate = {"content": {"role": "model", "parts": list(parts)}, "finishReason": finish}
    counts = {
        "promptTokenCount": 100,
        "candidatesTokenCount": 20,
        "thoughtsTokenCount": 0,
        "cachedContentTokenCount": 0,
        "totalTokenCount": 120,
        **usage,
    }
    return Answer(200, {"candidates": [{**candidate, "index": 0}], "usageMetadata": counts})


def error(status: int, words: str, *, retry_delay: str | None = None) -> Answer:
    """An error as `google.rpc.Status`, with the `RetryInfo` detail where a wait is given."""
    body: dict[str, Any] = {"code": status, "message": words, "status": STATUSES[status]}
    if retry_delay is not None:
        kind = "type.googleapis.com/google.rpc.RetryInfo"
        body["details"] = [{"@type": kind, "retryDelay": retry_delay}]
    return Answer(status, {"error": body})


DROPPED = Answer(dropped=True)


class FakeGeminiAPI(StandIn):
    def unscripted(self, request: Received) -> Answer | None:
        if request.method != "POST" or not ROUTE.fullmatch(request.path):
            return error(404, f"the stand-in has no {request.method} {request.path}")
        if not request.headers.get("x-goog-api-key"):
            return error(403, "the request has no API key")
        return None

    def ran_out(self) -> Answer:
        return error(500, "the stand-in was given no answer for this request")
