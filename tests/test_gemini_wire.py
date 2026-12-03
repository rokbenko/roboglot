"""`--llm gemini` through the real `google-genai` library and a real `roboglot run`, against a
stand-in.

Skipped wherever the library is not installed, which includes CI's test jobs: nothing there
installs a vendor's library. To run it, sync an environment with the extra and run pytest there:

    UV_PROJECT_ENVIRONMENT=<scratch> uv sync --frozen --extra gemini

No key and no network. `tests/fake_gemini_api.py` answers every request on 127.0.0.1, so what
this proves is what Roboglot puts on the wire through the library and what it makes of an answer
in the shape Google documents. It proves nothing about Google.
"""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("google.genai")

from typer.testing import CliRunner

from roboglot.agent.providers.base import (
    ProviderError,
    ProviderTurn,
    Transient,
    transient_failure,
)
from roboglot.agent.providers.catalogue import CATALOGUE
from roboglot.agent.providers.factory import make_provider
from roboglot.cli import app
from tests.fake_gemini_api import (
    DROPPED,
    NO_THINKING,
    SIGNATURE,
    FakeGeminiAPI,
    error,
    function_call,
    generated,
    text,
    thought,
)
from tests.fake_openrouter import SCRIPTS
from tests.golden.vendor_requests import (
    CASES,
    FIRST,
    KEY,
    SYSTEM,
    TOOLS,
    Case,
    as_sent,
    asked_of,
    asking,
    golden,
    sent,
)
from tests.vendor_stand_in import Answer, Received

GOLDEN = golden("gemini")

STOP = generated(function_call("stop", {}))

PATH = "/v1beta/models/{}:generateContent"

CLIENT = f"google-genai-sdk/{version('google-genai')} gl-python/{platform.python_version()}"

HEAD = {
    "x-goog-api-key": KEY,
    "accept": "*/*",
    "content-type": "application/json",
    "connection": "keep-alive",
    "user-agent": CLIENT,
    "x-goog-api-client": CLIENT,
}
"""Every header of a call but those of `OF_THE_MACHINE`, with its value."""

OF_THE_MACHINE = {"host", "content-length", "accept-encoding"}
"""The headers whose values are this computer's, this Python's or this body's."""


async def _step(api: FakeGeminiAPI, llm_id: str = "gemini-4-hydrogen") -> ProviderTurn:
    with asking("gemini", api):
        return await make_provider("gemini", llm_id=llm_id).step(SYSTEM, FIRST, TOOLS)


# ── what is sent ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", CASES["gemini"])
async def test_the_body_of_a_request_is_the_recorded_one_byte_for_byte(name: str) -> None:
    body = await sent("gemini", CASES["gemini"][name])
    assert body == as_sent("gemini", GOLDEN["bodies"][name])


async def test_every_llm_the_catalogue_lists_is_asked_as_it_was_recorded() -> None:
    assert list(GOLDEN["rows"]) == [spec.id for spec in CATALOGUE["gemini"]]
    for llm_id, name in GOLDEN["rows"].items():
        body = await sent("gemini", Case(llm_id))
        assert body == as_sent("gemini", asked_of(llm_id, GOLDEN["bodies"][name])), llm_id


async def test_the_head_of_a_request_is_the_recorded_one_to_the_last_header() -> None:
    """A preview LLM, since those are the ones a move to another version of the API could lose."""
    with FakeGeminiAPI([STOP]) as api:
        await _step(api, "gemini-3.1-pro-preview")
    (request,) = api.requests
    path = PATH.format("gemini-3.1-pro-preview")
    assert (request.method, request.path, request.query) == ("POST", path, "")
    assert request.headers.keys() >= OF_THE_MACHINE
    assert {k: v for k, v in request.headers.items() if k not in OF_THE_MACHINE} == HEAD


# ── what is made of an answer ───────────────────────────────────────────────────────────────


async def test_a_function_call_comes_back_with_its_signature_its_thoughts_and_its_bill() -> None:
    answer = generated(
        thought("The ball is ahead."),
        text("Walking."),
        function_call("walk", {"duration_s": 1.0}),
        promptTokenCount=300,
        candidatesTokenCount=20,
        thoughtsTokenCount=12,
        cachedContentTokenCount=200,
    )
    with FakeGeminiAPI([answer]) as api:
        turn = await _step(api)
    (call,) = turn.tool_calls
    assert (call.name, call.arguments, call.signature) == ("walk", {"duration_s": 1.0}, SIGNATURE)
    assert (turn.thinking, turn.text, turn.cut_off) == ("The ball is ahead.", "Walking.", False)
    assert turn.usage.model_dump() == {
        "input_tokens": 300,
        "output_tokens": 32,
        "reasoning_tokens": 12,
        "cache_read_tokens": 200,
        "cache_write_tokens": 0,
    }


async def test_a_turn_with_no_call_and_a_cut_off_one_are_told_apart() -> None:
    cut_off = generated(function_call("walk", {}), finish="MAX_TOKENS")
    with FakeGeminiAPI([generated(text("No.")), cut_off]) as api:
        turns = [await _step(api), await _step(api)]
    assert [(len(t.tool_calls), t.text, t.cut_off) for t in turns] == [
        (0, "No.", False),
        (1, None, True),
    ]


async def test_an_llm_without_thinking_is_asked_again_once_and_then_never_for_its_thoughts() -> (
    None
):
    with FakeGeminiAPI([error(400, NO_THINKING), STOP, STOP]) as api, asking("gemini", api):
        provider = make_provider("gemini", llm_id="gemini-4-hydrogen")
        for _ in range(2):
            assert (await provider.step(SYSTEM, FIRST, TOOLS)).tool_calls
    first, again, next_turn = (request.body for request in api.requests)
    assert {key for key in first if again.get(key) != first[key]} == {"generationConfig"}
    assert next_turn == again


# ── what is made of a failure ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answer", "says", "asked_again"),
    [
        (error(400, "bad schema"), "ClientError: 400 INVALID_ARGUMENT.", None),
        (error(403, "bad key"), "ClientError: 403 PERMISSION_DENIED.", None),
        (error(404, "no such LLM"), "ClientError: 404 NOT_FOUND.", None),
        (
            error(429, "quota", retry_delay="39s"),
            "ClientError: 429 RESOURCE_EXHAUSTED.",
            Transient("rate limited (429)", 429, 39.0),
        ),
        (
            error(503, "thinking is overloaded"),
            "ServerError: 503 UNAVAILABLE.",
            Transient("a server error (503)", 503, None),
        ),
        (DROPPED, "RemoteProtocolError: ", Transient("no connection", None, None)),
    ],
    ids=["400", "403", "404", "429", "503", "dropped"],
)
async def test_a_failure_is_said_in_words_and_marked_as_worth_asking_again_or_not(
    answer: Answer, says: str, asked_again: Transient | None
) -> None:
    """One request for each: the library retries nothing unless it is told to."""
    with FakeGeminiAPI([answer, STOP]) as api, pytest.raises(ProviderError) as failed:
        await _step(api)
    assert str(failed.value).startswith(f"gemini: {says}")
    assert transient_failure(failed.value) == asked_again
    assert len(api.requests) == 1


# ── a whole run ─────────────────────────────────────────────────────────────────────────────


def _hello_world() -> list[Answer]:
    return [
        generated(thought(f"turn {n}"), function_call(name, arguments, f"c2ln{n}w=="))
        for n, (name, arguments) in enumerate(SCRIPTS["hello-world"], start=1)
    ]


def _run(api: FakeGeminiAPI, runs: Path, *flags: str) -> Any:
    """`roboglot run`, with no `.env` of a developer's adding to the environment."""
    asked = ["run", "hello-world", "--llm", "gemini", "--robot", "microduck:mock"]
    with asking("gemini", api), patch("roboglot.cli.load_dotenv"):
        return CliRunner().invoke(
            app, ["--no-color", *asked, "--runs-dir", str(runs), "--no-memory", *flags]
        )


def _pictures(request: Received) -> int:
    return request.raw.count(b'"inlineData"')


def test_a_run_ends_in_success_and_hands_back_each_calls_signature(tmp_path: Path) -> None:
    with FakeGeminiAPI(_hello_world()) as api:
        result = _run(api, tmp_path)
    assert result.exit_code == 0, result.output
    assert len(api.requests) == 5 and _pictures(api.requests[0]) > 0
    theirs = [c["parts"] for c in api.requests[-1].body["contents"] if c["role"] == "model"]
    signatures = [part["thoughtSignature"] for parts in theirs for part in parts]
    assert signatures == [f"c2ln{n}w==" for n in range(1, 5)]


def test_a_run_told_not_to_look_sends_no_picture(tmp_path: Path) -> None:
    with FakeGeminiAPI(_hello_world()) as api:
        result = _run(api, tmp_path, "--no-vision")
    assert result.exit_code == 0, result.output
    assert [_pictures(request) for request in api.requests] == [0] * 5
