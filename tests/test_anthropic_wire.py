"""`--llm anthropic` through the real `anthropic` library and a real `roboglot run`, against a
stand-in.

Skipped wherever the library is not installed, which includes CI's test jobs: nothing there
installs a vendor's library. To run it, sync an environment with the extra and run pytest there:

    UV_PROJECT_ENVIRONMENT=<scratch> uv sync --frozen --extra anthropic

No key and no network. `tests/fake_anthropic_api.py` answers every request on 127.0.0.1, so what
this proves is what Roboglot puts on the wire through the library and what it makes of an answer
in the shape Anthropic documents. It proves nothing about Anthropic.
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("anthropic")

from typer.testing import CliRunner

from roboglot.agent.providers.anthropic import BINDING_BETA, FALLBACK_BETA
from roboglot.agent.providers.base import (
    Exchange,
    ProviderError,
    ProviderTurn,
    Transient,
    transient_failure,
)
from roboglot.agent.providers.catalogue import CATALOGUE
from roboglot.agent.providers.factory import make_provider
from roboglot.agent.transcript import Transcript
from roboglot.cli import app
from tests.fake_anthropic_api import (
    DROPPED,
    NO_ADAPTIVE_THINKING,
    NO_FORCED_TOOLS,
    FakeAnthropicAPI,
    error,
    message,
    redacted,
    refusal,
    text,
    thinking,
    tool_use,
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

GOLDEN = golden("anthropic")

STOP = message(tool_use("stop", {}))

PATH, QUERY = "/v1/messages", "beta=true"
"""Where a beta call goes. A plain one has the same path and no query."""

HEAD = {
    "x-api-key": KEY,
    "anthropic-version": "2023-06-01",
    "accept": "application/json",
    "content-type": "application/json",
    "connection": "keep-alive",
    "user-agent": f"AsyncAnthropic/Python {version('anthropic')}",
    "x-stainless-package-version": version("anthropic"),
    "x-stainless-lang": "python",
    "x-stainless-async": "async:asyncio",
    "x-stainless-retry-count": "0",
    "x-stainless-timeout": "600",
    "x-stainless-read-timeout": "600",
}
"""Every header of a plain call but those of `OF_THE_MACHINE`, with its value."""

OF_THE_MACHINE = {
    "host",
    "content-length",
    "accept-encoding",
    "x-stainless-os",
    "x-stainless-arch",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
}
"""The headers whose values are this computer's, this Python's or this body's."""


def _head(request: Received) -> dict[str, str]:
    assert request.headers.keys() >= OF_THE_MACHINE
    return {k: v for k, v in request.headers.items() if k not in OF_THE_MACHINE}


async def _step(
    api: FakeAnthropicAPI,
    llm_id: str = "claude-sonnet-5",
    history: list[Exchange] | None = None,
    **switches: str,
) -> ProviderTurn:
    with asking("anthropic", api, **switches):
        provider = make_provider("anthropic", llm_id=llm_id)
        return await provider.step(SYSTEM, history or FIRST, TOOLS)


# ── what is sent ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", CASES["anthropic"])
async def test_the_body_of_a_request_is_the_recorded_one_byte_for_byte(name: str) -> None:
    body = await sent("anthropic", CASES["anthropic"][name])
    assert body == as_sent("anthropic", GOLDEN["bodies"][name])


async def test_every_llm_the_catalogue_lists_is_asked_as_it_was_recorded() -> None:
    """A row's switches (`forced_tools`, `effort`, `binds_thinking`) decide its request, so each
    row is held to the recorded shape with its own id in it."""
    assert list(GOLDEN["rows"]) == [spec.id for spec in CATALOGUE["anthropic"]]
    for llm_id, name in GOLDEN["rows"].items():
        body = await sent("anthropic", Case(llm_id))
        assert body == as_sent("anthropic", asked_of(llm_id, GOLDEN["bodies"][name])), llm_id


@pytest.mark.parametrize(
    ("llm_id", "switches", "query", "betas"),
    [
        ("claude-opus-5-5", {}, QUERY, f"{FALLBACK_BETA},{BINDING_BETA}"),
        ("claude-sonnet-5", {}, QUERY, FALLBACK_BETA),
        ("claude-opus-5-5", {"ROBOGLOT_ANTHROPIC_FALLBACKS": "0"}, QUERY, BINDING_BETA),
        ("claude-sonnet-5", {"ROBOGLOT_ANTHROPIC_FALLBACKS": "0"}, "", None),
    ],
    ids=["both betas", "fallbacks", "binding", "plain"],
)
async def test_the_head_of_a_request_is_the_recorded_one_to_the_last_header(
    llm_id: str, switches: dict[str, str], query: str, betas: str | None
) -> None:
    with FakeAnthropicAPI([STOP]) as api:
        await _step(api, llm_id, **switches)
    (request,) = api.requests
    assert (request.method, request.path, request.query) == ("POST", PATH, query)
    assert _head(request) == HEAD | ({"anthropic-beta": betas} if betas else {})


# ── what is made of an answer ───────────────────────────────────────────────────────────────


async def test_a_tool_call_comes_back_with_its_thinking_its_text_and_its_bill() -> None:
    blocks = [
        thinking("The ball is ahead."),
        redacted(),
        text("Walking."),
        tool_use("walk", {"duration_s": 1.0}, "toolu_07"),
    ]
    usage = {
        "input_tokens": 10,
        "output_tokens": 30,
        "cache_read_input_tokens": 200,
        "cache_creation_input_tokens": 50,
        "output_tokens_details": {"thinking_tokens": 12},
    }
    with FakeAnthropicAPI([message(*blocks, **usage)]) as api:
        turn = await _step(api)
    (call,) = turn.tool_calls
    assert (call.id, call.name, call.arguments) == ("toolu_07", "walk", {"duration_s": 1.0})
    assert turn.thinking == "The ball is ahead.\n\n[redacted thinking]"
    assert turn.text == "Walking." and turn.stop_reason == "tool_use"
    assert turn.raw == blocks, "the next request replays them as they came"
    assert turn.usage.model_dump() == {
        "input_tokens": 260,
        "output_tokens": 30,
        "reasoning_tokens": 12,
        "cache_read_tokens": 200,
        "cache_write_tokens": 50,
    }
    assert not (turn.cut_off or turn.refused or turn.served_by)


async def test_a_turn_with_no_call_a_cut_off_one_and_a_refusal_are_told_apart() -> None:
    cut_off = message(tool_use("walk", {}), stop_reason="max_tokens")
    answers = [message(text("No."), stop_reason="end_turn"), cut_off, refusal("not this one")]
    with FakeAnthropicAPI([*answers, refusal(None)]) as api:
        turns = [await _step(api) for _ in range(4)]
    assert [(len(t.tool_calls), t.text, t.cut_off, t.refused) for t in turns] == [
        (0, "No.", False, False),
        (1, None, True, False),
        (0, "[refusal] not this one", False, True),
        (0, "[refusal] the LLM refused", False, True),
    ]


async def test_a_turn_a_fallback_took_names_the_llm_that_answered() -> None:
    iteration = {
        "type": "fallback_message",
        "model": "claude-opus-5",
        "input_tokens": 1,
        "output_tokens": 1,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    answer = message(tool_use("stop", {}), iterations=[iteration])
    answer.body["model"] = "claude-opus-5"
    with FakeAnthropicAPI([answer]) as api:
        turn = await _step(api)
    assert turn.served_by == "claude-opus-5"


@pytest.mark.parametrize(
    ("llm_id", "words", "field"),
    [
        ("claude-haiku-4-5", NO_ADAPTIVE_THINKING, "thinking"),
        ("claude-sonnet-5", "thinking: Extra inputs are not permitted", "thinking"),
        ("claude-sonnet-5", NO_FORCED_TOOLS, "tool_choice"),
    ],
)
async def test_what_an_llm_refuses_is_asked_again_once_without_it_and_then_never_sent(
    llm_id: str, words: str, field: str
) -> None:
    with FakeAnthropicAPI([error(400, words), STOP, STOP]) as api, asking("anthropic", api):
        provider = make_provider("anthropic", llm_id=llm_id)
        for _ in range(2):
            assert (await provider.step(SYSTEM, FIRST, TOOLS)).tool_calls
    first, again, next_turn = (request.body for request in api.requests)
    changed = {key for key in first if again.get(key) != first[key]}
    assert changed == {field} and next_turn == again


# ── what is made of a failure ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answer", "says", "asked_again"),
    [
        (error(400, "max_tokens: too many"), "bad request — Error code: 400", None),
        (error(401, "invalid x-api-key"), "invalid or missing API key (ANTHROPIC_API_KEY", None),
        (error(403, "no"), "this key lacks permission for the requested LLM", None),
        (error(404, "no such LLM"), "LLM not found — check --llm", None),
        (
            error(429, "slow down", retry_after="7"),
            "rate limited (retry-after 7s)",
            Transient("rate limited (429)", 429, 7.0),
        ),
        (error(500, "oops"), "API error 500", Transient("a server error (500)", 500, None)),
        (error(529, "Overloaded"), "API error 529", Transient("overloaded (529)", 529, None)),
        (DROPPED, "network error — Connection error.", Transient("no connection", None, None)),
    ],
    ids=["400", "401", "403", "404", "429", "500", "529", "dropped"],
)
async def test_a_failure_is_said_in_words_and_marked_as_worth_asking_again_or_not(
    answer: Answer, says: str, asked_again: Transient | None
) -> None:
    """One request for each: the library is built to retry nothing of its own."""
    with FakeAnthropicAPI([answer, STOP]) as api, pytest.raises(ProviderError) as failed:
        await _step(api)
    assert str(failed.value).startswith(f"anthropic: {says}")
    assert transient_failure(failed.value) == asked_again
    assert len(api.requests) == 1


# ── a whole run ─────────────────────────────────────────────────────────────────────────────


def _hello_world() -> list[Answer]:
    return [
        message(thinking(f"turn {n}", f"sig{n}"), tool_use(name, arguments, f"toolu_{n}"))
        for n, (name, arguments) in enumerate(SCRIPTS["hello-world"], start=1)
    ]


def _run(api: FakeAnthropicAPI, runs: Path, *flags: str) -> Any:
    """`roboglot run`, with no `.env` of a developer's adding to the environment."""
    asked = ["run", "hello-world", "--llm", "anthropic", "--robot", "microduck:mock"]
    with asking("anthropic", api), patch("roboglot.cli.load_dotenv"):
        return CliRunner().invoke(
            app, ["--no-color", *asked, "--runs-dir", str(runs), "--no-memory", *flags]
        )


def _pictures(request: Received) -> int:
    return request.raw.count(b'"type":"image"')


def test_a_run_ends_in_success_and_replays_each_turns_thinking_unchanged(tmp_path: Path) -> None:
    with FakeAnthropicAPI(_hello_world()) as api:
        result = _run(api, tmp_path)
    assert result.exit_code == 0, result.output
    assert len(api.requests) == 5 and _pictures(api.requests[0]) > 0
    last = [m["content"] for m in api.requests[-1].body["messages"] if m["role"] == "assistant"]
    assert [blocks[0] for blocks in last] == [thinking(f"turn {n}", f"sig{n}") for n in range(1, 5)]
    assert [blocks[-1]["id"] for blocks in last] == [f"toolu_{n}" for n in range(1, 5)]


def test_a_run_told_not_to_look_sends_no_picture(tmp_path: Path) -> None:
    with FakeAnthropicAPI(_hello_world()) as api:
        result = _run(api, tmp_path, "--no-vision")
    assert result.exit_code == 0, result.output
    assert [_pictures(request) for request in api.requests] == [0] * 5


def test_a_busy_api_is_asked_the_same_turn_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import roboglot.agent.loop as loop_module

    async def at_once(abort: Any, seconds: float) -> bool:
        return False

    monkeypatch.setattr(loop_module, "_wait_or_abort", at_once)
    with FakeAnthropicAPI([error(529, "Overloaded"), *_hello_world()]) as api:
        result = _run(api, tmp_path)
    assert result.exit_code == 0, result.output
    assert len(api.requests) == 6 and api.requests[0].raw == api.requests[1].raw
    events = Transcript.read(next(tmp_path.rglob("transcript.jsonl")))
    (failed,) = [e for e in events if e["kind"] == "llm" and "error" in e]
    assert "529" in failed["error"]
