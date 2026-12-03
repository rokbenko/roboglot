"""The request bodies `--llm anthropic` and `--llm gemini` send, through the vendors' own libraries.

`tests/test_anthropic_wire.py` and `tests/test_gemini_wire.py` hold the code and the installed
library to `anthropic_requests.json` and `gemini_requests.json`, byte for byte, which is how a new
release of a library says it asks the same thing as the one before it. They were first recorded
with anthropic 1.17.0 and google-genai 2.34.0. Run `python -m tests.golden.vendor_requests`, in an
environment with both extras, only when a request is meant to change, and say why in the commit.

Every body is what a stand-in on 127.0.0.1 received. The system prompt, the tools and the history
are written out here and not read from a robot, so a verb that changes moves no golden.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

from roboglot.agent.providers.base import Decision, Exchange, NamedPng, Observation, ToolCall
from roboglot.agent.providers.catalogue import CATALOGUE
from roboglot.agent.providers.factory import make_provider
from tests import fake_anthropic_api as claude
from tests import fake_gemini_api as gemini
from tests.vendor_stand_in import Answer, StandIn

GOLDEN = Path(__file__).resolve().parent
KEY = "stand-in-key"

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

SYSTEM = "You pilot one robot.\nCall one tool a turn. The café is 2 m away."

TOOLS: list[dict[str, Any]] = [
    {
        "name": "walk",
        "description": "Walk at a speed for a time.",
        "input_schema": {
            "title": "WalkParams",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "vx": {"title": "Vx", "type": "number", "default": 0.0, "maximum": 0.3},
                "duration_s": {"type": "number", "exclusiveMinimum": 0, "description": "seconds"},
                "gait": {"type": "string", "enum": ["slow", "fast"]},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            },
            "required": ["duration_s"],
        },
    },
    {
        "name": "stop",
        "description": "Stop.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]
"""The shapes pydantic writes a verb's parameters in, the keywords Gemini refuses among them."""

FIRST = [
    Exchange(
        observation=Observation(
            text="Step 1. A ball, 0.4 m ahead.", images=[NamedPng(name="front", png=PNG)]
        ),
        cache_points=("observation",),
    )
]

HISTORY = [
    Exchange(
        observation=Observation(
            text="Step 1. Two cameras.",
            images=[NamedPng(name="front", png=PNG), NamedPng(name="top", png=PNG)],
            cameras=["front", "top"],
            attachments=[NamedPng(name="sketch.png", png=PNG)],
        ),
        decision=Decision(
            tool_call=ToolCall(
                id="toolu_01", name="walk", arguments={"duration_s": 1.0}, signature="c2ln"
            ),
            text="Walking up to it.",
            raw=[
                claude.thinking("It is ahead."),
                claude.redacted(),
                claude.text("Walking up to it."),
                claude.tool_use("walk", {"duration_s": 1.0}),
            ],
        ),
    ),
    Exchange(
        observation=Observation(
            text="Walked 0.1 m.",
            images=[NamedPng(name="front", png=PNG)],
            cameras=["front", "top"],
            tool_call_id="toolu_01",
        ),
        decision=Decision(
            tool_call=ToolCall(id="toolu_02", name="stop", arguments={}), text="Near enough."
        ),
        cache_points=("observation", "decision"),
    ),
    Exchange(
        observation=Observation(text="Stopped.", tool_call_id="toolu_02"),
        cache_points=("observation",),
    ),
]
"""Three turns: pictures of two cameras and one of the task's own, a decision replayed from the
blocks it came in and one rebuilt from its call, and a tool result with a picture and without."""


@dataclass(frozen=True)
class Case:
    """One request: the LLM asked, the switches set, the history behind it, and the refusals
    answered before the request that is kept, which is the last one sent."""

    llm_id: str
    switches: dict[str, str] = field(default_factory=dict)
    history: list[Exchange] = field(default_factory=lambda: FIRST)
    refused: tuple[Answer, ...] = ()


CASES: dict[str, dict[str, Case]] = {
    "anthropic": {
        "auto tools, binds its thinking": Case("claude-opus-5-5"),
        "forced tools, binds its thinking": Case("claude-haiku-5-5"),
        "forced tools": Case("claude-sonnet-5"),
        "forced tools, no effort": Case("claude-haiku-4-5"),
        "no fallbacks": Case("claude-sonnet-5", {"ROBOGLOT_ANTHROPIC_FALLBACKS": "0"}),
        "no cache": Case("claude-sonnet-5", {"ROBOGLOT_ANTHROPIC_CACHE": "0"}),
        "no thinking display": Case("claude-sonnet-5", {"ROBOGLOT_THINKING_DISPLAY": ""}),
        "a history": Case("claude-opus-5-5", history=HISTORY),
        "asked again without thinking": Case(
            "claude-haiku-4-5", refused=(claude.error(400, claude.NO_ADAPTIVE_THINKING),)
        ),
        "asked again without forcing a tool": Case(
            "claude-sonnet-5", refused=(claude.error(400, claude.NO_FORCED_TOOLS),)
        ),
    },
    "gemini": {
        "thoughts": Case("gemini-4-hydrogen"),
        "no thoughts": Case("gemini-4-hydrogen", {"ROBOGLOT_GEMINI_THOUGHTS": "0"}),
        "a history": Case("gemini-4-hydrogen", history=HISTORY),
        "asked again without thoughts": Case(
            "gemini-4-hydrogen", refused=(gemini.error(400, gemini.NO_THINKING),)
        ),
    },
}

THEIR_VARIABLES = (
    "ANTHROPIC_",
    "GOOGLE_",
    "GEMINI_",
    "ROBOGLOT_ANTHROPIC_",
    "ROBOGLOT_GEMINI_",
    "ROBOGLOT_THINKING_DISPLAY",
    "ROBOGLOT_EFFORT",
    "ROBOGLOT_MAX_TOKENS",
)
"""What the two libraries read for themselves, and what the two providers do."""


@contextmanager
def asking(vendor: str, api: StandIn, **variables: str) -> Iterator[None]:
    """The environment of somebody whose `vendor` is `api`: a key and the address, as the
    vendor's own library reads them, `variables` beside, and none of `THEIR_VARIABLES` from
    outside. No proxy stands between a client and 127.0.0.1."""
    own = {
        "anthropic": {"ANTHROPIC_API_KEY": KEY, "ANTHROPIC_BASE_URL": api.url},
        "gemini": {"GEMINI_API_KEY": KEY, "GOOGLE_GEMINI_BASE_URL": api.url},
    }[vendor]
    kept = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(THEIR_VARIABLES) and not name.upper().endswith("_PROXY")
    }
    with patch.dict(os.environ, {**kept, "NO_PROXY": "*", **own, **variables}, clear=True):
        yield


async def sent(vendor: str, case: Case) -> bytes:
    """The body of the request `case` ends in, as the stand-in received it."""
    api: StandIn
    if vendor == "anthropic":
        call = claude.message(claude.tool_use("stop", {}))
        api = claude.FakeAnthropicAPI([*case.refused, call])
    else:
        call = gemini.generated(gemini.function_call("stop", {}))
        api = gemini.FakeGeminiAPI([*case.refused, call])
    with api, asking(vendor, api, **case.switches):
        provider = make_provider(vendor, llm_id=case.llm_id)
        turn = await provider.step(SYSTEM, case.history, TOOLS)
    assert [call.name for call in turn.tool_calls] == ["stop"]
    assert len(api.requests) == len(case.refused) + 1
    return api.requests[-1].raw


def as_sent(vendor: str, body: Any) -> bytes:
    """A golden body as the bytes the vendor's library puts on the wire for it: anthropic writes
    JSON with no spaces and its text as UTF-8, google-genai as `json.dumps` does by itself."""
    if vendor == "anthropic":
        return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return json.dumps(body).encode("ascii")


def golden(vendor: str) -> Any:
    return json.loads((GOLDEN / f"{vendor}_requests.json").read_text(encoding="utf-8"))


async def recorded(vendor: str) -> dict[str, Any]:
    """`bodies`, one per case, and `rows`: the case each LLM the catalogue lists is asked as, its
    own id in place of that case's."""
    bodies = {name: json.loads(await sent(vendor, case)) for name, case in CASES[vendor].items()}
    rows = {}
    for spec in CATALOGUE[vendor]:
        body = await sent(vendor, Case(spec.id))
        (rows[spec.id], *_) = (
            name for name in bodies if body == as_sent(vendor, asked_of(spec.id, bodies[name]))
        )
    return {"bodies": bodies, "rows": rows}


def asked_of(llm_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """`body` for another LLM. Gemini's is in the path, and its body names none."""
    return {**body, "model": llm_id} if "model" in body else body


def main() -> None:
    for vendor in CASES:
        text = json.dumps(asyncio.run(recorded(vendor)), indent=1, ensure_ascii=False)
        (GOLDEN / f"{vendor}_requests.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
