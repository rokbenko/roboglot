"""What a System One server is sent, on every Python, and what becomes of one that cannot read it.

From Python 3.14 on the standard library reads and writes zstd, and `typesafe-sdk` then sends a
request body of 1,024 bytes or more compressed, with `Content-Encoding: zstd`. Roboglot leaves that
to the SDK, so whoever writes a server has to read such a body (docs/guides/decision-llms/local.md).

A key of your own goes to such a server as the bearer, and to no host of OpenAI's or TypeSafe's,
which is held here as the SDK itself reads a host. Every request to anywhere but 127.0.0.1 is
caught in the process before it is sent.

The tests that build the SDK's own client are skipped where it is not installed, as in CI's test
jobs. CI's `vendors` job installs it. To run them here, sync an environment with the extra and run
pytest there:

    UV_PROJECT_ENVIRONMENT=<scratch> uv sync --locked --python 3.14 --extra decision
"""

from __future__ import annotations

import importlib
import json
import re
import socket
import sys
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

import pytest

from roboglot.agent.decision import systemone
from roboglot.agent.decision.base import TYPESAFE_HOSTS, DecisionError
from roboglot.agent.decision.catalogue import PRESETS
from roboglot.agent.decision.factory import ENV_KEY, make_decision_llm
from roboglot.agent.decision.systemone import SystemOneLLM
from tests.fake_systemone import ZSTD_HERE, SystemOneServer

ANSWERS = {"done": {"type": "noul", "noul": 0.25}}
QUESTIONS = {"done": {"type": "noul", "instructions": "Is the goal met?"}}
LONG = {"goal": "hold the arm still", "notes": "the ball is by the door. " * 100}
"""A state past the 1,024 bytes from which the SDK compresses a body."""
SHORT = {"goal": "hold the arm still"}


def _posted(server: SystemOneServer, body: bytes, encoding: str | None) -> int:
    headers = {"Content-Type": "application/json"}
    if encoding is not None:
        headers["Content-Encoding"] = encoding
    request = urllib.request.Request(f"{server.url}/v1/systemone", body, headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return int(response.status)
    except urllib.error.HTTPError as e:
        with e:
            return int(e.code)


def test_this_python_s_standard_library_reads_zstd_from_3_14_on() -> None:
    """The line the page draws for whoever writes a server, and where the next test runs."""
    assert ZSTD_HERE is (sys.version_info >= (3, 14))


@pytest.mark.skipif(not ZSTD_HERE, reason="this Python's standard library has no zstd")
def test_the_stand_in_server_reads_a_compressed_body_unless_it_is_one_that_cannot() -> None:
    """The server the SDK is tried against below, held to what it claims without the SDK, so it
    is checked on every Python that has zstd, CI's among them."""
    body = json.dumps({"state": LONG, "questions": QUESTIONS}).encode()
    squeezed = importlib.import_module("compression.zstd").compress(body)
    with SystemOneServer(ANSWERS) as server:
        assert _posted(server, squeezed, "zstd") == 200
        assert _posted(server, body, None) == 200
        assert [(encoding, read) for _path, encoding, read in server.requests] == [
            ("zstd", json.loads(body)),
            (None, json.loads(body)),
        ]
    with SystemOneServer(ANSWERS, reads_zstd=False) as server:
        assert _posted(server, squeezed, "zstd") == 415
        assert _posted(server, body, None) == 200


async def _decided(server: SystemOneServer, state: dict[str, str]) -> Any:
    llm = SystemOneLLM(PRESETS["local"], llm_id="fake", url=server.url)
    return await llm.decide(state, QUESTIONS)


async def test_a_long_request_is_compressed_where_python_has_zstd_and_is_read_either_way() -> None:
    """Roboglot's own client, over the real SDK: the long body goes compressed on 3.14 and newer
    and plain below it, a short one goes plain on all of them, and the server reads the same
    question each time."""
    pytest.importorskip("typesafe_sdk")
    with SystemOneServer(ANSWERS) as server:
        for state in (LONG, SHORT):
            result = await _decided(server, state)
            assert result.answers["done"].noul == ANSWERS["done"]["noul"]
        sent = [(path, encoding) for path, encoding, _body in server.requests]
        assert sent == [
            ("/v1/systemone", "zstd" if ZSTD_HERE else None),
            ("/v1/systemone", None),
        ]
        assert [body["state"] for _path, _encoding, body in server.requests] == [LONG, SHORT]


@pytest.mark.skipif(not ZSTD_HERE, reason="the SDK compresses nothing here")
async def test_a_server_that_reads_no_zstd_fails_the_long_request_and_not_the_short_one() -> None:
    """What somebody meets who wrote a server before 3.14: its refusal is an error of the SDK's,
    which the stepper takes as a turn with no answer, and never a wrong answer."""
    sdk = pytest.importorskip("typesafe_sdk")
    with SystemOneServer(ANSWERS, reads_zstd=False) as server:
        with pytest.raises(sdk.TypeSafeError):
            await _decided(server, LONG)
        assert (await _decided(server, SHORT)).answers["done"].noul == ANSWERS["done"]["noul"]


# ── a key of your own (`--decision-key`) ────────────────────────────────────────────────

MINE = "dk-wire-not-a-real-key-4242"
"""A key of your own, never a real one: every request here reaches 127.0.0.1 or nothing."""
LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


@pytest.fixture
def _sends_caught(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every request httpx2, the SDK's HTTP client, would send, caught in this process before any
    name is looked up or any connection made, and answered 418 there, each kept as its method,
    where it would have gone and its authorization line; and every lookup of a name that is not
    this machine's refused besides, so a request that got past the first would end at the second."""
    httpx2 = importlib.import_module("httpx2")
    caught: list[str] = []

    async def send(self: Any, request: Any, **kwargs: Any) -> Any:
        caught.append(f"{request.method} {request.url} {request.headers.get('authorization')}")
        return httpx2.Response(418, request=request)

    real = socket.getaddrinfo

    def lookup(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name not in LOOPBACK:
            raise OSError(f"this test lets no lookup of {name!r} leave the machine")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    return caught


def test_the_sdks_own_hosted_api_is_a_host_no_key_of_yours_goes_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`base.TYPESAFE_HOSTS` was read off the SDK's source, and this holds it to the SDK installed:
    a release whose own default address is a host not in that list fails here, rather than leaving
    a key of yours free to go there. Read as written and as the client it builds reads it."""
    sdk = pytest.importorskip("typesafe_sdk")
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    assert urlsplit(sdk.constants.DEFAULT_BASE_URL).hostname in TYPESAFE_HOSTS
    built = sdk.AsyncTypeSafeClient(api_key="local")
    assert systemone.host_it_reaches(built) in TYPESAFE_HOSTS


async def test_a_key_of_your_own_is_the_one_bearer_a_server_you_run_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the real SDK, typed and from the variable: the key of your own is the one
    `Authorization` line that arrives, and without it the word, as it always was."""
    pytest.importorskip("typesafe_sdk")
    with SystemOneServer(ANSWERS) as server:
        local = PRESETS["local"]
        await make_decision_llm(local, llm_id="fake", url=server.url, key=MINE).decide(
            SHORT, QUESTIONS
        )
        monkeypatch.setenv(ENV_KEY, f"{MINE}-env")
        await make_decision_llm(local, llm_id="fake", url=server.url).decide(SHORT, QUESTIONS)
        monkeypatch.setenv(ENV_KEY, "")
        await make_decision_llm(local, llm_id="fake", url=server.url).decide(SHORT, QUESTIONS)
    assert server.authorizations == [[f"Bearer {MINE}"], [f"Bearer {MINE}-env"], ["Bearer local"]]


@pytest.mark.parametrize("name", ["jev", "kev", "local"])
@pytest.mark.parametrize(
    "url",
    [
        "http://api\uff0eopenai.com",
        "https://api\u3002openai\u3002com",
        "https://api.openai.com\uff61",
        "https://api.typesafe.ai",
    ],
    ids=["U+FF0E", "U+3002", "U+FF61 at the end", "typesafe"],
)
async def test_a_key_of_your_own_is_refused_before_any_request_to_a_vendors_host(
    name: str, url: str, _sends_caught: list[str]
) -> None:
    """OpenAI's host spelled with a full stop from another script, which httpx2 reads as OpenAI's,
    and TypeSafe's hosted API named by its address: the real client is never built with a key of
    yours for either, and nothing is sent. Were it built, its request would be caught here."""
    pytest.importorskip("typesafe_sdk")
    with pytest.raises(DecisionError):
        llm = make_decision_llm(PRESETS[name], llm_id="fake", url=url, key=MINE)
        await llm.decide(SHORT, QUESTIONS)
    assert _sends_caught == []


@pytest.mark.parametrize(
    ("url", "reached"),
    [
        ("http://api\uff0eopenai.com", "api.openai.com"),
        ("https://eu\u3002api\u3002openai\u3002com", "eu.api.openai.com"),
        ("https://api.openai.com\uff61", "api.openai.com."),
        ("https://api.typesafe.ai", "api.typesafe.ai"),
    ],
    ids=["U+FF0E", "U+3002, a regional host", "U+FF61 at the end", "typesafe"],
)
async def test_the_real_client_is_read_back_as_its_http_client_reads_the_host(
    url: str, reached: str, monkeypatch: pytest.MonkeyPatch, _sends_caught: list[str]
) -> None:
    """The checks before the build read the address as written. With them taken away, the client
    the real SDK built is read back the way it sends, its own address through its own HTTP client,
    before anything is sent, and a key of yours still goes to no host of OpenAI's or TypeSafe's."""
    sdk = pytest.importorskip("typesafe_sdk")
    assert systemone.host_it_reaches(sdk.AsyncTypeSafeClient(api_key="local", base_url=url)) == (
        reached
    )
    monkeypatch.setattr(systemone, "refuses_your_key", lambda url: None)
    said = f"would send a key of your own to {reached}, "
    with pytest.raises(DecisionError, match=re.escape(said)):
        llm = SystemOneLLM(PRESETS["kev"], llm_id="fake", url=url, key=MINE)
        await llm.decide(SHORT, QUESTIONS)
    assert _sends_caught == []


@pytest.mark.parametrize("character", ["\x00", "\x7f"], ids=["NUL", "DEL"])
async def test_an_address_the_real_http_client_refuses_is_read_back_as_the_fault(
    character: str, _sends_caught: list[str]
) -> None:
    """A control character after the host, which `urlsplit` reads as part of it, so every check
    before the build lets it through, and httpx2 refuses as it builds a request: the real client
    is read back, the address is named as the fault rather than the release, and nothing is
    sent."""
    sdk = pytest.importorskip("typesafe_sdk")
    url = f"http://api.openai.com{character}"
    assert systemone.host_it_reaches(sdk.AsyncTypeSafeClient(api_key="local", base_url=url)) is None
    said = "because the address given is not one its HTTP client can read, so it is not built"
    with pytest.raises(DecisionError, match=re.escape(said)):
        llm = make_decision_llm(PRESETS["kev"], llm_id="fake", url=url, key=MINE)
        await llm.decide(SHORT, QUESTIONS)
    assert _sends_caught == []
