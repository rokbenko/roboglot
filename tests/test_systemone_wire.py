"""What a System One server is sent, on every Python, and what becomes of one that cannot read it.

From Python 3.14 on the standard library reads and writes zstd, and `typesafe-sdk` then sends a
request body of 1,024 bytes or more compressed, with `Content-Encoding: zstd`. Roboglot leaves that
to the SDK, so whoever writes a server has to read such a body (docs/guides/decision-llms/local.md).

The tests that build the SDK's own client are skipped where it is not installed, which includes
CI: nothing in the suite installs a provider SDK. To run them, sync an environment with the extra
and run pytest there:

    UV_PROJECT_ENVIRONMENT=<scratch> uv sync --locked --python 3.14 --extra decision
"""

from __future__ import annotations

import importlib
import json
import sys
import urllib.error
import urllib.request
from typing import Any

import pytest

from roboglot.agent.decision.catalogue import PRESETS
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
