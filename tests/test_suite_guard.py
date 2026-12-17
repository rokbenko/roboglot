"""The suite's own guard: no test but a live one sends a request to OpenAI (`tests/conftest.py`).

The guard stands in front of the openai SDK's `BaseClient._build_request`, where every request any
of the SDK's clients sends is built. These tests stand it in front of a class of their own of the
same shape, because the machine running them may have no SDK, and
`tests/test_openai_headers_wire.py` shows it standing on the real SDK, in front of the real pilot.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit
from xml.etree import ElementTree

import pytest

from tests.conftest import ReachedOpenAI, guard_openai_sdk, openai_address

REPO = Path(__file__).resolve().parents[1]

COMPLETIONS = "/v1/chat/completions"
"""The path the pilot's chat completions go to, under whichever address a client was built at."""


class _BaseClient:
    """The SDK's own base class as far as the guard reaches into it: `_build_request` turns the
    options a request was made with into the request about to be sent, merging a relative path
    onto `base_url` as the SDK's `_prepare_url` does, and nothing is sent until it has."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.sent: list[str] = []

    def _build_request(self, options: Any, *, retries_taken: int = 0) -> SimpleNamespace:
        url = str(options.url)
        if not urlsplit(url).scheme:
            url = self.base_url.rstrip("/") + "/" + url.lstrip("/")
        return SimpleNamespace(method=str(options.method).upper(), url=url)

    def post(self, path: str) -> None:
        """What a client's call does: build the request, then send it, here by keeping it."""
        built = self._build_request(SimpleNamespace(method="post", url=path))
        self.sent.append(built.url)


def _base_module() -> types.ModuleType:
    """A module standing where `openai._base_client` stands, holding the class above."""
    module = types.ModuleType("openai._base_client")
    module.BaseClient = _BaseClient  # type: ignore[attr-defined]
    return module


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com",
        "https://eu.api.openai.com",
        # Hosts of OpenAI's that Roboglot sends no key to. A request there carries a mock robot's
        # state all the same, so the guard stops it as well.
        "https://chatgpt.openai.com",
        "https://openai.com",
    ],
)
def test_the_suites_guard_stops_a_request_to_openai_before_it_is_sent(
    url: str, monkeypatch: pytest.MonkeyPatch, _no_request_reaches_openai: list[str]
) -> None:
    """The request was built and never sent, and the guard wrote down where it was going. The
    raise is an `AssertionError` a pilot reports as a failed call, which is why the list, at
    teardown, is what fails a test that reached for OpenAI. Taken back at the end here, or this
    test would fail in teardown, which is what the session further down shows happening."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    guard_openai_sdk(monkeypatch, _base_module(), _no_request_reaches_openai)
    client = _BaseClient(url)
    with pytest.raises(ReachedOpenAI):
        client.post(COMPLETIONS)
    assert client.sent == [], "the request was sent"
    assert _no_request_reaches_openai == [f"POST {url}{COMPLETIONS}"]
    _no_request_reaches_openai.clear()


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8765", "https://api.openai.com.evil.example"],
    ids=["a server you run", "a host that starts with openais name"],
)
def test_the_suites_guard_lets_through_what_cannot_reach_openai(
    url: str, monkeypatch: pytest.MonkeyPatch, _no_request_reaches_openai: list[str]
) -> None:
    """A request built for a host that is not OpenAI's goes through untouched: the stand-in on
    127.0.0.1 is what the wire tests point the real SDK at, and a host whose name only begins like
    OpenAI's is somebody else's."""
    guard_openai_sdk(monkeypatch, _base_module(), _no_request_reaches_openai)
    client = _BaseClient(url)
    client.post(COMPLETIONS)
    assert client.sent == [f"{url}{COMPLETIONS}"]
    assert _no_request_reaches_openai == []


OPENAIS = (
    "https://api.openai.com/v1/chat/completions",
    "https://eu.api.openai.com/v1/chat/completions",
    # a region OpenAI never named, which Roboglot sends no key to and the guard stops all the same
    "https://fr.api.openai.com/v1/chat/completions",
    "https://chatgpt.openai.com/v1/chat/completions",
    "https://openai.com/v1/chat/completions",
    # a host in capitals with the trailing dot DNS allows, another port, plain http and a user
    "https://API.OPENAI.COM./v1/chat/completions",
    "https://api.openai.com:8443/v1/chat/completions",
    "http://api.openai.com/v1/chat/completions",
    "https://user:pw@api.openai.com/v1/chat/completions",
)
"""Requests the guard stops: OpenAI's own domain and every host under it, wider than the hosts
Roboglot sends a key to on purpose (`openai_address`). A rule narrowed to those hosts would let
`fr.api.openai.com`, `chatgpt.openai.com` and `openai.com` through, so those three are what hold
it wide."""

NOT_OPENAIS = (
    "http://127.0.0.1:8765/v1/chat/completions",
    "https://api.openai.com.evil.example/v1/chat/completions",
    "https://openai.com.evil.example/v1/chat/completions",
    "https://notopenai.com/v1/chat/completions",
    "https://evil.example/api.openai.com/v1/chat/completions",
    "https://evil.example/v1/chat/completions?host=api.openai.com",
)
"""Requests the guard lets go: hosts that are not OpenAI's, however much of OpenAI's name they
carry, before the host's own dot, after it, or in the path or the query."""


@pytest.mark.parametrize("url", OPENAIS)
def test_the_guards_rule_takes_openai_com_and_every_host_under_it(url: str) -> None:
    assert openai_address(url) == url


@pytest.mark.parametrize("url", NOT_OPENAIS)
def test_the_guards_rule_lets_every_other_host_go(url: str) -> None:
    assert openai_address(url) is None


class _ClientsURL:
    """A URL as an HTTP client keeps one: its own reading of the host beside the text."""

    def __init__(self, text: str, host: str) -> None:
        self.text = text
        self.host = host

    def __str__(self) -> str:
        return self.text


def test_the_guard_reads_the_host_the_way_the_http_client_reads_it() -> None:
    """The request goes to the host the HTTP client read, so that is the reading the guard takes
    where the URL is the client's own, whatever `urlsplit` would make of its text."""
    url = _ClientsURL("https://elsewhere.example/v1/chat/completions", host="api.openai.com")
    assert openai_address(url) == "https://elsewhere.example/v1/chat/completions"
    assert openai_address(_ClientsURL("https://api.openai.com/v1", host="127.0.0.1")) is None


GUARDED = '''
import os
import sys
import types

import pytest
from dotenv import load_dotenv


class BaseClient:
    def _build_request(self, options, *, retries_taken=0):
        return types.SimpleNamespace(method=options.method.upper(), url=options.url)


class Lookalike(BaseClient):
    """A client built the way the SDK's are, which keeps each request it would have sent."""

    def __init__(self):
        self.sent = []

    def post(self, url):
        self._build_request(types.SimpleNamespace(method="post", url=url))
        self.sent.append(url)


# Where the SDK keeps `BaseClient`, put there before any fixture runs, so the suite's guard
# stands on the class above, with or without the SDK installed.
_base = types.ModuleType("openai._base_client")
_base.BaseClient = BaseClient
sys.modules["openai._base_client"] = _base

SHELL = "sk-from-the-shell-not-a-real-key"
ADDRESS = "https://api.openai.com/v1/chat/completions"


def _ask_openai(monkeypatch, tmp_path):
    """The key this test has, after a `.env` with one in it is loaded the way the CLI loads one,
    and one request to OpenAI's own address, whatever comes back swallowed, as a pilot reports a
    failed call rather than raising it."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-from-a-dotenv-not-a-real-key")
    load_dotenv(tmp_path / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    client = Lookalike()
    try:
        client.post(ADDRESS)
    except AssertionError:
        pass
    return key, client


def test_unmarked(monkeypatch, tmp_path):
    key, client = _ask_openai(monkeypatch, tmp_path)
    assert key == "" and client.sent == []


@pytest.mark.live_llm
def test_marked_live_llm(monkeypatch, tmp_path):
    key, client = _ask_openai(monkeypatch, tmp_path)
    assert key == SHELL and client.sent == [ADDRESS]
'''
"""Two tests that make the same request, for the session below to run."""


# The session below is capped at 600 s by its own `timeout=`, so that cap speaks first, with the
# session's output, and not the suite's 300 s per test (pyproject.toml), which would end this test
# before the cap and say nothing of the session.
@pytest.mark.timeout(660)
def test_the_suites_guard_fails_the_test_that_reached_for_openai_and_spares_a_live_one(
    tmp_path: Path,
) -> None:
    """End to end, in a pytest session of its own, because a test failing in its teardown is
    something only the session around it can see, and the key a test's process starts with is
    something only a process can show. The session is started with a key, as a developer's shell
    has one.

    Both tests ask OpenAI's address through the lookalike and swallow what comes back. The one
    without a live marker finds its key empty, a `.env` with a key in it notwithstanding, so a
    process it started would have none to send; its request never reaches the client; and it
    passes, and then fails in teardown naming the request. The one marked `live_llm` keeps the
    session's key and passes, its request having reached the client. The suite's conftest is
    loaded as a plugin, because the file is not under `tests/` where it would be found."""
    inner = tmp_path / "test_reaching_openai.py"
    inner.write_text(GUARDED, encoding="utf-8")
    report = tmp_path / "report.xml"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(inner),
            "-p",
            "tests.conftest",
            "-c",
            str(REPO / "pyproject.toml"),
            "--rootdir",
            str(REPO),
            "-p",
            "no:cacheprovider",
            f"--basetemp={tmp_path / 'inner'}",
            f"--junitxml={report}",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "OPENAI_API_KEY": "sk-from-the-shell-not-a-real-key",
        },
        timeout=600,
    )
    said = done.stdout + done.stderr
    assert report.exists(), said
    # Every testcase under its name, because a test that fails and then fails again in teardown
    # is written as two of them, and keeping one a name kept the teardown's alone: a failure in
    # the test itself was invisible here.
    cases: dict[str, list[ElementTree.Element]] = {}
    for case in ElementTree.parse(report).iter("testcase"):
        cases.setdefault(case.get("name") or "", []).append(case)
    assert set(cases) == {"test_unmarked", "test_marked_live_llm"}
    assert [[child.tag for child in case] for case in cases["test_unmarked"]] == [["error"]], said
    message = cases["test_unmarked"][0][0].get("message") or ""
    assert message.startswith("failed on teardown"), said
    assert f"POST https://api.openai.com{COMPLETIONS}" in message
    assert [list(case) for case in cases["test_marked_live_llm"]] == [[]], said
    assert done.returncode == 1, said
