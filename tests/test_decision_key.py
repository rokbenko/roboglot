"""`--decision-key` and `ROBOGLOT_DECISION_KEY`: the key a decision server of your own wants, sent
in place of the word `local`, and only there.

Unset, every client is built as it always was, the word and all. A vendor's hosted API changes
nothing: OpenAI's own hosts for `openai`, and TypeSafe's for `jev` with no address, are each sent
their vendor's key alone. No host of OpenAI's or TypeSafe's is sent a key of yours by any row, nor
a host written beyond ASCII or a host name with a percent sign, which the HTTP client or a proxy
may read as one of them, nor an address with no host Roboglot can read. A key typed for one of
those, for a decision LLM in this process, a plugin or none at all, stops the run before anything
is sent, in a sentence that says why, and the variable is simply not read there. Wherever Roboglot
prints or writes, the key is hidden: these tests look for it in every file a run leaves and in
everything it prints, and doctor says only that it is set.
"""

from __future__ import annotations

import dataclasses
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from roboglot.agent.decision.base import NO_KEY, DecisionError
from roboglot.agent.decision.catalogue import DECISIONS_API, IN_PROCESS, PRESETS, SYSTEM_ONE
from roboglot.agent.decision.decisions_api import DecisionsAPILLM
from roboglot.agent.decision.factory import (
    ENV_KEY,
    make_decision_llm,
    resolve_decision_key,
    sends_key,
    sends_your_key,
)
from roboglot.agent.decision.systemone import SystemOneLLM
from roboglot.cli import app
from roboglot.drive.run import DriveArgs, run_drive
from roboglot.webui import catalog
from tests import fake_decisions_api as fake_api
from tests import fake_laya, fake_systemone
from tests.conftest import help_text, plain_text

runner = CliRunner()
OPENAI = PRESETS["openai"]
YOURS = "http://127.0.0.1:8765"
"""A decision server of your own on this machine, which nothing here ever reaches."""
ANOTHER_MACHINE = "http://192.0.2.7:8000"
"""A server of your own on another machine, over plain HTTP, at an address set aside for
documentation, which no test reaches: the fakes answer in this process."""
SECRET = "dk-test-the-servers-own-0123456789"
"""Never a real key: nothing here leaves the machine. Long enough that the masked spelling doctor
shows, four characters and the last two, cannot be it."""
FROM_ENV = "dk-test-from-the-environment-9876543210"
VENDOR = "sk-test-the-vendors-own-key"
SYSTEM_ONE_ROWS = [name for name, spec in PRESETS.items() if spec.backend == SYSTEM_ONE]


@pytest.fixture(autouse=True)
def _no_ambient_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's `.env` holds these, and the CLI loads it. Empty rather than deleted, because
    an empty value survives `load_dotenv`."""
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "TYPESAFE_API_KEY",
        ENV_KEY,
    ):
        monkeypatch.setenv(name, "")


def _openai(monkeypatch: pytest.MonkeyPatch, **fake: Any) -> fake_api.FakeOpenAI:
    return fake_api.install(
        monkeypatch, fake_api.FakeOpenAI(**{"answers": fake_api.turn("stop"), **fake})
    )


def _system_one(monkeypatch: pytest.MonkeyPatch) -> fake_systemone.FakeDecisionLLM:
    return fake_systemone.install(
        monkeypatch, fake_systemone.FakeDecisionLLM(answers=fake_systemone.turn("stop"))
    )


def _authorization(fake: fake_api.FakeOpenAI) -> list[str]:
    """Every authorization line a client built like this sends, under each release the extra
    allows, as the release merges its headers: the key the SDK is handed becomes the first, and
    a second beside it would show."""
    lines = []
    for release in fake_api.RELEASES:
        sent = fake_api.sent(fake, release)
        lines.append([value for name, value in sent if name.lower() == "authorization"])
    assert all(found == lines[0] for found in lines), lines
    return lines[0]


def _squeezed(text: str) -> str:
    """`text` with its styling, its borders and every space and line break taken out, so a key a
    panel or a terminal folded across two lines is still found whole."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"[\s─-╿|]", "", text)


def _nowhere(secret: str, *folders: Path) -> int:
    """Hold that no file under `folders` holds `secret`, read as bytes and read again as text
    with its spaces and folds taken out, and say how many files were looked at."""
    looked = 0
    for folder in folders:
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            looked += 1
            data = path.read_bytes()
            assert secret.encode() not in data, f"{path} holds the key"
            folded = _squeezed(data.decode("utf-8", errors="replace"))
            assert secret not in folded, f"{path} holds the key across a fold"
    return looked


# ── what a server of your own is sent ───────────────────────────────────────────────────


@pytest.mark.parametrize("url", [YOURS, ANOTHER_MACHINE], ids=["this machine", "another"])
def test_a_server_of_your_own_on_openais_row_is_sent_the_key_as_its_bearer(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key goes where the word went: handed to the SDK as its key, and so the one
    authorization line on every request, under every release. Plain HTTP to another machine is
    sent it too, as `--api-key` is with a `--base-url` of the same kind."""
    fake = _openai(monkeypatch)
    llm = make_decision_llm(OPENAI, url=url, key=SECRET)
    assert fake.kwargs["api_key"] == SECRET
    assert fake.headers["Authorization"] == f"Bearer {SECRET}"
    assert _authorization(fake) == [f"Bearer {SECRET}"]
    assert llm.url == url, "the address is the one given"


@pytest.mark.parametrize("name", SYSTEM_ONE_ROWS)
def test_a_system_one_server_of_your_own_is_sent_the_key_in_place_of_the_word(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every System One row reached at an address you gave, `jev` among them, which at an address
    you typed is a server you run. The SDK sends what it is handed as the bearer."""
    fake = _system_one(monkeypatch)
    make_decision_llm(PRESETS[name], url=ANOTHER_MACHINE, key=SECRET)
    assert fake.api_key == SECRET
    assert fake.base_url == ANOTHER_MACHINE


@pytest.mark.parametrize("flag", [None, "", "   "], ids=["no flag", "blank", "spaces"])
def test_with_neither_the_flag_nor_the_variable_the_word_goes_as_it_always_has(
    flag: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Byte for byte what went before either existed: the word, as the SDK's key and as the one
    authorization line, and a blank flag is a shell saying unset."""
    fake = _openai(monkeypatch)
    make_decision_llm(OPENAI, url=YOURS, key=flag)
    assert fake.kwargs["api_key"] == NO_KEY == "local"
    assert fake.headers["Authorization"] == "Bearer local"
    assert _authorization(fake) == ["Bearer local"]
    system_one = _system_one(monkeypatch)
    make_decision_llm(PRESETS["local"], url=YOURS, key=flag)
    assert system_one.api_key == "local"


@pytest.mark.parametrize("flag", [None, "", "   "], ids=["no flag", "blank", "spaces"])
def test_the_variable_is_read_when_the_flag_is_absent(
    flag: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    fake = _openai(monkeypatch)
    make_decision_llm(OPENAI, url=YOURS, key=flag)
    assert _authorization(fake) == [f"Bearer {FROM_ENV}"]
    system_one = _system_one(monkeypatch)
    make_decision_llm(PRESETS["kev"], key=flag)
    assert system_one.api_key == FROM_ENV


def test_the_flag_beats_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    fake = _openai(monkeypatch)
    make_decision_llm(OPENAI, url=YOURS, key=SECRET)
    assert _authorization(fake) == [f"Bearer {SECRET}"]
    system_one = _system_one(monkeypatch)
    make_decision_llm(PRESETS["opendecision"], key=SECRET)
    assert system_one.api_key == SECRET


def test_the_key_is_taken_without_the_whitespace_around_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A line in a `.env` or a pasted key often ends in a space or a line break, which would be
    sent as part of the bearer. Taken off as the key is read, and again by each client, for a
    caller that builds one without the factory."""
    monkeypatch.setenv(ENV_KEY, f"  {FROM_ENV}\n")
    fake = _openai(monkeypatch)
    make_decision_llm(OPENAI, url=YOURS)
    assert fake.kwargs["api_key"] == FROM_ENV
    DecisionsAPILLM(OPENAI, url=YOURS, key=f" {SECRET}\n")
    assert fake.kwargs["api_key"] == SECRET
    system_one = _system_one(monkeypatch)
    SystemOneLLM(PRESETS["local"], url=YOURS, key=f"{SECRET}\r\n")
    assert system_one.api_key == SECRET


@pytest.mark.parametrize(
    "bad",
    ["dk-two words", "dk-\x1b[2Jcleared", "dk-ключ", "dk-tab\there"],
    ids=["a space", "an escape", "not ascii", "a tab"],
)
@pytest.mark.parametrize("given", ["flag", "variable"])
def test_a_key_no_header_can_carry_is_refused_by_where_it_came_from_and_never_quoted(
    bad: str, given: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key an `Authorization` header cannot carry is refused before any client is built,
    naming the flag or the variable it came from, and the sentence never quotes it."""
    fake = _openai(monkeypatch)
    if given == "variable":
        monkeypatch.setenv(ENV_KEY, bad)
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(OPENAI, url=YOURS, key=bad if given == "flag" else None)
    said = str(refused.value)
    assert ("--decision-key" if given == "flag" else ENV_KEY) in said
    assert bad.strip() not in said and "dk-" not in said
    assert fake.kwargs == {}, "a client was built"


# ── where it never goes ─────────────────────────────────────────────────────────────────


OWN_API = "is OpenAI's own API, which is sent OPENAI_API_KEY alone"
ITS_HOSTS = "is one of OpenAI's own hosts, which is sent no key of yours"
TYPESAFES = "is TypeSafe's hosted API, which is sent no key of yours"
DOTS = {"U+3002": "\u3002", "U+FF0E": "\uff0e", "U+FF61": "\uff61"}
"""The three characters IDNA reads as a full stop, as httpx2 does before it connects, each by the
name a refusal gives it."""


def _dotted(scheme: str, dot: str, where: str) -> str:
    """OpenAI's host spelled with `dot`: in place of each of its full stops, or after its last
    letter, where a full stop names the same host to a resolver."""
    if where == "inside":
        return f"{scheme}://api{dot}openai{dot}com"
    return f"{scheme}://api.openai.com{dot}"


def _beyond_ascii(dot: str) -> str:
    """The words a refusal for a host written beyond ASCII has to say, `dot` among them."""
    return f"is not plain ASCII ({dot} is in it)"


@pytest.mark.parametrize(
    ("url", "said"),
    [
        (None, f"https://api.openai.com {OWN_API}"),
        ("https://api.openai.com", f"https://api.openai.com {OWN_API}"),
        ("https://eu.api.openai.com", f"https://eu.api.openai.com {OWN_API}"),
        (" https://api.openai.com ", f"https://api.openai.com {OWN_API}"),
        ("http://api.openai.com", f"http://api.openai.com {ITS_HOSTS}"),
        ("https://api.openai.com:8443", f"https://api.openai.com:8443 {ITS_HOSTS}"),
    ],
    ids=["the row's own", "typed", "a regional host", "with spaces", "plain http", "a port"],
)
def test_a_key_typed_for_openais_own_hosts_is_refused_before_a_client_is_built(
    url: str | None, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAI's own API is sent `OPENAI_API_KEY` and nothing else, and no host of OpenAI's is
    sent a key of yours by any scheme or port, which is not OpenAI's API and is OpenAI's machine
    all the same."""
    monkeypatch.setenv("OPENAI_API_KEY", VENDOR)
    fake = _openai(monkeypatch)
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(OPENAI, url=url, key=SECRET)
    assert said in str(refused.value), str(refused.value)
    assert SECRET not in str(refused.value) and VENDOR not in str(refused.value)
    assert fake.kwargs == {} and not fake.posts


@pytest.mark.parametrize("name", SYSTEM_ONE_ROWS)
@pytest.mark.parametrize("url", ["https://api.openai.com", "http://eu.api.openai.com:8080"])
def test_a_system_one_row_pointed_at_openai_is_sent_the_word_and_never_a_key_of_yours(
    name: str, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A System One server is sent the word at any address it is given, OpenAI's hosts among them,
    and that stays as it was. A key of yours is not: typed, it stops the build, and from the
    variable it is not read."""
    fake = _system_one(monkeypatch)
    with pytest.raises(DecisionError, match=re.escape(ITS_HOSTS)) as refused:
        make_decision_llm(PRESETS[name], url=url, key=SECRET)
    assert SECRET not in str(refused.value) and fake.timeout is None, "a client was built"
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    make_decision_llm(PRESETS[name], url=url)
    assert fake.api_key == NO_KEY


@pytest.mark.parametrize(
    ("build", "said"),
    [
        (lambda: SystemOneLLM(PRESETS["jev"], key=SECRET), "is its vendor's hosted API"),
        (lambda: SystemOneLLM(PRESETS["kev"], url="https://api.openai.com", key=SECRET), ITS_HOSTS),
        (
            lambda: SystemOneLLM(
                PRESETS["kev"], url=_dotted("http", "\uff0e", "inside"), key=SECRET
            ),
            _beyond_ascii("U+FF0E"),
        ),
        (
            lambda: SystemOneLLM(PRESETS["local"], url="https://api.typesafe.ai", key=SECRET),
            TYPESAFES,
        ),
        (lambda: DecisionsAPILLM(OPENAI, url="https://api.openai.com", key=SECRET), OWN_API),
        (lambda: DecisionsAPILLM(OPENAI, url="http://api.openai.com", key=SECRET), ITS_HOSTS),
        (
            lambda: DecisionsAPILLM(OPENAI, url=_dotted("http", "\u3002", "inside"), key=SECRET),
            _beyond_ascii("U+3002"),
        ),
        (lambda: DecisionsAPILLM(OPENAI, url="https://api.typesafe.ai", key=SECRET), TYPESAFES),
    ],
    ids=[
        "jev, hosted",
        "kev at openai",
        "kev at openai beyond ascii",
        "local at typesafe",
        "openai",
        "openai over plain http",
        "openai beyond ascii",
        "openai at typesafe",
    ],
)
def test_each_client_refuses_it_for_whoever_builds_one_directly(
    build: Any, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The factory decides before any client exists, and each client holds the same line again,
    before its SDK is asked for anything, for a caller that builds one without the factory."""
    monkeypatch.setenv("OPENAI_API_KEY", VENDOR)
    monkeypatch.setenv("TYPESAFE_API_KEY", VENDOR)
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    with pytest.raises(DecisionError, match=re.escape(said)) as refused:
        build()
    assert SECRET not in str(refused.value)
    assert openai.kwargs == {} and system_one.timeout is None, "a client was built"


LETTERS = {
    "U+00FC": "b\u00fccher.example",
    "U+FF41": "\uff41pi.openai.com",
    "U+0435": "api.op\u0435nai.com",
}
"""Hosts written beyond ASCII in a letter rather than a full stop, each by the name a refusal gives
it: a name in another script, which httpx2 reaches as `xn--bcher-kva.example`, and OpenAI's host
with a fullwidth a, which httpx2 2.16.2 refuses, or with a Cyrillic e, which it reaches as
`api.xn--opnai-0we.com`. IDNA's compatibility mapping, which the WHATWG URL standard applies,
reads the fullwidth a as its ASCII twin, so a client or a proxy that follows it reaches OpenAI's."""


@pytest.mark.parametrize("name", [*SYSTEM_ONE_ROWS, "openai"])
@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize(
    "written", [*(f"{dot} {where}" for dot in DOTS for where in ("inside", "trailing")), *LETTERS]
)
def test_a_host_written_beyond_ascii_stops_a_typed_key_and_is_sent_the_word_from_the_variable(
    written: str, scheme: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAI's host spelled with a full stop from another script is `api.openai.com` to httpx2,
    which reads U+3002, U+FF0E and U+FF61 as full stops before it connects, and another string to
    every check that reads the address as written; a letter from another script makes another
    host of it, or of any name (`LETTERS`). Typed for such a host, by either scheme and on every
    row a key of yours could go to, the key stops the build in a sentence that names the character
    and the ASCII spelling that works. The variable is not read there, and the row is sent the
    word as it always was."""
    character, _, where = written.partition(" ")
    url = _dotted(scheme, DOTS[character], where) if where else f"{scheme}://{LETTERS[character]}"
    spec = PRESETS[name]
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(spec, url=url, key=SECRET)
    said = str(refused.value)
    assert _beyond_ascii(character) in said and "in its xn-- form" in said, said
    assert SECRET not in said
    assert openai.kwargs == {} and system_one.timeout is None, "a client was built"
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    assert resolve_decision_key(None, spec=spec, url=url) is None
    make_decision_llm(spec, url=url)
    sent = openai.kwargs["api_key"] if spec.backend == DECISIONS_API else system_one.api_key
    assert sent == NO_KEY, url


@pytest.mark.parametrize("name", [n for n in SYSTEM_ONE_ROWS if PRESETS[n].key_env is None])
def test_the_variable_address_beyond_ascii_is_sent_the_word_and_a_typed_key_stops(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ROBOGLOT_DECISION_URL` moves the rows with no key of their vendor's, and the key is
    decided on the address it moved them to, as written and as the HTTP client will read it."""
    monkeypatch.setenv("ROBOGLOT_DECISION_URL", _dotted("https", "\u3002", "inside"))
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    system_one = _system_one(monkeypatch)
    make_decision_llm(PRESETS[name])
    assert system_one.api_key == NO_KEY
    monkeypatch.setenv(ENV_KEY, "")
    with pytest.raises(DecisionError, match=re.escape(_beyond_ascii("U+3002"))):
        resolve_decision_key(SECRET, spec=PRESETS[name])


@pytest.mark.parametrize("name", [*SYSTEM_ONE_ROWS, "openai"])
@pytest.mark.parametrize(
    "url",
    ["https://api.typesafe.ai", "http://api.typesafe.ai:8080", "https://API.TypeSafe.ai./"],
    ids=["its own", "plain http and a port", "spelled otherwise"],
)
def test_typesafes_hosted_api_by_its_address_is_sent_the_word_and_never_a_key_of_yours(
    name: str, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`jev` with no address is TypeSafe's hosted API by its row, and the same API named by its
    address is TypeSafe's all the same, for every row and by any scheme or port: it is sent the
    word as it always was and never a key of yours, which typed stops the build."""
    spec = PRESETS[name]
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    with pytest.raises(DecisionError, match=re.escape(TYPESAFES)) as refused:
        make_decision_llm(spec, url=url, key=SECRET)
    assert SECRET not in str(refused.value)
    assert openai.kwargs == {} and system_one.timeout is None, "a client was built"
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    make_decision_llm(spec, url=url)
    sent = openai.kwargs["api_key"] if spec.backend == DECISIONS_API else system_one.api_key
    assert sent == NO_KEY, url


PERCENT = [
    "http://api%2eopenai%2ecom",
    "http://%61pi.openai.com",
    "http://API%2EOPENAI%2ECOM",
    "http://api.typesafe.ai%2E",
]
"""OpenAI's host and TypeSafe's written with a percent sign, which `urlsplit` and httpx2 both keep
as written, and which a proxy that decodes the host, as the WHATWG URL standard does, reads as
theirs."""
ZONE = "http://[fe80::1%25eth0]:8009"
"""A server on this machine's own link, by an IPv6 address and the zone id after its percent sign,
`%25` being the sign itself as an address writes it: the one host a percent sign belongs in."""


@pytest.mark.parametrize("name", [*SYSTEM_ONE_ROWS, "openai"])
@pytest.mark.parametrize("url", PERCENT)
def test_a_host_with_a_percent_sign_stops_a_typed_key_and_is_sent_the_word_from_the_variable(
    url: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another host to every check here, and to the client, which looks the name up as written;
    a proxy on the way that decodes it reaches OpenAI's or TypeSafe's. Typed, the key stops the
    build in a sentence that says so; the variable is not read, and the row is sent the word as it
    always was."""
    spec = PRESETS[name]
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(spec, url=url, key=SECRET)
    said = str(refused.value)
    assert f"the host in {url} is written with a percent sign, which a proxy" in said, said
    assert SECRET not in said
    assert openai.kwargs == {} and system_one.timeout is None, "a client was built"
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    assert resolve_decision_key(None, spec=spec, url=url) is None
    make_decision_llm(spec, url=url)
    sent = openai.kwargs["api_key"] if spec.backend == DECISIONS_API else system_one.api_key
    assert sent == NO_KEY, url


@pytest.mark.parametrize("name", ["local", "openai"])
@pytest.mark.parametrize("given", ["flag", "variable"])
def test_an_ipv6_address_with_a_zone_id_is_sent_the_key(
    given: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The percent sign of a zone id stands inside an IPv6 address's brackets, where no proxy
    makes a name of it, and the server there is one of your own: sent the key, typed or from the
    variable, as its bearer."""
    spec = PRESETS[name]
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    if given == "variable":
        monkeypatch.setenv(ENV_KEY, SECRET)
    make_decision_llm(spec, url=ZONE, key=SECRET if given == "flag" else None)
    if spec.backend == DECISIONS_API:
        assert _authorization(openai) == [f"Bearer {SECRET}"]
    else:
        assert system_one.api_key == SECRET and system_one.base_url == ZONE


UNREADABLE = {
    "brackets": "http://[api.openai.com]",
    "no scheme": "api.openai.com",
    "one slash": "http:/api.openai.com",
}
"""Addresses with no host Roboglot can read, each a slip in writing OpenAI's: a name in brackets,
which `urlsplit` refuses, and one with no scheme or a slash short, in which it finds no host."""
NOT_AN_ADDRESS = (
    "the address given is not one an HTTP client can read: give it as https://host or "
    "http://host:port, or drop --decision-key"
)


@pytest.mark.parametrize("name", SYSTEM_ONE_ROWS)
@pytest.mark.parametrize("url", [*UNREADABLE.values()], ids=[*UNREADABLE])
def test_an_address_with_no_host_to_read_stops_a_typed_key_and_the_variable_is_not_read(
    url: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No check can say where a key would go at an address with no host Roboglot can read. Typed,
    the key stops the build in a sentence that names the address as the fault and not the SDK;
    from the variable it is not read, and the row is built as it is with no key at all, the word
    and all, so a run goes on as it would without either."""
    spec = PRESETS[name]
    system_one = _system_one(monkeypatch)
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(spec, url=url, key=SECRET)
    said = str(refused.value)
    assert NOT_AN_ADDRESS in said and "typesafe-sdk" not in said and "install" not in said, said
    assert SECRET not in said and system_one.timeout is None, "a client was built"
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    assert resolve_decision_key(None, spec=spec, url=url) is None
    make_decision_llm(spec, url=url)
    assert system_one.api_key == NO_KEY, url


@pytest.mark.parametrize("character", ["\x00", "\x7f"], ids=["NUL", "DEL"])
def test_an_address_its_http_client_refuses_is_read_back_as_the_fault(
    character: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`urlsplit` reads a control character after the host as part of it, so the checks before
    the build let the address through, and httpx2 refuses it as it builds the request, with its
    own `InvalidURL`. Read back, that is the address's fault and said to be, not the release's,
    and nothing is built with a key of yours."""
    url = f"http://api.openai.com{character}"
    fake = fake_systemone.install(monkeypatch, fake_systemone.FakeDecisionLLM())
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(PRESETS["local"], url=url, key=SECRET)
    said = str(refused.value)
    assert (
        "--decision-llm local cannot read back where a key of your own would go, because the "
        "address given is not one its HTTP client can read, so it is not built: give the address "
        "as https://host or http://host:port, or run it without the key"
    ) in said, said
    assert "typesafe-sdk" not in said and SECRET not in said and not fake.calls


class _Unreadable(fake_systemone.FakeDecisionLLM):
    """A client that keeps its address where no release from 0.7.0 to 0.7.6 does."""

    def __call__(self, **kwargs: Any) -> fake_systemone.FakeDecisionLLM:
        built = super().__call__(**kwargs)
        del built._config
        return built


class _NoRequest:
    """An HTTP client that builds no request, for a reason of its own and not the address's."""

    def build_request(self, method: str, url: str) -> Any:
        raise TypeError("build_request() takes a shape this release does not")


class _BuildsNothing(fake_systemone.FakeDecisionLLM):
    """A client whose HTTP client fails to build a request for a reason no address can mend."""

    def __call__(self, **kwargs: Any) -> fake_systemone.FakeDecisionLLM:
        built = super().__call__(**kwargs)
        built._http_client = _NoRequest()
        return built


class _ReadsAs(fake_api.FakeOpenAI):
    """An OpenAI client that reads its address as `reads`, whatever it was handed."""

    def __init__(self, reads: str) -> None:
        super().__init__(answers=fake_api.turn("stop"))
        self.reads = reads

    @property
    def base_url(self) -> str:
        return self.reads


@pytest.mark.parametrize(
    ("reaches", "said"),
    [
        ("http://api.openai.com", "to api.openai.com, one of OpenAI's own hosts"),
        ("https://eu.api.openai.com.", "to eu.api.openai.com., one of OpenAI's own hosts"),
        ("https://api.typesafe.ai", "to api.typesafe.ai, TypeSafe's hosted API"),
        (None, "cannot read back where typesafe-sdk"),
    ],
    ids=["openai", "a regional host with its dot", "typesafe", "unreadable"],
)
def test_a_system_one_client_is_read_back_before_it_is_built_with_your_key(
    reaches: str | None, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks before the build read the address as written, and the client is read back as
    its HTTP client will read it, before anything is sent: one that would reach a host of OpenAI's
    or TypeSafe's, or one whose address cannot be read back, is not built with a key of yours.
    Without one, it is built as it always was, the word and all."""
    fake = _Unreadable() if reaches is None else fake_systemone.FakeDecisionLLM(reaches=reaches)
    fake_systemone.install(monkeypatch, fake)
    with pytest.raises(DecisionError, match=re.escape(said)) as refused:
        SystemOneLLM(PRESETS["local"], url=YOURS, key=SECRET)
    assert SECRET not in str(refused.value) and not fake.calls
    SystemOneLLM(PRESETS["local"], url=YOURS)
    assert fake.api_key == NO_KEY


def test_a_system_one_client_that_builds_no_request_is_the_releases_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the HTTP client's own refusal of the address, or no host in what it read, is the
    address's fault. Its failing to build a request for any other reason is the release's, said
    as it always was, and nothing is built with a key of yours."""
    fake = fake_systemone.install(monkeypatch, _BuildsNothing())
    with pytest.raises(DecisionError) as refused:
        SystemOneLLM(PRESETS["local"], url=YOURS, key=SECRET)
    said = str(refused.value)
    assert "cannot read back where typesafe-sdk" in said and "the address given" not in said, said
    assert SECRET not in said and not fake.calls


@pytest.mark.parametrize(
    ("reads", "said"),
    [
        ("http://api.openai.com/v1/", "to api.openai.com, one of OpenAI's own hosts"),
        ("https://api.typesafe.ai/v1/", "to api.typesafe.ai, TypeSafe's hosted API"),
    ],
    ids=["openai over plain http", "typesafe"],
)
def test_an_openai_client_is_read_back_by_either_scheme_before_it_is_built_with_your_key(
    reads: str, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read-back that holds the address to OpenAI's own API asks of https alone; a key of
    yours is held to the host the client reads by either scheme as well."""
    fake = fake_api.install(monkeypatch, _ReadsAs(reads))
    with pytest.raises(DecisionError, match=re.escape(said)) as refused:
        DecisionsAPILLM(OPENAI, url=YOURS, key=SECRET)
    assert SECRET not in str(refused.value) and not fake.posts
    DecisionsAPILLM(OPENAI, url=YOURS)
    assert fake.kwargs["api_key"] == NO_KEY


@pytest.mark.parametrize("reads", ["", "http:///v1/"], ids=["nothing", "no host"])
def test_an_openai_client_that_reads_no_host_back_is_not_built_with_your_key(
    reads: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`check_address` refuses an address with no host before any client is built, so a client a
    run builds always reads one back. One that reads its own address with none, as no release
    does, is still not built with a key of yours, and nothing is sent."""
    fake = fake_api.install(monkeypatch, _ReadsAs(reads))
    with pytest.raises(DecisionError, match=re.escape("cannot read back where openai ")) as refused:
        DecisionsAPILLM(OPENAI, url=YOURS, key=SECRET)
    assert SECRET not in str(refused.value) and not fake.posts
    DecisionsAPILLM(OPENAI, url=YOURS)
    assert fake.kwargs["api_key"] == NO_KEY


@pytest.mark.parametrize("url", [None, "https://eu.api.openai.com"], ids=["own", "regional"])
def test_the_variable_is_not_read_at_openais_own_api(
    url: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left in a `.env` for a server of your own, it is no mistake at OpenAI's hosts and stops
    nothing: they are sent their own key, built as the SDK builds a client by itself."""
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    monkeypatch.setenv("OPENAI_API_KEY", VENDOR)
    fake = _openai(monkeypatch)
    make_decision_llm(OPENAI, url=url)
    assert fake.kwargs["api_key"] == VENDOR
    assert "default_headers" not in fake.kwargs
    assert FROM_ENV not in repr(fake.kwargs)


def test_a_key_typed_for_jev_at_its_hosted_api_is_refused_and_the_variable_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`jev` with no address is TypeSafe's hosted API, where its SDK sends `TYPESAFE_API_KEY`."""
    monkeypatch.setenv("TYPESAFE_API_KEY", VENDOR)
    fake = _system_one(monkeypatch)
    with pytest.raises(DecisionError) as refused:
        make_decision_llm(PRESETS["jev"], key=SECRET)
    said = str(refused.value)
    assert "--decision-llm jev with no --decision-url is its vendor's hosted API" in said
    assert "which is sent TYPESAFE_API_KEY alone" in said
    assert SECRET not in said and fake.timeout is None, "a client was built"
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    make_decision_llm(PRESETS["jev"])
    assert fake.api_key is None, "the SDK reads its own variable, and is handed nothing"


def _plugin() -> Any:
    """A third party's decision LLM as `find_preset` describes one: whatever its client sends is
    its own affair."""
    return dataclasses.replace(PRESETS["local"], name="stub", backend="plugin:stub", sdk=None)


@pytest.mark.parametrize(
    ("spec", "said"),
    [
        (PRESETS["laya"], "--decision-llm laya runs in this process, with no server to send it to"),
        (_plugin(), "--decision-llm stub is a plugin, whose own client decides what it sends"),
        (None, "no decision LLM is named: name the server with --decision-llm"),
    ],
    ids=["in this process", "a plugin", "none named"],
)
def test_a_key_typed_with_nowhere_to_go_is_refused_and_the_variable_is_not(
    spec: Any, said: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DecisionError, match=re.escape(said)) as refused:
        resolve_decision_key(SECRET, spec=spec)
    assert SECRET not in str(refused.value)
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    assert resolve_decision_key(None, spec=spec) is None


def test_decision_llm_off_said_on_the_line_is_refused_nothing() -> None:
    """`--decision-llm off` sends nothing anywhere, so a key beside it is no mistake, as frames
    beside it are none."""
    assert resolve_decision_key(SECRET, spec=None, refused=True) is None


@pytest.mark.parametrize(
    "url",
    [
        None,
        YOURS,
        "https://api.openai.com",
        "https://eu.api.openai.com",
        "http://api.openai.com",
        "https://api.typesafe.ai",
        _dotted("http", "\u3002", "inside"),
    ],
)
@pytest.mark.parametrize("name", [*PRESETS])
def test_the_rule_for_a_key_of_your_own_is_what_each_client_sends(
    name: str, url: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`factory.sends_your_key` answers before any client exists, for the refusal and for doctor,
    and each client decides what it sends for itself. Held to each other with the variable set:
    the key goes in the word's place exactly where the rule says, and everywhere else what went
    before, the vendor's own key, the word or nothing."""
    spec = PRESETS[name]
    if spec.backend == SYSTEM_ONE and spec.url is None and spec.key_env is None and url is None:
        url = YOURS  # `local` is refused without an address, which is another test's
    monkeypatch.setenv(ENV_KEY, FROM_ENV)
    monkeypatch.setenv("OPENAI_API_KEY", VENDOR)
    monkeypatch.setenv("TYPESAFE_API_KEY", VENDOR)
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    fake_laya.install(monkeypatch, fake_laya.FakeRouter())
    make_decision_llm(spec, url=url)
    goes = sends_your_key(spec, url)
    if spec.backend == DECISIONS_API:
        before = VENDOR if sends_key(spec, url) else NO_KEY
        assert openai.kwargs["api_key"] == (FROM_ENV if goes else before), url
    elif spec.backend == SYSTEM_ONE:
        before = None if sends_key(spec, url) else NO_KEY
        assert system_one.api_key == (FROM_ENV if goes else before), url
    else:
        assert spec.backend == IN_PROCESS and not goes, "nothing in this process takes one"


# ── the command line ────────────────────────────────────────────────────────────────────


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *argv: str, log: bool = False) -> Any:
    """The read-only arm task, its memory and its runs under `tmp_path`, with the log on where
    `log` says so, as it is for a person, so its lines are looked through as well. The record
    writes the command down from `sys.argv`, as a shell hands it over, so that is set too."""
    args = [
        "--no-color",
        "run",
        "lerobot-lookout",
        "--robot",
        "lerobot:mock",
        "--llm",
        "fake",
        *argv,
        *(["--log"] if log else ["--no-log"]),
        "--memory-dir",
        str(tmp_path / "memory"),
        "--runs-dir",
        str(tmp_path / "runs"),
    ]
    monkeypatch.setattr(sys, "argv", ["roboglot", *args])
    return runner.invoke(app, args)


def _left_nothing(tmp_path: Path) -> bool:
    runs = tmp_path / "runs"
    return not runs.exists() or not any(runs.iterdir())


@pytest.mark.parametrize(
    ("argv", "env", "said"),
    [
        (
            ("--decision-llm", "openai"),
            {"OPENAI_API_KEY": VENDOR},
            "https://api.openai.com is OpenAI's own API, which is sent OPENAI_API_KEY alone",
        ),
        (
            ("--decision-llm", "openai", "--decision-url", "https://eu.api.openai.com"),
            {"OPENAI_API_KEY": VENDOR},
            "https://eu.api.openai.com is OpenAI's own API, which is sent OPENAI_API_KEY alone",
        ),
        (
            ("--decision-llm", "jev"),
            {"TYPESAFE_API_KEY": VENDOR},
            "--decision-llm jev with no --decision-url is its vendor's hosted API, which is sent "
            "TYPESAFE_API_KEY alone",
        ),
        (
            ("--decision-llm", "kev", "--decision-url", "https://api.openai.com"),
            {},
            f"https://api.openai.com {ITS_HOSTS}",
        ),
        (
            ("--decision-llm", "kev", "--decision-url", _dotted("http", "\uff0e", "inside")),
            {},
            _beyond_ascii("U+FF0E"),
        ),
        (
            ("--decision-llm", "jev", "--decision-url", "https://api.typesafe.ai"),
            {"TYPESAFE_API_KEY": VENDOR},
            f"https://api.typesafe.ai {TYPESAFES}",
        ),
        (
            ("--decision-llm", "kev", "--decision-url", PERCENT[0]),
            {},
            f"the host in {PERCENT[0]} is written with a percent sign",
        ),
        (
            ("--decision-llm", "local", "--decision-url", UNREADABLE["no scheme"]),
            {},
            NOT_AN_ADDRESS,
        ),
        (("--decision-llm", "laya"), {}, "--decision-llm laya runs in this process"),
        ((), {}, "--decision-key is the key of a decision server of your own, and no decision"),
    ],
    ids=[
        "openai",
        "openai, a regional host",
        "jev, hosted",
        "kev at openai",
        "kev at openai beyond ascii",
        "jev at typesafe by address",
        "kev at openai with a percent sign",
        "local with no scheme",
        "laya",
        "none named",
    ],
)
def test_a_key_typed_where_it_cannot_go_stops_the_run_before_anything_is_sent(
    argv: tuple[str, ...],
    env: dict[str, str],
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refused on every machine while the flags are still being read: no client built, no
    request, no run directory, and the sentence says why without quoting the key."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    result = _run(monkeypatch, tmp_path, *argv, "--decision-key", SECRET)
    assert result.exit_code == 1, result.output
    assert said in plain_text(result.output), result.output
    assert SECRET not in _squeezed(result.output)
    assert openai.kwargs == {} and not openai.posts
    assert system_one.timeout is None and not system_one.calls
    assert _left_nothing(tmp_path), "the run started before the refusal"


@pytest.mark.parametrize("command", ["run", "drive"])
def test_a_key_typed_for_openai_is_refused_where_its_sdk_is_missing_too(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the SDK a run goes on without its decision LLM, so a key refused only as the client
    was built would be dropped without a word on such a machine and refused on the next. It is
    refused on every machine, before anything asks whether the SDK is there."""
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setenv("OPENAI_API_KEY", VENDOR)
    runs = tmp_path / "runs"
    if command == "run":
        robot = ["run", "lerobot-lookout", "--robot", "lerobot:mock", "--no-memory"]
    else:
        robot = ["drive", "--robot", "microduck:mock"]
    result = runner.invoke(
        app,
        [
            *("--no-color", *robot, "--llm", "fake", "--decision-llm", "openai"),
            *("--decision-key", SECRET, "--runs-dir", str(runs)),
        ],
        input="quit\n",
    )
    assert result.exit_code == 1, result.output
    said = plain_text(result.output)
    assert f"https://api.openai.com {OWN_API}" in said and "without it" not in said, said
    assert not runs.exists() or not any(runs.iterdir())


@pytest.mark.parametrize(
    ("argv", "env"),
    [
        (("--decision-llm", "openai", "--decision-mode", "shadow"), {"OPENAI_API_KEY": VENDOR}),
        (("--decision-llm", "jev", "--decision-mode", "shadow"), {"TYPESAFE_API_KEY": VENDOR}),
        ((), {}),
    ],
    ids=["openai", "jev, hosted", "none named"],
)
def test_the_variable_where_the_key_cannot_go_stops_nothing_and_goes_nowhere(
    argv: tuple[str, ...],
    env: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(ENV_KEY, SECRET)
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    result = _run(monkeypatch, tmp_path, *argv)
    assert result.exit_code == 0, result.output
    assert SECRET not in repr(openai.kwargs) and system_one.api_key is None
    assert SECRET not in _squeezed(result.output)
    _nowhere(SECRET, tmp_path)


@pytest.mark.parametrize("command", ["run", "drive"])
def test_decision_llm_off_beside_a_typed_key_runs_and_sends_nothing(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _home_in_tmp: Path
) -> None:
    """`--decision-llm off` sends nothing anywhere, so a key typed beside it, as an alias may keep
    one, is no mistake: the command runs as it would without either, no client is built, and the
    key is printed nowhere and written nowhere."""
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    off = ("--decision-llm", "off", "--decision-key", SECRET)
    if command == "run":
        result = _run(monkeypatch, tmp_path, *off)
    else:
        result = runner.invoke(
            app,
            [
                *("--no-color", "drive", "--robot", "microduck:mock", "--llm", "fake", *off),
                *("--runs-dir", str(tmp_path / "runs")),
            ],
            input="quit\n",
        )
    assert result.exit_code == 0, result.output
    assert openai.kwargs == {} and system_one.timeout is None, "a client was built"
    assert SECRET not in _squeezed(result.output)
    _nowhere(SECRET, tmp_path, _home_in_tmp.parent)


def test_the_variable_address_at_openai_takes_the_word_and_a_typed_key_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _home_in_tmp: Path
) -> None:
    """`ROBOGLOT_DECISION_URL` moves `kev`, and the key is decided on the address it moved it to.
    At one of OpenAI's hosts the variable key is not read, and the run goes on with the word sent
    as it always was; the same key typed stops the run before anything is sent."""
    monkeypatch.setenv("ROBOGLOT_DECISION_URL", "http://api.openai.com")
    monkeypatch.setenv(ENV_KEY, SECRET)
    system_one = _system_one(monkeypatch)
    result = _run(monkeypatch, tmp_path, "--decision-llm", "kev", "--decision-mode", "shadow")
    assert result.exit_code == 0, result.output
    assert system_one.base_url == "http://api.openai.com"
    assert system_one.api_key == NO_KEY and system_one.calls, "never asked"
    assert SECRET not in _squeezed(result.output)
    _nowhere(SECRET, tmp_path, _home_in_tmp.parent)
    monkeypatch.setenv(ENV_KEY, "")
    typed = tmp_path / "typed"
    result = _run(monkeypatch, typed, "--decision-llm", "kev", "--decision-key", SECRET)
    assert result.exit_code == 1, result.output
    assert f"http://api.openai.com {ITS_HOSTS}" in plain_text(result.output), result.output
    assert SECRET not in _squeezed(result.output)
    assert _left_nothing(typed), "the run started before the refusal"


@pytest.mark.parametrize("url", [*UNREADABLE.values()], ids=[*UNREADABLE])
def test_the_variable_address_with_no_host_to_read_takes_the_word_and_a_typed_key_stops_the_run(
    url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _home_in_tmp: Path
) -> None:
    """A `ROBOGLOT_DECISION_KEY` left in a `.env` for another server is not read at an address with
    no host Roboglot can read, so the run goes on as it does with no key at all, the word sent;
    the same key typed stops the run before anything is sent, and the address is named as the
    fault."""
    monkeypatch.setenv("ROBOGLOT_DECISION_URL", url)
    monkeypatch.setenv(ENV_KEY, SECRET)
    system_one = _system_one(monkeypatch)
    result = _run(monkeypatch, tmp_path, "--decision-llm", "kev", "--decision-mode", "shadow")
    assert result.exit_code == 0, result.output
    assert system_one.base_url == url
    assert system_one.api_key == NO_KEY and system_one.calls, "never asked"
    assert SECRET not in _squeezed(result.output)
    _nowhere(SECRET, tmp_path, _home_in_tmp.parent)
    monkeypatch.setenv(ENV_KEY, "")
    typed = tmp_path / "typed"
    result = _run(monkeypatch, typed, "--decision-llm", "kev", "--decision-key", SECRET)
    assert result.exit_code == 1, result.output
    assert NOT_AN_ADDRESS in plain_text(result.output), result.output
    assert SECRET not in _squeezed(result.output)
    assert _left_nothing(typed), "the run started before the refusal"


@pytest.mark.parametrize(
    ("row", "given"),
    [
        ("openai", ("--decision-key", SECRET)),
        ("local", (f"--decision-key={SECRET}",)),
        ("openai", ()),
        ("local", ()),
    ],
    ids=[
        "openai, the flag",
        "local, the flag with =",
        "openai, the variable",
        "local, the variable",
    ],
)
def test_a_run_given_the_key_sends_it_and_writes_it_nowhere_and_prints_it_nowhere(
    row: str,
    given: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _home_in_tmp: Path,
) -> None:
    """The key reaches the server of your own as its bearer, and nothing else the run makes
    holds it: not its output, the log on, and not one file under its runs, its memory or the
    home it ran in, the transcript, the events, the summary and the terminal's copy among them.
    The record says a key was given, and shows `***` for it."""
    if not given:
        monkeypatch.setenv(ENV_KEY, SECRET)
    openai = _openai(monkeypatch)
    system_one = _system_one(monkeypatch)
    argv = ("--decision-llm", row, "--decision-url", YOURS, "--decision-mode", "shadow", *given)
    result = _run(monkeypatch, tmp_path, *argv, log=True)
    assert result.exit_code == 0, result.output
    if row == "openai":
        assert _authorization(openai) == [f"Bearer {SECRET}"] and openai.posts, "never asked"
    else:
        assert system_one.api_key == SECRET and system_one.calls, "never asked"
    assert SECRET not in _squeezed(result.output)
    assert _nowhere(SECRET, tmp_path, _home_in_tmp.parent) > 3, "the run wrote nothing"
    (transcript,) = (tmp_path / "runs").rglob("transcript.jsonl")
    start = next(
        json.loads(line)
        for line in transcript.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("kind") == "run_start"
    )
    command = start["command"]
    if given:
        assert any(arg in ("***", "--decision-key=***") for arg in command), command
    else:
        assert not any("--decision-key" in arg for arg in command), command
    assert start["decision_price"]["source"] == "self-hosted", "a server of your own stays free"
    assert set(start["decision_llm"]) == {"name", "llm_id", "url", "frames"}


def test_a_server_that_says_the_key_back_never_puts_it_in_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _home_in_tmp: Path
) -> None:
    """A server that refuses a key may quote it, and the SDK puts the reply in its exception's
    message. The turn is recorded by the exception's type and status alone, so the key goes
    nowhere it says it."""
    quoted = {"error": {"message": f"Incorrect API key provided: {SECRET}"}}
    openai = _openai(
        monkeypatch, raises=fake_api.status_error(fake_api.APIStatusError, 401, quoted)
    )
    argv = ("--decision-llm", "openai", "--decision-url", YOURS, "--decision-mode", "shadow")
    result = _run(monkeypatch, tmp_path, *argv, "--decision-key", SECRET, log=True)
    assert result.exit_code == 0, result.output
    assert openai.posts, "the stepper was never asked"
    assert SECRET not in _squeezed(result.output)
    _nowhere(SECRET, tmp_path, _home_in_tmp.parent)


@pytest.mark.parametrize("command", ["run", "drive"])
def test_help_names_the_flag_and_never_the_variables_value(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Listed as an option of its own, with its sentence and the variable it reads, and never
    the value the variable holds. Typer 0.16, the floor `lowest` installs, prints no metavar
    between the flag and its sentence, a later one `<str>`, and Click's own `TEXT`."""
    monkeypatch.setenv(ENV_KEY, SECRET)
    said = help_text([command, "--help"])
    flag = r"--decision-key (?:<str> |TEXT )?The key a decision server of your own wants"
    assert re.search(flag, said), said
    assert f"{ENV_KEY} does the same when the flag is absent" in said
    assert SECRET not in _squeezed(said)


# ── drive ───────────────────────────────────────────────────────────────────────────────


async def test_drive_sends_a_server_of_your_own_the_key_and_keeps_it_out_of_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _home_in_tmp: Path
) -> None:
    system_one = _system_one(monkeypatch)
    said: list[str] = []
    args = DriveArgs(
        robot="microduck:mock",
        llm="fake",
        decision_llm="local",
        decision_url=YOURS,
        decision_key=SECRET,
        runs_dir=str(tmp_path / "runs"),
    )
    await run_drive(args, say=said.append, stream=io.StringIO("quit\n"), keyboard=False)
    assert system_one.api_key == SECRET
    assert SECRET not in _squeezed(" ".join(said))
    _nowhere(SECRET, tmp_path, _home_in_tmp.parent)


def test_drive_refuses_a_key_typed_for_openais_own_api_before_anything_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", VENDOR)
    openai = _openai(monkeypatch)
    runs = tmp_path / "runs"
    result = runner.invoke(
        app,
        [
            *("--no-color", "drive", "--robot", "microduck:mock", "--llm", "fake"),
            *("--decision-llm", "openai", "--decision-key", SECRET, "--runs-dir", str(runs)),
        ],
        input="quit\n",
    )
    assert result.exit_code == 1, result.output
    said = plain_text(result.output)
    assert "https://api.openai.com is OpenAI's own API, which is sent OPENAI_API_KEY alone" in said
    assert SECRET not in _squeezed(result.output)
    assert openai.kwargs == {}
    assert not runs.exists() or not any(runs.iterdir())


# ── doctor and the page ─────────────────────────────────────────────────────────────────


MINE = "Qz7XvKw2Rj5Yp8Hn"
"""A key of your own for doctor to say is set, with no run of four characters a screen of doctor's
holds otherwise, so any piece of it shown would be found."""
YOUR_ROWS = {"kev", "openjev", "opendecision", "local"}
"""The rows a run with no `--decision-url` sends a key of your own to."""
KEY_WORDS = {"none", "needed", "unset", "OPENAI_API_KEY", "TYPESAFE_API_KEY"}
"""Every word the key column holds where no key is set: `none needed` and each vendor's variable
beside `unset`."""


def _key_cells(width: int) -> dict[str, list[str]]:
    """Each decision LLM's key cell, line by line, as `roboglot doctor` prints its table `width`
    columns wide, read off the rows between the table's head and its foot by the bar between
    columns, in either of the boxes Rich draws."""
    printed = runner.invoke(app, ["--no-color", "doctor"], env={"COLUMNS": str(width)})
    assert printed.exit_code == 0, printed.output
    lines = printed.output.splitlines()
    head = next(i for i, line in enumerate(lines) if re.search(r"[│|] decision llm +[│|]", line))
    cells: dict[str, list[str]] = {}
    name = ""
    for line in lines[head + 1 :]:
        parts = re.split(r"[│|]", line)
        if len(parts) != 7:
            if cells:
                break
            continue
        name = parts[1].strip() or name
        cells.setdefault(name, []).append(parts[3].strip())
    assert set(PRESETS) <= set(cells), printed.output
    return cells


def _cut_where_it_always_was(name: str, cell: list[str]) -> None:
    """Hold that every line of `cell` is whole words of the column's, or one cut short with an
    ellipsis, as the column cuts a cell too wide for it, and never a piece of a word folded onto
    the next line."""
    for word in " ".join(cell).split():
        whole = word in KEY_WORDS
        cut = word.endswith("…") and any(w.startswith(word[:-1]) for w in KEY_WORDS)
        assert whole or cut, f"{name}: {cell}"


def test_doctor_says_a_key_of_your_own_is_set_on_the_rows_it_goes_to_and_shows_none_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Said to be set, and where it came from, on the rows a run with no `--decision-url` would
    send it to, in the table and in `--json`: never beside a vendor's hosted API, whose own cell
    says whether its own key is set, and none of the key itself, not even the ends a vendor's key
    is shown by."""
    monkeypatch.setenv(ENV_KEY, MINE)
    shown = runner.invoke(app, ["--no-color", "doctor", "--json"])
    assert shown.exit_code == 0, shown.output
    rows = {row["name"]: row for row in json.loads(shown.stdout)["steppers"]}
    for name, row in rows.items():
        goes = sends_your_key(PRESETS[name]) if name in PRESETS else False
        assert (row["key"], row["key_from"]) == (("set", ENV_KEY) if goes else (None, None)), row
    assert {name for name, row in rows.items() if row["key_from"]} == YOUR_ROWS
    # wide enough that no cell is folded, so the words of one cell read in a row
    printed = runner.invoke(app, ["--no-color", "doctor"], env={"COLUMNS": "200"})
    assert printed.exit_code == 0, printed.output
    assert plain_text(printed.output).count(f"{ENV_KEY} set") == 4, printed.output
    for said in (shown.output, _squeezed(printed.output)):
        assert not any(MINE[i : i + 4] in said for i in range(len(MINE) - 3)), said
        assert "…" + MINE[-2:] not in said


def test_doctor_says_no_key_of_yours_is_set_at_an_address_with_no_host_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ROBOGLOT_DECISION_URL` moves the four rows a key of your own goes to, and at an address with
    no host Roboglot can read a run does not read the key, so no row says it is set."""
    monkeypatch.setenv("ROBOGLOT_DECISION_URL", UNREADABLE["brackets"])
    monkeypatch.setenv(ENV_KEY, MINE)
    shown = runner.invoke(app, ["--no-color", "doctor", "--json"])
    assert shown.exit_code == 0, shown.output
    rows = {row["name"]: row for row in json.loads(shown.stdout)["steppers"]}
    assert {rows[name]["url"] for name in YOUR_ROWS} == {UNREADABLE["brackets"]}, rows
    assert not any(row["key"] == "set" or row["key_from"] for row in rows.values()), rows
    printed = runner.invoke(app, ["--no-color", "doctor"], env={"COLUMNS": "200"})
    assert printed.exit_code == 0, printed.output
    assert f"{ENV_KEY} set" not in plain_text(printed.output), printed.output


@pytest.mark.parametrize("width", [60, 80])
def test_doctor_with_no_key_of_your_own_cuts_the_key_column_where_it_always_has(
    width: int,
) -> None:
    """With no key of your own, the key column is drawn as it was before there was one, at a
    width a terminal may have and at the eighty columns Rich draws for a file or a pipe: a word
    too wide for it is cut with an ellipsis, and none is folded across two lines. Held as a
    property of what each Rich release `lowest` and the lock install draws, not as its bytes."""
    for name, cell in _key_cells(width).items():
        _cut_where_it_always_was(name, cell)


@pytest.mark.parametrize("width", [60, 80])
def test_doctor_folds_the_cell_of_a_key_of_your_own_and_no_other(
    width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one cell that names the variable a key of your own came from folds, so the name a
    reader looks up is whole across its lines, and every other cell is cut where it always was."""
    monkeypatch.setenv(ENV_KEY, MINE)
    for name, cell in _key_cells(width).items():
        if name in YOUR_ROWS:
            assert "".join(cell).replace(" ", "") == f"{ENV_KEY}set", f"{name}: {cell}"
        else:
            _cut_where_it_always_was(name, cell)


def test_the_page_offers_the_key_on_the_rows_a_server_of_your_own_answers_for() -> None:
    """Setup shows a field for `ROBOGLOT_DECISION_KEY` beside a decision LLM reached over a
    network, and none beside the one in this process or a plugin."""
    assert {name for name, spec in PRESETS.items() if catalog.decision_server(spec)} == {
        name for name, spec in PRESETS.items() if spec.backend != IN_PROCESS
    }
    assert not catalog.decision_server(_plugin())
