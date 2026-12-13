"""What Roboglot asks of a decision LLM, and the three ways it can be absent.

One method. A decision LLM is handed the state Roboglot built and the questions Roboglot wrote,
and hands back answers; everything else -- which turns are a choice, what the state may
contain, how confident an answer must be before it moves a servo -- is `stepper.py`'s and
stays there whatever answers them.

One decision LLM may also be shown a camera frame beside the state, when a run asks for it
(`SeeingDecisionLLM`, `DecisionFrame`). Which one, and when, is `frames.py`'s question.

The errors are phrased like `providers/base.py`'s, deliberately: a reader who has met
`ProviderNotInstalled` should recognise its neighbour here without being told.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import SplitResult, urlsplit

TIMEOUT_S = 1.0
"""How long one turn may wait for an answer, whoever is answering.

A decision LLM that has not answered in a second is not worth waiting for: the point of it is
that it is quicker than the pilot LLM, and past this the turn is cheaper spent on the pilot LLM
directly. The turn escalates and the record says the call timed out.

Enforced at the seam, in `Stepper.advise`, rather than left to each backend. A vendor's client
has a timeout of its own with its own meaning -- TypeSafe's `RetryPolicy.timeout` is the budget
for the whole retry sequence and its client's own clock, ten seconds unless told otherwise, is on
each operation of a request -- an LLM in this process has none at all, and a plugin has
whatever its author thought of. One bound around `decide` is the only way the number quoted in
the docs is the number that holds.

A starting value, like the floors. It was chosen against Jev's published latency, and a
CPU-only server on your own machine may well need more; `--decision-mode shadow` is how you
find that out before it matters."""


def client_timeout(bound_s: float) -> float:
    """The clock a decision LLM's own client is given for a request that `bound_s` already bounds
    from outside: twice it.

    A second clock set to the same number as the first races it. The stepper's bound and an SDK's
    own timeout, both at `TIMEOUT_S`, come due within moments of each other, and the event loop
    runs the two in whichever turn it reaches them, so one request that ran out of its second was
    recorded at random as Roboglot's `no answer within 1.0 s` or as the SDK's own timeout type, both
    seen against the same slow server through OpenAI's SDK. A clock a whole budget later can only
    fire on a request the bound has already ended, so the bound is the one clock that decides a
    turn, and a turn that ran out is recorded one way. Doubling keeps the number derived from the
    budget rather than invented beside it, and keeps a clock there at all, of the same order, for
    a caller who calls `decide` with nothing around it."""
    return 2 * bound_s


def state_text(state: Mapping[str, str]) -> str:
    """The state as one JSON object in text, the way a decision LLM is shown it, and the one
    string every measurement of it is taken on.

    Its letters as letters (`ensure_ascii=False`). JSON's default writes every character outside
    ASCII as an escape, `ž` as `\\u017e`, which a JSON reader turns back into the letter and an
    LLM shown the text does not. OpenAI's `input` is plain text the API never decodes, so a goal
    in Slovenian reached `gpt-6-luna` as six-character escapes, and so did the dash in every `last`
    field, while the size the stepper recorded counted every escape as six characters too.
    Measured on this string, `state_chars` is the size of what OpenAI is sent, letter for letter,
    and the token estimate for every other row starts from the letters rather than the escapes."""
    return json.dumps(dict(state), ensure_ascii=False)


NO_KEY = "local"
"""What goes in the key field for a server that wants none, and for a keyed row reached at an
address that is not its vendor's. A word rather than nothing, because either SDK handed no key
goes and reads its own variable for one, and that is the hosted key this exists to keep at
home; and not the empty string, which TypeSafe's refuses. `local` is the word Kev's own example
uses. Here rather than in either client because both send it, for the same reason: a hosted key
sitting in somebody's `.env` never reaches a server on their own machine.

A server of your own that wants a key is sent the one `--decision-key` or
`ROBOGLOT_DECISION_KEY` gives in the word's place, and only there (`factory.sends_your_key`): never
a vendor's hosted API, where the vendor's own key goes, and never one of OpenAI's hosts."""


class DecisionError(RuntimeError):
    """A decision LLM that cannot be built or cannot be reached. Raised while the CLI is still
    parsing, never mid-run: a turn that fails is a gate on the record, not an exception."""


class DecisionNotInstalled(DecisionError):
    def __init__(self, name: str, extra: str) -> None:
        super().__init__(
            f"--decision-llm {name} needs the optional extra roboglot[{extra}] — "
            f'run: uvx --from "roboglot[{extra}]" roboglot ...  '
            f'or: uv pip install "roboglot[{extra}]"'
        )


class DecisionMissingKey(DecisionError):
    def __init__(self, name: str, env_var: str) -> None:
        super().__init__(
            f"--decision-llm {name} needs {env_var} (set it in .env or the environment)"
        )


def clean_key(key: str | None, source: str) -> str | None:
    """A key of your own as it goes in place of `NO_KEY`, or None for none, which leaves the word
    to go as it always has.

    The whitespace around it taken off, because a key read out of a file with `$(cat ...)` ends in
    a newline, and blank is none. Refused where what is left is not one word of printable ASCII,
    which is all a bearer token can be: TypeSafe's client refuses such a key with an error of its
    own, which would reach a person as a traceback, and an HTTP library that refuses the header
    may quote it. `source` names where it came from, the flag or the variable, and the sentence
    never quotes the key."""
    cleaned = (key or "").strip()
    if not cleaned:
        return None
    if not (cleaned.isascii() and cleaned.isprintable()) or " " in cleaned:
        raise DecisionError(
            f"{source} holds a character a key cannot carry in an Authorization header: give it "
            "as one word of printable ASCII, with no space in it"
        )
    return cleaned


TYPESAFE_HOSTS = frozenset({"api.typesafe.ai"})
"""TypeSafe's hosted API, which `jev` with no address is sent `TYPESAFE_API_KEY` at: the host of the
SDK's own `DEFAULT_BASE_URL`, `https://api.typesafe.ai`, the one address it names to send anything
to (typesafe-sdk 0.7.0 and 0.7.6, `typesafe_sdk/constants.py`, read 2026-12-13). Its other mentions
of the name are links to TypeSafe's site and docs in its docstrings. Matched whole, in lower case
and without a trailing dot, as `OPENAI_HOSTS` is (`vendor_host`), and held to the SDK's own default
by `tests/test_systemone_wire.py` wherever the SDK is installed."""


def vendor_host(host: str) -> str | None:
    """Whose hosted API `host` is, of the two a key of your own never goes to, in the words a
    refusal names it with, or None for a host that is neither.

    `host` is what a parser made of an address: `urlsplit` before a client is built, and the
    client's own once it is (`host_reached`). Compared whole and in lower case, with the dot taken
    off the end that names the same host to a resolver."""
    from roboglot.agent.providers.openai_headers import OPENAI_HOSTS

    name = host.lower().rstrip(".")
    if name in OPENAI_HOSTS:
        return "one of OpenAI's own hosts"
    if name in TYPESAFE_HOSTS:
        return "TypeSafe's hosted API"
    return None


def beyond_ascii(url: str) -> str | None:
    """The first character outside ASCII in the host `url` is written with, as `U+3002`, or None
    for a host in ASCII alone, or none at all.

    Such a host is not the one an HTTP client reaches. httpx2 puts it through IDNA before it
    connects, which reads U+3002, U+FF0E and U+FF61 as full stops, so OpenAI's host spelled with
    any of them in place of its dots is `api.openai.com` to it and another string to `urlsplit`.
    Every check of a host here reads the string, so a key of yours goes to no host written beyond
    ASCII (`refuses_your_key`), and the ASCII spelling of a name in another script, its `xn--`
    form, is the same host to both.

    `urlsplit` refuses an authority that NFKC would turn into another, which only one with a
    character beyond ASCII in it can be, and the whole address is searched then."""
    try:
        host = urlsplit(url.strip()).hostname or ""
    except ValueError:
        host = url
    for character in host:
        if not character.isascii():
            return f"U+{ord(character):04X}"
    return None


def _an_ipv6_address(host: str) -> bool:
    """Whether `host`, as `urlsplit` takes it out of an address's brackets, is an IPv6 address, a
    zone id after its `%` included: the one host a percent sign belongs in."""
    try:
        return ipaddress.ip_address(host).version == 6
    except ValueError:
        return False


def refuses_your_key(url: str) -> str | None:
    """Why a key of your own may not go to `url` as written, as the end of the sentence that
    refuses it, or None where it may: a host written beyond ASCII (`beyond_ascii`), one of OpenAI's
    hosts by any scheme or port (`openai_headers.names_an_openai_host`), or TypeSafe's
    (`TYPESAFE_HOSTS`); an address whose host or port `urlsplit` cannot read, or in which it finds
    no host at all; and a host name written with a percent sign.

    An address whose host or port `urlsplit` cannot read, or in which it finds none, leaves no host
    for any check here to hold a key to, so a key of yours is refused there, in a sentence that
    names the address and never the SDK, and the variable is not read: a System One row there is
    built as it is with no key, and its turns fail to the pilot LLM as they always have. A percent
    sign in a host is a character written as its code, which httpx2 keeps as written:
    `api%2eopenai%2ecom` is another name to every check here and to the client, and a proxy on the
    way that decodes it reads OpenAI's. The one host a percent sign belongs in is an IPv6 address
    with a zone id, `[fe80::1%25eth0]`, a server on this machine's own link, and that is let
    through.

    A blank `url` is no address at all, and is refused nothing here: a row with none is its
    vendor's hosted API, or `local`, which is not built without one, each in a sentence of its own.

    Read before any client exists, by `factory.sends_your_key` and by each client again for whoever
    builds one directly. Each client then reads the host back from the client it built, as its HTTP
    client parsed it (`vendor_host`), before it sends anything."""
    from roboglot.agent.providers.openai_headers import names_an_openai_host
    from roboglot.command import readable_url, redacted_url

    written = url.strip()
    if not written:
        return None
    shown = redacted_url(url) if readable_url(url) else "that address"
    character = beyond_ascii(url)
    if character is not None:
        dot = character if character in ("U+3002", "U+FF0E", "U+FF61") else "U+3002"
        return (
            f"the host in {shown} is not plain ASCII ({character} is in it), which an HTTP client "
            f"rewrites before it connects, {dot} into a full stop among others, so the key could "
            "reach a host other than the one written: write the host in ASCII, a name in another "
            "script in its xn-- form, or drop --decision-key"
        )
    parts: SplitResult | None
    try:
        parts = urlsplit(written)
        host = parts.hostname
    except ValueError:
        parts, host = None, None
    if names_an_openai_host(url):
        whose: str | None = "one of OpenAI's own hosts"
    else:
        whose = vendor_host(host) if host is not None else None
    if whose is not None:
        return (
            f"{shown} is {whose}, which is sent no key of yours: drop --decision-key, or give "
            "--decision-url the address of your own server"
        )
    form = "give it as https://host or http://host:port, or drop --decision-key"
    if parts is None or not (parts.scheme and parts.netloc):
        return f"the address given is not one an HTTP client can read: {form}"
    try:
        _ = parts.port  # read for the ValueError a port out of range or not a number raises
    except ValueError:
        return f"{shown} has a port that is not a number from 0 to 65535: {form}"
    if not host:
        return f"{shown} has no host: {form}"
    if "%" in host and not _an_ipv6_address(host):
        return (
            f"the host in {shown} is written with a percent sign, which a proxy on the way may "
            "decode into another host: write the host without one, or drop --decision-key"
        )
    return None


def host_reached(url: Any) -> str | None:
    """The host an HTTP client's own URL object reaches, as that client parsed it: its `raw_host`,
    the ASCII spelling a connection is made to in httpx and httpx2 alike, or the host of its text
    for one that has none, a stand-in's string among them. None for one with no host at all."""
    raw = getattr(url, "raw_host", None)
    if isinstance(raw, bytes):
        return raw.decode("ascii", errors="replace").lower() or None
    try:
        return urlsplit(str(url)).hostname
    except ValueError:
        return None


class UnreadableReply(ValueError):
    """A reply a backend could not read, said in Roboglot's own words, which the record keeps.

    A turn that fails is recorded by its exception's type and HTTP status and never by its
    message, because a message is the other side's text and a reply can quote the request it
    turned down (`stepper._failure`). That rule would also swallow the sentences Roboglot writes
    itself about the shape of a reply, which quote nothing: a page that was not JSON and a JSON
    object with no list of answers in it would both read as a bare `ValueError`, and a reader could
    not tell which of the two a server had sent. Raised with such a sentence, this is recorded with
    it. So the sentence has to describe the reply by its shape, the type of what came back, and
    never by what it said, because whatever is written here reaches the transcript.

    A `ValueError`, so whatever caught a reply-shape `ValueError` before still catches this. Not a
    `DecisionError`, which is raised while the CLI is still parsing: this is raised mid-run and is
    a turn on the record rather than a sentence before the robot connects."""


class Busy(Exception):
    """A decision LLM in this process still at work an earlier turn started, which the record
    keeps in Roboglot's own words.

    The turn's bound cancels the wait for a load or a forward pass, never the work itself, which
    goes on in its thread. A turn that started another behind it would only add a thread that
    waits where no cancel reaches, so a turn asked while one runs is refused at once, says which
    of the two was still running, and goes to the pilot as any failed turn does."""


LOAD_STILL_RUNNING = "the load of the decision LLM's weights was still running"
"""What a turn asked while the load an earlier turn started is still running says."""

PASS_STILL_RUNNING = "a forward pass an earlier turn started was still running"
"""What a turn asked while a forward pass an earlier turn started is still running says."""


@runtime_checkable
class DecisionLLM(Protocol):
    """One decision LLM, however it is reached.

    `decide` is handed a flat mapping of short English strings -- the named state Roboglot built
    for this turn -- and a mapping of question name to a plain dict in the System One shape:
    `{"type": "choice" | "noul" | "score", "instructions": ..., "criteria": ...}`. Plain dicts
    rather than an SDK's own classes, so the same four questions go to a hosted API, a server
    on this machine and an LLM in this process without being rebuilt for each. A backend whose
    wire format is another shape translates them itself, both ways, and hands back answers in
    this one (`decisions_api.py`), so the stepper never learns which it was talking to.

    What comes back may be anything `stepper._answer` can read: an object carrying `answers`, or
    a mapping with an `"answers"` key, whose members carry `choice` and `confidence` (and
    optionally `probabilities`), or a bare `noul`, as attributes or as keys. A `choice` is the
    label as a string, and a `confidence` or a `noul` a number from 0 to 1, never a word or a
    flag: anything else, in `next_verb`, `done` or `need_human`, is an answer the stepper cannot
    read, and it hands the turn to the pilot LLM on `unreadable` (`stepper._probability`). A `usage`
    with `input_tokens` is used where it is there and estimated where it is not, so a backend
    that counts nothing costs the run an estimate rather than an error.

    It may also carry `refused` beside `answers`, the same way: a list of the names of the
    questions it declined to answer rather than answered, each of which then answers nothing.
    Any name there hands the turn to the pilot LLM on the gate `refused`, and is never read as a
    low probability or as a question that merely went missing (`stepper._refused`).

    Raising is allowed and is not fatal: `Stepper.advise` catches every `Exception`, records the
    turn as `gate: error` and hands it to the pilot LLM. A decision LLM may never end a run. The
    record keeps the exception's type, and its HTTP status where it carries one, and never its
    message, which can quote what the server sent back, but for an `UnreadableReply`'s, which
    says what shape a reply had in the backend's own words and is kept. An interrupt is not an
    `Exception`, and a second Ctrl-C or a team's cancel while a request is out ends the run as it
    would anywhere else, with that turn on the record as `interrupted`.
    """

    name: str
    """The preset that built it. What `--decision-llm` took and what the record says."""
    llm_id: str
    """The id it answers as, for the record. Empty where the backend names none."""
    url: str | None
    """Where it was reached, for the record, or `None` where its SDK owns the address (`jev`
    at its default) and for one that runs in this process. Written through
    `command.redacted_url`, never raw."""

    async def decide(
        self, state: Mapping[str, str], questions: Mapping[str, Mapping[str, Any]]
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class DecisionFrame:
    """One camera frame as a decision LLM is shown it: the bytes that go, and what the record
    says about them.

    Made by `frames.encode` from the primary camera's picture, and handed to
    `SeeingDecisionLLM.decide` beside the state and never inside it. The bytes go two places,
    the API and one file beside the transcript, and the record keeps everything else about them
    (`record`): their size and their hash, never the bytes themselves."""

    camera: str
    """Which of the body's cameras took it, by the body's own name for it."""
    media_type: str
    """What the bytes are, `image/jpeg`, which is how the data URL names them."""
    data: bytes
    width: int
    height: int
    detail: str
    """How closely the API is asked to look: `low`, `high`, `auto` or `original`, by OpenAI's
    reference for an image part."""

    @property
    def sha256(self) -> str:
        """The hash of the bytes, so the file kept beside the transcript can be checked against
        the record of the turn that sent it. Worked out from the bytes on every read rather than
        stored beside them, so a frame cannot carry a hash of some other picture."""
        return hashlib.sha256(self.data).hexdigest()

    def data_url(self) -> str:
        """The bytes as an inline data URL, the one form OpenAI's API takes an image in: a link
        or a file id is refused there."""
        return f"data:{self.media_type};base64,{base64.b64encode(self.data).decode('ascii')}"

    def record(self) -> dict[str, Any]:
        """What the record keeps of it: every field but the bytes, and how many there were."""
        return {
            "camera": self.camera,
            "media_type": self.media_type,
            "width": self.width,
            "height": self.height,
            "bytes": len(self.data),
            "detail": self.detail,
            "sha256": self.sha256,
        }


@runtime_checkable
class SeeingDecisionLLM(DecisionLLM, Protocol):
    """A decision LLM that may be shown a camera frame beside the state.

    The same protocol with two things added: `frames`, whether it was built to be shown any, and
    a `decide` that takes them, keyword only, after the state and the questions. Every other row
    and every plugin keeps the two-argument `decide` and is never handed the keyword. Whether a
    frame goes at all is `frames.may_send_frames`'s answer, which is true of Roboglot's own client
    for OpenAI's Decisions API alone, built with `frames` true, at OpenAI's own address.

    `timeout_s`, where it is given, bounds the whole request, as `DecisionsAPILLM.decide` says.
    The stepper passes none, because its own bound around `decide` is the one clock that ends its
    turn (`TIMEOUT_S`)."""

    frames: bool
    """Whether it was built to be shown frames. A frame handed to one built without is refused
    before anything is sent."""

    async def decide(
        self,
        state: Mapping[str, str],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        frames: Sequence[DecisionFrame] = (),
        timeout_s: float | None = None,
    ) -> Any: ...
