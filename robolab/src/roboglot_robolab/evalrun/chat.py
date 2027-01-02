"""One episode's pilot whose LLM answers by a Chat Completions API: the loop that Claude Code is for
Claude.

    python -m roboglot_robolab.evalrun.chat --session-id ID --folder DIR --llm NAME --effort high
        --system-prompt TEXT --mcp-config robot.json --api URL ... -- INSTRUCTION

It is started as `claude -p` is (`pilot.Recipe`) and says what it does in the same events
(`stream.py`), so the runner, the ledger and all that reads them know one kind of session.

**The loop.** It starts the robot's server, gives the LLM the four tools of `pilot.OFFERED`, asks,
plays the calls of the answer one after another in the LLM's order, hands back what each said, and
asks again. An answer without a call is the pilot's last word. Once the robot's server says that the
episode is over (`stream.says_over`), nothing the pilot could say would count any more, so it is not
asked. Nothing else is decided here: no call is left out or made up, what is wrong with one is told
to the LLM and not mended, and nothing in it is changed but the unit of its pixels, where the LLM
points in thousandths (`pointing.py`). Each answer is paid for, so a session gets no more than
`--most-answers` of them, over all its processes.

**What the LLM is given to read.** The words that the robot's server has for every pilot, without
what this one has not got (`NOT_HERE`), then our prompt, so that ours are the later ones where the
two differ, and last what `--points-in` has it count a pixel in. Then the task's instruction, and
after that its own answers and what the tools said. Each picture stands under the caption that the
server gave it, and `--pictures-in` says where: in the `answers` of the tools, or in a `message` of
a user's after them, for a service that takes none in a tool's answer. Nemotron's template drops
what the LLM thought before the last message of a user, so with that one it loses its thinking at
every look, and with the pictures in the answers it keeps all of it. Once a request would hold more
than `--pictures`, the oldest go, down to half of that at once: a service reads from its cache up to
the first thing that changed. One that takes fewer says so in its refusal, and is asked again with
as many as it takes. With `--picture-quality` each is saved again as JPEG of that quality, in the
size that it has, since a service that is busy may turn a request down for its bytes.

It may do so above all where it has to read them all anew: after the oldest went, or once its cache
has let them go. So after `FULL_TRIES` such refusals of one request every other try has no pictures
but those of the last look, and where the service answers one of these, the LLM goes on without the
older ones. Where that look was a close-up alone, the last one at the whole stays too: the robot
does not show that again before something has moved.

**What is asked for again.** Whatever a service that is busy or gone gave no answer to, for as long
as `--wait` says. The robot's server, the pilot's verdict in it and its last look stay as they are
meanwhile, and the runner is told of every wait (`system/api_retry`). A service that has answered
before (`--served`) is asked again too where it knows the key, the account or the LLM no more: an
answer ago they were right. A request that nothing comes of in its time (`CONNECT_S`, `ANSWER_S`)
goes out again at once where it is the first time, and then has more time.

An answer that was cut off at `--longest-answer` is asked for again after a word to the LLM that it
was (`THINK_LESS`), and without one an answer that has no word and no call in it, or whose words
have a call among them that the service did not read as one: none of these is anybody's last word.
The third such in a row ends the session.

**Going on after a break.** Every line of the conversation is in `DIR/conversation.jsonl` before the
next thing happens, so `--resume ID` goes on from all of it in a new process. A call that nobody
heard the answer of is told as that.

The key comes in the environment, under the name that `pilot.BILLINGS` has for it. It goes to the
address of `--api` and nowhere else: a redirect is not followed, the robot's server is not given it,
and it is in no event, no file and on no command line.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import email.utils
import http.client
import io
import itertools
import json
import os
import re
import ssl
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, NoReturn

import anyio
import anyio.to_thread
from PIL import Image

from .llms import KNOWN, PLACES
from .pilot import (
    BILLINGS,
    EFFORTS,
    NO_KEY,
    OFFERED,
    SERVER,
    SERVER_START_MS,
    SIGN_IN_NAMES,
    TOOL_CALL_MS,
    is_key,
)
from .pointing import UNITS, Pointing
from .stream import HEARD_OVER, PICTURE_FORMATS, is_ours, says_over

KEY = SIGN_IN_NAMES[list(BILLINGS).index("nebius")]
"""The variable that holds the key, and the name by which the opening event says where it was."""

CONNECT_S = 20.0
"""How long it may take to connect to the service. Two of the 828 requests of 30 December 2026 hung
as they did that, for all of the ten minutes that an answer had then, and each was answered within
6 seconds as it was sent once more."""
ANSWER_S = (240.0, 480.0, 600.0)
"""And how long the service for an answer, by how often it has let the same request hang before.
None of 2,525 answers of Kimi's took more than 41 seconds, and none of 883 of Nemotron's more than
136, those among them that were cut off at the most tokens there may be (29 to 31 December 2026).
The runner takes a session that has said nothing for 900 seconds for one that lost its
connection."""
RETRIES_S = (1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0)
"""How long to wait before each new try where the service is busy or gone. After the last of them it
is asked every so often as that one says, until `--wait` is over, and then the session ends. On 29
December 2026 Nebius turned one request of Kimi's down for 44 minutes on end. A session that ended
meanwhile had a new robot's server when it went on, which had no verdict and had shown nothing: in 9
of 9 such cases it refused the pilot's next call."""
WRONG_TRIES, WRONG_S = 2, 600.0
"""How often a request goes out again that the service will not have, and that it did not find too
long or too full of pictures: the same words will hardly be right later. And for so long, seconds,
where it has answered before: one that cannot load a picture for a while says so of each that it is
sent. An episode waits meanwhile, and is lost with its session."""
FULL_TRIES = 5
"""After so many refusals of one request by a service that is full, every other try is without the
pictures from before the last look at the whole. On 29 December 2026 Nebius turned Kimi's request
with 48 pictures down 15 times in ten minutes, and when it was asked beside that, it took the same
one with the last two at once. They are gone for good only once it has taken one without them: of
ten requests that lost theirs before that, seven were turned down without them too."""
CLOSE_UP = "camera close_up:"
"""The caption of a picture that shows a part of another one, as the robot's server writes it."""
LONGEST_WAIT_S = 600.0
"""The most that a service may ask for between two tries."""
WAITED_OUT = ("rate_limit", "overloaded", "server_error", "unknown")
"""The errors that are asked again after also where the service has not answered yet, in the words
of Claude Code's `error` field. `unknown` is here a connection that brought no answer."""
STATUS = {
    **dict.fromkeys((301, 302, 303, 307, 308), "model_not_found"),
    401: "authentication_failed",
    402: "billing_error",
    403: "authentication_failed",
    404: "model_not_found",
    408: "server_error",
    429: "rate_limit",
    503: "overloaded",
    529: "overloaded",
}
"""What an HTTP status is in those words, a redirect among them: the service is not at `--api`. Any
other from 500 on is `server_error`, and what is left is a request that the service will not have,
however often it is sent."""
HERE = ("127.0.0.1", "::1", "localhost")
"""This computer's own names. No proxy is asked the way to them, whatever the environment says."""

CUT_SHORT = ("length", "repetition")
"""How `finish_reason` names an answer that the LLM did not bring to its end: it had the most tokens
there may be, or said the same over and over (vLLM's word)."""
BROKEN_OFF = ("abort", "error")
"""And one that the service itself broke off (vLLM's words)."""
WRITTEN = ("<tool_call>", "<function=", "<|open|>")
"""How a call begins as Nemotron writes it, by its chat template, and as Kimi does. The service
makes the answer's calls of these, and leaves in its text what it cannot read as one."""
WRITTEN_OUT = re.compile("|".join(map(re.escape, WRITTEN)), re.IGNORECASE)
ASSESS = "robot_assess_task"
"""The tool that repeats what the LLM wrote, its spots among it, and tells none of its own."""
NOT_HERE = tuple(
    re.compile(words.replace(" ", r"\s+"), re.DOTALL)
    for words in (
        # in what the server says of itself
        r"Call robot_list_verbs first: .+? nothing else\. ",
        r", and loading a \.glot .+? new verdict",
        r"Prefer composite verbs .+? velocities\. ",
        r"Load a \.glot file .+? your instructions\. ",
        # and in what it says of a verdict
        r" in its robot_list row",
        r", and only the verbs robot_list_verbs .+? run",
        r", and read `could` .+? needs",
        r"Ask the person .+? answer again\. ",
        r" Fill in `needs` .+? names the need\.",
    )
)
"""What Roboglot's server tells every client, and what is not so for this pilot: that there are more
tools (`pilot.KEPT_BACK`), task files, other verbs and other robots, and somebody to ask. It is left
out of what the LLM reads. Of 99 practice flights of Kimi's 93 began with thoughts on
`robot_list_verbs`, which they were told to call first, and it was sent as a verb twice (29 to 31
December 2026)."""
NOT_ASKED = ("limits_consulted", "estimates", "needs")
"""And the fields of a verdict that are there for those. In the same flights 69 of 129 verdicts had
`needs` filled in, though our prompt says to leave it out, and 20 were turned down, each for the
form of its `estimates`, which nobody had told the LLM. Nothing moves until it has given another."""
POOR_IN_A_ROW = 3
"""The answer that ends the session, where none before it in a row was whole either."""

CUT_OFF = (
    "Nobody heard what came of this call: the session broke off while it ran. It may have been "
    "played in part, in full or not at all. Look before you go on."
)
"""What a call is answered with whose answer was lost with the process that made it."""

GONE = "[{} of an earlier look, taken out to make room for later ones.]"

THINK_LESS = (
    "Your last answer was cut off: it thought for too long without coming to a call, so none of it "
    "counts and the robot has not moved. Think in a few sentences at most now, choose one thing "
    "that you have not tried yet, and send its call."
)
"""What the LLM is told after an answer that was cut off. Asked the same once more it thinks in the
same circle. On 29 December 2026 Nemotron 3.5 Super VL lost four practice flights with three such
answers in a row, and with a good part of the time left. Asked again there, as it was before, 14 of
26 answers were cut off once more, and none of 34 with these words after it. Without "choose one
thing that you have not tried yet" it was 5 of 23."""


class Trouble(Exception):
    """The service gave no answer. `error` is Claude Code's word for the kind of it."""

    def __init__(
        self,
        error: str,
        words: str,
        status: int | None = None,
        after_s: float = 0.0,
        *,
        hung: bool = False,
    ) -> None:
        super().__init__(words)
        self.error, self.words, self.status, self.after_s = error, words, status, after_s
        self.hung = hung
        """Whether it is that nothing came in the time there is for it."""
        self.took_s = 0.0
        """How long the request took that came to this. It is no time of the LLM's."""


class ServerGone(Exception):
    """The robot's server answers no more."""


@dataclass
class Tries:
    """What has come of one request until now, and whether it goes out again."""

    most_s: float
    """For how long it does."""
    served: bool
    """Whether the service has answered before."""
    count: int = 0
    waits: int = 0
    hung: int = 0
    """How often nothing came of it in its time."""
    full: int = 0
    """How often the service said that it is full."""
    wrong: int = 0
    since: float = field(default_factory=time.monotonic)

    @property
    def light(self) -> bool:
        """Whether it goes out with the pictures of the last look alone."""
        return self.full >= FULL_TRIES and (self.full - FULL_TRIES) % 2 == 0

    def wait_s(self, e: Trouble) -> float | None:
        """How long to wait before it goes out again after this, or None where it does not."""
        self.count += 1
        self.hung += e.hung
        # at 503 it may be gone instead, and then no request is too large for it
        self.full += e.error == "overloaded" and e.status != 503
        if e.hung and self.hung == 1:
            return 0.0  # one alone says nothing of the service
        if e.error == "invalid_request":
            self.wrong += 1
            soon = self.served and time.monotonic() - self.since < WRONG_S
            if self.wrong > WRONG_TRIES and not soon:
                return None
        elif e.error not in WAITED_OUT and not self.served:
            return None
        if self.waits >= len(RETRIES_S) and time.monotonic() - self.since >= self.most_s:
            return None
        wait_s = RETRIES_S[min(self.waits, len(RETRIES_S) - 1)]
        self.waits += 1
        return max(wait_s, e.after_s)


# ── the service ───────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Call:
    """One tool that the LLM asked for."""

    id: str
    name: str
    asked: dict[str, Any]
    wrong: str = ""
    """Why nothing can be called by it, for the LLM to read."""
    said: str = ""
    """What stood in place of its arguments, where that was no JSON object."""


@dataclass(frozen=True)
class Answer:
    id: str
    llm: str
    text: str
    thought: str
    calls: tuple[Call, ...]
    ended: str
    """The API's `finish_reason`."""
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def poor(self) -> str:
        """What keeps this from being an answer, or nothing."""
        if self.ended in (*CUT_SHORT, *BROKEN_OFF):
            return "cut off"
        if self.calls or self.ended == "content_filter":
            return ""
        if WRITTEN_OUT.search(self.text):
            return "garbled"
        return "" if self.text else "empty"


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Whoever follows a redirect hands the key to whatever it names."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


@contextlib.contextmanager
def _soon(connection: http.client.HTTPConnection) -> Iterator[None]:
    """Gives connecting a time of its own. After it the answer's holds, which the connection was
    made with."""
    answer_s, connection.timeout = connection.timeout, CONNECT_S
    try:
        yield
    finally:
        connection.timeout = answer_s
    connection.sock.settimeout(answer_s)


class _Plain(http.client.HTTPConnection):
    def connect(self) -> None:
        with _soon(self):
            super().connect()


class _Sealed(http.client.HTTPSConnection):
    """It agrees on its keys within that time too."""

    def connect(self) -> None:
        with _soon(self):
            super().connect()


class _Http(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_Plain, req)


class _Https(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_Sealed, req)  # which checks the certificate, unless told otherwise


def _answer_s(hung: int) -> float:
    """How long the answer to a request may take that has hung so often before."""
    return ANSWER_S[min(hung, len(ANSWER_S) - 1)]


class Service:
    """The LLM's side. Each request holds the whole conversation, and there is one at a time."""

    def __init__(self, api: str, key: str, always: Mapping[str, Any]) -> None:
        """`always` is what every request has besides its messages."""
        self._url = f"{api.rstrip('/')}/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "evalrun",  # urllib's own name for itself is turned away by some
        }
        self._always = dict(always)
        near = urllib.parse.urlsplit(api).hostname in HERE
        self._opener = urllib.request.build_opener(
            _NoRedirects, _Http, _Https, *([urllib.request.ProxyHandler({})] if near else [])
        )

    def ask(self, messages: Sequence[Mapping[str, Any]], *, hung: int = 0) -> dict[str, Any]:
        """The body of the service's answer, or `Trouble`. `hung` is how often the same request has
        come to nothing in its time."""
        body = json.dumps({**self._always, "messages": messages}).encode("ascii")
        request = urllib.request.Request(self._url, data=body, headers=self._headers, method="POST")
        try:
            with self._opener.open(request, timeout=_answer_s(hung)) as response:
                said = response.read()
        except urllib.error.HTTPError as e:
            raise _refused(e) from None
        except (OSError, http.client.HTTPException) as e:
            why = getattr(e, "reason", e)
            if isinstance(why, ssl.SSLCertVerificationError):
                # nothing that passes by itself, and no key goes to somebody who is not known
                raise Trouble("authentication_failed", f"HTTPS: {_words_of(e)}") from None
            # an address that is wrong and a service that is gone look the same from here
            late = isinstance(why, TimeoutError)
            raise Trouble("unknown", f"connection error: {_words_of(e)}", hung=late) from None
        try:
            answer = json.loads(said)
        except (ValueError, RecursionError):
            raise Trouble(
                "server_error", "the service answered something that is no JSON"
            ) from None
        if not isinstance(answer, dict) or not _a_list(answer.get("choices")):
            told = _told_in(answer) or "the service answered with no choice in it"
            status = _status_in(answer)
            raise Trouble(_kind_of(status or 500), told, status)
        return answer


async def in_its_time(
    service: Service, messages: Sequence[Mapping[str, Any]], hung: int
) -> dict[str, Any]:
    """What the service answers to one request, or `Trouble`. A socket's own time is for each of its
    reads and not for all of them, and the look-up of a name has none, so there is an end to the
    whole here too."""
    most_s = _answer_s(hung) + 3 * CONNECT_S
    with anyio.move_on_after(most_s):
        ask = partial(service.ask, messages, hung=hung)
        return await anyio.to_thread.run_sync(ask, abandon_on_cancel=True)
    raise Trouble("unknown", f"connection error: no whole answer in {most_s:g} s", hung=True)


def _words_of(e: BaseException) -> str:
    return str(e) or type(e).__name__


def _refused(e: urllib.error.HTTPError) -> Trouble:
    kind = _kind_of(e.code)
    if e.code < 400:
        where = f"it leads to {e.headers.get('Location')}, and no redirect is followed"
        return Trouble(kind, f"HTTP {e.code}: {where}", e.code)
    said = ""
    with contextlib.suppress(OSError, http.client.HTTPException):
        said = e.read(100_000).decode("utf-8", "replace")
    with contextlib.suppress(ValueError, RecursionError):
        body = json.loads(said)
        said = _told_in(body) or said
        if e.code == 429 and _code_in(body) == "slow_down":
            kind = "overloaded"  # by the service's own word it is full, and no limit was met
    words = f"HTTP {e.code}: {' '.join(said.split()) or e.reason}"
    return Trouble(kind, words, e.code, _asked_to_wait(e.headers.get("Retry-After")))


def _kind_of(status: int) -> str:
    return STATUS.get(status) or ("server_error" if status >= 500 else "invalid_request")


def _code_in(body: Any) -> str:
    said = body.get("error") if isinstance(body, dict) else None
    return str(said.get("code") if isinstance(said, dict) else "")


def _status_in(body: Any) -> int | None:
    """The status that an error has in its own words, where it came with a 200. The service writes
    it as a string of digits, or has a word there."""
    code = _code_in(body)
    return int(code) if re.fullmatch(r"[45]\d\d", code, re.ASCII) else None


def _a_list(said: Any) -> list[Any]:
    return said if isinstance(said, list) else []


def _told_in(body: Any) -> str:
    """The words of an error, wherever a service of this kind puts them."""
    while isinstance(body, dict):
        named = (body[name] for name in ("error", "message", "detail", "msg") if body.get(name))
        body = next(named, "")
    if isinstance(body, list):
        return "; ".join(filter(None, map(_told_in, body)))
    return str(body or "")


def _asked_to_wait(said: str | None) -> float:
    """`Retry-After`, which is a number of seconds or a date."""
    if not said:
        return 0.0
    with contextlib.suppress(ValueError):
        return min(max(0.0, float(said)), LONGEST_WAIT_S)
    with contextlib.suppress(ValueError, TypeError):
        until = email.utils.parsedate_to_datetime(said).timestamp()
        return min(max(0.0, until - time.time()), LONGEST_WAIT_S)
    return 0.0


def answer_of(body: Mapping[str, Any], number: int, taken: set[str]) -> Answer:
    """The first choice of a service's answer. `number` is the answer's own in its session, and
    `taken` are the calls' names that the conversation has already. Both keep apart what a service
    names alike or not at all: the record counts answers and calls by their names."""
    choice = body["choices"][0]
    choice = choice if isinstance(choice, dict) else {}
    message = choice.get("message")
    message = message if isinstance(message, dict) else {}
    calls = []
    free = (f"call-{number}-{n}" for n in itertools.count(1))
    for asked in _a_list(message.get("tool_calls")):
        asked = asked if isinstance(asked, dict) else {}
        said = asked.get("function")
        said = said if isinstance(said, dict) else {}
        name = str(asked.get("id") or "")
        while not name or name in taken:
            name = next(free)
        taken.add(name)
        calls.append(_call_of(name, str(said.get("name") or ""), said.get("arguments")))
    named = body.get("id")
    return Answer(
        id=f"answer-{number}-{named}" if named else f"answer-{number}",
        llm=str(body.get("model") or ""),
        text=_text_in(message.get("content")).strip(),
        thought=_text_in(message.get("reasoning_content") or message.get("reasoning")).strip(),
        calls=tuple(calls),
        ended=str(choice.get("finish_reason") or ""),
        usage=_usage_of(body.get("usage")),
    )


def _call_of(id: str, name: str, said: Any) -> Call:
    if isinstance(said, dict):
        return Call(id, name, said)
    try:
        asked = json.loads(said, parse_constant=_no_number) if said else {}
        json.dumps(asked, allow_nan=False)  # it goes back as JSON, and 1e999 is read as infinity
    except (ValueError, TypeError, RecursionError) as e:
        why = f"Nothing was called: the arguments are no JSON ({_words_of(e)})."
        return Call(id, name, {}, why, str(said))
    if not isinstance(asked, dict):
        why = "Nothing was called: the arguments have to be one JSON object."
        return Call(id, name, {}, why, str(said))
    return Call(id, name, asked)


def _no_number(said: str) -> NoReturn:
    raise ValueError(f"{said} is no number of JSON's")


def _text_in(said: Any) -> str:
    """What a field holds that is a string, or a list of parts with a text each."""
    if isinstance(said, list):
        return "".join(str(part.get("text") or "") for part in said if isinstance(part, dict))
    return said if isinstance(said, str) else ""


def _usage_of(said: Any) -> dict[str, int]:
    """The API's counts as the Messages API tells them, where what came from the cache is not in
    what was read besides. The thinking is a part of what was written."""

    def count(of: Any, name: str) -> int:
        value = of.get(name) if isinstance(of, dict) else None
        return int(value) if isinstance(value, int | float) else 0

    read = count(said, "prompt_tokens")
    details = said.get("prompt_tokens_details") if isinstance(said, dict) else None
    cached = min(count(details, "cached_tokens"), read)
    return {
        "input_tokens": read - cached,
        "output_tokens": count(said, "completion_tokens"),
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": 0,
    }


# ── the conversation ──────────────────────────────────────────────────────────────────────────


class Conversation:
    """All that was said, in its order, and in a file from which a later process goes on.

    A line is what somebody was told (`said`), an `answer` of the LLM's, the `result` of one of its
    calls, that the service takes `fewer` pictures than we meant to send, or how many of the oldest
    are `gone`."""

    def __init__(self, path: Path, *, resume: bool) -> None:
        self.lines: list[dict[str, Any]] = _whole_lines(path) if resume else []
        self.gone = max((int(line["pictures"]) for line in self.of("gone")), default=0)
        """How many of the oldest pictures are not sent any more."""
        mode = "a" if resume else "w"
        self._file = open(path, mode, encoding="ascii", newline="\n")  # noqa: SIM115

    def add(self, kind: str, **said: Any) -> None:
        line = {"kind": kind, **said}
        self.lines.append(line)
        self._file.write(json.dumps(line) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def of(self, kind: str) -> Iterator[dict[str, Any]]:
        return (line for line in self.lines if line["kind"] == kind)

    @property
    def answers(self) -> int:
        """How many the service gave, those among them that were asked for again."""
        return sum(line["kind"] in ("answer", "poor") for line in self.lines)

    @property
    def calls(self) -> set[str]:
        """The names that calls have had."""
        return {call["id"] for line in self.of("answer") for call in line["calls"]}

    def unanswered(self) -> list[str]:
        """The calls nobody heard the answer of, which are among the last answer's."""
        heard = {line["call"] for line in self.of("result")}
        asked = [call["id"] for line in self.of("answer") for call in line["calls"]]
        return [call for call in asked if call not in heard]

    def account(self) -> dict[str, dict[str, int]]:
        """What every answer read and wrote, one that was asked for again too, by its LLM."""
        found: dict[str, Counter[str]] = {}
        for line in self.lines:
            if line["kind"] in ("answer", "poor"):
                found.setdefault(line["llm"], Counter()).update(line["usage"])
        return {llm: dict(counts) for llm, counts in found.items()}

    # ── what is sent ─────────────────────────────────────────────────────────────────────────

    def _looks(self) -> list[list[str]]:
        """The captions of the pictures that came after each answer."""
        looks: list[list[str]] = []
        for line in self.lines:
            if line["kind"] == "answer":
                looks.append([])
            elif line["kind"] == "result" and looks:
                looks[-1] += [picture["caption"] for picture in line["pictures"]]
        return looks

    def let_go(self, gone: int) -> int:
        """Lets the oldest pictures go until so many have, and answers how many went just now."""
        now = max(gone - self.gone, 0)
        if now:
            self.gone = gone
            self.add("gone", pictures=gone)
        return now

    def make_room(self, most: int) -> int:
        """Lets the oldest pictures go where there are more than `most`, and answers how many are
        left. Those of the last answer's calls, which the LLM has not seen yet, stay as long as they
        are no more than that themselves."""
        looks = [len(look) for look in self._looks()]
        total = sum(looks)
        if total - self.gone > most:
            left = 0
            for look in reversed(looks):
                if left and look and left + look > most // 2:
                    break
                left += look
            self.let_go(total - min(left, most))
        return total - self.gone

    def older(self) -> int:
        """How many pictures came before the last look at the whole. After that look there can only
        be close-ups."""
        looks = self._looks()
        while looks and all(caption == CLOSE_UP for caption in looks[-1]):
            looks.pop()
        return sum(len(look) for look in looks[:-1])

    def messages(
        self, system: str, *, in_answers: bool = False, gone: int | None = None
    ) -> list[dict[str, Any]]:
        """The conversation as the API takes it. What follows on an answer is first what each of its
        calls said, and then their pictures, with whatever else the LLM is told. With `in_answers`
        the pictures are in what the call said that took them. `gone` is how many of the oldest are
        left out this time, where those are more than are gone for good."""
        told: list[dict[str, Any]] = [{"role": "system", "content": system}]
        shown: list[dict[str, Any]] = []
        """The pictures of the calls whose answers are being told."""
        gone = self.gone if gone is None else gone
        for line in self.lines:
            if line["kind"] == "answer":
                _tell(told, shown)
                shown = []
                told.append(line["message"])
            elif line["kind"] == "result":
                pictures = line["pictures"]
                left_out = min(gone, len(pictures))
                gone -= left_out
                seen: list[dict[str, Any]] = []
                if left_out:
                    count = "1 picture" if left_out == 1 else f"{left_out} pictures"
                    seen.append({"type": "text", "text": GONE.format(count)})
                if left_out < len(pictures) and not in_answers:
                    seen.append({"type": "text", "text": f"The pictures of {line['tool']}:"})
                for picture in pictures[left_out:]:
                    url = f"data:{picture['mime']};base64,{picture['data']}"
                    seen += [{"type": "text", "text": picture["caption"]}] * bool(
                        picture["caption"]
                    )
                    seen.append({"type": "image_url", "image_url": {"url": url}})
                content: str | list[dict[str, Any]] = line["text"]
                if in_answers and seen:
                    words = [{"type": "text", "text": line["text"]}] * bool(line["text"])
                    content = _joined(words, seen)
                else:
                    shown += seen
                told.append({"role": "tool", "tool_call_id": line["call"], "content": content})
            elif line["kind"] == "said":
                _tell(told, [*shown, {"type": "text", "text": line["words"]}])
                shown = []
        _tell(told, shown)
        return told


def _whole_lines(path: Path) -> list[dict[str, Any]]:
    """The lines of a conversation that broke off. What a process that was killed left of a last one
    is cut from the file, and nothing else in it is touched."""
    found, length = [], 0
    with open(path, "rb+") as kept:
        for line in kept:
            if not line.endswith(b"\n"):
                break
            found.append(json.loads(line))
            length += len(line)
        kept.truncate(length)
    return found


def _joined(first: list[dict[str, Any]], more: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The parts of one message. A later text begins a line of its own: Nemotron's template puts
    nothing between the parts, and a caption would stand on the line of the picture before it."""
    whole = [*first]
    for part in more:
        if whole and part["type"] == "text":
            whole.append({**part, "text": "\n" + part["text"]})
        else:
            whole.append(part)
    return whole


def _tell(told: list[dict[str, Any]], parts: list[dict[str, Any]]) -> None:
    """Adds a user's message of these parts, or adds them to the one that is last. One that is a
    text and nothing else goes as a string, which every template knows."""
    if not parts:
        return
    first: list[dict[str, Any]] = []
    if told[-1]["role"] == "user":
        before = told.pop()["content"]
        first = [{"type": "text", "text": before}] if isinstance(before, str) else before
    whole = _joined(first, parts)
    alone = len(whole) == 1 and whole[0]["type"] == "text"
    told.append({"role": "user", "content": whole[0]["text"] if alone else whole})


# ── the robot ─────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Robot:
    """The robot's server, connected."""

    client: Any
    instructions: str
    tools: tuple[Any, ...]
    """Those of its tools that the pilot is given."""

    async def call(self, call: Call) -> tuple[list[dict[str, Any]], bool]:
        """What a call was answered with, as blocks of the Messages API, and whether it failed."""
        names = [tool.name for tool in self.tools]
        if call.wrong or call.name not in names:
            listed = ", ".join(names)
            why = call.wrong or f"There is no tool {call.name!r}. Your tools are {listed}."
            return [{"type": "text", "text": why}], True
        try:
            said = await self.client.call_tool(
                call.name, call.asked, read_timeout_seconds=TOOL_CALL_MS / 1000
            )
        except Exception as e:  # the client raises whatever the wire or an answer makes it raise
            if not await self._answers():
                raise ServerGone(f"{type(e).__name__} at {call.name}") from e
            return [{"type": "text", "text": f"{call.name} failed: {_words_of(e)}"}], True
        return [_block(one) for one in said.content], bool(said.is_error)

    async def _answers(self) -> bool:
        with anyio.move_on_after(30.0), contextlib.suppress(Exception):
            await self.client.send_ping()
            return True
        return False


def _block(one: Any) -> dict[str, Any]:
    if one.type == "text":
        return {"type": "text", "text": one.text}
    if one.type == "image":
        source = {"type": "base64", "media_type": one.mime_type, "data": one.data}
        return {"type": "image", "source": source}
    return {"type": "text", "text": one.model_dump_json(by_alias=True, exclude_none=True)}


def saved_at(quality: int | None, mime: str, data: str) -> tuple[str, str]:
    """A picture as JPEG of this quality, in the size that it has, or as it came where nobody asks
    for one or where it cannot be read."""
    if quality is None:
        return mime, data
    kept = io.BytesIO()
    try:
        with Image.open(io.BytesIO(base64.b64decode(data)), formats=PICTURE_FORMATS) as picture:
            picture.convert("RGB").save(kept, "JPEG", quality=quality, optimize=True)
    except Exception:  # Pillow raises whatever a broken file makes its readers raise
        return mime, data
    return "image/jpeg", base64.b64encode(kept.getvalue()).decode("ascii")


def _parted(blocks: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    """A tool's answer as its words, and its pictures with the caption that stood before each."""
    words: list[str] = []
    pictures: list[dict[str, str]] = []
    for number, block in enumerate(blocks):
        if block["type"] == "text":
            words.append(str(block["text"]))
            continue
        # the first words are the answer itself, even where a picture follows them at once
        captioned = number > 1 and blocks[number - 1]["type"] == "text"
        source = block["source"]
        pictures.append(
            {
                "mime": str(source["media_type"]),
                "data": str(source["data"]),
                "caption": words.pop() if captioned else "",
            }
        )
    return "\n".join(words), pictures


@contextlib.asynccontextmanager
async def connected(server: Mapping[str, Any]) -> AsyncIterator[Robot]:
    """The robot's server, started as `robot.json` says and gone at the end. It has this process's
    environment, which holds no key any more, and what `robot.json` adds to that."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    asked = StdioServerParameters(
        command=server["command"],
        args=list(server["args"]),
        env={**os.environ, **(server.get("env") or {})},
    )
    # its errors go where ours do now, and not where they did as that module was imported
    pipes = stdio_client(asked, sys.stderr)
    async with pipes as (read, write), ClientSession(read, write) as client:
        with anyio.fail_after(SERVER_START_MS / 1000):
            about = await client.initialize()
            listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        tools = tuple(listed[name] for name in OFFERED if name in listed)
        yield Robot(client, (about.instructions or "").strip(), tools)


def as_here(said: str) -> str:
    """What the robot's server says of itself or of a tool, without what is not so here."""
    for words in NOT_HERE:
        said = words.sub("", said)
    return said.strip()


def as_function(tool: Any) -> dict[str, Any]:
    """A tool as this kind of API is told of one, and as it is for this pilot."""
    takes = dict(tool.input_schema)
    if fields := takes.get("properties"):
        takes["properties"] = {name: fields[name] for name in fields if name not in NOT_ASKED}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": as_here(tool.description or ""),
            "parameters": takes,
        },
    }


# ── the session ───────────────────────────────────────────────────────────────────────────────


class Pilot:
    """One process of a session: its turns, and what it says of them."""

    def __init__(self, asked: argparse.Namespace, key: str) -> None:
        self.asked = asked
        self.session = str(asked.session_id or asked.resume)
        self._key = key
        self._hidden = json.dumps(key)[1:-1]
        """The same as it would stand in an event."""
        self.most = int(asked.pictures)
        """The most pictures in one request."""
        self.kept = Conversation(
            asked.folder / "conversation.jsonl", resume=asked.resume is not None
        )
        for line in self.kept.of("fewer"):
            self.most = int(line["most"])
        for call in self.kept.unanswered():
            self.kept.add("result", call=call, tool="", text=CUT_OFF, pictures=[])
        self.pointing = Pointing(asked.points_in)
        for line in self.kept.of("result"):
            self.pointing.shown(line["pictures"])

    def _say(self, kind: str, **said: Any) -> None:
        """One event, at once. All of them name the session, and none the key, which a service may
        repeat as it turns it down."""
        line = json.dumps({"type": kind, **said, "session_id": self.session})
        line = line.replace(self._hidden, "<removed>")
        sys.stdout.buffer.write(line.encode("ascii") + b"\n")
        sys.stdout.buffer.flush()

    # ── its process ──────────────────────────────────────────────────────────────────────────

    async def fly(self) -> int:
        """From the server's start to the pilot's last word, or for as long as it is told more."""
        words = self.asked.words if self.asked.input_format is None else await _next_message()
        if words is None:
            return 0
        self.kept.add("said", words=words)
        server = json.loads(self.asked.mcp_config.read_text("utf-8"))["mcpServers"][SERVER]
        opened, code = False, -1
        try:
            async with connected(server) as robot:
                opened = True
                self._open("connected", [tool.name for tool in robot.tools])
                service, system = self._service(robot), self._system(robot)
                while True:
                    code = 0 if await self._turn(robot, service, system) else 1
                    words = await _next_message() if self.asked.input_format else None
                    if words is None:
                        return code
                    self.kept.add("said", words=words)
                    code = -1
        except Exception as e:  # what was raised in there comes in groups, by the way it is run
            first = _first_of(e)
            why = f"{type(first).__name__}: {first}"
            if code >= 0:  # its last word was said, and only the server's end went wrong
                return code
            if not opened:
                self._open("failed", [])
                self._end(f"the robot's server did not come up: {why}", failed=True)
            elif isinstance(first, ServerGone):
                self._end(f"the robot's server is gone: {first}", failed=True, broken=True)
            else:
                traceback.print_exception(first)
                self._end(f"this program broke off: {why}", failed=True, broken=True)
            return 1

    def _service(self, robot: Robot) -> Service:
        asked = self.asked
        return Service(
            asked.api,
            self._key,
            {
                "model": asked.llm,
                "reasoning_effort": asked.effort,
                "max_tokens": asked.longest_answer,
                **({} if asked.temperature is None else {"temperature": asked.temperature}),
                **({} if asked.top_p is None else {"top_p": asked.top_p}),
                "tools": [as_function(tool) for tool in robot.tools],
                "tool_choice": "auto",
            },
        )

    def _system(self, robot: Robot) -> str:
        ours = str(self.asked.system_prompt).strip()
        parts = as_here(robot.instructions), ours, self.pointing.words
        return "\n\n".join(part for part in parts if part)

    def _open(self, status: str, tools: Sequence[str]) -> None:
        self._say(
            "system",
            subtype="init",
            cwd=os.getcwd(),
            tools=[f"mcp__{SERVER}__{name}" for name in tools],
            mcp_servers=[{"name": SERVER, "status": status}],
            model=self.asked.llm,
            permissionMode="dontAsk",
            apiKeySource=KEY,
            api=self.asked.api,
        )

    # ── a turn ───────────────────────────────────────────────────────────────────────────────

    async def _turn(self, robot: Robot, service: Service, system: str) -> bool:
        """From what the LLM was told last to an answer of its that calls nothing. Whether it came
        to one."""
        try:
            return await self._turn_to_its_end(robot, service, system)
        except Trouble as e:
            self._fail(e)
            return False
        except anyio.get_cancelled_exc_class():
            self._end("it was interrupted", failed=True, broken=True)
            raise

    async def _turn_to_its_end(self, robot: Robot, service: Service, system: str) -> bool:
        poor: list[Answer] = []
        while True:
            if self.kept.answers >= self.asked.most_answers:
                words = f"it had all of the {self.asked.most_answers} answers that a session gets"
                self._end(words, reason="max_answers")
                return True
            answer = await self._answer(service, system)
            if answer.poor:
                poor.append(answer)
                if len(poor) >= POOR_IN_A_ROW:
                    # an LLM that comes to no answer has failed, as one that gives up has, and that
                    # is no fault of anybody else's. Only a service that broke off every one is
                    words = f"{len(poor)} answers in a row were {answer.poor}"
                    broken = all(one.ended in BROKEN_OFF for one in poor)
                    self._end(words, failed=broken, broken=broken, reason="no_answer")
                    return not broken
                if answer.ended in CUT_SHORT:
                    self.kept.add("said", words=THINK_LESS)
                    self._say("system", subtype="told", words=THINK_LESS)
                continue
            poor.clear()
            # each call is answered, those too that come after the episode's end
            over = [await self._play(robot, call) for call in answer.calls]
            if any(over):
                self._end("the robot's server said that the episode is over", reason=HEARD_OVER)
                return True
            if not answer.calls:
                declined = answer.ended == "content_filter"
                self._end(answer.text, stopped="refusal" if declined else "end_turn")
                return True

    async def _answer(self, service: Service, system: str) -> Answer:
        """The LLM's next answer, once the service has one, kept and said."""
        tries = Tries(self.asked.wait, self.asked.served or self.kept.answers > 0)
        in_answers = self.asked.pictures_in == "answers"
        while True:
            sent = self.kept.make_room(self.most)
            gone = self.kept.older() if tries.light else 0
            if light := gone > self.kept.gone:
                sent -= gone - self.kept.gone
            messages = self.kept.messages(
                system, in_answers=in_answers, gone=gone if light else None
            )
            asked = time.monotonic()
            try:
                body = await in_its_time(service, messages, tries.hung)
                break
            except Trouble as e:
                # the key goes before the words are cut: nobody knows a part of it again
                e.words = e.words.replace(self._key, "<removed>")[:500]
                e.took_s = time.monotonic() - asked
                if self._takes_fewer(e, sent):
                    continue
                wait_s = tries.wait_s(e)
                if wait_s is None:
                    raise
                self._say(
                    "system",
                    subtype="api_retry",
                    attempt=tries.count,
                    retry_delay_ms=round(wait_s * 1000),
                    failed_after_ms=round(e.took_s * 1000),
                    error_status=e.status,
                    error=e.error,
                    words=e.words,
                )
                await anyio.sleep(wait_s)
        if light:
            self._say("system", subtype="last_look_alone", pictures=self.kept.let_go(gone))
        answer = answer_of(body, 1 + self.kept.answers, self.kept.calls)
        calls = () if answer.poor else answer.calls
        if answer.poor:
            # it counts, since it was paid for, and it is no part of what was said
            self.kept.add("poor", why=answer.poor, usage=answer.usage, llm=answer.llm)
        else:
            self.kept.add(
                "answer",
                llm=answer.llm,
                usage=answer.usage,
                calls=[{"id": call.id, "tool": call.name} for call in calls],
                message=as_said(answer),
            )
        self._say_answer(answer, calls)
        return answer

    def _takes_fewer(self, e: Trouble, sent: int) -> bool:
        """Whether a request was turned down for its pictures or its length, and goes again with
        fewer of them. The number is the service's own where it names one."""
        if e.error != "invalid_request":
            return False
        named = re.search(r"at most (\d+) image", e.words, re.IGNORECASE)
        long = re.search(r"\bimages?\b|context length|too (?:large|long)", e.words, re.IGNORECASE)
        if named:
            most = int(named[1])
        elif long or e.status == 413:
            most = sent // 2
        else:
            return False
        if not 0 < most < sent:
            return False
        self.most = most
        self.kept.add("fewer", most=most)
        self._say("system", subtype="fewer_pictures", most=most, words=e.words)
        return True

    async def _play(self, robot: Robot, call: Call) -> bool:
        """One call of an answer's, and what came of it, in the LLM's own way to point. Whether it
        came to the episode's end, or came after it."""
        blocks, failed = await robot.call(replace(call, asked=self.pointing.to_robot(call.asked)))
        over = says_over(call.name, blocks)
        for source in (one["source"] for one in blocks if one["type"] == "image"):
            source["media_type"], source["data"] = saved_at(
                self.asked.picture_quality, source["media_type"], source["data"]
            )
        self.pointing.shown(_parted(blocks)[1])
        if call.name != ASSESS:  # it repeats the LLM's own words, with its spots as it named them
            blocks = [
                {**one, "text": self.pointing.to_llm(one["text"], call.asked)}
                if one["type"] == "text"
                else one
                for one in blocks
            ]
        text, pictures = _parted(blocks)
        self.kept.add("result", call=call.id, tool=call.name, text=text, pictures=pictures)
        result = {
            "type": "tool_result",
            "tool_use_id": call.id,
            "content": blocks,
            "is_error": failed,
        }
        self._say("user", message={"role": "user", "content": [result]}, parent_tool_use_id=None)
        return over

    # ── what it says ─────────────────────────────────────────────────────────────────────────

    def _say_answer(self, answer: Answer, calls: Sequence[Call]) -> None:
        blocks: list[dict[str, Any]] = []
        if answer.thought:
            blocks.append({"type": "thinking", "thinking": answer.thought})
        if answer.text:
            blocks.append({"type": "text", "text": answer.text})
        blocks += [
            {
                "type": "tool_use",
                "id": call.id,
                "name": f"mcp__{SERVER}__{call.name}",
                "input": {"no_json": call.said} if call.wrong else call.asked,
            }
            for call in calls
        ]
        self._say(
            "assistant",
            message={
                "id": answer.id,
                "role": "assistant",
                "model": answer.llm,
                "content": blocks,
                "stop_reason": answer.ended,
                "usage": answer.usage,
            },
            parent_tool_use_id=None,
            **({"asked_again": answer.poor} if answer.poor else {}),
        )

    def _fail(self, e: Trouble) -> None:
        """The service will not have the request, or was gone for longer than is waited here."""
        content = [{"type": "text", "text": e.words}]
        message = {"role": "assistant", "model": "<synthetic>", "content": content}
        self._say(
            "assistant",
            message=message,
            parent_tool_use_id=None,
            error=e.error,
            failed_after_ms=round(e.took_s * 1000),
        )
        self._end(e.words, failed=True, status=e.status)

    def _end(
        self,
        words: str,
        *,
        failed: bool = False,
        broken: bool = False,
        reason: str = "completed",
        stopped: str = "",
        status: int | None = None,
    ) -> None:
        """The account of the session until here, over every process of it. `broken` is an end that
        is not the LLM's doing and may not come again, and `reason` says why one came that is no
        failure."""
        by_llm: dict[str, Any] = {}
        cost: float | None = 0.0
        for llm, counts in self.kept.account().items():
            # its price goes by the name it was asked for by, however the service writes that
            usd = cost_of(self.asked.llm if is_ours(llm, self.asked.llm) else llm, counts)
            cost = cost + usd if usd is not None and cost is not None else None
            by_llm[llm] = {
                "inputTokens": counts["input_tokens"],
                "outputTokens": counts["output_tokens"],
                "cacheReadInputTokens": counts["cache_read_input_tokens"],
                "cacheCreationInputTokens": counts["cache_creation_input_tokens"],
                **({} if usd is None else {"costUSD": usd}),
            }
        self._say(
            "result",
            subtype="error_during_execution" if broken else "error" if failed else "success",
            is_error=failed,
            result=words,
            num_turns=self.kept.answers,
            stop_reason=stopped or None,
            terminal_reason="" if failed else reason,
            modelUsage=by_llm,
            **({} if cost is None else {"total_cost_usd": cost}),
            **({} if status is None else {"api_error_status": status}),
        )


def as_said(answer: Answer) -> dict[str, Any]:
    """An answer as it goes back to the API. A service of this kind reads the arguments of earlier
    calls as JSON, and turns the whole request down where they are none."""
    message: dict[str, Any] = {"role": "assistant", "content": answer.text}
    if answer.thought:
        message["reasoning_content"] = answer.thought
    if answer.calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.asked)},
            }
            for call in answer.calls
        ]
    return message


def cost_of(llm: str, counts: Mapping[str, int]) -> float | None:
    """What so many tokens cost by the service's list, or None where `llms.KNOWN` has no price."""
    if llm not in KNOWN:
        return None
    read, cached, wrote = KNOWN[llm].price
    return (
        counts["input_tokens"] * read
        + counts["cache_read_input_tokens"] * cached
        + counts["output_tokens"] * wrote
    ) / 1e6


def _first_of(e: BaseException) -> BaseException:
    """The first error in a group of them, which is how a task group hands on even a single one. A
    robot's server that is gone goes before whatever else that made fail."""
    while isinstance(e, BaseExceptionGroup):
        e = (e.subgroup(ServerGone) or e).exceptions[0]
    return e


async def _next_message() -> str | None:
    """The next message on standard input, or None once there will be none: a line of JSON, as
    `pilot.message` writes it."""
    line = await anyio.to_thread.run_sync(sys.stdin.buffer.readline, abandon_on_cancel=True)
    return str(json.loads(line)["message"]["content"]) if line.strip() else None


def parser() -> argparse.ArgumentParser:
    asked = argparse.ArgumentParser(prog="python -m roboglot_robolab.evalrun.chat")
    which = asked.add_mutually_exclusive_group(required=True)
    which.add_argument("--session-id", metavar="ID", help="begin a session of this name")
    which.add_argument("--resume", metavar="ID", help="go on with the one in --folder")
    asked.add_argument("--folder", type=Path, required=True, help="where the conversation is kept")
    asked.add_argument(
        "--wait",
        type=float,
        default=0.0,
        metavar="S",
        help="how long one request goes out again to a service that is busy or gone",
    )
    asked.add_argument(
        "--served",
        action="store_true",
        help="the service has answered in this run before, so its refusals pass",
    )
    asked.add_argument("--llm", required=True, metavar="NAME")
    asked.add_argument("--effort", required=True, choices=EFFORTS)
    asked.add_argument("--system-prompt", required=True, metavar="TEXT")
    asked.add_argument("--mcp-config", type=Path, required=True, metavar="FILE")
    asked.add_argument("--api", required=True, metavar="URL")
    asked.add_argument("--longest-answer", type=int, required=True, metavar="TOKENS")
    asked.add_argument("--temperature", type=float, help="left to the service without it")
    asked.add_argument("--top-p", type=float, help="and this one")
    asked.add_argument("--pictures", type=int, required=True, metavar="N")
    asked.add_argument("--pictures-in", choices=PLACES, required=True)
    asked.add_argument("--picture-quality", type=int, metavar="N", help="as they come without it")
    asked.add_argument("--points-in", choices=UNITS, required=True)
    asked.add_argument("--most-answers", type=int, required=True, metavar="N")
    asked.add_argument("--input-format", choices=("stream-json",), help="read messages from stdin")
    asked.add_argument("words", nargs="?", help="the first message, where stdin has none")
    return asked


def main(argv: Sequence[str] | None = None) -> int:
    asked = parser().parse_args(argv)
    # popped, and so it is in no environment that is handed on from here
    key = os.environ.pop(KEY, "").strip()
    if not is_key(key):
        sys.stderr.write(f"{KEY} {NO_KEY if key else 'is not set'}\n")
        return 1
    pilot = Pilot(asked, key)
    try:
        return anyio.run(pilot.fly)
    except KeyboardInterrupt:
        return 130
    finally:
        pilot.kept.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # a request that is still out, or a read of standard input, would hold the exit


__all__ = ["KEY", "Answer", "Call", "Conversation", "Service", "answer_of", "as_said", "cost_of"]
