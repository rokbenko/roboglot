"""The command somebody typed, written down without the secrets in it.

A run's record said what Roboglot did and never what it was asked to do. The flags are half the
story of any run: which robot, which LLM, which budget, whether it was a dry run, what the
task was called. Reading a transcript a month later and having to guess at them is the same
gap the wall clock had, and it is closed the same way, by writing the thing down once at the
top.

Secrets reach that line by more routes than one, and those are the reason this is a module
rather than a line. `--api-key`, `--token`, `--host-token`, `--policy-token` and `--decision-key`
carry one outright, a URL flag carries one in its userinfo or its query string, and `--extra-body`
carries one in whatever field a vendor asked for. A run directory is pasted into issues, attached to
bug reports and copied off a bench machine, and a key that reaches one is a key that has to be
rotated.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import SplitResult, urlsplit

SECRET_FLAGS = ("--api-key", "--token", "--host-token", "--policy-token", "--decision-key")
"""Flags whose VALUE never appears in a record. The flag itself does, so a reader can see
that one was given, which is often the thing they are checking. `--host-token` is the Jetson
host daemon's, which guards a camera and a GPU rather than a body, and is hidden all the same:
a run directory is copied off the bench whatever it holds. `--policy-token` is the policy
server's, whose answers move the arm. `--decision-key` is a decision server's of your own, sent
in place of the word `local`."""

URL_FLAGS = (
    "--base-url",
    "--address",
    "--map-address",
    "--camera-url",
    "--decision-url",
    "--policy-url",
)
"""Flags that take a URL, which is a second way to type a password.

`https://user:pass@gateway/v1` is how an LLM proxy is reached, `ws://user:pass@host:9090` how
a rosbridge is, and `http://user:pass@host/snapshot.jpg` is the standard way an IP camera's
snapshot is authenticated. A System One server you run yourself is reached the same way, over
`--decision-url`, so a credential sitting in that URL is redacted like any other, and so is a
policy server's `--policy-url`, which refuses one outright but is typed all the same, and a
passport sticker's `--url`, for a passport served behind a password, and a robot's
`--map-address` beside its `--address`. The host is
the useful half of one of these and the credential is never the useful half, so the host stays
and the credential goes. A query string is searched too, because `?api_key=` is the other
place vendors put one.
"""

SECRET_QUERY_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "api-key",
        "key",
        "token",
        "access_token",
        "password",
        "passwd",
        "pwd",
        "secret",
        "auth",
        "authorization",
        "sig",
        "signature",
    }
)
"""Query parameter names whose value is replaced. Matched case-insensitively."""

SECRET_BODY_KEYS = SECRET_QUERY_KEYS
"""The same names, for `--extra-body`, which is a JSON object a vendor asked for and is
therefore exactly where an `authorization` header ends up."""

BODY_FLAGS = ("--extra-body",)
"""Flags that take a JSON object for the vendor's request. Its credential-named keys are
hidden in the command line as `run_start`'s own `extra_body` hides them (`redacted_body`), so
one record never shows a key as `***` in one field and in full in the next."""

HIDDEN = "***"


_STRIPPED = "".join(chr(code) for code in range(0x21))
"""What the parser strips from the start of an address before it reads one, the C0 controls and
the space (`urllib.parse.urlsplit`, as the WHATWG URL standard does)."""

_REMOVED = "\t\r\n"
"""What the parser takes out of an address wherever it stands, before it reads one."""


def _query_name(pair: str) -> str:
    """The name half of one `a=b`, folded for comparison, as the parser reads it: without a tab
    or a line break in it. A pair with no `=` is all name."""
    name = pair.split("=", 1)[0]
    for removed in _REMOVED:
        name = name.replace(removed, "")
    return name.lower()


def _redacted_query(query: str) -> str:
    """`query` with the value of every pair named in `SECRET_QUERY_KEYS` replaced.

    Split by hand rather than through `parse_qsl`, which percent-decodes: rebuilding from its
    output turns `goal=pick%20up` into a URL with a space in it and, worse, turns a value
    holding `%26` into two parameters. Every pair but a secret one is carried across as the
    exact substring it was typed as, and a query with none comes back as it was."""
    pairs = query.split("&")
    if not any(_query_name(pair) in SECRET_QUERY_KEYS for pair in pairs):
        return query
    return "&".join(
        f"{pair.split('=', 1)[0]}={HIDDEN}" if _query_name(pair) in SECRET_QUERY_KEYS else pair
        for pair in pairs
    )


_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
"""A URL's scheme and its `:`, at the very start of a value, as RFC 3986 spells one. Anchored in
the pattern as well as by `match`: tried at every start of a long value with no `:`, as a search
would try it, it would take time growing with the square of the value's length."""


def _authority_start(value: str) -> int:
    """Where the authority of an address as typed begins: after `scheme://`, after a bare `//`,
    after the one-slash typo `scheme:/`, or at the value's start, where it has no scheme."""
    if value.startswith("//"):
        return 2
    scheme = _SCHEME.match(value)
    if scheme is not None:
        if value.startswith("//", scheme.end()):
            return scheme.end() + 2
        if value.startswith("/", scheme.end()):
            return scheme.end() + 1
    return 0


def as_a_client_reads(value: str) -> SplitResult | None:
    """`value` as the clients read an address, by the parser (`urlsplit`), or None where none of
    them can: the parser raises, finds no host, or finds a port that is not a number from 0 to
    65535."""
    try:
        parts = urlsplit(value)
        _ = parts.port  # raises for a port no client sends to: not a number, or out of range
    except ValueError:
        return None
    return parts if parts.hostname else None


def _without_userinfo(value: str) -> str:
    """`value` with its userinfo replaced by `***`, the user name with the password, since a token
    is often typed as the user name. The userinfo is the one the clients read
    (`as_a_client_reads`), found in the text as it was typed, and where an `@` follows it, all of
    it up to the last: `P@ssw0rd#1` ends at its `#` to a client, which takes `ssw0rd` for the
    host. Where no client can read the address, it is the one a person typed
    (`_without_userinfo_by_hand`). An address with neither comes back byte for byte."""
    parts = as_a_client_reads(value)
    if parts is None:
        return _without_userinfo_by_hand(value)
    if "@" not in parts.netloc:
        return value
    # the parser reads the text with its start stripped and every tab and line break taken out,
    # so its netloc is found in the text as typed through the characters it kept
    lead = len(value) - len(value.lstrip(_STRIPPED))
    kept = [i for i in range(lead, len(value)) if value[i] not in _REMOVED]
    start = len(parts.scheme) + 3 if parts.scheme else 2
    if "".join(value[i] for i in kept[start : start + len(parts.netloc)]) != parts.netloc:
        # a parser that reads the text some other way than this one is read by hand
        return _without_userinfo_by_hand(value)
    return f"{value[: kept[start]]}{HIDDEN}{value[value.rindex('@') :]}"


def _without_userinfo_by_hand(value: str) -> str:
    """`value`, an address no client can read, with its userinfo replaced, found where a person
    typed it rather than where the parser ends it. From the authority's start
    (`_authority_start`), everything up to the last `@` that has a `:` anywhere before it, or
    that comes before the authority's first `/`, `?` or `#`, becomes `***`, whatever the password
    holds: one holding an unencoded `#`, `?` or `/`, as an IP camera's often does, is no userinfo
    to the parser, which ends the authority at the first of them. A value with no such `@` comes
    back byte for byte."""
    start = _authority_start(value)
    rest = value[start:]
    colon = rest.find(":")
    ends = [i for i in (rest.find("/"), rest.find("?"), rest.find("#")) if i != -1]
    authority_end = min(ends) if ends else len(rest)
    cut = -1
    for i, char in enumerate(rest):
        if char == "@" and (0 <= colon < i or i < authority_end):
            cut = i
    if cut == -1:
        return value
    return f"{value[:start]}{HIDDEN}@{rest[cut + 1 :]}"


def redacted_url(value: str) -> str:
    """A URL with its credentials taken out and everything a reader needs left in.

    The userinfo goes whole, user name and password (`_without_userinfo`), and so does the value
    of every query parameter named like a credential. The scheme, the host, the port and the path
    are the whole reason the flag is in the record: somebody reading a failed run needs to see
    which gateway it was pointed at.

    The userinfo is the one the clients read, so what a record shows of the host is the host they
    reach, unless an `@` after it says the password may go on, when everything up to the last `@`
    goes. An address no client can read, or one with no scheme, loses whatever a person typed as
    a userinfo all the same. Nothing is rebuilt through the parser, so an address with no
    credential comes back exactly as it was typed, an `@` in its path or its query and an IPv6
    host among them: a mangled value in the record would send a reader after the wrong bug.
    """
    shown = _without_userinfo(value)
    head, hashed, fragment = shown.partition("#")
    head, asked, query = head.partition("?")
    if not asked:
        return shown
    return f"{head}{asked}{_redacted_query(query)}{hashed}{fragment}"


def readable_url(value: str) -> bool:
    """Whether the parser can read `value` as a URL with a scheme and a host. A refusal that would
    rather not guess at one it cannot read quotes none of it, though `redacted_url` takes such a
    value apart by hand and finds a userinfo and a query wherever a person typed them."""
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def redacted_body(body: Any) -> Any:
    """An `--extra-body` object with anything credential-shaped in it replaced.

    `--extra-body` is documented as a field the vendor wants and Roboglot never reads, and an
    `authorization` header is the canonical such field. It reaches the record through
    `run_start`, so it is redacted where it is written rather than where it is parsed, and it
    is walked to the bottom because a vendor's nesting is nobody's to predict.
    """
    if isinstance(body, Mapping):
        return {
            k: HIDDEN if str(k).lower() in SECRET_BODY_KEYS else redacted_body(v)
            for k, v in body.items()
        }
    if isinstance(body, list):
        return [redacted_body(v) for v in body]
    return body


def redacted_body_text(value: str) -> str:
    """An `--extra-body` value as the command line keeps it: the object with the keys
    `redacted_body` hides written as `***`, or the value as it was typed when it holds none.

    A value that is not one JSON object is hidden whole. Nothing can find a key in text that
    does not parse, a body cut short by a shell or a `.env` is what a pasted header looks
    like, and Roboglot sends no body but an object (`parse_extra_body` refuses the rest before
    any request), so a reader loses nothing a run used. A blank one is left as it was, since
    there is nothing to hide and the record should show the mistake as it was made. A body
    nested deeper than the parser or the walk will go is hidden whole too, rather than failing
    the record it is written into."""
    if not value.strip():
        return value
    try:
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            return HIDDEN
        cleaned = redacted_body(parsed)
        return value if cleaned == parsed else json.dumps(cleaned)
    except (ValueError, RecursionError):
        return HIDDEN


def redacted_argv(argv: Sequence[str]) -> list[str]:
    """The arguments as they were typed, with any secret replaced.

    Both spellings a shell allows: `--api-key sk-...` and `--api-key=sk-...`. A trailing
    `--api-key` with nothing after it is left alone, and so is an `--api-key=` given nothing
    after the sign: there is no secret to hide in either, and writing `***` where nothing was
    typed puts a secret in the record that never existed. The record should show the mistake
    as it was made.

    A secret flag standing where a value was expected is read as the flag, not as the value.
    `--api-key --token sk-live-...` is somebody who lost their place, and the shell's own
    reading of it (the key is the literal text `--token`, and the real secret is a stray
    argument) is the reading that writes a live key into the record in the clear. A flag name
    is not worth hiding and a key always is, so the tie goes to hiding.
    """
    out: list[str] = []
    hide_next = False
    clean_next = False
    body_next = False
    for arg in argv:
        flag, sep, value = arg.partition("=")
        secret = flag in SECRET_FLAGS
        url = flag in URL_FLAGS
        body = flag in BODY_FLAGS
        named = secret or url or body
        if hide_next and not named:
            out.append(HIDDEN)
            hide_next = False
            continue
        if clean_next and not named:
            out.append(redacted_url(arg))
            clean_next = False
            continue
        if body_next and not named:
            out.append(redacted_body_text(arg))
            body_next = False
            continue
        hide_next = clean_next = body_next = False
        if secret:
            out.append(f"{flag}={HIDDEN}" if sep and value else arg)
            hide_next = not sep
            continue
        if url:
            out.append(f"{flag}={redacted_url(value)}" if sep and value else arg)
            clean_next = not sep
            continue
        if body:
            out.append(f"{flag}={redacted_body_text(value)}" if sep and value else arg)
            body_next = not sep
            continue
        out.append(arg)
    return out


FRONT_FLAG = "--front"
"""The hidden flag the page `roboglot ui` starts its runs with (`roboglot.front`). Left out of the
command a record names, which is the command to type at a terminal for the same run, and a
terminal given `--front jsonl` answers in JSON lines; `run_start` names the front instead."""


def without_front(args: Sequence[str]) -> list[str]:
    """`args` with `--front X` and `--front=X` taken out, wherever they stand."""
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg == FRONT_FLAG:
            skip = True
            continue
        if arg.startswith(f"{FRONT_FLAG}="):
            continue
        out.append(arg)
    return out


def command_line(argv: Sequence[str] | None = None) -> list[str]:
    """What was run, as a list, redacted, starting with `roboglot`.

    `sys.argv[0]` is replaced rather than reported: it is the absolute path of the console
    script that ran, which sits inside a virtualenv on one machine and in a uvx cache
    directory on the next, so it changes with the install and tells a reader of the record
    nothing. What the person typed was `roboglot`. The page's `--front` is left out, as the
    command to type at a terminal for the same run (`FRONT_FLAG`).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    return ["roboglot", *redacted_argv(without_front(args))]


WITHHELD_ENV = "ROBOGLOT_PAGE_ADDRESSES"
"""What the page `roboglot ui` kept off a child's command line (`withheld`), as a JSON object of
each argument's place and its value as typed. The page sets it for its own children alone, and the
child takes it out of its environment before it reads a `.env` or starts a child of its own."""


def withheld(args: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """`args` as they may go on a child's command line, and the environment that gives the child
    the rest (`take_withheld`). Every user of a Linux machine can read a command line, and of the
    flags an address goes by, some have no variable a command reads in their place and the others
    one that only some pilots read, so the address itself goes by the environment, whichever flag
    it is for. The command line shows it with its credentials as `***`, as the record does. Where
    no address holds one, `args` come back as they were, with nothing to give."""
    if len(args) == 1:  # a check's request (`webui.probe`), one JSON object
        shown = [_shown_request(args[0])]
    else:
        shown = [
            redacted_url(arg) if i and args[i - 1] in URL_FLAGS else arg
            for i, arg in enumerate(args)
        ]
    held = {i: arg for i, arg in enumerate(args) if shown[i] != arg}
    return shown, {WITHHELD_ENV: json.dumps(held)} if held else {}


def _shown_request(text: str) -> str:
    """A check's request with the credentials in its address and its cameras' as `***`, or `text`
    as it is, where it holds none or is no request."""
    try:
        request = json.loads(text)
    except ValueError:
        return text
    if not isinstance(request, dict):
        return text
    shown = dict(request)
    if isinstance(request.get("address"), str):
        shown["address"] = redacted_url(request["address"])
    if isinstance(request.get("camera_url"), list):
        shown["camera_url"] = [redacted_url(str(url)) for url in request["camera_url"]]
    return text if shown == request else json.dumps(shown)


def take_withheld() -> None:
    """Put back into `sys.argv` what the page kept off it (`withheld`): called by what the page
    starts, before anything reads the command line."""
    for place, typed in json.loads(os.environ.pop(WITHHELD_ENV, "{}")).items():
        sys.argv[1 + int(place)] = typed


def command_text(argv: Sequence[str] | None = None) -> str:
    """The same thing as one line, quoted so a reader can see where an argument ends.

    `shlex.join` on every platform, including Windows, where it is not what `cmd` would want
    back. This is a record of what was run and not a script to re-run it: one quoting style
    everywhere means a command copied out of a Linux run directory reads the same as one
    copied off the bench laptop.
    """
    return shlex.join(command_line(argv))
