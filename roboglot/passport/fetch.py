"""Fetching a passport the way spec section 5.7 allows: no redirects, a byte budget, five seconds.

A reader that followed a passport wherever it pointed would turn every robot on a network into
a way to probe that network. This fetches exactly one URL, the one it was given, and nothing a
response names.

It speaks just enough HTTP itself, one HTTP/1.0 GET with the connection closed after it, rather
than through urllib, because the limits have to hold for the whole exchange. urllib's timeout
is per read, so a server dripping a byte at a time could hold a reader for minutes, and its
parser reads headers and interim responses before it counts a byte of the body. Here one clock
and one budget cover everything from the name's lookup, through every address tried and the TLS
handshake, to the last byte."""

from __future__ import annotations

import ipaddress
import re
import select
import socket
import ssl
import threading
import time
from typing import Any
from urllib.parse import SplitResult, urlsplit, urlunsplit

from roboglot.passport import jws
from roboglot.passport.errors import PassportError

HIDDEN = "***"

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
"""Query parameter names whose value a refusal replaces, matched case-insensitively: the core's
`roboglot.command.SECRET_QUERY_KEYS`, kept here for the reason `_shown` is, and held equal to it
by `tests/test_passport_isolation.py`."""


_STRIPPED = "".join(chr(code) for code in range(0x21))
"""What the parser strips from the start of a url before it reads one: the C0 controls and the
space."""

_REMOVED = "\t\r\n"
"""What the parser takes out of a url wherever it stands, before it reads one."""


def _query_name(pair: str) -> str:
    """The name half of one `a=b`, folded for comparison, as the parser reads it: without a tab
    or a line break in it. A pair with no `=` is all name."""
    name = pair.split("=", 1)[0]
    for removed in _REMOVED:
        name = name.replace(removed, "")
    return name.lower()


def _redacted_query(query: str) -> str:
    """`query` with the value of every pair named in `SECRET_QUERY_KEYS` replaced, the rest as
    typed: split by hand, as the core's rule splits it, since `parse_qsl` percent-decodes."""
    pairs = query.split("&")
    if not any(_query_name(pair) in SECRET_QUERY_KEYS for pair in pairs):
        return query
    return "&".join(
        f"{pair.split('=', 1)[0]}={HIDDEN}" if _query_name(pair) in SECRET_QUERY_KEYS else pair
        for pair in pairs
    )


_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
"""A URL's scheme and its `:`, at the very start of a value."""


def _authority_start(url: str) -> int:
    """Where the authority of a url as typed begins: after `scheme://`, a bare `//`, the
    one-slash typo `scheme:/`, or at the start, where it has no scheme."""
    if url.startswith("//"):
        return 2
    scheme = _SCHEME.match(url)
    if scheme is not None:
        if url.startswith("//", scheme.end()):
            return scheme.end() + 2
        if url.startswith("/", scheme.end()):
            return scheme.end() + 1
    return 0


def _as_read(url: str) -> SplitResult | None:
    """`url` as the parser reads it, or None where it raises, finds no host, or finds a port that
    is not a number from 0 to 65535: the core's `roboglot.command.as_a_client_reads`."""
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises for a port that is not a number, or out of range
    except ValueError:
        return None
    return parts if parts.hostname else None


def _without_userinfo(url: str) -> str:
    """`url` with its userinfo replaced, user name and password: the one the parser reads, found
    in the text as typed, up to the last `@` where another follows it, or, where it cannot read
    the url, the one a person typed (`_without_userinfo_by_hand`). A url with neither comes back
    as it was."""
    parts = _as_read(url)
    if parts is None:
        return _without_userinfo_by_hand(url)
    if "@" not in parts.netloc:
        return url
    # the parser reads the text with its start stripped and every tab and line break taken out
    lead = len(url) - len(url.lstrip(_STRIPPED))
    kept = [i for i in range(lead, len(url)) if url[i] not in _REMOVED]
    start = len(parts.scheme) + 3 if parts.scheme else 2
    if "".join(url[i] for i in kept[start : start + len(parts.netloc)]) != parts.netloc:
        return _without_userinfo_by_hand(url)
    return f"{url[: kept[start]]}{HIDDEN}{url[url.rindex('@') :]}"


def _without_userinfo_by_hand(url: str) -> str:
    """`url`, one the parser cannot read, with everything from its authority's start to the last
    `@` that has a `:` before it, or that comes before the authority's first `/`, `?` or `#`,
    replaced: the userinfo as a person typed it, whatever the password holds."""
    start = _authority_start(url)
    rest = url[start:]
    colon = rest.find(":")
    ends = [i for i in (rest.find("/"), rest.find("?"), rest.find("#")) if i != -1]
    authority_end = min(ends) if ends else len(rest)
    cut = -1
    for i, char in enumerate(rest):
        if char == "@" and (0 <= colon < i or i < authority_end):
            cut = i
    if cut == -1:
        return url
    return f"{url[:start]}{HIDDEN}@{rest[cut + 1 :]}"


def _shown(url: str) -> str:
    """`url` as a message quotes it, with its credentials taken out: a passport served behind a
    password is read with it in its url, or with a token in its query. This package imports
    only itself, the standard library and `cryptography` (`tests/test_passport_isolation.py`),
    so this is `roboglot.command.redacted_url`'s rule, kept here and held equal to it there: the
    userinfo goes whole, user name and password (`_without_userinfo`), and so does the value of
    every query parameter named in `SECRET_QUERY_KEYS`. Nothing is rebuilt through the parser, so
    a url with no credential comes back as it was."""
    shown = _without_userinfo(url)
    head, hashed, fragment = shown.partition("#")
    head, asked, query = head.partition("?")
    if not asked:
        return shown
    return f"{head}{asked}{_redacted_query(query)}{hashed}{fragment}"


WELL_KNOWN_JSON = "/.well-known/robot-passport.json"
WELL_KNOWN_JWS = "/.well-known/robot-passport.jws"
FETCH_TIMEOUT_S = 5.0
#: The most a reader reads of a passport: the JWS of the largest passport there may be, 8,192
#: bytes made a third longer by base64url, with a header and a signature (spec 5.7).
MAX_WIRE_BYTES = 12_288
#: The most a reader reads of a response's status line and headers, all of them together.
HEADER_BYTES = 8_192
_STATUS = re.compile(rb"^HTTP/1\.[01] ([1-5][0-9][0-9])(?: ([^\r\n]*))?$")
_REDIRECTS = (301, 302, 303, 307, 308)
#: The reader's one clock, and how a socket is made: what a test replaces to run a slow host on
#: a clock it moves.
_now = time.monotonic
_new_socket = socket.socket


class Unreachable(PassportError):
    """A host that could not be reached, or did not answer within the reader's time: no answer
    at all, which is worth trying again later, where a refusal is an answer (spec 5.7)."""

    def __init__(self, message: str) -> None:
        super().__init__("5.7", message)


class HttpStatus(PassportError):
    """A host that answered, with a status other than 200."""

    def __init__(self, url: str, status: int, reason: str) -> None:
        # quoted as the run's record has it: a passport behind a password answers 401 to a
        # wrong one, typed into the very url this quotes
        super().__init__("5.7", f"{_shown(url)} answered {status} {reason}".rstrip())
        self.status = status


def target(text: str) -> str:
    """The URL to fetch for one a person typed (spec 5.1). A bare host, `http://10.0.0.5:8790`,
    means its well-known URL, and a fragment, which never travels to a server, is dropped.

    One that carries a userinfo, by the rule a message quotes it by (`_without_userinfo`), is
    refused here, before the url is rebuilt: a password with an unencoded `#` in it is a fragment
    to the parser, and the url rebuilt without it kept the password's first half where a port
    belongs, which the refusals then quoted twice."""
    if _without_userinfo(text.strip()) != text.strip():
        raise PassportError(
            "5.7", f"{_shown(text.strip())!r} carries a user name, which a reader never sends"
        )
    parts = urlsplit(text.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise PassportError("5.7", f"{_shown(text)!r} is not an http or https URL")
    path = parts.path if parts.path not in ("", "/") else WELL_KNOWN_JSON
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def fetch(url: str, *, limit: int = MAX_WIRE_BYTES, timeout: float = FETCH_TIMEOUT_S) -> bytes:
    """The body at `url`, at most `limit` bytes and all of it within `timeout` seconds, or a
    `PassportError` saying why not."""
    status, reason, headers, body = _exchange("GET", url, None, "", limit, timeout)
    if status in _REDIRECTS:
        where = headers.get("location", "somewhere else")
        raise PassportError(
            "5.7", f"it redirects to {_shown(where)}, and a reader follows no redirects"
        )
    if status != 200:
        raise HttpStatus(url, status, reason)
    if len(body) > limit:
        raise PassportError(
            "rule 1", f"{_shown(url)} sent more than the {limit} bytes a reader accepts"
        )
    return body


def post(
    url: str, data: bytes, kind: str, *, limit: int, timeout: float = FETCH_TIMEOUT_S
) -> tuple[int, bytes]:
    """`data` posted to a talk inbox at `url` (spec 6.2): the status and the reply, whatever the
    status, since 204, 403 and 429 are answers and not failures. The same clock and budget hold
    as for a fetch, and a redirect is refused the same way."""
    status, _reason, headers, body = _exchange("POST", url, data, kind, limit, timeout)
    if status in _REDIRECTS:
        where = headers.get("location", "somewhere else")
        raise PassportError(
            "6.2", f"it redirects to {_shown(where)}, and talk follows no redirects"
        )
    if len(body) > limit:
        raise PassportError(
            "6.1", f"{_shown(url)} answered with more than the {limit} bytes a reply has"
        )
    return status, body


def _exchange(
    method: str, url: str, data: bytes | None, kind: str, limit: int, timeout: float
) -> tuple[int, str, dict[str, str], bytes]:
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError as e:
        # not the parser's own words, which quote the port as typed, and a port can be half a
        # password the parser split off
        raise PassportError(
            "5.7", f"{_shown(url)!r} is not a URL a reader can fetch: its port is not a number"
        ) from e
    host = parts.hostname
    if parts.scheme not in ("http", "https") or not host:
        raise PassportError("5.7", f"{_shown(url)!r} is not an http or https URL")
    if parts.username is not None or parts.password is not None:
        raise PassportError(
            "5.7", f"{_shown(url)!r} carries a user name, which a reader never sends"
        )
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    if not path.isascii() or any(c in path for c in " \r\n"):
        raise PassportError("5.7", f"{_shown(url)!r} has a path a request cannot carry as it is")
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority += f":{port}"
    head = (
        f"{method} {path} HTTP/1.0\r\nHost: {authority}\r\n"
        "Accept: application/jose, application/json\r\nUser-Agent: roboglot\r\n"
    )
    if data is not None:
        head += f"Content-Type: {kind}\r\nContent-Length: {len(data)}\r\n"
    request = (head + "\r\n").encode("ascii") + (data or b"")
    deadline = _now() + timeout
    try:
        raw = _connect(
            host, port or (443 if parts.scheme == "https" else 80), deadline, url, timeout
        )
        sock = raw
        try:
            if parts.scheme == "https":
                context = ssl.create_default_context()
                # Python has refused anything older since 3.10, and this says so where it is used:
                # a floor a reader, and a scanner, can see without knowing which Python runs it
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                # the TLS socket takes over the connection, so it is the one to close
                sock = context.wrap_socket(raw, server_hostname=host, do_handshake_on_connect=False)
                _handshake(sock, deadline, url, timeout)
            sock.settimeout(_left(deadline, url, timeout))
            sock.sendall(request)
            answer = _read(sock, HEADER_BYTES + limit + 1, deadline, url, timeout)
        finally:
            sock.close()
            raw.close()
    except PassportError:
        raise
    except OSError as e:
        raise Unreachable(f"{_shown(url)} could not be reached: {e}") from e
    return _parse(answer, url)


def _left(deadline: float, url: str, timeout: float) -> float:
    """What is left of the reader's one clock, or the refusal once nothing is."""
    left = deadline - _now()
    if left <= 0:
        raise Unreachable(f"{_shown(url)} took more than the {timeout:g} s a reader waits")
    return left


def _connect(host: str, port: int, deadline: float, url: str, timeout: float) -> socket.socket:
    """A connection to `host`, its name looked up and each address it has tried in turn, all of
    it inside the deadline. `socket.create_connection` looks a name up with no timeout at all
    and gives every address the whole timeout again."""
    last: OSError | None = None
    for family, kind, proto, _canonical, address in _lookup(host, port, deadline, url, timeout):
        left = _left(deadline, url, timeout)
        sock = _new_socket(family, kind, proto)
        try:
            sock.settimeout(left)
            sock.connect(address)
        except OSError as e:
            sock.close()
            last = e
            continue
        return sock
    raise last or OSError(f"{host} has no address")


def _lookup(host: str, port: int, deadline: float, url: str, timeout: float) -> list[Any]:
    """`getaddrinfo` for `host`, waited on for what is left of the deadline. An address needs no
    lookup and is answered at once, so talk's posts, which go to addresses, start no thread. A
    name is looked up on a thread of its own, since the resolver takes no timeout; one that
    outlives the deadline is left to finish by itself, and what it finds is dropped."""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass  # a name, looked up below
    else:
        return list(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
    found: list[Any] = []
    failed: list[BaseException] = []

    def look() -> None:
        try:
            found.extend(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except Exception as e:  # handed to the caller, which raises it as its own
            failed.append(e)

    thread = threading.Thread(target=look, name="roboglot-passport-lookup", daemon=True)
    thread.start()
    thread.join(_left(deadline, url, timeout))
    if thread.is_alive():
        raise Unreachable(f"{_shown(url)} took more than the {timeout:g} s a reader waits")
    if failed:
        raise failed[0]
    return found


def _handshake(sock: ssl.SSLSocket, deadline: float, url: str, timeout: float) -> None:
    """The TLS handshake, inside the deadline. With a timeout set once, each read of it gets the
    whole of that again, so a server that sent its part a byte at a time held the reader for as
    long as it liked; here the socket waits only for what is left, every time it waits."""
    sock.setblocking(False)
    while True:
        try:
            sock.do_handshake()
            return
        except ssl.SSLWantReadError:
            reading = True
        except ssl.SSLWantWriteError:
            reading = False
        left = _left(deadline, url, timeout)
        ready = select.select([sock] if reading else [], [] if reading else [sock], [], left)
        if not any(ready):
            raise Unreachable(f"{_shown(url)} took more than the {timeout:g} s a reader waits")


def _read(sock: socket.socket, budget: int, deadline: float, url: str, timeout: float) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        left = deadline - _now()
        if left <= 0:
            raise Unreachable(f"{_shown(url)} took more than the {timeout:g} s a reader waits")
        sock.settimeout(left)
        try:
            chunk = sock.recv(min(65_536, budget - total))
        except TimeoutError as e:
            raise Unreachable(
                f"{_shown(url)} took more than the {timeout:g} s a reader waits"
            ) from e
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        total += len(chunk)
        if total >= budget:
            raise PassportError(
                "rule 1", f"{_shown(url)} sent more than a reader reads of a passport"
            )


def _parse(data: bytes, url: str) -> tuple[int, str, dict[str, str], bytes]:
    """A response's status, reason, headers and body, or a refusal for one that is not HTTP."""
    head, blank, body = data.partition(b"\r\n\r\n")
    if not blank:
        if len(data) >= HEADER_BYTES:
            raise PassportError("5.7", f"{_shown(url)} sent more headers than a reader reads")
        raise PassportError("5.7", f"{_shown(url)} did not answer in HTTP, or stopped partway")
    if len(head) > HEADER_BYTES:
        raise PassportError("5.7", f"{_shown(url)} sent more headers than a reader reads")
    status_line, *lines = head.split(b"\r\n")
    match = _STATUS.match(status_line)
    if match is None:
        raise PassportError("5.7", f"{_shown(url)} did not answer in HTTP")
    headers: dict[str, str] = {}
    for line in lines:
        name, colon, value = line.partition(b":")
        if not colon:
            raise PassportError("5.7", f"{_shown(url)} sent a header that is not a header")
        key = name.strip().decode("latin-1").lower()
        text = value.strip().decode("latin-1")
        if key in headers and headers[key] != text and key in ("content-length", "location"):
            raise PassportError("5.7", f"{_shown(url)} sent two different {key} headers")
        headers[key] = text
    if headers.get("transfer-encoding", "").lower() == "chunked":
        body = _dechunk(body, url)
    elif "content-length" in headers:
        length = headers["content-length"]
        # headers are read as Latin-1, where a superscript digit passes `isdigit` and not `int`
        if not (length.isascii() and length.isdigit()):
            raise PassportError("5.7", f"{_shown(url)} sent a Content-Length that is not a number")
        # a zero in front of a number is no length anybody sends; and past a few thousand
        # digits `int` raises, while no body is longer than the whole answer, so a length with
        # more digits than that has is more than was sent, read or not
        if len(length) > 1 and length[0] == "0":
            raise PassportError("5.7", f"{_shown(url)} sent a Content-Length padded with zeros")
        if len(length) > len(str(len(data))) or len(body) < int(length):
            raise PassportError("5.7", f"{_shown(url)} closed before it sent all it said it would")
        body = body[: int(length)]
    return int(match.group(1)), (match.group(2) or b"").decode("latin-1"), headers, body


def _dechunk(body: bytes, url: str) -> bytes:
    """A body in HTTP/1.1 chunks, which a server should not send an HTTP/1.0 request but some do."""
    out = bytearray()
    rest = body
    while True:
        line, newline, rest = rest.partition(b"\r\n")
        size_text = line.split(b";", 1)[0].strip()
        if not newline or not re.fullmatch(rb"[0-9A-Fa-f]{1,8}", size_text):
            raise PassportError("5.7", f"{_shown(url)} sent chunks a reader cannot follow")
        size = int(size_text, 16)
        if size == 0:
            return bytes(out)
        if len(rest) < size + 2:
            raise PassportError("5.7", f"{_shown(url)} closed before it sent all it said it would")
        out += rest[:size]
        rest = rest[size + 2 :]


def fetch_passport(url: str, *, timeout: float = FETCH_TIMEOUT_S) -> bytes:
    """A passport at `url`, signed when it can be: for a `robot-passport.json`, the `.jws` beside
    it on the same host is asked for first, since a reader that verifies uses the JWS (spec 5.1),
    and the JSON is fetched only when the host has no JWS. Nothing else is ever fetched.

    What a `.jws` URL serves has to be a JWS. Otherwise a host could answer the signed URL with
    the unsigned document, and a reader that took it would have been talked down from a signed
    passport to a claim without being told."""
    parts = urlsplit(url)
    if parts.path.endswith("robot-passport.json"):
        signed = urlunsplit(
            (parts.scheme, parts.netloc, parts.path[: -len("json")] + "jws", parts.query, "")
        )
        try:
            return _signed(signed, fetch(signed, timeout=timeout))
        except HttpStatus as e:
            if e.status != 404:
                raise
    body = fetch(url, timeout=timeout)
    return _signed(url, body) if parts.path.endswith(".jws") else body


def _signed(url: str, body: bytes) -> bytes:
    if not jws.looks_like_jws(body.decode("utf-8", errors="replace")):
        raise PassportError(
            "4.4", f"{_shown(url)} is where a signed passport belongs, and it served none"
        )
    return body
