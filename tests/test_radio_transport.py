"""Talk's one way out: `ble://` to a link, `http://` to an inbox over the LAN, nothing else; and
the line between a host that never answered, which is tried again, and one that said no."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from roboglot.passport import fetch
from roboglot.passport.errors import PassportError
from roboglot.radio.links import LinkDown
from roboglot.radio.transport import Transports, http_post
from tests.support import unused_port


class Inbox(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        kind = self.headers["Content-Type"]
        reply = f"{kind}:{body.decode()}".encode()
        self.send_response(200 if self.path.endswith("/inbox") else 404)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def inbox() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Inbox)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


class Link:
    def __init__(self) -> None:
        self.posted: list[tuple[str, str]] = []

    def post(self, route: str, wire: str) -> tuple[int, str | None]:
        self.posted.append((route, wire))
        return 204, None


def test_each_route_goes_its_own_way_and_no_other() -> None:
    sent: list[tuple[str, str]] = []
    link = Link()
    transports = Transports(http=lambda r, w: sent.append((r, w)) or (200, "ok"), link=link)  # type: ignore[arg-type,func-returns-value]
    assert transports.post("ble://0000abcd", "a.b.c") == (204, None)
    assert transports.post("http://10.0.0.2:8790/robot-passport/inbox", "a.b.c") == (200, "ok")
    assert link.posted == [("ble://0000abcd", "a.b.c")]
    assert sent == [("http://10.0.0.2:8790/robot-passport/inbox", "a.b.c")]
    for elsewhere in ("mqtt://broker/x", "file:///etc/passwd", "ble:0000abcd"):
        with pytest.raises(PassportError, match="not a route") as refused:
            transports.post(elsewhere, "a.b.c")
        assert refused.value.rule == "6.2"
    with pytest.raises(LinkDown, match="no radio"):
        Transports(http=lambda r, w: (200, None)).post("ble://0000abcd", "a.b.c")


def test_a_message_goes_to_an_http_inbox_labelled_as_what_it_is(inbox: str) -> None:
    assert http_post(f"{inbox}/robot-passport/inbox", "h.p.s") == (200, "application/jose:h.p.s")
    assert http_post(f"{inbox}/robot-passport/inbox", '{"a":1}') == (
        200,
        'application/json:{"a":1}',
    )
    status, _reply = http_post(f"{inbox}/elsewhere", "h.p.s")
    assert status == 404


def test_a_host_that_never_answers_is_unreachable_and_one_that_says_no_is_not(inbox: str) -> None:
    with pytest.raises(fetch.Unreachable, match="could not be reached") as nobody:
        http_post(f"http://127.0.0.1:{unused_port()}/robot-passport/inbox", "h.p.s")
    assert nobody.value.rule == "5.7"
    # a host that takes the connection and then says nothing at all
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen()
    try:
        with pytest.raises(fetch.Unreachable, match="took more than"):
            fetch.fetch(f"http://127.0.0.1:{silent.getsockname()[1]}/x", timeout=0.3)
    finally:
        silent.close()
    with pytest.raises(fetch.HttpStatus) as answered:
        fetch.fetch(f"{inbox}/robot-passport.json")
    assert not isinstance(answered.value, fetch.Unreachable)


def test_a_passport_url_is_quoted_without_its_password() -> None:
    """A passport served behind a password is read with it in its url, and a wrong one is
    answered 401, which the refusal quoted with the url whole. Both refusals quote the url as
    the run's record has it."""
    said = str(fetch.HttpStatus("https://rok:s3cret-passport@duck.example/p.json", 401, "No"))
    assert "s3cret-passport" not in said and "https://***@duck.example/p.json" in said, said
    with pytest.raises(PassportError) as refused:
        fetch.target("ftp://rok:s3cret-passport@duck.example/p.json")
    assert "s3cret-passport" not in str(refused.value), str(refused.value)


def test_a_passport_url_with_an_at_sign_after_a_colon_in_its_query_is_read() -> None:
    """A `:` and then an `@` in the query read as a userinfo by hand, and the url was refused as
    one that carries a user name, quoting `'http://***@ops'` (the third refuter pass, T3). The
    parser finds no userinfo in it, and it is fetched as it was typed."""
    url = "http://10.0.0.5:8790/.well-known/robot-passport.json?since=12:00&by=@ops"
    assert fetch.target(url) == url


@pytest.fixture
def no_host(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Every connect refused, as a host that is down refuses one, and each asked remembered."""
    asked: list[tuple[str, int]] = []

    def refuse(address: tuple[str, int], *_args: object, **_kwargs: object) -> socket.socket:
        asked.append(address)
        raise ConnectionRefusedError(10061, "No connection could be made")

    monkeypatch.setattr(fetch.socket, "create_connection", refuse)
    return asked


@pytest.mark.parametrize(
    ("url", "secret", "connects"),
    [
        (
            "https://rok:s3cret-in-the-url@127.0.0.1:9/.well-known/robot-passport.json",
            "s3cret-in-the-url",
            False,
        ),
        (
            "http://127.0.0.1:9/.well-known/robot-passport.json?token=t0k3n-in-the-query",
            "t0k3n-in-the-query",
            True,
        ),
    ],
    ids=["carries-a-user-name", "unreachable-with-a-token"],
)
def test_every_passport_refusal_quotes_no_credential_from_its_url(
    url: str, secret: str, connects: bool, no_host: list[tuple[str, int]]
) -> None:
    """A url that carries a user name is refused before anything connects, and that refusal is
    the first a password in it meets; a host that is down is refused as unreachable, its
    `?token=` and all. Both quoted the url as typed. Every message that names a url quotes it as
    the run's record has it now."""
    with pytest.raises(PassportError) as refused:
        fetch.fetch(url)
    assert bool(no_host) is connects
    assert secret not in str(refused.value), str(refused.value)


@pytest.mark.parametrize(
    ("url", "secret"),
    [
        ("https://rok:s3cret-in-the-url@127.0.0.1:9/", "s3cret-in-the-url"),
        ("http://127.0.0.1:9/?token=t0k3n-in-the-query", "t0k3n-in-the-query"),
    ],
    ids=["a-password", "a-token"],
)
def test_passport_check_prints_no_credential_from_the_url_it_refuses(
    url: str, secret: str, no_host: list[tuple[str, int]]
) -> None:
    """The same refusals end to end: `roboglot passport check URL` prints them as `refused
    under 5.7: ...` on a terminal a person may be sharing. Rich folds a long line wherever it
    likes, a url included, so the output is read with its whitespace taken out."""
    from typer.testing import CliRunner

    from roboglot.cli import app

    result = CliRunner().invoke(app, ["passport", "check", url], input="")
    assert result.exit_code == 1, result.output
    assert "refused under" in result.output, result.output
    assert secret not in "".join(result.output.split()), result.output


@pytest.mark.parametrize("mark", ["#", "?", "/"])
def test_passport_check_prints_no_half_of_a_password_the_parser_splits(
    mark: str, no_host: list[tuple[str, int]]
) -> None:
    """A password with an unencoded `#` is a fragment to the parser: the url was rebuilt
    without it, `https://rok:pa/...`, its port `pa` failed, and the refusal quoted that url and
    the parser's own words about the port, the password's first half twice. A url with a
    userinfo is refused as one before the parser reads it, and no refusal quotes the parser."""
    from typer.testing import CliRunner

    from roboglot.cli import app

    url = f"https://rok:s3cretA{mark}s3cretB@127.0.0.1:9/"
    result = CliRunner().invoke(app, ["passport", "check", url], input="")
    flat = "".join(result.output.split())
    assert result.exit_code == 1, result.output
    assert "s3cretA" not in flat and "s3cretB" not in flat, result.output
    assert no_host == [], "refused before anything connects"


def test_a_port_the_parser_cannot_read_is_refused_without_its_words(
    no_host: list[tuple[str, int]],
) -> None:
    """Handed to the reader with no `target()` in front, `https://rok:pa#ss@host/` still reads
    as the port `pa`, and the refusal quoted the parser's own sentence about it, `Port could not
    be cast to integer value as 'pa'`, half the password. It says what is wrong in its own words."""
    with pytest.raises(PassportError) as refused:
        fetch.fetch("https://rok:s3cretA#s3cretB@127.0.0.1:9/robot-passport.json")
    said = str(refused.value)
    assert "s3cretA" not in said and "s3cretB" not in said, said
    assert "its port is not a number" in said, said
