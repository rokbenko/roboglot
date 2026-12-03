"""What the stand-ins for Anthropic's and Google's own APIs share: a server on 127.0.0.1 that
answers from a list and records every request as it arrived.

Standard library only, so it runs wherever the suite does. `fake_anthropic_api.py` and
`fake_gemini_api.py` say which route is served and what each answer looks like. A test hands over
the answers it wants, one per request and in order, and reads the requests back.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Self


@dataclass(frozen=True)
class Answer:
    """One answer: a status, a JSON body and the headers beside it, or the connection closed with
    no status line at all (`dropped`), as a server that went away mid-request leaves it, or held
    open with nothing said until the stand-in stops (`silent`)."""

    status: int = 200
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    dropped: bool = False
    silent: bool = False


def redirect(status: int, url: str) -> Answer:
    """A redirect to `url`, which is where a client that followed it would send the request."""
    return Answer(status, None, {"Location": url})


@dataclass(frozen=True)
class Received:
    """One request: the method, the path, the query beside it, the headers with their names in
    lower case, and the body as bytes."""

    method: str
    path: str
    query: str
    headers: dict[str, str]
    raw: bytes

    @property
    def body(self) -> Any:
        return json.loads(self.raw)


class StandIn:
    """A vendor's API as a context manager, on a free port of 127.0.0.1. One request more than it
    was given answers for is a 500 that says so."""

    def __init__(self, answers: Iterable[Answer] = ()) -> None:
        self.answers = list(answers)
        self.requests: list[Received] = []
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._server: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self._server is not None, "start the stand-in first"
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def unscripted(self, request: Received) -> Answer | None:
        """The vendor's own answer to a request no test scripts, a wrong route or no key, which
        takes none from the list."""
        raise NotImplementedError

    def ran_out(self) -> Answer:
        raise NotImplementedError

    def finished(self, request: Received, body: Any) -> Any:
        """A scripted body with what only the request says filled in."""
        return body

    def _answer(self, request: Received) -> Answer:
        with self._lock:
            self.requests.append(request)
            if (refused := self.unscripted(request)) is not None:
                return refused
            return self.answers.pop(0) if self.answers else self.ran_out()

    def __enter__(self) -> Self:
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path, _, query = self.path.partition("?")
                headers = {name.lower(): value for name, value in self.headers.items()}
                request = Received(self.command, path, query, headers, raw)
                answer = stand_in._answer(request)
                if answer.silent:
                    stand_in._stopped.wait()
                if answer.dropped or answer.silent:
                    self.close_connection = True
                    return
                body = stand_in.finished(request, answer.body)
                payload = b"" if body is None else json.dumps(body).encode("utf-8")
                self.send_response(answer.status)
                for name, value in answer.headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _serve

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stopped.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
