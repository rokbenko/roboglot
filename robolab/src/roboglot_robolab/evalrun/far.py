"""The runner's two uses of the far end's wire: to watch, and once an episode, to say `end`."""

from __future__ import annotations

import contextlib
import socket
import time
from typing import Any

from roboglot_robolab.farend.wirecodec import (
    WIRE,
    Message,
    Refused,
    Status,
    WireError,
    encode,
    receive,
)

WHO = "roboglot-robolab run"
"""What the runner calls itself in the hello, and so in the far end's log. `timing` leaves out what
was asked under this name, and under the keeper's: neither is the pilot."""
NOT_THE_PILOT = (WHO, "keeper")

ANSWER_S = 15.0
"""How long the far end may take to answer a hello or a status. Its wire answers both at once,
whatever the engine does, so this is a machine under load."""
END_S = 180.0
"""How long it may take to answer `end`, which the engine takes up once the move it plays is over:
four simulated seconds at most, which a slow simulator plays in many of the clock's."""
SEAT_S = 60.0
"""How long the runner waits for the pilot's seat to say `end`. The session that had it is dead by
then, and its connection's end is all that is on its way."""


class Gone(Exception):
    """The far end does not answer: its engine has ended, or hangs."""


class Line:
    """One connection to the far end, in either role."""

    def __init__(self, port: int, *, role: str = "watch", timeout: float = ANSWER_S) -> None:
        self._asked = 0
        try:
            self._sock = socket.create_connection(("127.0.0.1", port), timeout)
        except OSError as e:
            raise Gone(f"nothing answers on port {port}: {e}") from e
        try:
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.welcome = self._ask("hello", wire=WIRE, role=role, who=WHO).header
            self.first = Status.from_header(self.welcome.get("status") or {})
            """The status the welcome carried."""
        except BaseException:
            self.close()
            raise

    def _ask(self, kind: str, **said: Any) -> Message:
        self._asked += 1
        try:
            self._sock.sendall(encode(kind, self._asked, said))
            answer = receive(self._sock)
        except (OSError, WireError) as e:
            raise Gone(f"the far end did not answer `{kind}`: {e}") from e
        if answer is None:
            raise Gone(f"the far end hung up on `{kind}`")
        if answer.kind == "refused":
            raise Refused(str(answer.header.get("code")), str(answer.header.get("why")))
        return answer

    def status(self) -> Status:
        try:
            return Status.from_header(self._ask("status").header)
        except WireError as e:
            raise Gone(str(e)) from e

    def end(self, episode: int, why: str) -> None:
        self._sock.settimeout(END_S)
        self._ask("end", episode=episode, why=why)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._sock.close()

    def __enter__(self) -> Line:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def say_end(port: int, episode: int, why: str, *, seat_s: float = SEAT_S) -> bool:
    """Ends the episode as its pilot, and answers whether there was still one to end. The engine
    holds still from then on until the episode's own time is up, and writes its row as ever."""
    by = time.monotonic() + seat_s
    while True:
        try:
            with Line(port, role="pilot") as line:
                if line.first.episode != episode or line.first.phase != "running":
                    return False
                line.end(episode, why)
                return True
        except Refused as e:
            if e.code in ("episode_over", "closing", "no_episode"):
                return False
            if e.code != "busy" or time.monotonic() > by:
                raise Gone(f"the far end would not take `end`: {e.why}") from e
            time.sleep(0.2)


__all__ = ["NOT_THE_PILOT", "WHO", "Gone", "Line", "say_end"]
