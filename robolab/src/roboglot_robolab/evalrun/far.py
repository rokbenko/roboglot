"""The runner's two uses of the far end's wire: to watch, and once an episode, to say `end`."""

from __future__ import annotations

import contextlib
import json
import socket
import time
from collections.abc import Mapping
from pathlib import Path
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


def not_asked_for(row: Mapping[str, Any]) -> bool:
    """Whether this row of the far end's log is an `act` that no LLM asked for: the half second for
    which the arm is held still at the start of an episode. It has a `why`, and no other `act` has
    one."""
    return row["kind"] == "act" and bool(row.get("why"))


ANSWER_S = 15.0
"""How long one hello or status is waited for. The far end answers both at once, whatever its engine
does, but for a library of the simulator's that works without letting go of Python's lock. So no
answer is no news, and the next look asks again."""
END_S = 180.0
"""How long it may take to answer `end`, which the engine takes up once the move it plays is over:
four simulated seconds at most, which a slow simulator plays in many of the clock's."""
SEAT_S = 60.0
"""How long the runner waits for the pilot's seat to say `end`. The session that had it is dead by
then, and its connection's end is all that is on its way."""


class Gone(Exception):
    """The far end does not answer. Its engine has ended, or hangs, or has it stand still."""


class Line:
    """One connection to the far end, in either role.

    One that had no answer is closed. The answer may come yet, and would be taken for the one to
    whatever was asked next. A watcher's next `status` opens another."""

    def __init__(self, port: int, *, role: str = "watch", timeout: float | None = None) -> None:
        self._port, self._role = port, role
        self._timeout = ANSWER_S if timeout is None else timeout
        self._sock: socket.socket | None = None
        self._asked = 0
        self.welcome: dict[str, Any] = {}
        self.first = self._open()
        """The status the first welcome carried."""

    def _open(self) -> Status:
        try:
            self._sock = socket.create_connection(("127.0.0.1", self._port), self._timeout)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as e:
            self.close()
            raise Gone(f"nothing answers on port {self._port}: {e}") from e
        try:
            self.welcome = dict(self._ask("hello", wire=WIRE, role=self._role, who=WHO).header)
            return Status.from_header(self.welcome.get("status") or {})
        except WireError as e:
            self.close()
            raise Gone(str(e)) from e
        except Refused:
            self.close()
            raise

    def _ask(self, kind: str, **said: Any) -> Message:
        assert self._sock is not None
        self._asked += 1
        try:
            self._sock.sendall(encode(kind, self._asked, said))
            answer = receive(self._sock)
        except (OSError, WireError) as e:
            self.close()
            raise Gone(f"the far end did not answer `{kind}`: {e}") from e
        if answer is None:
            self.close()
            raise Gone(f"the far end hung up on `{kind}`")
        if answer.kind == "refused":
            raise Refused(str(answer.header.get("code")), str(answer.header.get("why")))
        return answer

    def status(self) -> Status:
        if self._sock is None:
            return self._open()
        try:
            return Status.from_header(self._ask("status").header)
        except WireError as e:
            self.close()
            raise Gone(str(e)) from e

    def end(self, episode: int, why: str) -> None:
        assert self._sock is not None
        self._sock.settimeout(END_S)
        self._ask("end", episode=episode, why=why)

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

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
            if e.code != "busy":
                raise
            if time.monotonic() > by:
                raise Gone(f"the far end would not take `end`: {e.why}") from e
            time.sleep(0.2)


def read_log(path: Path) -> list[dict[str, Any]]:
    """The far end's log, less what is no whole line of it: the last one, where its engine was
    killed in the middle, and any other that the disk has spoiled. It is read for times once every
    episode is flown, and no verdict is in it, so a line less may not cost the whole pack."""
    try:
        lines = path.read_bytes().split(b"\n")
    except FileNotFoundError:
        return []
    found = []
    for line in lines[:-1]:
        with contextlib.suppress(ValueError):
            found.append(json.loads(line))
    return found


__all__ = ["NOT_THE_PILOT", "WHO", "Gone", "Line", "not_asked_for", "read_log", "say_end"]
