"""`robolab:mock`: the real transport over the real far end, with a small world behind it.

`FakeWorld` starts `farend/world.py` as a child process on this Python, reads the port off its
first line, and ends it with the transport. Nothing here answers for the simulator: what the mock
does, the world did (`farend/world.py`).

A child, and not a thread, because the far end is written for a process that is not Roboglot's, and
because a child is what a simulator is. It is started without a shell or a window, out of reach of
the terminal's Ctrl-C, which is Roboglot's to answer. Its end is its stdin's: that pipe is held here
and nowhere else, so a world whose parent is killed ends as one whose transport closes does, and
no system is left with one that nobody started.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from roboglot.transport.base import TransportError

PACKAGE = Path(__file__).resolve().parent
"""The folder the world's process finds `farend` in, as a simulator's Python does: with nothing of
Roboglot imported on the way."""
WORLD = ("-m", "farend.world", "--port", "0")
"""What the child runs, on a port the system picks."""
START_S = 180.0
"""How long the world has to print its first line. Only for one that hangs, since one that dies is
noticed at once: importing numpy alone took half a minute on a laptop with every core busy."""
END_S = 5.0
"""How long it has to end by itself once its stdin is closed, before it is killed."""
KILL_S = 5.0
"""How long the system has to take a killed one away."""
WORDS_S = 1.0
"""How long a world whose connection has just dropped has to be gone, for its last words to be read
as last ones: a process that is ending closes its sockets before it is over."""
POLL_S = 0.02
LAST_LINES = 12
"""How much of what it wrote to stderr is kept for its last words."""


class FakeWorld:
    """One world as a child process. `command` is what to run in place of this Python and
    `farend.world`, for a test's stand-in."""

    close_bound_s = END_S + KILL_S + 2 * WORDS_S

    def __init__(self, command: Sequence[str] | None = None) -> None:
        # -P keeps the folder Roboglot was started in off the child's path, where a file of the
        # person's called json.py would be imported for the library's; -u has its first line
        # leave it whether or not the world flushes
        self.command = list(command) if command else [sys.executable, "-P", "-u", *WORLD]
        self.process: subprocess.Popen[bytes] | None = None
        self._first: bytes | None = None
        """Its first line, or nothing at all where it closed its stdout before one, or None until
        either."""
        self._wrote: deque[str] = deque(maxlen=LAST_LINES)
        self._readers: list[threading.Thread] = []

    async def start(self) -> int:
        """Start it and return the port it listens on, or raise `TransportError` with its last
        words. One that is given up on, or whose start is cancelled, is ended first."""
        try:
            self._spawn()
            until = time.monotonic() + START_S
            while self._first is None:
                if time.monotonic() >= until:
                    late = f"the mock's world said no port within {START_S:g} s"
                    raise TransportError(await self._with_words(late))
                await asyncio.sleep(POLL_S)
            port = _port_in(self._first)
            if port is None:
                shown = self._first.decode("utf-8", "replace").strip()[:200]
                said = f"wrote {shown!r} where its port goes" if shown else "gave no port"
                raise TransportError(await self._with_words(f"the mock's world {said}"))
            return port
        except BaseException:
            await self.close()
            raise

    def _spawn(self) -> None:
        path = [str(PACKAGE), *filter(None, [os.environ.get("PYTHONPATH")])]
        apart: dict[str, Any] = {"start_new_session": True}
        if sys.platform == "win32":
            apart = {
                "creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            }
        try:
            self.process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(path)},
                **apart,
            )
        except OSError as e:
            raise TransportError(f"the mock's world did not start: {e}") from e
        assert self.process.stdout is not None and self.process.stderr is not None
        for read, stream in (
            (self._read_out, self.process.stdout),
            (self._read_err, self.process.stderr),
        ):
            reader = threading.Thread(target=read, args=(stream,), daemon=True)
            reader.name = f"roboglot-robolab-world-{read.__name__}"
            reader.start()
            self._readers.append(reader)

    def _read_out(self, stream: IO[bytes]) -> None:
        """Its first line, and then everything after it, so its stdout never fills up."""
        with contextlib.suppress(OSError, ValueError):  # closed while this read
            self._first = stream.readline(4096)
            while stream.read(65536):
                pass
        self._first = self._first or b""

    def _read_err(self, stream: IO[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError):
            while line := stream.readline(4096):
                if said := line.decode("utf-8", "replace").strip():
                    self._wrote.append(said[:500])

    async def _gone(self, within: float) -> bool:
        """Whether it has ended, within so many seconds. Looked at rather than waited for in a
        thread, so that a cancel ends the wait too."""
        process, until = self.process, time.monotonic() + within
        while process is not None and process.poll() is None:
            if time.monotonic() >= until:
                return False
            await asyncio.sleep(POLL_S)
        return True

    async def last_words(self) -> str | None:
        """How it ended and what it wrote to stderr last, or None while it runs."""
        if self.process is None or not await self._gone(WORDS_S):
            return None
        for reader in self._readers:  # its pipes have closed with it, so these end too
            reader.join(WORDS_S)
        wrote = " | ".join(self._wrote)
        ended = f"The mock's world has ended (exit {self.process.returncode})"
        return f"{ended}: {wrote}" if wrote else ended

    async def _with_words(self, why: str) -> str:
        words = await self.last_words() or " | ".join(self._wrote)
        return f"{why}. {words}" if words else why

    async def close(self) -> None:
        """Close its stdin, which is what it ends on, and kill what is left after `END_S`. Whoever
        cancels this gets a world that is dead all the same. Safe to call twice."""
        process = self.process
        if process is None:
            return
        try:
            if process.stdin is not None:
                with contextlib.suppress(OSError):
                    process.stdin.close()
            await self._gone(END_S)
        finally:
            _kill(process)
            for reader, stream in zip(
                self._readers, (process.stdout, process.stderr), strict=False
            ):
                reader.join(WORDS_S)
                if stream is not None and not reader.is_alive():  # or closing it would wait on it
                    stream.close()


def _port_in(line: bytes) -> int | None:
    """The port in the world's first line, `{"port": 54321, "pid": 1234}`, or None."""
    try:
        port = json.loads(line)["port"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    good = isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535
    return port if good else None


def _kill(process: subprocess.Popen[bytes]) -> None:
    """End a process that is still there, with what it started, and take it away. On POSIX it leads
    a session of its own, so the whole group goes; on Windows the launcher a virtual environment
    starts Python through takes its Python with it."""
    if process.poll() is not None:
        return
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(KILL_S)


__all__ = ["FakeWorld"]
