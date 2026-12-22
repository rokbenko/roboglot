"""The runner's side of a kept command: `keeper.py` says what a keeper is and why there is one."""

from __future__ import annotations

import base64
import contextlib
import os
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

KEEPER = Path(__file__).with_name("keeper.py")

STOP_S = 20.0
"""How long a keeper may take to go once it has been told to stop. It kills and does not ask, so
this is a machine under load and not a command that says goodbye."""


def _apart() -> dict[str, Any]:
    """How a keeper is started so that the terminal's Ctrl-C reaches the runner alone, which then
    decides what becomes of what is in the air."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


class Kept:
    """A command under its keeper. Its pipes are the command's own, and its exit code too."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path | None = None,
        stdout: int | IO[bytes] | None = None,
        stderr: int | IO[bytes] | None = None,
        feed: bool = False,
        options: Sequence[str] = (),
    ) -> None:
        """`feed` gives the command a standard input that stays open, for `say`, and for an engine
        that ends when it closes. Without it the command reads nothing. `options` are the
        keeper's."""
        self.command = list(command)
        self._speaking = threading.Lock()
        self._proc: subprocess.Popen[bytes] = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(KEEPER),
                *(["--feed"] if feed else []),
                *options,
                "--",
                *command,
            ],
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            env=dict(env),
            cwd=None if cwd is None else os.fspath(cwd),
            **_apart(),
        )

    @property
    def pid(self) -> int:
        """The keeper's own."""
        return self._proc.pid

    @property
    def stdout(self) -> IO[bytes]:
        assert self._proc.stdout is not None
        return self._proc.stdout

    @property
    def stderr(self) -> IO[bytes]:
        assert self._proc.stderr is not None
        return self._proc.stderr

    def poll(self) -> int | None:
        return self._proc.poll()

    def wait(self, timeout: float | None = None) -> int | None:
        """The exit code, or None where it still runs after `timeout` seconds."""
        try:
            return self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None

    def tell(self, line: str) -> None:
        """One line to the keeper. One that has gone hears nothing, and its exit code says why."""
        pipe = self._proc.stdin
        assert pipe is not None
        with self._speaking, contextlib.suppress(OSError, ValueError):
            pipe.write(line.encode("ascii") + b"\n")
            pipe.flush()

    def say(self, data: bytes) -> None:
        """Hands `data` to the command's standard input, where `feed` gave it one."""
        self.tell("say " + base64.b64encode(data).decode("ascii"))

    def hush(self) -> None:
        """Closes that input, once all that was said has been handed on."""
        self.tell("hush")

    def stop(self) -> int | None:
        """Ends the command and all it started, and returns once they are gone."""
        if self._proc.poll() is None:
            self.tell("stop")
            if self.wait(STOP_S) is None:
                self._proc.kill()
                self.wait(STOP_S)
        self.close()
        return self._proc.poll()

    def close(self) -> None:
        """Lets go of the pipe. On a command that still runs, this is what a runner's death is."""
        pipe = self._proc.stdin
        if pipe is not None:
            with self._speaking, contextlib.suppress(OSError, ValueError):
                pipe.close()


__all__ = ["KEEPER", "STOP_S", "Kept"]
