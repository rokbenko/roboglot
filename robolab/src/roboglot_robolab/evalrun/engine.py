"""One engine process: RoboLab, or the small world, flying the runs of one task.

The package's docstring lists the flags every engine takes and how it says it is ready."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .far import Gone, Line, read_log
from .keeper import LOCKED, rows_in, take_lock
from .kept import Kept
from .pilot import BILLINGS
from .rows import NAME

START_S = 1800.0
"""How long an engine may take until its port listens. Isaac Sim compiles its shaders the first
time it is started, which its own pages put at many minutes (reading)."""
LINGER_S = 1800.0
"""How long an engine whose runner died may take at least to write the row of the episode it had in
the air. It stands still until the task's own time limit, and a long one gets longer
(`keeper.HOLD`)."""
LEAVE_S = 60.0
"""How long an engine may take to close by itself after its last row. Every file is written by
then, so one that does not is ended."""


UNKNOWN = "unknown"
"""What an engine says of a version it could not find out."""
TRACEBACK = "Traceback (most recent call last):"


class EngineFailed(Exception):
    """The engine did not start, ended early, or hangs."""


def differ(one: Mapping[str, Any], other: Mapping[str, Any]) -> list[str]:
    """The names under which two starts of an engine say different versions. One that could not
    find a version out says nothing against the other."""
    return [
        name
        for name in sorted({*one, *other})
        if one.get(name) != other.get(name)
        and not any(str(said.get(name, "")).startswith(UNKNOWN) for said in (one, other))
    ]


def error_of(said: str) -> str:
    """The error that the last traceback in a program's words ends with, or nothing."""
    _, found, after = said.rpartition(TRACEBACK)
    lines = after.splitlines()[1:] if found else []
    return next((line for line in lines if line.strip() and not line[0].isspace()), "").strip()


def world() -> tuple[list[str], dict[str, str]]:
    """The small world as an engine: its command, and what its environment needs."""
    here = Path(__file__).resolve().parents[1]
    return [sys.executable, "-m", "farend.world"], {"PYTHONPATH": str(here)}


def engine_environment(base: Mapping[str, str], extra: Mapping[str, str]) -> dict[str, str]:
    """What an engine gets of the runner's environment: all of it, since a simulator needs more
    than anyone can list, but for whatever has to do with Claude Code, and for every credential that
    a pilot can sign in with. None of them has any business in the simulator."""
    ours = ("CLAUDE", "ANTHROPIC", *BILLINGS.values())
    return {**{k: v for k, v in base.items() if not k.upper().startswith(ours)}, **extra}


class Engine:
    """One start of an engine on a task's folder. `start` counts them, and names its files."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path | None,
        folder: Path,
        start: int,
        task: str,
        runs: int,
        action_space: str,
        noise: Sequence[float],
        seed: int,
        start_s: float = START_S,
        linger_s: float = LINGER_S,
    ) -> None:
        self.folder = folder
        self.output = folder / "output"
        self.task = task
        self.ready = folder / f"ready-{start}.json"
        self.farend_log = folder / f"farend-{start}.jsonl"
        self.log = folder / f"engine-{start}.log"
        self.port = 0
        self._env, self._cwd = dict(env), cwd
        self._start_s, self._linger_s = start_s, linger_s
        self._kept: Kept | None = None
        # Without noise the flag is left out: RoboLab reads even a zero as "randomize".
        moved = ["--init-pose-noise", *(f"{value:g}" for value in noise)] if noise else []
        self.command = [
            *command,
            *("--port", "0"),
            *("--ready-file", str(self.ready)),
            *("--task", task),
            *("--num-runs", str(runs)),
            *("--run-index-offset", "0"),
            *("--output-dir", str(self.output)),
            *("--action-space", action_space),
            *moved,
            *("--seed", str(seed)),
            *("--farend-log", str(self.farend_log)),
        ]

    @property
    def lock(self) -> Path:
        return self.folder / "engine.lock"

    def free(self) -> bool:
        """Whether no earlier engine is still at work in this folder. One whose runner died stays
        until the row of what it had in the air is written (`keeper.py`)."""
        fd = take_lock(self.lock)
        if fd is not None:
            os.close(fd)
        return fd is not None

    def start(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        self.ready.unlink(missing_ok=True)
        with open(self.log, "ab") as log:
            self._kept = Kept(
                self.command,
                env=self._env,
                cwd=self._cwd,
                stdout=log,
                stderr=log,
                feed=True,
                options=[
                    *("--lock", str(self.lock)),
                    *("--linger-s", f"{self._linger_s:g}"),
                    *("--ready-file", str(self.ready)),
                    *("--results", str(self.output / NAME)),
                ],
            )

    @property
    def runs(self) -> bool:
        return self._kept is not None and self._kept.poll() is None

    def check(self) -> None:
        """Raises where the process has ended."""
        if self._kept is None or (code := self._kept.poll()) is None:
            return
        if code == LOCKED:
            raise EngineFailed("another engine is still at work in its folder")
        raise EngineFailed(f"it ended with exit code {code}: {self.last_words(code)}")

    def last_words(self, code: int | None = None) -> str:
        """What it said last, in one line: the error, where its exit code says that Python ended it
        by one, and the end of its log where not. A traceback further up may be of something that
        it went on after."""
        try:
            with open(self.log, "rb") as log:
                log.seek(max(0, self.log.stat().st_size - 20_000))
                said = log.read().decode("utf-8", "replace")
        except OSError:
            said = ""
        if code == 1 and (error := error_of(said)):
            return error[:600]
        return " / ".join(line.strip() for line in said.splitlines()[-4:] if line.strip())[-400:]

    def blind(self) -> bool:
        """Whether the last look anyone took in it got no picture, which the far end's log says. An
        engine that has none to give ends itself (`farend/server.py`), and that is no crash."""
        with contextlib.suppress(OSError, ValueError):
            for row in reversed(read_log(self.farend_log)):
                if row.get("kind") == "observe" and (row.get("failed") or row.get("cameras")):
                    return bool(row.get("failed"))
        return False

    def wait_ready(self, given_up: Callable[[], bool], poll_s: float) -> Line:
        """Waits until it listens and answers a watcher connected to it."""
        by = time.monotonic() + self._start_s
        while True:
            self.check()
            try:
                self.port = int(json.loads(self.ready.read_text("utf-8"))["port"])
                return Line(self.port)
            except (OSError, ValueError, KeyError, TypeError, Gone):
                pass
            if given_up():
                raise EngineFailed("the run was stopped while it started")
            if time.monotonic() > by:
                raise EngineFailed(
                    f"it was not ready after {self._start_s / 60:g} minutes: {self.last_words()}"
                )
            time.sleep(poll_s)

    def fly(self, episode: int) -> None:
        """A pilot is about to have this episode in the air."""
        assert self._kept is not None
        self._kept.tell(f"fly {episode} {rows_in(self.output / NAME)}")

    def land(self) -> None:
        """Nobody has: its row is written, or its session never could act."""
        assert self._kept is not None
        self._kept.tell("land")

    def leave(self) -> None:
        """Lets it close by itself after its last row, and ends it where it does not."""
        if self._kept is not None:
            self._kept.wait(LEAVE_S)
        self.stop()

    def stop(self) -> int | None:
        return None if self._kept is None else self._kept.stop()


__all__ = [
    "UNKNOWN",
    "Engine",
    "EngineFailed",
    "differ",
    "engine_environment",
    "error_of",
    "world",
]
