"""The ledger: what was flown, a line for each thing that happened, in the order it happened.

`ledger.jsonl` is the one place that says which episodes have been flown, so it is what a runner
reads when it starts again after a crash. Three rules make it worth believing:

- **A line is on the disk before what it says is done.** The line that begins a flight is written
  and synced before the session's process exists. A runner killed between the two leaves an episode
  that counts as flown and was not, which costs an episode and never flies one twice.
- **Lines are only added.** A line a crash cut short stays where it is, ended by the next runner,
  and is read as the end it was. One that found no room on the disk is taken out again.
- **One (task, run) goes one way.** `open` to `flying` to `ended` to `closed`, and back to `open`
  only from a flight whose session was never able to act (`grounded`). Anything else raises here,
  before it is written, so a mistake elsewhere in the runner stops the run and flies nothing twice.

The verdict on a `closed` line is a copy of what RoboLab's own row says, with the row's hash.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .stream import as_line

Key = tuple[str, int]
"""A task and the run within it."""

OPEN, FLYING, ENDED, CLOSED = "open", "flying", "ended", "closed"

STEPS: dict[tuple[str, str], str] = {
    (OPEN, "begin"): FLYING,
    (FLYING, "wait"): FLYING,
    (FLYING, "resume"): FLYING,
    (FLYING, "grounded"): OPEN,
    (FLYING, "ended"): ENDED,
    (ENDED, "row_lost"): ENDED,
    (ENDED, "closed"): CLOSED,
}
"""Every step an episode may take. One that is not here is refused."""
FIRST = ("runner", "experiment")
"""What a runner says before anything else: that it runs, or in a new folder what it flies."""

HOW = {
    "pilot_done": "the pilot ended its session with the episode still running",
    "episode_over": "the episode ended first",
    "session_failed": "the session ended on an error of its own",
    "out_of_time": "the robot had waited for its pilot for as long as one session may take",
    "outage": "a usage limit or an outage outlasted the wait allowed",
    "refused": "the service or this run's rules refused the session after it had acted",
    "stopped": "it was stopped by hand",
    "engine_died": "the simulator ended or hung with it in the air",
    "no_picture": "the simulator had no picture to give any more, and was given up",
    "runner_died": "the runner died with it in the air",
}
"""How a flight can end, and the words for it."""
FAULTS = (
    "session_failed",
    "outage",
    "refused",
    "stopped",
    "engine_died",
    "no_picture",
    "runner_died",
)
"""The ends that are no doing of the pilot's. Such an episode counts as its row says, like every
other, and whoever reads the result is told how many there were."""
LONG_WAIT_S = 120.0
"""How long a session may ask the service again and again by itself, until the ledger has that as a
wait (`inside`). A shorter one is a part of the time that the LLM took to answer."""
ROW_LOST = "row_lost"
"""What it is called where a flight had ended as it should and the simulator then failed before it
wrote the row: the row there is now is of a second start of that run, which nobody flew."""


class LedgerError(Exception):
    """The ledger cannot be read, or was asked to say something that cannot have happened."""


@dataclass
class Flight:
    """What the ledger says of one (task, run)."""

    task: str
    run: int
    state: str = OPEN
    tries: int = 0
    """Sessions begun for it. More than one only where the earlier ones were grounded."""
    session: str = ""
    start: int = 0
    """Which start of the task's engine it was flown in, and `episode` its number there."""
    episode: int = 0
    began: float = 0.0
    """Unix time the session that counts was begun."""
    ended: float = 0.0
    how: str = ""
    why: str = ""
    told: dict[str, Any] = field(default_factory=dict)
    """What the session's record adds up to (`stream.Record.totals`)."""
    waits: list[dict[str, Any]] = field(default_factory=list)
    """The times it stood still for a limit or an outage: why, since when and for how many seconds.
    In one that is `inside` its session broke off nothing, and asked again by itself."""
    grounded: list[str] = field(default_factory=list)
    """Why each session that never could act could not."""
    row_lost: bool = False
    """Whether the engine it was flown in never wrote its row. The one it is closed with is then of
    a second start of the run, which this runner ended at once."""
    success: bool | None = None
    no_verdict: bool = False
    """Whether RoboLab's row says neither success nor failure (`rows.Row.decided`)."""
    steps: int = 0
    env_name: str = ""
    """What RoboLab calls the task's environment, and its folder."""
    closed: float = 0.0
    row: str = ""
    """The sha256 of the row its verdict was read from."""

    @property
    def key(self) -> Key:
        return self.task, self.run

    @property
    def fault(self) -> str:
        """What cost the episode its own end where the pilot did not, or nothing."""
        if self.how in FAULTS:
            return self.how
        return ROW_LOST if self.row_lost else ""


def fold(events: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> dict[Key, Flight]:
    """Every episode's state, from the first line to the last."""
    flights: dict[Key, Flight] = {}
    for event in events:
        if "run" in event and "task" in event:
            key = (str(event["task"]), int(event["run"]))
            advance(flights.setdefault(key, Flight(*key)), event)
    return flights


def advance(flight: Flight, event: Mapping[str, Any]) -> None:
    """Takes one step, or raises where the episode cannot take it from where it is."""
    kind = str(event["event"])
    to = STEPS.get((flight.state, kind))
    if to is None:
        raise LedgerError(
            f"{flight.task} run {flight.run} is {flight.state}, and `{kind}` cannot follow that"
        )
    if kind == "begin":
        flight.tries += 1
        flight.session = str(event["session"])
        flight.start = int(event.get("start") or 0)
        flight.episode = int(event.get("episode") or 0)
        flight.began = float(event["time"])
        flight.waits = []
    elif kind == "wait":
        since = event.get("since", event["time"])
        if flight.waits and not flight.waits[-1]["s"]:  # then this one goes on from that
            flight.waits[-1]["s"] = max(0.0, float(since) - float(flight.waits[-1]["since"]))
        inside = {"inside": True} if event.get("inside") else {}
        flight.waits.append({"why": event.get("why", ""), "s": 0.0, "since": since, **inside})
    elif kind == "resume":
        if flight.waits:
            last = flight.waits[-1]
            last["s"] = max(0.0, float(event["time"]) - float(last["since"]))
    elif kind == "grounded":
        flight.grounded.append(str(event.get("why", "")))
    elif kind == "ended":
        flight.ended = float(event["time"])
        flight.how = str(event["how"])
        flight.why = str(event.get("why", ""))
        flight.told = dict(event.get("told") or {})
    elif kind == "row_lost":
        flight.row_lost = True
    elif kind == "closed":
        flight.success = bool(event["success"])
        flight.no_verdict = bool(event.get("no_verdict"))
        flight.steps = int(event["steps"])
        flight.env_name = str(event.get("env_name") or "")
        flight.closed = float(event["time"])
        flight.row = str(event["row"])
    flight.state = to


def read(path: Path) -> list[dict[str, Any]]:
    """Every line, in order. A line a crash cut short is passed over where a runner's death explains
    it: at the end of the file, or before the first line of the next runner."""
    try:
        text = path.read_bytes().decode("utf-8", "replace")
    except FileNotFoundError:
        return []
    events: list[dict[str, Any]] = []
    cut = 0
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if not isinstance(event, dict) or "event" not in event:
            cut = cut or number
        elif cut and event["event"] not in FIRST:
            raise LedgerError(
                f"{path} is damaged at line {cut}: it is not JSON, and no runner's start follows "
                "it. Restore the file from a copy, since nothing else says what was flown"
            )
        else:
            cut = 0
            events.append(event)
    return events


class Ledger:
    """The file, open for adding to, and every episode's state as it stands."""

    def __init__(self, path: Path, *, secrets: Sequence[str] = ()) -> None:
        """`secrets` are never written, whatever a line says."""
        self.path = path
        self._secrets = [secret.encode() for secret in secrets if secret]
        self.events = read(path)
        self.flights = fold(self.events)
        self._lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        # O_APPEND puts each line at the end whatever else has the file open. Binary, or Windows
        # would write "\r\n".
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        self._fd = os.open(path, flags, 0o644)
        if path.stat().st_size:
            os.lseek(self._fd, -1, os.SEEK_END)
            if os.read(self._fd, 1) != b"\n":
                os.write(self._fd, b"\n")

    def close(self) -> None:
        with self._lock:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1

    def flight(self, key: Key) -> Flight:
        with self._lock:
            return self.flights.setdefault(key, Flight(*key))

    def say(self, event: str, **said: Any) -> dict[str, Any]:
        """Adds one line and returns once it is on the disk.

        A line about an episode is tried on its state first, so an impossible one is never
        written. The state changes only once the line is safe."""
        now = time.time()
        line = {"event": event, "at": stamp(now), "time": round(now, 3), **said}
        with self._lock:
            if self._fd < 0:
                raise LedgerError("the ledger is closed")
            if "run" in said and "task" in said:
                key = (str(said["task"]), int(said["run"]))
                if (self.flight(key).state, event) not in STEPS:
                    advance(self.flight(key), line)
            self._write(as_line(line, self._secrets))
            self.events.append(line)
            if "run" in said and "task" in said:
                advance(self.flight((str(said["task"]), int(said["run"]))), line)
        return line

    def _write(self, data: bytes) -> None:
        """One write and one sync a line: what a crash can cut short is the last line alone. One
        that a full disk cuts short is taken out again, or the next would be added to its end. A
        ledger that cannot even do that takes no more lines."""
        size = os.fstat(self._fd).st_size
        view = memoryview(data)
        try:
            while view:
                view = view[os.write(self._fd, view) :]
            os.fsync(self._fd)
        except OSError:
            try:
                os.ftruncate(self._fd, size)
            except OSError:
                self.close()
            raise

    def last(self, event: str, **match: Any) -> dict[str, Any] | None:
        """The latest line of this kind whose fields are these."""
        with self._lock:
            for line in reversed(self.events):
                if line["event"] == event and all(line.get(k) == v for k, v in match.items()):
                    return line
        return None

    def all(self, event: str) -> list[dict[str, Any]]:
        with self._lock:
            return [line for line in self.events if line["event"] == event]


def stamp(when: float) -> str:
    """A time as a person reads it, in UTC."""
    return dt.datetime.fromtimestamp(when, dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


__all__ = [
    "CLOSED",
    "ENDED",
    "FAULTS",
    "FLYING",
    "HOW",
    "LONG_WAIT_S",
    "OPEN",
    "ROW_LOST",
    "STEPS",
    "Flight",
    "Key",
    "Ledger",
    "LedgerError",
    "advance",
    "fold",
    "read",
    "sha256",
    "stamp",
]
