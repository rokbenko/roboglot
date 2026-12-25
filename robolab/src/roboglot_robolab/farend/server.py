"""The episode's state machine, between the wire and the engine's own thread.

An engine owns its thread and steps its own simulation; it never touches a socket and never waits
for one. It says when an episode begins and ends, and whenever it has nothing left to play it asks
for the next targets and stands still until they come:

    far = FarEnd(engine="world", action_space="joint", step_s=1 / 15, cameras=specs, versions={})
    far.start()                                  # binds, serves on threads of its own
    write_ready(path, far.port)                  # whoever waits for this engine may connect now
    far.begin(instruction, time_limit_s, run=0)  # on the engine's thread, once per episode
    while not over:
        targets = far.next_targets(state, look, trace)
        if targets is None:                      # the pilot has ended: hold still from here on
            break
        ...                                      # play every row, one control step each
        far.stepped(state)                       # after each of them, and after each step held
    far.over(state, trace)                       # the engine ended the episode, mid-play or not
    far.close()

`next_targets` first answers the `act` whose targets were just played, with `state` and `trace`,
and then blocks for as long as the pilot thinks, serving each `observe` by calling `look` on this
same thread. `over` answers an `act` still being played with what was played of it.

`stepped` is for whoever watches. An engine asks for nothing while it plays an `act`, nor while it
holds still from the pilot's `end` to its own time limit, which can be an hour of a slow
simulator's time. `status` is answered all the while, by a thread that knows nothing of the
engine, so its `steps` and `t` are what tells one at work from one that hangs: they count each step
the engine tells of here, and stand still when it does.

**Who does what.** One thread accepts connections and each connection has a thread that reads it,
so `hello` and `status` are answered at once, whatever the engine is doing. `observe`, `act` and
`end` are checked by that thread and then wait in one queue for the engine's, which takes them up
inside `next_targets` in the order they came. An answer the engine makes goes into the
connection's outbox, and a second thread of the pilot's connection sends it. Whatever a peer does,
or stops doing, holds its own threads and never the engine's.

The engine can hold theirs. A simulator's library that works without letting go of Python's lock
stops every thread of the process, and until it is done nobody here is answered. What came
meanwhile is still read, though its time is up by then, and the log says how long that took.

**A look that fails** is answered in words, and costs the pilot that look. But a simulator that has
no picture to give may well go on stepping, and what is flown blind in it would be judged as if
somebody had seen something. So `next_targets` raises, on the engine's own thread, at the third
look in a row that failed (`FAILED_LOOKS`), in one episode or over several, and where a pilot ends
its episode with the last look failed. The engine is to end by that, with no row for the episode.

A renderer that has gone black raises nothing, as one may do that is out of the card's memory. So a
look at two or more cameras has failed as well where each of its pictures is one single colour. One
camera alone may be pressed against a surface: its plain picture is given like any other, and it
says nothing of the renderer, so it is no failed look and does not end a row of them either.

**The pilot's seat.** One pilot at a time, and watchers up to `MAX_WATCHERS`. A pilot that hangs up
frees the seat: an act already being played is played to its end and its answer dropped, and what
it had asked and the engine had not taken up is forgotten, but for an `end`, which holds. The next
pilot may take the same episode over. Once the pilot has said `end`, `next_targets` returns None
at once until the next `begin`, `ended_by_pilot` is true, and every later `act` or `observe` is
refused.

**The log**, for an engine started with one, is JSON Lines, appended to and flushed row by row. It
has a row for `begin`, one for each request the engine served, in the order it served them, and
one for `over`. A process counts its episodes from 1, so a log that two processes appended to is
read by its `begin` rows. Every row has:

- `wall`: Unix time when the engine took the request up, so for an `act` when its play began.
- `episode`, `run`: the far end's own count, and the engine's index of the episode.
- `kind`: `begin`, `observe`, `act`, `end` or `over`.
- `steps`, `t`: the control steps played and the simulated seconds passed in the episode, once the
  row's request had been served.

An `observe`, an `act` and an `end` also have, in seconds of wall time:

- `waited_s`: how long the engine stood with nothing to do until this request was there. After an
  `observe` it counts from the moment that one was served.
- `stood_s`: how long the simulation had stood still when this request was there, since the last
  play ended or the episode began. On an `act` this is the pilot's whole decision, its looks
  included: the number an inference time is made of. The first `act` of an episode counts from
  `begin`, when no pilot may have been there yet, which `seated_s` tells apart.
- `seated_s`: how long ago the pilot who asked had said hello.
- `took_s`: how long serving it took: for an `act` the play itself, for an `observe` the pictures.

and `who`, what that pilot called itself, and `dropped`, whether it had gone before its answer was
ready. An `act` also has `asked` and `played`, the rows it carried and the rows that were played,
and `over`, whether the episode ended during it. One that no LLM asked for has `why`, as it came
with it, and no other has. An `observe` has `cameras`, the names it showed, and `failed`, in words,
where the engine could not take them. An `end` has `why`, in the pilot's words. `begin` has
`instruction`, `time_limit_s` and `pid`. `over` has `ended_by_pilot` and `held`, the control steps
the engine played after that `end`. Both have `stalled_s`: the longest that this end's threads were
kept from their turn since the last row of these two. How an episode ended is not known here and is
in no row.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import math
import os
import queue
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .wirecodec import (
    ACTION_SPACES,
    HEAD,
    ROLES,
    STATE_WIDTH,
    WIRE,
    CameraSpec,
    Look,
    Message,
    Refused,
    State,
    Status,
    WireError,
    cameras_out,
    decode,
    encode,
    lengths,
    targets_in,
)

logger = logging.getLogger("roboglot_robolab.farend")

MAX_ACT_STEPS = 60
"""The most control steps one `act` may carry: four seconds at 15 Hz."""
MAX_REQUEST = 1024 * 1024
"""The largest payload a request may bring. The largest there is, a full `act`, is 4 KB; the
wire's own bound is for the pictures that go the other way."""
MAX_CONNECTIONS = 64
"""How many connections are served at once, a thread each. One more takes the place of the oldest
that has not said hello, and is refused where all of them have."""
MAX_WATCHERS = 56
"""How many of those may be watchers, so that a pilot always finds room."""
MAX_OWED = 8
"""How many of a pilot's requests may wait for the engine, or for the pilot to read their answers.
Its transport asks one or two at a time. The bound is on what a peer that never reads can make
this process keep, since one observation is up to 19 MB."""
TICK_S = 0.2
"""How often a thread that waits on its socket looks up, to see a deadline or that this end is
closing. Shutting a socket wakes the thread that reads it on some systems and not on others."""
HELLO_S = 10.0
"""How long a connection may stay without its hello. One that has said hello may idle for ever."""
MESSAGE_S = 10.0
"""How long a message may take to arrive once its first byte has: over loopback, no time at all."""
ANSWER_S = 30.0
"""How long a peer may take to read one answer before it is hung up on."""
FAILED_LOOKS = 3
"""So many looks in a row without a picture end the engine. One or two may be a slip."""
SEAT_S = 1.0
"""How long a pilot's hello waits for the seat before it is refused. A pilot that reconnects, or
follows one whose process has just ended, can be here before the old connection's end is."""
CLOSING_S = 1.0
"""How long `close` leaves the connections open to ask `status` once more and hear `closing`."""
LEAVE_S = 1.0
"""How long this end waits for its own threads to leave. Each sees within a tick that it should."""
ENGINE_TICK_S = 0.5
"""How often the engine's thread wakes while it waits for the pilot, so that Ctrl-C reaches it on
Windows, where a wait with no end is not interrupted."""
UNIT_TOLERANCE = 0.01
"""How far from length one an `abs_ik` target's quaternion may be. One that went through float32
is within a millionth of it, and one this far out was never made a rotation."""


class _Peer:
    """One connection. All but its socket and its outbox is read and changed under the far end's
    lock."""

    def __init__(self, sock: socket.socket, number: int) -> None:
        self.sock = sock
        self.number = number
        self.role = ""
        """Empty until its hello has been taken."""
        self.who = ""
        self.seated = 0.0
        self.owed = 0
        self.cut = False
        """Set by any thread that wants the connection gone. Its reader then ends it."""
        self.outbox: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self.sending = threading.Lock()
        """Held for one whole message, since two threads answer down one socket."""
        self.writer: threading.Thread | None = None


@dataclass
class _Request:
    """What a pilot asked of the engine, already checked."""

    peer: _Peer
    id: int
    kind: str
    targets: np.ndarray | None = None
    cameras: list[str] | None = None
    why: str = ""
    wall: float = 0.0
    """This and what follows are filled in when the engine takes it up."""
    taken: float = 0.0
    waited_s: float = 0.0
    stood_s: float = 0.0
    seated_s: float = 0.0
    steps: int = 0


class _Hangup(Exception):
    """This end is done with the connection."""


class FarEnd:
    """See the module's docstring for how an engine uses it."""

    def __init__(
        self,
        *,
        engine: str,
        action_space: str,
        step_s: float,
        cameras: Sequence[CameraSpec],
        versions: Mapping[str, str] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        log: Path | None = None,
        max_act_steps: int = MAX_ACT_STEPS,
    ) -> None:
        """`log` is a JSON Lines file of what crossed, one row per request, with the wall time the
        engine stood waiting before each move: where the pilot's thinking time is measured."""
        if action_space not in ACTION_SPACES:
            raise ValueError(f"action_space is one of {ACTION_SPACES}, not {action_space!r}")
        if not math.isfinite(step_s) or step_s <= 0:
            raise ValueError(f"a control step lasts some time, not {step_s} s")
        if max_act_steps < 1:
            raise ValueError(f"an act is at least one step, not {max_act_steps}")
        self._engine = engine
        self._action_space = action_space
        self._step_s = float(step_s)
        self._cameras = tuple(cameras)
        self._camera_names = tuple(spec.name for spec in self._cameras)
        if len(set(self._camera_names)) != len(self._camera_names):
            raise ValueError(f"two cameras of one name: {self._camera_names}")
        self._versions = {str(k): str(v) for k, v in (versions or {}).items()}
        self._host = _loopback(host)
        self._port = port
        self._max_act_steps = max_act_steps

        self._log_path = log
        self._log_file: TextIO | None = None
        self._log_lock = threading.Lock()

        self._listener: socket.socket | None = None
        self._acceptor: threading.Thread | None = None
        self._closing = threading.Event()
        """No new connection is taken."""
        self._closed = threading.Event()
        """Every thread leaves."""

        self._changed = threading.Condition()
        """Guards everything below, and is held for a few lines at a time: never while a socket is
        read or written, a picture is taken or a row is logged."""
        self._peers: list[_Peer] = []
        self._readers: list[threading.Thread] = []
        self._numbered = 0
        self._pilot: _Peer | None = None
        self._requests: deque[_Request] = deque()
        self._flying: _Request | None = None
        """The act whose targets the engine is playing."""
        self._phase = "idle"
        self._episode = 0
        self._run = -1
        self._instruction = ""
        self._time_limit_s = 0.0
        self._t = 0.0
        self._steps = 0
        self._unasked = 0
        """How many of those were played of an act that no LLM asked for."""
        self._waiting = False
        self._ended_by_pilot = False
        self._ended_at = 0
        """The steps there were when the pilot ended the episode: what `held` counts from."""
        self._turn = math.inf
        """When the thread that accepts last had its turn, which it asks for every tick."""
        self._stalled_s = 0.0

        self._still_since = 0.0
        """When the last play ended or the episode began: what `stood_s` counts from. The engine's
        thread alone touches it, and the next."""
        self._free_since = 0.0
        """When the engine last had nothing left to do: what `waited_s` counts from."""
        self._failed_looks = 0
        """How many in a row have failed by now, whichever episode they were asked in."""

    # ── what the engine calls ────────────────────────────────────────────────────────────────

    @property
    def port(self) -> int:
        """The port it listens on, known once `start` has returned."""
        if self._listener is None:
            raise RuntimeError("the far end has no port before start()")
        return self._port

    def start(self) -> None:
        """Opens the log, binds, and serves from here on, on threads of its own."""
        if self._acceptor is not None or self._closing.is_set():
            raise RuntimeError("a far end is started once")
        if self._log_path is not None:
            path = Path(self._log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        family = socket.AF_INET6 if ":" in self._host else socket.AF_INET
        listener = socket.socket(family, socket.SOCK_STREAM)
        try:
            if sys.platform == "win32":
                # Windows lets another program bind the same port unless this one says otherwise
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self._host, self._port))
            listener.listen(MAX_CONNECTIONS)
            listener.settimeout(TICK_S)
        except BaseException:
            listener.close()
            self._close_log()
            raise
        self._listener = listener
        self._port = int(listener.getsockname()[1])
        self._acceptor = threading.Thread(target=self._accept, name="farend accept", daemon=True)
        self._acceptor.start()

    def begin(self, instruction: str, time_limit_s: float, *, run: int) -> int:
        """A new episode, whose number this returns. One still running is over first."""
        limit = float(time_limit_s)
        if not math.isfinite(limit) or limit < 0:
            raise ValueError(f"a time limit is some seconds, not {time_limit_s}")
        self.over()
        with self._changed:
            if self._phase == "closing":
                raise RuntimeError("the far end is closed: no episode can begin")
            self._phase = "running"
            self._episode += 1
            self._run = int(run)
            self._instruction = str(instruction)
            self._time_limit_s = limit
            self._t = 0.0
            self._steps = self._unasked = 0
            self._ended_by_pilot = False
            episode = self._episode
            self._changed.notify_all()
        self._still_since = self._free_since = time.monotonic()
        self._note(
            "begin",
            time.time(),
            instruction=str(instruction),
            time_limit_s=limit,
            pid=os.getpid(),
            stalled_s=self._stalled(),
        )
        return episode

    def next_targets(
        self, state: State, look: Look, trace: np.ndarray | None = None
    ) -> np.ndarray | None:
        """The next rows to play, `(n, 8)`, or None once the pilot has ended its episode. `trace`
        is `(m, STATE_WIDTH)`: the reading after each step of the targets just played. Raises where
        the simulator has no picture to give any more, as the module's docstring says."""
        here = time.monotonic()
        reading = state.row()
        rows = _rows(trace)
        with self._changed:
            if self._phase not in ("running", "closing"):
                raise RuntimeError("no episode is running: call begin() before next_targets()")
            self._read_clock(reading)
            flying, self._flying = self._flying, None
            self._waiting = self._phase == "running" and not self._ended_by_pilot
        try:
            if flying is not None:
                assert flying.targets is not None
                played = len(flying.targets) if trace is None else len(rows)
                self._landed(flying, here, reading, rows, played, over=False)
                self._still_since = self._free_since = here
            while (request := self._next_request()) is not None:
                if request.kind == "act":
                    return request.targets
                if request.kind == "end":
                    self._end(request)
                    return None
                self._observe(request, reading, look)
            return None
        finally:
            with self._changed:
                self._waiting = False

    def stepped(self, state: State) -> None:
        """The engine has played a control step and asks for nothing: one of an `act`, or one that
        it held still for after the pilot's `end`. `status` counts it, and that is all: nothing is
        answered, nothing is waited for, and the episode and the pilot's seat stay as they are."""
        with self._changed:
            if self._phase not in ("running", "closing"):
                raise RuntimeError("no episode is running: call begin() before stepped()")
            self._read_clock(state.row())

    def over(self, state: State | None = None, trace: np.ndarray | None = None) -> None:
        """The engine ended the episode. How is not asked and not said.

        An act still being played is answered with what `trace` shows was played of it, or with
        what the step counts say where there is no trace. An engine whose last reading went with
        the episode passes no `state`: the answer then carries the trace's last row, or numbers
        that are not numbers. Said twice, or before any episode, it does nothing."""
        here = time.monotonic()
        rows = _rows(trace)
        reading = state.row() if state is not None else rows[-1].copy() if len(rows) else None
        with self._changed:
            if self._phase != "running":
                return
            self._phase = "over"
            if reading is None:
                reading = np.full(STATE_WIDTH, math.nan)
                reading[:2] = self._t, self._steps
            self._read_clock(reading)
            flying, self._flying = self._flying, None
            left = self._forget_requests()
            ended_by_pilot = self._ended_by_pilot
            episode, steps = self._episode, self._steps
            held = steps - self._ended_at if ended_by_pilot else 0
            self._changed.notify_all()
        if flying is not None:
            assert flying.targets is not None
            played = len(rows) if trace is not None else steps - flying.steps
            played = min(max(played, 0), len(flying.targets))
            self._landed(flying, here, reading, rows, played, over=True)
        for request in left:
            self._refuse_later(request, "episode_over", _over_words(episode))
        self._note(
            "over",
            time.time(),
            ended_by_pilot=ended_by_pilot,
            held=held,
            stalled_s=self._stalled(),
        )

    def status(self) -> Status:
        """What a watcher may know, now. Any thread may ask."""
        with self._changed:
            return Status(
                phase=self._phase,
                episode=self._episode,
                run=self._run,
                instruction=self._instruction,
                time_limit_s=self._time_limit_s,
                t=self._t,
                steps=self._steps,
                pilot=self._pilot is not None,
                waiting=self._waiting,
                ended_by_pilot=self._ended_by_pilot,
                unasked=self._unasked,
            )

    def close(self) -> None:
        """Ends every thread and frees the port, within a second or two. Any thread may say it,
        and say it again.

        The phase is `closing` first, and the connections stay open for up to `CLOSING_S`, so that
        a pilot waiting for an episode hears there will be none and hangs up by itself. An engine
        that waits in `next_targets` gets None."""
        with self._changed:
            self._phase = "closing"
            left = self._forget_requests()
            if self._flying is not None:
                left.append(self._flying)
                self._flying = None
            self._changed.notify_all()
        for request in left:
            self._refuse_later(request, "closing", _CLOSING_WORDS)
        self._closing.set()
        if self._acceptor is not None:
            self._acceptor.join(LEAVE_S)
        with self._changed:
            self._changed.wait_for(lambda: not self._peers, CLOSING_S)
            self._closed.set()
            peers, readers = list(self._peers), list(self._readers)
        for peer in peers:
            _cut(peer)
        by = time.monotonic() + LEAVE_S
        for reader in readers:
            reader.join(max(0.0, by - time.monotonic()))
        self._close_log()

    # ── the engine's thread, inside those ────────────────────────────────────────────────────

    def _next_request(self) -> _Request | None:
        """The next thing the pilot asks, however long that takes, or None when there will be no
        more of them: the pilot has ended the episode, or this end is closing."""
        with self._changed:
            while True:
                if self._phase != "running" or self._ended_by_pilot:
                    return None
                if self._requests:
                    break
                self._changed.wait(ENGINE_TICK_S)
            request = self._requests.popleft()
            request.wall = time.time()
            request.taken = time.monotonic()
            request.waited_s = max(0.0, request.taken - self._free_since)
            request.stood_s = max(0.0, request.taken - self._still_since)
            request.seated_s = max(0.0, request.taken - request.peer.seated)
            request.steps = self._steps
            if request.kind == "act":
                self._flying = request
                self._waiting = False
            return request

    def _observe(self, request: _Request, reading: np.ndarray, look: Look) -> None:
        failed = ""
        names: list[str] = []
        plain = False
        try:
            listed, arrays = cameras_out(look(request.cameras) if request.cameras != [] else ())
            plain = all(_one_colour(arrays[f"{entry['name']}.rgb"]) for entry in listed)
            if plain and len(listed) > 1:
                raise RuntimeError(f"each of the {len(listed)} pictures is one single colour")
            names = [entry["name"] for entry in listed]
            data = encode(
                "observation", request.id, {"cameras": listed}, {"state": reading, **arrays}
            )
        except Exception as e:
            logger.exception("the engine could not take the pictures")
            failed = f"{type(e).__name__}: {e}"[:300]
            data = _refusal(
                request.id,
                "bad_request",
                f"no picture: the simulator could not give one ({failed})",
            )
        dropped = self._post(request.peer, data)
        self._note(
            "observe",
            request.wall,
            **_waits(request, time.monotonic()),
            dropped=dropped,
            cameras=names,
            **({"failed": failed} if failed else {}),
        )
        self._free_since = time.monotonic()
        if request.cameras == [] or (plain and not failed):
            return  # the reading alone, or one plain picture: neither tells of the renderer
        self._failed_looks = self._failed_looks + 1 if failed else 0
        if self._failed_looks >= FAILED_LOOKS:
            raise RuntimeError(
                f"the simulator gave no picture at {self._failed_looks} looks in a row, so nothing "
                f"more is flown in it. The last time it said {failed}"
            )

    def _end(self, request: _Request) -> None:
        with self._changed:
            self._ended_by_pilot = True
            self._ended_at = self._steps
            self._waiting = False
            left = self._forget_requests()
        dropped = self._post(request.peer, encode("ended", request.id))
        for other in left:
            if other.kind == "end":
                self._post(other.peer, encode("ended", other.id))
            else:
                self._refuse_later(other, "episode_over", _ENDED_WORDS)
        self._note(
            "end",
            request.wall,
            **_waits(request, time.monotonic()),
            dropped=dropped,
            why=request.why,
        )
        if self._failed_looks:
            raise RuntimeError(
                "the pilot ended the episode after a look the simulator had no picture for, so "
                "the episode is not one to judge: the far end's log says what failed"
            )

    def _landed(
        self,
        act: _Request,
        at: float,
        reading: np.ndarray,
        rows: np.ndarray,
        played: int,
        *,
        over: bool,
    ) -> None:
        """Answers the act whose targets have been played, `at` the moment they had been."""
        assert act.targets is not None
        data = encode(
            "played", act.id, {"played": played, "over": over}, {"state": reading, "trace": rows}
        )
        dropped = self._post(act.peer, data)
        self._note(
            "act",
            act.wall,
            **_waits(act, at),
            dropped=dropped,
            asked=len(act.targets),
            played=played,
            over=over,
            **({"why": act.why} if act.why else {}),
        )

    def _read_clock(self, reading: np.ndarray) -> None:
        """Under the lock: the status's own clock, which a reading that is not a number leaves. The
        steps it goes on by while an act is being played are that act's, at every one of them, so
        that nobody who asks half-way takes them for the pilot's."""
        if math.isfinite(reading[0]):
            self._t = float(reading[0])
        if math.isfinite(reading[1]):
            steps = int(reading[1])
            if self._flying is not None and self._flying.why:
                self._unasked += steps - self._steps
            self._steps = steps

    def _forget_requests(self) -> list[_Request]:
        """Under the lock: what was asked and will not be served, for its refusals."""
        left = list(self._requests)
        self._requests.clear()
        return left

    def _post(self, peer: _Peer, data: bytes) -> bool:
        """Leaves an answer for the connection's own thread to send, and says whether nobody is
        there any more to read it."""
        if peer.cut:
            return True
        peer.outbox.put(data)
        return False

    def _refuse_later(self, request: _Request, code: str, why: str) -> None:
        self._post(request.peer, _refusal(request.id, code, why))

    # ── the log ──────────────────────────────────────────────────────────────────────────────

    def _note(self, kind: str, wall: float, **said: Any) -> None:
        """One row. A log that can no longer be written is given up, and said so: the episode it
        measures goes on."""
        with self._changed:
            row: dict[str, Any] = {
                "wall": wall,
                "episode": self._episode,
                "run": self._run,
                "kind": kind,
                "steps": self._steps,
                "t": self._t,
            }
        row.update(said)
        rounded = {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
        with self._log_lock:
            if self._log_file is None:
                return
            try:
                self._log_file.write(json.dumps(rounded, separators=(",", ":")) + "\n")
                self._log_file.flush()
            except OSError as e:
                logger.error("the far end's log ends here, since it cannot be written: %s", e)
                with contextlib.suppress(OSError):
                    self._log_file.close()
                self._log_file = None

    def _close_log(self) -> None:
        with self._log_lock:
            if self._log_file is not None:
                with contextlib.suppress(OSError):
                    self._log_file.close()
                self._log_file = None

    # ── the connections' threads ─────────────────────────────────────────────────────────────

    def _accept(self) -> None:
        listener = self._listener
        assert listener is not None
        while not self._closing.is_set():
            self._take_turn()
            try:
                sock, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                # out of file descriptors, or a peer that was gone again before it was taken up
                self._closing.wait(TICK_S)
                continue
            try:
                self._take(sock)
            except Exception:
                logger.exception("a connection could not be taken up")
                sock.close()
        listener.close()

    def _take_turn(self) -> None:
        """Notes by how much more than a tick the last turn is ago."""
        with self._changed:
            now = time.monotonic()
            self._stalled_s = max(self._stalled_s, now - self._turn - TICK_S)
            self._turn = now

    def _stalled(self) -> float:
        """The longest of those since this was last asked, one that has only just ended too."""
        with self._changed:
            self._take_turn()
            stalled, self._stalled_s = self._stalled_s, 0.0
        return stalled

    def _take(self, sock: socket.socket) -> None:
        """A new connection, and a thread for it where there is room."""
        sock.settimeout(TICK_S)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        evicted: _Peer | None = None
        with self._changed:
            here = [p for p in self._peers if not p.cut]
            if len(here) >= MAX_CONNECTIONS:
                evicted = next((p for p in here if not p.role), None)
            room = len(here) < MAX_CONNECTIONS or evicted is not None
            self._numbered += 1
            peer = _Peer(sock, self._numbered)
            reader = threading.Thread(
                target=self._serve, args=(peer,), name=f"farend peer {peer.number}", daemon=True
            )
            if room:
                self._peers.append(peer)
        if evicted is not None:
            _cut(evicted)
        if not room:
            with contextlib.suppress(OSError):
                sock.send(_refusal(0, "busy", f"{MAX_CONNECTIONS} connections are open already"))
            sock.close()
            return
        try:
            reader.start()
        except RuntimeError:
            self._drop(peer)  # this process can have no more threads
            raise
        with self._changed:
            self._readers = [t for t in self._readers if t.is_alive()]
            self._readers.append(reader)

    def _serve(self, peer: _Peer) -> None:
        """One connection, from its hello to its end. Whatever goes wrong with it ends here."""
        try:
            if self._greet(peer):
                while (message := self._read(peer, None)) is not None:
                    self._handle(peer, message)
        except WireError as e:
            with contextlib.suppress(OSError, _Hangup):
                self._send(peer, _refusal(0, "bad_request", str(e)))
        except (OSError, _Hangup):
            pass
        except Exception:
            logger.exception("a connection ended on a mistake of this end's")
        finally:
            self._drop(peer)

    def _greet(self, peer: _Peer) -> bool:
        """Takes the hello. False when the connection is of no more use without one."""
        while (message := self._read(peer, HELLO_S)) is not None:
            try:
                self._seat(peer, message)
            except Refused as e:
                self._send(peer, _refusal(message.id, e.code, e.why))
                if e.code == "wire":
                    return False
                continue
            said = {
                "wire": WIRE,
                "engine": self._engine,
                "versions": self._versions,
                "action_space": self._action_space,
                "step_s": self._step_s,
                "max_act_steps": self._max_act_steps,
                "cameras": [asdict(spec) for spec in self._cameras],
                "status": self.status().header(),
            }
            self._send(peer, encode("welcome", message.id, said))
            return True
        return False

    def _seat(self, peer: _Peer, message: Message) -> None:
        """Gives the connection the role its hello asks for, or refuses."""
        if message.kind != "hello":
            raise Refused("wire", f"a connection begins with hello, not {_short(message.kind)}")
        wire, role, who = (message.header.get(name) for name in ("wire", "role", "who"))
        if type(wire) is not int or wire != WIRE:
            raise Refused(
                "wire",
                f"this end speaks version {WIRE} of the wire and the hello says {_short(wire)}: "
                "run both ends from one checkout",
            )
        if role not in ROLES:
            raise Refused("bad_request", f"a role is one of {ROLES}, not {_short(role)}")
        with self._changed:
            if role == "pilot":
                self._changed.wait_for(
                    lambda: self._pilot is None or self._phase == "closing" or peer.cut, SEAT_S
                )
            if self._phase == "closing":
                raise Refused("closing", _CLOSING_WORDS)
            if role == "pilot" and self._pilot is not None:
                raise Refused(
                    "busy",
                    f"another pilot is connected ({self._pilot.who or 'it gave no name'}) and "
                    "there is one at a time: try again once it has hung up",
                )
            watching = sum(p.role == "watch" and not p.cut for p in self._peers)
            if role == "watch" and watching >= MAX_WATCHERS:
                raise Refused("busy", f"{MAX_WATCHERS} are watching already")
            if peer.cut:
                raise _Hangup("its place went to another connection while it waited")
            peer.who = "".join(c for c in str(who or "") if c.isprintable())[:80]
            peer.seated = time.monotonic()
            peer.role = str(role)
            if role == "watch":
                return
            self._pilot = peer
        writer = threading.Thread(
            target=self._write, args=(peer,), name=f"farend peer {peer.number} out", daemon=True
        )
        writer.start()
        peer.writer = writer

    def _handle(self, peer: _Peer, message: Message) -> None:
        """Answers one request, or leaves it for the engine's thread."""
        try:
            if message.kind == "status":
                self._send(peer, encode("status", message.id, self.status().header()))
                return
            if message.kind == "hello":
                raise Refused("bad_request", "this connection has said hello already")
            if message.kind not in ("observe", "act", "end"):
                raise Refused("bad_request", f"there is no request {_short(message.kind)}")
            if peer.role != "pilot":
                raise Refused(
                    "role", f"a watcher may ask status alone, and {message.kind} is the pilot's"
                )
            if self._queue(peer, message):
                self._send(peer, encode("ended", message.id))
        except Refused as e:
            self._send(peer, _refusal(message.id, e.code, e.why))

    def _queue(self, peer: _Peer, message: Message) -> bool:
        """Leaves a pilot's request for the engine. True for an `end` that is so already, since
        nobody is waiting on the engine's side any more to say it."""
        episode = message.header.get("episode")
        if type(episode) is not int:
            raise Refused("bad_request", f"{message.kind} names the episode it is meant for")
        with self._changed:
            self._check_running(message.kind, episode)
        request = self._request(peer, message)
        with self._changed:
            # asked again: the engine may have ended the episode in between
            self._check_running(message.kind, episode)
            if self._ended_by_pilot:
                return True
            if peer.owed >= MAX_OWED:
                raise Refused(
                    "bad_request", f"{MAX_OWED} requests are waiting already: read their answers"
                )
            peer.owed += 1
            self._requests.append(request)
            self._changed.notify_all()
        return False

    def _check_running(self, kind: str, episode: int) -> None:
        """Under the lock: whether `kind` can be asked of `episode` now."""
        if self._phase == "closing":
            raise Refused("closing", _CLOSING_WORDS)
        if self._phase == "idle":
            raise Refused("no_episode", "no episode has begun: ask status until one is running")
        if episode > self._episode:
            raise Refused("episode_over", f"episode {_short(episode)} has not begun")
        if episode != self._episode or self._phase != "running":
            raise Refused("episode_over", _over_words(episode))
        if self._ended_by_pilot and kind != "end":
            raise Refused("episode_over", _ENDED_WORDS)

    def _request(self, peer: _Peer, message: Message) -> _Request:
        """The request, held to what the wire says of it."""
        request = _Request(peer=peer, id=message.id, kind=message.kind)
        if message.kind == "observe":
            request.cameras = self._cameras_asked(message.header.get("cameras"))
            return request
        if message.kind == "act":
            request.targets = self._targets(message)
        why = message.header.get("why", "")
        request.why = why[:500] if isinstance(why, str) else _short(why)
        return request

    def _cameras_asked(self, asked: Any) -> list[str] | None:
        if asked is None:
            return None
        if not isinstance(asked, list) or not all(isinstance(name, str) for name in asked):
            raise Refused("bad_request", "cameras is a list of names, or null for all of them")
        unknown = next((name for name in asked if name not in self._camera_names), None)
        if unknown is not None:
            known = ", ".join(self._camera_names) or "none"
            raise Refused(
                "bad_request", f"there is no camera {_short(unknown)}: ask for one of {known}"
            )
        return list(dict.fromkeys(asked))

    def _targets(self, message: Message) -> np.ndarray:
        try:
            targets = targets_in(message, self._max_act_steps)
        except WireError as e:
            raise Refused("bad_request", str(e)) from e
        if np.abs(targets).max() > np.finfo(np.float32).max:
            raise Refused("bad_request", "a target larger than the simulator's own numbers")
        if self._action_space == "abs_ik":
            off = np.abs(np.linalg.norm(targets[:, 3:7], axis=1) - 1.0)
            if off.max() > UNIT_TOLERANCE:
                raise Refused(
                    "bad_request",
                    f"target {int(off.argmax())}'s rotation is no unit quaternion, w first",
                )
        return targets.copy()

    def _write(self, peer: _Peer) -> None:
        """Sends the pilot what the engine left for it."""
        try:
            while (data := peer.outbox.get()) is not None:
                self._send(peer, data)
                with self._changed:
                    peer.owed -= 1
        except (OSError, _Hangup):
            _cut(peer)
        except Exception:
            logger.exception("an answer was lost on a mistake of this end's")
            _cut(peer)

    def _drop(self, peer: _Peer) -> None:
        """The connection is over: its seat is free, and nothing it asked is waited for but an
        `end`."""
        peer.cut = True
        with self._changed:
            if self._pilot is peer:
                self._pilot = None
            self._requests = deque(
                r for r in self._requests if r.peer is not peer or r.kind == "end"
            )
            self._changed.notify_all()
        _cut(peer)
        peer.outbox.put(None)
        if peer.writer is not None:
            # before the socket is closed, whose number may be another connection's a moment later
            peer.writer.join(LEAVE_S)
        peer.sock.close()
        with self._changed:
            if peer in self._peers:
                self._peers.remove(peer)
            self._changed.notify_all()

    def _send(self, peer: _Peer, data: bytes) -> None:
        """One whole message, or an exception and a connection of no more use."""
        by = time.monotonic() + ANSWER_S
        left = memoryview(data)
        with peer.sending:
            while left:
                self._still(peer)
                late = time.monotonic() > by
                with contextlib.suppress(TimeoutError):
                    left = left[peer.sock.send(left[: 1 << 20]) :]
                if late and left:
                    raise _Hangup("it does not read its answers")

    def _read(self, peer: _Peer, idle_s: float | None) -> Message | None:
        """The next request, or None when the peer hung up between two. `idle_s` is how long it
        may take to begin, or None for as long as it likes."""
        first = self._first_byte(peer, idle_s)
        if not first:
            return None
        by = time.monotonic() + MESSAGE_S
        header, payload = lengths(first + self._exactly(peer, HEAD.size - 1, by))
        if payload > MAX_REQUEST:
            raise WireError(f"a request of {payload} bytes: {MAX_REQUEST} is the most taken here")
        text = self._exactly(peer, header, by)
        return decode(text, self._exactly(peer, payload, by))

    def _first_byte(self, peer: _Peer, idle_s: float | None) -> bytes:
        by = math.inf if idle_s is None else time.monotonic() + idle_s
        while True:
            self._still(peer)
            late = time.monotonic() > by
            with contextlib.suppress(TimeoutError):
                return peer.sock.recv(1)
            if late:
                raise WireError(f"no hello in {idle_s:g} s")

    def _exactly(self, peer: _Peer, count: int, by: float) -> bytes:
        """`count` bytes, kept as they come: what a header only claims is never allocated."""
        got = bytearray()
        while len(got) < count:
            self._still(peer)
            late = time.monotonic() > by
            with contextlib.suppress(TimeoutError):
                some = peer.sock.recv(min(count - len(got), 1 << 16))
                if not some:
                    raise WireError(f"the connection ended {count - len(got)} bytes into a message")
                got += some
            if late and len(got) < count:
                raise WireError(f"a message that had not all arrived in {MESSAGE_S:g} s")
        return bytes(got)

    def _still(self, peer: _Peer) -> None:
        if peer.cut or self._closed.is_set():
            raise _Hangup("this end is done with the connection")


_ENDED_WORDS = "the pilot has ended this episode: nothing more is played or shown in it"
_CLOSING_WORDS = "the engine is shutting down: there is nothing more to fly here"


def _over_words(episode: int) -> str:
    return f"episode {_short(episode)} is over: nothing more is played or shown in it"


def _refusal(id: int, code: str, why: str) -> bytes:
    return encode("refused", id, {"code": code, "why": why})


def _waits(request: _Request, served: float) -> dict[str, Any]:
    """What the log says of any request the engine served, by `served`."""
    return {
        "waited_s": request.waited_s,
        "stood_s": request.stood_s,
        "seated_s": request.seated_s,
        "took_s": max(0.0, served - request.taken),
        "who": request.peer.who,
    }


def _rows(trace: np.ndarray | None) -> np.ndarray:
    if trace is None or np.size(trace) == 0:
        return np.empty((0, STATE_WIDTH))
    return np.asarray(trace, dtype=np.float64).reshape(-1, STATE_WIDTH)


def _one_colour(picture: np.ndarray) -> bool:
    """Whether every pixel is like the first. Nearly every picture is told by its first row, in no
    time. A plain one is read to its end, 40 rows at a time: 1280 x 720 took 2 ms on a busy PC, and
    25 ms where each pixel was held to the first."""
    row = picture[0]
    if (row != row[0]).any():
        return False
    return all((picture[at : at + 40] == row).all() for at in range(0, len(picture), 40))


def _short(value: Any) -> str:
    """A peer's own value in a refusal's words, at a length a person reads."""
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _cut(peer: _Peer) -> None:
    """Asks a connection's own thread to end it, waking that thread where the system does."""
    peer.cut = True
    with contextlib.suppress(OSError):
        peer.sock.shutdown(socket.SHUT_RDWR)


def _loopback(host: str) -> str:
    """`host`, where it is this machine alone. Whoever reaches the port flies the arm, and nothing
    on the wire asks who they are."""
    if host == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is None or not address.is_loopback:
        raise ValueError(
            f"the far end listens on loopback alone, and {host!r} is not: use 127.0.0.1, and an "
            "ssh tunnel to reach it from another machine"
        )
    return str(address)


def write_ready(path: Path | str, port: int) -> None:
    """Says that an engine listens: `{"port": ..., "pid": ...}`, in a file that is there whole or
    not at all. Both engines' `--ready-file` is written by this."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(json.dumps({"port": int(port), "pid": os.getpid()}).encode() + b"\n")
    for pause in (0.02, 0.1, 0.5):
        try:
            os.replace(temporary, target)
            return
        except PermissionError:
            # Windows will not replace a file while somebody has it open to read
            time.sleep(pause)
    os.replace(temporary, target)


__all__ = ["MAX_ACT_STEPS", "FarEnd", "write_ready"]
