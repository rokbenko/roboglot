"""The wire's client as a `RobotTransport`: Roboglot's end of `robolab`.

**Time is the simulator's.** `now()` is simulated seconds, and it passes only while a move plays,
so a pilot thinking costs no time and every budget counts what the benchmark counts. `sleep(s)`
holds the arm where it was last sent for that long. `heartbeat()` asks the far end's `status`,
which its wire answers even while a move plays, and never moves the clock.

**One episode per connection.** `connect()` says hello, waits for an episode to be running (up to
`EPISODE_WAIT_S` of wall time) and binds to its number. Whatever is sent afterwards names that
number, so nothing of this session can land in a later episode. A connection that drops is opened
again once and bound to the same episode, or fails.

**An address that ends in `/N` is for the far end's episode N and no other**, by its own count from
1. A session can start late, or be started again, and would else sit down in whichever episode runs
by then. `connect()` only watches until N runs and takes the pilot's seat then and not before, since
until then the seat is another session's. It fails at once where N is over.

**An episode begins with the arm held still** for `SETTLE_STEPS`. The things on the table still
fall into their places then, and the first picture is to show them at rest. `connect()` has that
played where the arm has not made a step yet, and only there: not after a connection that dropped,
nor for a session that is started again. The far end is told `why`, so that nobody counts it for a
move of the pilot's. Where it is refused or the episode ends in it, the session goes on without it.

**What a verb may use** on `ctx.transport`, all of it read-only but `send_intent`, `let_off` and
`set_window`:

- `get_state()`: a `RobotState` with `t` the simulated seconds of the episode and these `extras`:

      tool          measured pose of base_link, [x, y, z, qw, qx, qy, qz], or None where unreadable
      commanded     the pose last sent, the same shape: where the next segment starts from
      closed        whether the gripper was last told to close
      gripper       its measured closure, 0 open to 1 closed, or None
      q             the seven joints, radians, or None
      q_sent        the joints last sent, radians, or None: in `joint` alone, and once any were
      lead_s        how far ahead of its row a joint is sent that comes with its speed, in
                    seconds of that speed: 0 in `abs_ik`
      load_n        what the drives were told to hold up in the last step, newtons, beside the
                    arm itself: None in `abs_ik`, where nobody tells them
      pinches       whether the wrist tells that something thin is between fingers that read
                    wholly shut (`wrist.py`), and None while it has yet to tell: False in `abs_ik`
      weak          whether the arm has little hold to the side with joint 2 near 0 (`sideways.py`),
                    as far as is known
      loose         whether the arm has little hold to the side as it stands (`sideways.py`), as is
                    known of RoboLab's own or as it has shown: False in `abs_ik`
      turns         how fast it turned about its base there in the last step, radians a second: 0
                    elsewhere
      time_limit_s, seconds_left   of the episode, simulated
      step_s        how long one control step is, simulated
      episode, over, instruction, action_space

- `look()`: every camera's picture with depth and calibration (`Seen`), now, no simulated time.
  Kept as `last_look`.
- `get_frames()`: `look()` as the pictures the pilot sees, the primary first, and the close-up
  last while `window` is set.
- `window`: the close-up `zoom` asked for (`geometry.Window`), or None. The one thing a verb sets,
  through `set_window()`.
- `last_trace`: the reading after each step of the segment played last, `(steps, STATE_WIDTH)`.
- `move_lock`: held by a verb from its first segment to its last.

**What moves the arm** is an intent, so the executor's gates, its brake and its record hold for
every step of it:

- `Intent(kind="pose", params={"tool": [7 numbers], "closed": bool, "steps": n})`: one straight
  segment of `n` control steps, 1 to `MAX_SEGMENT_STEPS`, from the pose last sent to `tool`, in
  equal strides (`geometry.segment`). A segment to where it already is holds for `n` steps. In the
  `joint` action space the transport turns the poses into joint targets (`farend/kinematics.py`),
  or sends the ones that came along, `"joints": [n rows of 7 angles]`, where they fit: inside
  the limits, no faster than a joint turns, and the gripper on the segment at every row. A verb
  that has solved its whole line knows where it goes on to, which one segment does not show.
  Beside them may come `"speeds": [n rows of 7]`, how fast each joint turns at that row,
  radians a second. Every joint trails its target on its own (`kinematics.LAG_S`), so the tool
  point swings off its line while the hand turns. With the speeds each is sent ahead of its
  row by what it would trail it by when the step ends (`kinematics.LEAD_S`), as far as its
  limit, and the arm itself keeps to the line. That line is what `commanded` and `q_sent` go on
  saying. A last row with a speed aims past its end, so where the arm is to rest the speed is
  0, and that is the verb's to say. Speeds that no joint turns at are left out, and so are all
  of them where the joints are.
  `"load_n": newtons` says what hangs from the hand from here on, and either kind of intent
  may bring it. The drives are springs, which a weight bends, so in `joint` they are sent as far
  above the line as it bends them, and the arm stands on the line. It stays until another is
  said, goes in by `LOAD_STEP_N` a step, and is gone with the step that opens the hand.
  Against what turns the wrist by itself while something thin is in the fingers the drives are
  sent too, by what the joints read, and nobody has to ask for it (`wrist.py`). Nor for what joints
  1 and 3 are sent farther ahead where the arm has little hold to the side (`sideways.py`). That
  hangs on what came of the step before, so there a segment goes out step by step.
  In `abs_ik` the simulator's own solver folds the arm, and a segment is refused whose end is
  out of reach by the chain here, unless `"reckoned": True` came along: a verb that has taken
  its whole line through that solver knows better than another one does.
- `Intent(kind="gripper", params={"open": bool, "steps": n})`: hold the pose, change the gripper.

The answer is an `Ack` once the segment has been played. It is refused, in words the pilot can act
on, when the episode is over (`EPISODE_OVER`), when the pose cannot be reached, or when the
parameters are not a segment. `stop()` sends nothing: between two segments the simulator stands
still, and a verb that is interrupted sends no more. It lets the arm off, as below.

A verb plans its own path, speed and arrival out of these: nothing here retries, corrects or adds
a step nobody asked for.

**A move that ends early is let off.** An arm on its way trails the pose sent last by about 0.2 s,
and whatever plays next, a hold too, would take it on to there: 5 to 12 cm. After `let_off()` the
arm counts as sent where it stands, `commanded` and `q_sent` say so, and the next segment starts
there. Nothing is sent for it and no time passes. A verb calls it where it ends its move before
the end, and can say with it what the drives hold up from then on, where that is not what they were
told last. The transport does where the verb itself is ended inside `send_intent`, and at every
`stop()`, which is what the executor sends after a verb that it ended between two segments.

**The books stay right whoever stops waiting.** The simulator plays what it was sent to its end,
also for a verb the executor ends in the middle of a segment, and a connection can drop before the
answer. Either way the arm is read again before anything more is said or asked of it, its own step
count says what was played, and no segment is ever sent twice.

What arrives is another process's, and is taken as such: a message that is not this wire, an
answer nobody asked for or a reading that is no number ends in words, not in a traceback.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import math
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol, TypeVar

import numpy as np
from PIL import Image

from roboglot.transport.base import (
    Ack,
    CameraFrame,
    HeartbeatError,
    Intent,
    RobotState,
    TransportError,
)
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    Window,
    angle_between,
    as_pose,
    pad_forward,
    segment,
)
from roboglot_robolab.farend.wirecodec import (
    ACTION_SPACES,
    CODES,
    STATE_WIDTH,
    TARGET_WIDTH,
    WIRE,
    Camera,
    CameraSpec,
    Message,
    Refused,
    State,
    Status,
    WireError,
    cameras_in,
    encode,
    receive_async,
)
from roboglot_robolab.sideways import NUMB_RAD, Sideways
from roboglot_robolab.wrist import Wrist

DEFAULT_PORT = 8795
"""The port `robolab:sim` connects to where `--address` names none. Roboglot's own choice: nothing
upstream listens on one, and the runner names every engine's."""
LOOPBACK = {"127.0.0.1": "127.0.0.1", "localhost": "127.0.0.1", "::1": "::1", "[::1]": "::1"}
"""The only hosts this connects to, and the address each stands for. The wire has no password, so
it is kept to one machine. The far end listens on 127.0.0.1, which `localhost` is taken for here
rather than asked of a resolver that may name the other loopback first."""

MAX_SEGMENT_STEPS = 30
"""The most control steps one intent carries: two seconds at 15 Hz, which is the longest a brake
pressed in the middle of a segment waits for."""
EPISODE_WAIT_S = 600.0
"""How long `connect()` waits for the far end to have an episode running."""
EPISODE_POLL_S = 0.25
"""How often it asks meanwhile."""
SETTLE_STEPS = 8
"""For how many control steps the arm is held still as an episode begins: half a second. In 400 that
others recorded of 40 tasks something that the hand was not near moved by over 5 mm in the first
three seconds of 146, and by over 1 cm in 105, 38 cm at the most. After eight steps it had so much
still to go in 50 and 36, and after thirty in 47 and 35: no longer wait would see those out."""
CONNECT_S = 10.0
"""How long the far end has to accept a connection, on this machine or through a tunnel."""
HELLO_S = 240.0
"""How long it has to answer the hello: as patient as a status is, for the same reason."""
STATUS_S = 240.0
"""How long it has to answer a `status`, by wall clock. Its wire's own thread answers one whatever
the engine is doing, unless a library of the simulator's keeps Python's lock to itself: then nothing
in that process answers. So a silence is no failure before the longest thing there is to ask for has
had its time, an `act` (`ACT_S`). The heartbeat that gives up ends the session, and the arm stands
still meanwhile. An engine that has died is noticed at once, by its socket. From reading: Gate 0
measures how long the simulator can hold its own threads, which the far end's log says as
`stalled_s`."""
OBSERVE_S = 120.0
"""How long an `observe` may take: every camera rendered, and any segment still playing before it.
From reading, for Gate 0 to measure."""
ACT_S = 240.0
"""How long an `act` may take: eight seconds of wall clock for each of its thirty steps. From
reading, for Gate 0 to measure. It is here for an engine that hangs, which its wire's own thread
goes on answering for, and not to hurry a slow one."""
BUSY_WAIT_S = 10.0
"""How long a far end that has another pilot is asked again: the session before this one, or this
one's own dropped connection, whose end it may not have noticed yet."""
BUSY_POLL_S = 0.2
CLOSE_S = 2.0
"""How long a close waits for the socket and its reader to be gone."""
IDLE_S = 0.05
"""What `sleep` waits by wall clock once no simulated time can pass, so a loop that waits on the
clock does not hold the event loop."""
SUBSCRIBE_S = 0.5
"""How often `subscribe` gives the state, by wall clock: it never moves the simulator's."""
READ_AHEAD = 4 * 1024 * 1024
"""How much of a picture the stream takes in before it pauses the socket."""

CLOSED_PAST = 0.1
"""The measured closure past which a gripper nobody here has told anything yet is taken for one
told to close before: an open one reads 0, and one closed on something stops short of 1."""
OFF_LINE_M, OFF_LINE_RAD = 2 * kinematics.LINE_M, 2 * kinematics.LINE_RAD
"""How far from its segment joints that came with one may take the gripper: twice what the chain
solves a line to, since they were rounded on their way here."""
OFF_START_RAD = 0.05
"""How much further than one step's turn the first of them may be from the joints sent last: a
verb plans from the joints it reads, and an arm stands near where it was sent and not at it."""
ROUNDED_RAD = 1e-4
"""What their rounding may add to a step's turn: they come with five decimals."""
LOAD_STEP_N = 7.5
"""The most by which what the drives hold up changes in one control step, newtons, so that all they
may be told goes in over four of them."""
CLOSE_UP = "close_up"
"""The close-up's name among the pictures."""
MAX_CLOSE_UP_PX = 4096
"""The longest side of an enlarged close-up: three times a whole 1280 by 720 picture."""
MAX_CAMERAS = 16
MAX_CAMERA_PX = 8192

EPISODE_OVER = (
    "the episode is over: nothing sent from here does anything. Write one closing sentence and "
    "call no more tools"
)
"""What every tool says once the episode has ended."""
UNREADABLE = (
    "the arm's pose cannot be read, so there is nowhere to start a move from: observe again, and "
    "end here if it stays so"
)
"""What a move is refused with while the simulator has not given one pose made of numbers."""
TUNNEL = (
    "the simulator's wire has no password, so Roboglot connects to it on this machine alone. For "
    "one that runs elsewhere, open a tunnel, ssh -L {port}:127.0.0.1:{port} THAT-MACHINE, and "
    "give --address 127.0.0.1:{port}"
)

_GONE = ("episode_over", "no_episode", "closing")
"""The refusals that mean this connection's episode is behind it."""

T = TypeVar("T")


# ── what a verb is handed ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Seen:
    """What `look()` returned: the pictures, and the reading they were taken at."""

    state: State
    cameras: dict[str, Camera] = field(default_factory=dict)
    """By name, in the far end's order."""
    pinches: bool = False
    """Whether the wrist told then of something thin in the fingers, which in that reading are shut
    as on nothing (`wrist.py`)."""


class World(Protocol):
    """A far end this transport starts itself and ends with itself (`mock.FakeWorld`)."""

    close_bound_s: float
    """How long its close can take."""

    async def start(self) -> int:
        """Start it, and return the port it listens on."""
        ...

    async def close(self) -> None: ...

    async def last_words(self) -> str | None:
        """What it said last, once it has ended, or None while it runs."""
        ...


class EpisodeOver(TransportError):
    """Something was asked of an episode that has ended. Its words are `EPISODE_OVER`."""

    def __init__(self) -> None:
        super().__init__(EPISODE_OVER)


# ── the address ──────────────────────────────────────────────────────────────────────────────


class Address(NamedTuple):
    """Where the far end is, and which of its episodes the session is for."""

    host: str
    port: int
    episode: int | None = None
    """This one and no other, by the far end's own count, or None for whichever runs."""


def parse_address(address: str | None) -> Address:
    """`HOST:PORT`, `HOST` or `:PORT`, and `/N` after any of them for episode N alone, or
    `TransportError` in words: another machine's address says how to tunnel to it."""
    given = (address or "").strip()
    place, slash, number = given.partition("/")
    host, port = place, ""
    if place.startswith("["):
        inside, bracket, rest = place.partition("]")
        host, port = inside + bracket, rest.removeprefix(":")
    elif place.count(":") == 1:
        host, _, port = place.partition(":")
    at = DEFAULT_PORT
    if port:
        at = int(port) if port.isascii() and port.isdigit() and len(port) <= 5 else 0
        if not 1 <= at <= 65535:
            raise TransportError(
                f"robolab: {port!r} is no port: give --address as 127.0.0.1:{DEFAULT_PORT}"
            )
    known = LOOPBACK.get(host.lower() or "127.0.0.1")
    if known is None:
        raise TransportError(
            f"robolab: {given!r} is no address on this machine, as 127.0.0.1:{at} is: "
            f"{TUNNEL.format(port=at)}"
        )
    if not slash:
        return Address(known, at)
    episode = int(number) if number.isascii() and number.isdigit() and len(number) < 10 else 0
    if episode < 1:
        raise TransportError(
            f"robolab: {number!r} is no episode: after the / goes the number of one, from 1 on, "
            f"as in 127.0.0.1:{at}/1"
        )
    return Address(known, at, episode)


# ── reading what arrives ─────────────────────────────────────────────────────────────────────


def _said(text: Any, most: int = 300) -> str:
    """Another process's words, on one line, printable, and no longer than `most`. A list or an
    object is named and not written out, since one nested deep enough cannot be."""
    if isinstance(text, dict | list):
        text = f"a {type(text).__name__}"
    line = " ".join(str(text).split())
    line = "".join(c if c.isprintable() else "?" for c in line)
    return line if len(line) <= most else line[:most] + "..."


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(value: Any) -> bool:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer no float holds
        return False


@dataclass(frozen=True)
class _Welcome:
    """The far end's answer to a hello, each field checked."""

    engine: str
    versions: dict[str, str]
    action_space: str
    step_s: float
    cameras: tuple[CameraSpec, ...]
    status: Status


def _status_in(header: Mapping[str, Any]) -> Status:
    """A status whose every field is what it says it is."""
    status = Status.from_header(header)
    if not all(_count(n) for n in (status.episode, status.run, status.steps)):
        raise WireError("a status whose counts are not counts")
    if not (_finite(status.time_limit_s) and _finite(status.t)):
        raise WireError("a status whose times are not numbers")
    if not all(isinstance(b, bool) for b in (status.pilot, status.waiting, status.ended_by_pilot)):
        raise WireError("a status whose flags are neither true nor false")
    if not isinstance(status.instruction, str):
        raise WireError("a status whose instruction is not text")
    return dataclasses.replace(status, instruction=_said(status.instruction, 4000))


def _cameras_in_welcome(listed: Any) -> tuple[CameraSpec, ...]:
    if not isinstance(listed, list) or len(listed) > MAX_CAMERAS:
        raise WireError("a welcome whose list of cameras is not one")
    found: list[CameraSpec] = []
    for entry in listed:
        entry = entry if isinstance(entry, dict) else {}
        name = entry.get("name")
        sides: list[Any] = [entry.get("width"), entry.get("height")]
        if not isinstance(name, str) or not 0 < len(name) <= 64 or not name.isprintable():
            raise WireError("a welcome with a camera of no name")
        if name == CLOSE_UP or any(name == known.name for known in found):
            raise WireError(f"a welcome with two cameras called {name}")
        if not all(_count(side) and 0 < side <= MAX_CAMERA_PX for side in sides):
            raise WireError(f"a welcome whose camera {name} has no size")
        found.append(CameraSpec(name, *sides))
    return tuple(found)


def _welcome_in(message: Message) -> _Welcome:
    """The welcome, or `Refused` where it is from a far end this side cannot drive."""
    said = message.header
    if not _count(said.get("wire")) or said["wire"] != WIRE:
        raise Refused(
            "wire",
            f"it speaks version {_said(said.get('wire'), 20)} of the wire and this Roboglot "
            f"version {WIRE}: run both from the same release",
        )
    space, step_s, most = said.get("action_space"), said.get("step_s"), said.get("max_act_steps")
    if space not in ACTION_SPACES:
        raise Refused(
            "wire",
            f"it takes {_said(space, 40)} actions, and this side sends "
            f"{' or '.join(ACTION_SPACES)}",
        )
    if step_s is None or not _finite(step_s) or not 0 < step_s <= 1:
        raise WireError("a welcome whose control step is no length of time")
    if most is None or not _count(most) or most < MAX_SEGMENT_STEPS:
        raise Refused(
            "wire",
            f"it plays {_said(most, 20)} steps at a time at most, and a segment is up to "
            f"{MAX_SEGMENT_STEPS}",
        )
    status, versions = said.get("status"), said.get("versions")
    if not isinstance(status, dict):
        raise WireError("a welcome with no status")
    versions = versions if isinstance(versions, dict) else {}
    return _Welcome(
        engine=_said(said.get("engine") or "unnamed", 80),
        versions={
            _said(name, 60): _said(version, 80)
            for name, version in itertools.islice(versions.items(), 32)
        },
        action_space=str(space),
        step_s=float(step_s),
        cameras=_cameras_in_welcome(said.get("cameras")),
        status=_status_in(status),
    )


@dataclass(frozen=True)
class _Played:
    steps: int
    over: bool
    state: State
    trace: np.ndarray


def _played_in(message: Message, sent: int) -> _Played:
    """What became of an `act` of `sent` rows."""
    steps, over = message.header.get("played"), message.header.get("over")
    if steps is None or not _count(steps) or not 0 <= steps <= sent:
        raise WireError(f"it played {_said(steps, 20)} of {sent} steps, which is no count of them")
    if not isinstance(over, bool):
        raise WireError("it did not say whether the episode is over")
    trace = message.array("trace", (None, STATE_WIDTH))
    if len(trace) > sent:
        raise WireError(f"a trace of {len(trace)} readings over {sent} steps")
    state = State.from_row(message.array("state", (STATE_WIDTH,)))
    return _Played(steps, over, state, trace)


# ── one connection ───────────────────────────────────────────────────────────────────────────


class _Lost(Exception):
    """The connection is of no more use. The words say why."""


class _Silent(Exception):
    """The connection stands and an answer did not come in time."""


def _why_closed(error: Exception) -> str:
    if isinstance(error, ConnectionRefusedError):
        return "nothing listens there"
    return _said(getattr(error, "strerror", None) or str(error) or type(error).__name__)


class _Link:
    """One open connection: every question goes out under a number of its own, and one task hands
    each answer to whoever asked it, so a `status` is answered while an `act` still plays."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._ids = itertools.count(1)
        self._asked: dict[int, asyncio.Future[Message]] = {}
        self._given_up: set[int] = set()
        """Asked, and nobody waits any more: a verb ended, or it took too long. Their answers
        are dropped when they come, where an answer to anything else ends the connection."""
        self.lost: str | None = None
        """Why it is of no more use, or None while it is."""
        self._task = asyncio.create_task(self._read(), name="roboglot-robolab-wire")
        self._gone = asyncio.create_task(self._watch(), name="roboglot-robolab-socket")

    @classmethod
    async def open(cls, host: str, port: int) -> _Link:
        try:
            async with asyncio.timeout(CONNECT_S):
                reader, writer = await asyncio.open_connection(host, port, limit=READ_AHEAD)
        except TimeoutError:
            raise _Lost(f"nothing answered within {CONNECT_S:g} s") from None
        except OSError as e:
            raise _Lost(_why_closed(e)) from e
        return cls(reader, writer)

    async def _read(self) -> None:
        try:
            while (message := await receive_async(self._reader)) is not None:
                self._hand_over(message)
            why = "the far end closed it"
        except asyncio.CancelledError:
            self.end("closed from here")
            raise
        except WireError as e:
            why = str(e)
        except OSError as e:
            why = _why_closed(e)
        except Exception as e:  # a hostile message can fail in ways no list here would name
            why = f"what arrived could not be read ({type(e).__name__}: {e})"
        self.end(why)

    async def _watch(self) -> None:
        """End it once the socket is gone. The reader hears of that too, but not always: a loss
        that comes in one turn of the loop with a part of a message leaves it waiting for the
        rest for ever, since `StreamReader.readexactly` looks for a loss only as it begins.
        Windows' own loop hands the two over like that. Never cancelled, as that would cancel
        what it waits for: `end` closes the socket, and with it this is done."""
        try:
            await self._writer.wait_closed()
            why = "the far end closed it"
        except Exception as e:
            why = _why_closed(e)
        self.end(why)

    def _hand_over(self, message: Message) -> None:
        if (waiting := self._asked.pop(message.id, None)) is not None:
            if not waiting.done():
                waiting.set_result(message)
        elif message.id in self._given_up:
            self._given_up.discard(message.id)
        elif message.kind == "refused" and message.id == 0:
            # what a far end says before it hangs up on something it could not read or has no
            # room for, which is an answer to no question in particular
            raise WireError(f"the far end broke off: {_said(message.header.get('why'))}")
        else:
            raise WireError("it answered something nobody asked")

    def end(self, why: str) -> None:
        """Take the connection for lost, for this reason, and tell whoever waits on it."""
        if self.lost is None:
            self.lost = _said(why)
        asked, self._asked = self._asked, {}
        for waiting in asked.values():
            if not waiting.done():
                waiting.set_exception(_Lost(self.lost))
        with contextlib.suppress(Exception):
            self._writer.close()
        if self._task is not asyncio.current_task():
            self._task.cancel()

    async def ask(
        self,
        kind: str,
        header: Mapping[str, Any] | None = None,
        arrays: Mapping[str, np.ndarray] | None = None,
        *,
        answer: str,
        within: float,
    ) -> Message:
        """Send one question and wait `within` seconds of wall clock for its `answer`. Raises
        `Refused`, `_Silent`, or `_Lost` where the connection went or was never this wire."""
        if self.lost is not None:
            raise _Lost(self.lost)
        number = next(self._ids)
        data = encode(kind, number, header, arrays)
        waiting: asyncio.Future[Message] = asyncio.get_running_loop().create_future()
        self._asked[number] = waiting
        try:
            async with asyncio.timeout(within):
                self._writer.write(data)
                await self._writer.drain()
                message = await waiting
        except TimeoutError:
            raise _Silent(f"no answer to {kind} within {within:g} s") from None
        except OSError as e:
            self.end(_why_closed(e))
            raise _Lost(self.lost) from e
        finally:
            if self._asked.pop(number, None) is not None:
                self._given_up.add(number)
            elif waiting.done() and not waiting.cancelled():
                waiting.exception()  # taken here, where the write failed before anyone waited
        if message.kind == "refused":
            code, why = message.header.get("code"), message.header.get("why")
            raise Refused(
                code if isinstance(code, str) and code in CODES else "bad_request",
                _said(why) if isinstance(why, str) and why.strip() else "it gave no reason",
            )
        if message.kind != answer:
            self.end(f"it answered {kind} with {_said(message.kind, 40)}")
            raise _Lost(self.lost)
        return message

    async def close(self) -> None:
        self.end("closed from here")
        await asyncio.wait({self._task, self._gone}, timeout=CLOSE_S)


# ── the transport ────────────────────────────────────────────────────────────────────────────


class _No(Exception):
    """A segment that is not sent or was not played, and why in words the pilot can act on."""


@dataclass
class _Segment:
    """One segment: what was asked for, and then what went out for it."""

    steps: int
    tool: np.ndarray | None = None
    """Where it ends, or None to hold the pose last sent."""
    closed: bool | None = None
    """What the gripper is told, or None to leave it as it was told last."""
    joints: np.ndarray | None = None
    """The joints at every step, where whoever asked has worked them out. They are advice, and the
    pose is what was asked for. So the ones that do not fit it are left out and not refused, and
    in `abs_ik`, where the simulator's own solver folds the arm, all of them are: nothing there
    could follow them, and the pose lacks nothing without them."""
    speeds: np.ndarray | None = None
    """How fast each joint turns at every step, radians a second, where that came along too:
    what is sent leads the joints by as much as the arm trails it. Of no use without them."""
    reckoned: bool = False
    """Whether whoever asked has taken it through the simulator's own solver, which gets to the
    end of lines that the chain here gives up. In `abs_ik` its end is then not asked for again;
    in `joint` it changes nothing, since there the chain here is what folds the arm."""
    poses: np.ndarray = field(default_factory=lambda: np.empty((0, 7)))
    line: np.ndarray = field(default_factory=lambda: np.empty((0, 7)))
    """The joints at every step in `joint`, which what is sent may lead."""
    rows: np.ndarray = field(default_factory=lambda: np.empty((0, TARGET_WIDTH)))
    began: int = 0
    """The arm's step count before it."""
    let_off: bool = False
    """Whether the arm is let off once this has played."""
    load_n: float | None = None
    """What hangs from the hand from here on, newtons, or None to leave it as it was told last."""
    loads: np.ndarray = field(default_factory=lambda: np.empty(0))
    """What the drives are sent to hold up at every step."""
    why: str = ""
    """What it is for, where no verb has asked for it."""


class RoboLabTransport:
    """See the module's docstring for what it promises."""

    picture_format = "jpeg"
    """How the pilot is sent its pictures. The renderer's noise makes a PNG of 1 to 1.5 MB of each,
    and Claude Code leaves a session's oldest pictures out once all of them together are too much
    for one request: after 8 to 17 looks, by the 32 MB its error texts speak of."""

    def __init__(
        self, address: str | None = None, *, name: str = "sim", world: World | None = None
    ) -> None:
        """`world` is a far end to start at `connect()` and end at `close()`, which then says the
        port; without one, `address` says where the running one is."""
        self.name = name
        self.host, self.port, self.only = parse_address(address)
        """`only` is the number of the one episode this session is for, or None for any."""
        self._role = "pilot" if self.only is None else "watch"
        """What it says hello as. A session for one episode watches until that one runs."""
        self.world = world
        self.engine: str | None = None
        self.versions: dict[str, str] = {}
        self.cameras: tuple[CameraSpec, ...] = ()
        self.action_space = ACTION_SPACES[0]
        self.step_s = 0.0
        """How long one control step is, simulated: the welcome's word, and 0 before one."""
        self.episode: int | None = None
        """The number of the episode this connection is bound to, or None before one."""
        self.camera_error: str | None = None
        """Why the last look gave fewer pictures than there are cameras, or None."""
        self.move_lock = asyncio.Lock()
        self._link: _Link | None = None
        self._bound = Status()
        """The status this connection was bound at."""
        self._over = False
        self._closed = False
        self._failed: str | None = None
        """Why the connection could not be opened again, once it could not: nothing is asked
        after that."""
        self._opening = asyncio.Lock()
        self._turn = asyncio.Lock()
        """Held by whatever the engine is asked, one thing at a time. A status passes it by."""
        self._reading: State | None = None
        self._clock = 0.0
        self._q: np.ndarray | None = None
        """The last joints read that were numbers."""
        self._commanded: np.ndarray | None = None
        self._joints: np.ndarray | None = None
        """The joints last sent, in the `joint` action space, or None before any."""
        self._load = self._load_told = 0.0
        """What the drives held up in the last step, newtons, and what they are to come to."""
        self._wrist = Wrist()
        self._sideways = Sideways()
        self._told_to_close = False
        self._sent: _Segment | None = None
        """A segment that went out and whose answer has not come."""
        self._unsure = False
        """Whether the arm has to be read again before anything is said or asked of it: a
        segment is out whose answer has not come, or the connection was opened again."""
        self._seen: Seen | None = None
        self._trace: np.ndarray | None = None
        self._window: Window | None = None

    @property
    def where(self) -> str:
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"

    # ── connecting ──────────────────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Say hello, wait for an episode to be running, bind to it, and take the first reading.
        Whatever was opened is closed again when that fails or is cancelled.

        What this raises opens with the adapter's name, for the person who gave the address. The
        pilot reads whatever is raised later, and no word it is given names the benchmark."""
        if self._closed or self._link is not None:
            raise TransportError("robolab: a transport connects once, and this one has")
        try:
            if self.world is not None:
                self.host, self.port = "127.0.0.1", await self.world.start()
            await self._bind(await self._greet())
        except BaseException as e:
            await self.close()
            if isinstance(e, TransportError):
                raise TransportError(f"robolab: {e}") from e
            raise

    async def _greet(self) -> Status:
        """Say hello over a new connection, take in what the far end says of itself, and return
        how it stands."""
        if self._link is not None:
            await self._link.close()
        self._link, welcome = await self._first_hello()
        self.engine, self.versions = welcome.engine, welcome.versions
        self.cameras = welcome.cameras
        self.action_space, self.step_s = welcome.action_space, welcome.step_s
        return welcome.status

    async def _hello(self) -> tuple[_Link, _Welcome]:
        """A connection the far end has welcomed in this role, or `Refused` or `_Lost`."""
        link = await _Link.open(self.host, self.port)
        try:
            who = {"wire": WIRE, "role": self._role, "who": "roboglot"}
            answered = await link.ask("hello", who, answer="welcome", within=HELLO_S)
            return link, _welcome_in(answered)
        except (_Silent, WireError) as e:
            link.end(str(e))
            raise _Lost(str(e)) from e
        except BaseException:
            link.end("closed from here")
            raise

    async def _welcomed(self) -> tuple[_Link, _Welcome]:
        """`_hello`, asked again for a while where another pilot still has the far end."""
        until = time.monotonic() + BUSY_WAIT_S
        while True:
            try:
                return await self._hello()
            except Refused as e:
                if e.code != "busy" or time.monotonic() >= until:
                    raise
            await asyncio.sleep(BUSY_POLL_S)

    async def _first_hello(self) -> tuple[_Link, _Welcome]:
        try:
            return await self._welcomed()
        except Refused as e:
            raise TransportError(f"the far end at {self.where} cannot be used: {e.why}") from e
        except _Lost as e:
            if self.world is not None:
                why = await self._with_last_words(f"no connection: {e}")
                raise TransportError(why) from e
            raise TransportError(
                f"no connection to a simulator at {self.where}: {e}. Start RoboLab with this "
                "package's far end first (docs/guides/robolab/README.md), and give --address its "
                "port"
            ) from e

    async def _bind(self, status: Status) -> None:
        """Wait for an episode this session may take, take it for this connection's, and read the
        arm."""
        until = time.monotonic() + EPISODE_WAIT_S
        while True:
            if status.phase == "closing":
                if self.world is not None and self._link is not None:
                    await self._link.close()  # which a world on its way out waits for
                said = f"the simulator at {self.where} is shutting down"
                raise TransportError(await self._with_last_words(said))
            if self._ours(status):
                if self._role == "watch":
                    self._role = "pilot"
                    status = await self._greet()
                    continue  # it may be over by now
                self.episode, self._bound, self._over = status.episode, status, False
                self._sideways = Sideways(self.engine or "")
                with contextlib.suppress(EpisodeOver):
                    async with self._turn:
                        self._read_off((await self._observe([])).state)
                    self._told_to_close, self._unsure = self._reads_closed(), False
                    await self._let_settle()
                    return
                self.episode, self._over = None, False  # it ended first: wait for the next one
            if time.monotonic() >= until:
                none = "no episode" if self.only is None else f"no episode {self.only}"
                raise TransportError(
                    f"{none} began at {self.where} within {EPISODE_WAIT_S:g} s: start one "
                    "there, then connect again"
                )
            await asyncio.sleep(EPISODE_POLL_S)
            status = await self._status()

    async def _let_settle(self) -> None:
        """Hold the arm as it stands where the episode has only just begun. Whatever comes of that,
        the session goes on."""
        if self._reading is not None and self._reading.steps == 0:
            await self._play(_Segment(steps=SETTLE_STEPS, why="settling"))

    def _ours(self, status: Status) -> bool:
        """Whether an episode runs that this session may take. `TransportError` where it is for
        one that is over, which no waiting brings back."""
        # one that a pilot has ended may still count as running while it is held to its end
        runs = status.phase == "running" and not status.ended_by_pilot
        if self.only is None or (runs and status.episode == self.only):
            return runs
        if status.episode < self.only:
            return False
        now = "running" if runs else "over too"
        later = f" and episode {status.episode} is {now}" if status.episode > self.only else ""
        raise TransportError(
            f"episode {self.only} is over{later}: this session was started for episode "
            f"{self.only} and takes no other. Start another session for another episode"
        )

    def _reads_closed(self) -> bool:
        reading = self._reading
        return reading is not None and reading.gripper > CLOSED_PAST  # which NaN is not

    def _linked(self) -> _Link:
        if self._closed:
            raise TransportError("the connection to the simulator was closed from here")
        if self._failed is not None:
            raise TransportError(self._failed)
        if self._link is None:
            raise TransportError("not connected yet")
        return self._link

    async def _open_again(self, dropped: _Link, why: str) -> None:
        """Open the connection once more in place of `dropped`, and bind it to the same episode.
        An episode that has moved on meanwhile is over, which is no failure. Raises
        `TransportError` where the far end cannot be reached, now and from then on."""
        async with self._opening:
            if self._linked() is not dropped or self._over:
                return  # whoever noticed first has done it, or there is nothing to open it for
            self._unsure = True
            try:
                self._link, welcome = await self._welcomed()
            except (Refused, _Lost) as e:
                if isinstance(e, Refused) and e.code in _GONE and self.episode is not None:
                    self._over = True
                    return
                self._failed = await self._with_last_words(
                    f"the connection to the simulator at {self.where} was lost ({why}), and "
                    f"opening it again failed: {e}"
                )
                raise TransportError(self._failed) from e
            if self._closed:  # while this waited
                await self._link.close()
                self._linked()
            if self.episode is None:
                return
            now, then = welcome.status, self._bound
            if now.instruction != then.instruction or welcome.action_space != self.action_space:
                self._over = True
            self._note(now)

    async def _with_last_words(self, why: str) -> str:
        """`why`, and what the far end this transport started said last, where it has ended."""
        words = await self.world.last_words() if self.world is not None else None
        return f"{why}. {words}" if words else why

    # ── asking ──────────────────────────────────────────────────────────────────────────────

    async def _once(
        self,
        link: _Link,
        kind: str,
        header: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray] | None = None,
        *,
        answer: str,
        within: float,
        read: Callable[[Message], T],
    ) -> T:
        """Ask one thing and read the answer. An answer that is not what the wire says it is costs
        the connection, as one that never was a message does."""
        message = await link.ask(kind, header, arrays, answer=answer, within=within)
        try:
            return read(message)
        except WireError as e:
            link.end(str(e))
            raise _Lost(str(e)) from e

    async def _talk(
        self,
        kind: str,
        header: Mapping[str, Any],
        *,
        answer: str,
        within: float,
        read: Callable[[Message], T],
    ) -> T:
        """Ask one thing that moves nothing, and so can be asked again: once, over the connection
        opened again, where this one drops."""
        link = self._linked()
        try:
            try:
                return await self._once(link, kind, header, answer=answer, within=within, read=read)
            except _Lost as e:
                await self._open_again(link, str(e))
            if self._over:
                raise EpisodeOver()
            link = self._linked()
            return await self._once(link, kind, header, answer=answer, within=within, read=read)
        except _Silent as e:
            raise TransportError(f"the simulator at {self.where} gave {e}") from e
        except _Lost as e:
            raise TransportError(
                f"the connection to the simulator at {self.where} was opened again and lost "
                f"again: {e}"
            ) from e

    async def _status(self) -> Status:
        try:
            return await self._talk(
                "status",
                {},
                answer="status",
                within=STATUS_S,
                read=lambda message: _status_in(message.header),
            )
        except Refused as e:
            raise TransportError(f"the simulator gives no status: {e.why}") from e

    def _note(self, status: Status) -> None:
        """Whether this connection's episode is still the one running."""
        if (
            status.phase != "running"
            or status.ended_by_pilot
            or (status.episode, status.run) != (self._bound.episode, self._bound.run)
        ):
            self._over = True

    async def _observe(self, cameras: Sequence[str] | None) -> Seen:
        """The arm's reading with these cameras' pictures, or all of them. `_turn` is held. An
        arm with fewer steps behind it than before is another episode's, whose number happens to
        be the same: a simulator that was started again."""
        try:
            seen = await self._talk(
                "observe",
                {"episode": self.episode, "cameras": None if cameras is None else list(cameras)},
                answer="observation",
                within=OBSERVE_S,
                read=self._seen_in,
            )
        except Refused as e:
            if e.code in _GONE:
                self._over = True
                raise EpisodeOver() from e
            raise TransportError(e.why) from e
        if self._reading is not None and seen.state.steps < self._reading.steps:
            self._over = True
            raise EpisodeOver()
        return seen

    def _seen_in(self, message: Message) -> Seen:
        state = State.from_row(message.array("state", (STATE_WIDTH,)))
        came = {camera.name: camera for camera in cameras_in(message)}
        known = [camera.name for camera in self.cameras]
        for name, camera in came.items():
            if name not in known:
                raise WireError(f"a picture from {_said(name, 64)}, which the welcome did not list")
            if 0 in camera.rgb.shape:
                raise WireError(f"a picture from {name} with nothing in it")
        pictures = {name: came[name] for name in known if name in came}
        return Seen(state, pictures, bool(self._wrist.pinches))

    async def _ready(self) -> None:
        """Have a connection that stands and books that are right before the engine is asked for
        anything, or raise `EpisodeOver`. `_turn` is held."""
        if not self._over:
            link = self._linked()
            if link.lost is not None:
                await self._open_again(link, link.lost)
        if self._unsure and not self._over:
            await self._settle()
        if self._over:
            raise EpisodeOver()

    # ── the reading ─────────────────────────────────────────────────────────────────────────

    def _read_off(self, state: State) -> None:
        """Take a reading for the present one."""
        self._reading = state
        at = state.t if math.isfinite(state.t) else state.steps * self.step_s
        self._clock = max(self._clock, at)
        if np.isfinite(state.q).all():
            self._q = state.q
        if self._commanded is None:
            with contextlib.suppress(ValueError):  # not a pose yet: the next reading may be one
                self._commanded = as_pose(state.tool)

    def _account(self, sent: _Segment, played: int, state: State, trace: np.ndarray | None) -> None:
        """Enter `played` steps of a segment, and the reading after them."""
        if played > 0:
            self._commanded = sent.poses[played - 1].copy()
            self._told_to_close = bool(sent.rows[played - 1, 7] > 0.5)
            if self.action_space == "joint":
                self._joints = sent.line[played - 1].copy()
                self._load, self._load_told = float(sent.loads[played - 1]), sent.load_n or 0.0
                self._feel(sent.rows[:played], trace)
        self._trace = trace
        self._read_off(state)
        if sent.let_off:
            self._stand(state)

    def _feel(self, rows: np.ndarray, trace: np.ndarray | None) -> None:
        """Read what turns the wrist by itself off every step of a segment that was played, but
        where the arm has little hold to the side: what joints 1 and 3 are off by there would read
        as a push on the hand."""
        before = self._q
        for row, reading in zip(rows, () if trace is None else trace, strict=False):
            q, shut = reading[9:16], float(reading[16])  # as `State.row` has them
            if row[7] <= 0.5:
                self._wrist.forget()
            elif before is not None and not self._loose(before):
                self._wrist.feel(before, row[:7], q, shut, self.step_s)
            before = q

    def _loose(self, q: np.ndarray) -> bool:
        """Whether the arm has too little hold to the side with its joints so to feel a push from
        there, as far as is known."""
        near = self.action_space == "joint" and abs(float(q[1])) < NUMB_RAD
        return near and self._sideways.loose

    def let_off(self, load_n: float | None = None) -> None:
        """Count the arm as sent where it stands, or where it will once what is in the air has
        played: for a move that ends before its end, and that a hold or the next move would else
        go on with. `load_n` is what the drives hold up from then on, or None to leave it. Sends
        nothing, and no time passes."""
        if self._sent is not None:
            self._sent.let_off = True
            self._sent.load_n = self._sent.load_n if load_n is None else load_n
            return
        if load_n is not None:
            self._load = self._load_told = load_n
        if self._reading is not None:
            self._stand(self._reading)

    def _stand(self, state: State) -> None:
        if state.readable:  # an arm that is not keeps what it was sent, and time can pass
            self._commanded = as_pose(state.tool)
            if self._joints is not None:
                self._joints = state.q

    async def _settle(self) -> int:
        """Read the arm after an answer that never came or a connection opened again, and enter
        what was played of the segment sent last, by the arm's own step count: how many steps
        that was. `_turn` is held."""
        sent, state = self._sent, (await self._observe([])).state
        self._sent, self._unsure = None, False
        if sent is None:
            self._read_off(state)
            return 0
        played = max(0, min(sent.steps, state.steps - sent.began))
        self._account(sent, played, state, None)
        return played

    async def get_state(self) -> RobotState:
        """The last reading, which is exact: nothing moves between two segments. One that is
        still playing is waited for, also where the verb that sent it has ended."""
        if not self._over:
            self._linked()
            if self._unsure:
                async with self._turn:
                    with contextlib.suppress(EpisodeOver):
                        await self._ready()
        reading = self._reading
        if reading is None:
            raise TransportError("not connected yet")
        limit = float(self._bound.time_limit_s)
        extras: dict[str, Any] = {
            "tool": _measured(reading.tool),
            "commanded": None if self._commanded is None else _numbers(self._commanded),
            "closed": self._told_to_close,
            "gripper": float(reading.gripper) if math.isfinite(reading.gripper) else None,
            "q": _numbers(reading.q),
            "q_sent": None if self._joints is None else _numbers(self._joints),
            "lead_s": kinematics.LEAD_S if self.action_space == "joint" else 0.0,
            "load_n": self._load if self.action_space == "joint" else None,
            "pinches": self._wrist.pinches if self.action_space == "joint" else False,
            "loose": self._loose(reading.q),
            "weak": self.action_space == "joint" and self._sideways.loose,
            "turns": self._sideways.went if self._loose(reading.q) else 0.0,
            "time_limit_s": limit,
            "seconds_left": max(0.0, limit - self._clock),
            "step_s": self.step_s,
            "episode": self.episode,
            "over": self._over,
            "instruction": self._bound.instruction,
            "action_space": self.action_space,
        }
        if not reading.readable:
            extras["state_stale"] = True  # which `RobotState.summary` says as unreadable
        return RobotState(t=self._clock, policy="hold", extras=extras)

    def now(self) -> float:
        """Simulated seconds of the episode, 0 before there is one. Never goes back."""
        return self._clock

    # ── moving ──────────────────────────────────────────────────────────────────────────────

    async def send_intent(self, intent: Intent) -> Ack:
        if intent.kind == "stop":
            await self.stop()
            return Ack()
        try:
            wanted = _segment_in(intent)
        except _No as e:
            return Ack(accepted=False, reason=str(e))
        try:
            return await self._play(wanted)
        except BaseException:  # the verb is ended, by a cancel or for want of an answer
            if self._sent is None or self._sent is wanted:  # and not one another waits for
                self.let_off()
            raise

    async def _play(self, wanted: _Segment) -> Ack:
        """Send a segment once it is its turn, and wait until it has played. A verb that is ended
        before then has sent nothing, and one that is ended while it plays leaves the books unsure
        until the arm has been read again (`_settle`)."""
        async with self._turn:
            try:
                await self._ready()
                self._plan(wanted)
                played = await self._act(wanted)
                if played == wanted.steps:
                    return Ack()
                if self._over:
                    raise EpisodeOver()
                raise _No(
                    f"the simulator played {played} of its {wanted.steps} steps and no more: "
                    "observe, then decide again"
                )
            except (EpisodeOver, _No) as e:
                return Ack(accepted=False, reason=str(e))

    async def _act(self, wanted: _Segment) -> int:
        """Send a planned segment and enter what came of it: how many of its steps were played.
        It goes out once, and in one piece but for the steps on which the arm may have little hold
        to the side (`_next`). After a stop no further piece goes out. Where the connection drops
        before the answer, the arm's own step count says what was played, over the connection opened
        again."""
        link, reading, q = self._linked(), self._reading, self._q
        wanted.began = 0 if reading is None else reading.steps
        self._sent, self._unsure = wanted, True
        steps, trace, played = 0, np.empty((0, STATE_WIDTH)), None
        try:
            while played is None or not (played.over or steps == wanted.steps):
                rows = self._next(wanted, steps, q)
                played = await self._asked(link, rows, wanted.why)
                steps, trace = steps + played.steps, np.concatenate((trace, played.trace))
                for row, state in zip(rows, played.trace, strict=False):
                    before, q = q, state[9:16]  # as `State.row` has them
                    if before is not None and self.action_space == "joint":
                        self._sideways.feel(before, row[:7], q, self.step_s)
                if played.steps < len(rows) or wanted.let_off:
                    break
        except Refused as e:
            self._sent, self._unsure = None, False
            if played is not None:
                self._account(wanted, steps, played.state, trace)
            if e.code in _GONE:
                self._over = True
                raise EpisodeOver() from e
            raise _No(f"the simulator would not play it: {e.why}") from e
        except _Silent as e:
            raise TransportError(
                f"the simulator at {self.where} gave {e}, so the move may still be playing"
            ) from e
        except _Lost as e:
            await self._open_again(link, str(e))
            if self._over:
                raise EpisodeOver() from e
            steps = await self._settle()
            if steps < wanted.steps:
                raise _No(
                    "the connection to the simulator dropped on the way and is open again: "
                    f"{steps} of the {wanted.steps} steps were played, and none is sent twice. "
                    "Observe, then decide again"
                ) from e
            return steps
        self._sent, self._unsure = None, False
        self._over = self._over or played.over
        self._account(wanted, steps, played.state, trace)
        return steps

    async def _asked(self, link: _Link, rows: np.ndarray, why: str) -> _Played:
        """Have these rows of a segment played, and what became of them."""
        return await self._once(
            link,
            "act",
            {"episode": self.episode, **({"why": why} if why else {})},
            {"targets": rows},
            answer="played",
            within=ACT_S,
            read=lambda message: _played_in(message, len(rows)),
        )

    def _next(self, wanted: _Segment, played: int, q: np.ndarray | None) -> np.ndarray:
        """Which rows go out next, once so many have been played and the arm stands at `q`: all
        that are left, or those up to where the arm may have little hold to the side. There each
        goes out by itself, since what it is sent hangs on what came of the one before it. Joints
        that read no numbers, as where the simulator's physics blow up, say nothing of that."""
        rows = wanted.rows[played:]
        if self.action_space != "joint" or q is None or not np.isfinite(q).all():
            return rows
        if not self._sideways.near(q, rows[0]):
            near = (i for i, row in enumerate(rows) if self._sideways.near(row))
            return rows[: next(near, len(rows))]
        rows[0, :7] = self._sideways.against(rows[0, :7], q, self.step_s)
        return rows[:1]

    def _plan(self, wanted: _Segment) -> None:
        """Lay the segment out as the rows that go on the wire, from the pose last sent, or raise
        `_No`."""
        start = self._commanded
        if start is None:
            raise _No(UNREADABLE)
        end = start if wanted.tool is None else wanted.tool
        still = bool(np.allclose(end, start, rtol=0.0, atol=1e-9))
        poses = np.tile(start, (wanted.steps, 1)) if still else segment(start, end, wanted.steps)
        rows = np.empty((wanted.steps, TARGET_WIDTH))
        rows[:, 7] = self._told_to_close if wanted.closed is None else wanted.closed
        if self.action_space == "joint":
            wanted.line = self._joints_through(poses, wanted.joints, still=still)
            own = wanted.line is wanted.joints
            closed = bool(rows[0, 7] > 0.5)
            up = self._held_up(wanted, closed=closed)
            rows[:, :7] = _ahead(wanted.line, wanted.speeds if own else None, up)
            if closed:
                rows[:, :7] = self._wrist.against(rows[:, :7])
        else:
            if not still and not wanted.reckoned and (why := self._out_of_reach(end)):
                raise _No(why)
            rows[:, :7] = poses
        if not np.isfinite(rows).all():
            raise _No("the way there cannot be worked out: give a position in metres, within reach")
        wanted.poses, wanted.rows = poses, rows

    def _held_up(self, wanted: _Segment, *, closed: bool) -> np.ndarray | None:
        """How far off its line each joint is sent at every step, for the drives to hold up what
        hangs from the hand, or None where that is nothing.

        It is gone at once with the step that opens the hand. A thing that stands bears its own
        weight then, where a pull that dies away over some steps would lift it while the pads part.
        One in the air falls before the arm has sunk by a centimetre."""
        told = self._load_told if wanted.load_n is None else wanted.load_n
        wanted.load_n = told if closed else 0.0
        by = LOAD_STEP_N * np.arange(1, wanted.steps + 1)
        wanted.loads = (self._load + np.clip(told - self._load, -by, by)) * closed
        if not wanted.loads.any():
            return None
        reading = self._reading
        closure = 1.0 if reading is None or not reading.readable else reading.gripper
        levers = [kinematics.levers(row, pad_forward(closure))[2] for row in wanted.line]
        return np.asarray(wanted.loads[:, None] * levers / kinematics.STIFFNESS_NM)

    def _out_of_reach(self, pose: np.ndarray) -> str | None:
        """Why the arm cannot take this pose, or None where it can, or where no joints have been
        read to ask it from. The simulator's own solver would chase it and stop short."""
        return None if self._q is None else kinematics.reach_refusal(pose, self._q)

    def _joints_through(
        self, poses: np.ndarray, given: np.ndarray | None, *, still: bool
    ) -> np.ndarray:
        """Joint targets through `poses`, from the joints last sent, or the ones read before any
        were: the ones that came along where they fit, and else solved here. They may honestly not
        fit, since the pads they were worked out for move as the gripper does. A segment that goes
        nowhere sends the same ones again."""
        seed = self._q if self._joints is None else self._joints
        if seed is None:
            raise _No(UNREADABLE)
        if given is not None and _fit(given, poses, seed, self.step_s):
            return given
        if still:
            return np.tile(seed, (len(poses), 1))
        found = kinematics.follow(poses, seed)
        if isinstance(found, kinematics.Unreachable):
            raise _No(found.why)
        return np.asarray(found, dtype=np.float64).reshape(len(poses), 7)

    async def sleep(self, seconds: float) -> None:
        """Let `seconds` of simulated time pass, at least, with the arm held where it was last
        sent. Once the episode is over no time passes, and this returns after a moment."""
        self._linked()
        steps = math.ceil(seconds / self.step_s - 1e-6) if seconds > 0 else 0
        while steps > 0 and not self._over:
            now = min(steps, MAX_SEGMENT_STEPS)
            ack = await self._play(_Segment(steps=now))
            if not ack.accepted and not self._over:
                raise TransportError(f"the arm was not held: {ack.reason}")
            steps -= now
        await asyncio.sleep(IDLE_S if self._over else 0)

    async def stop(self) -> None:
        """Nothing is sent, and it always succeeds. The simulator moves only while a segment
        plays, so once a verb sends no more, the arm goes no further than the segment it is in,
        at most `MAX_SEGMENT_STEPS`, and stands still there, whatever plays next: it is let
        off."""
        self.let_off()

    @property
    def stop_error(self) -> str | None:
        """Why the last stop did not reach the arm: never, since none has to."""
        return None

    # ── seeing ──────────────────────────────────────────────────────────────────────────────

    @property
    def camera_keys(self) -> tuple[str, ...]:
        """Every picture an observation holds, by name, the primary camera's first."""
        names = tuple(camera.name for camera in self.cameras)
        return names if self._window is None else (*names, CLOSE_UP)

    @property
    def last_look(self) -> Seen | None:
        return self._seen

    @property
    def last_trace(self) -> np.ndarray | None:
        """The reading after each step of the segment played last, or None before any and after
        one whose answer was lost with its connection."""
        return self._trace

    @property
    def window(self) -> Window | None:
        return self._window

    def set_window(self, window: Window | None) -> None:
        """Set the close-up every look from now on ends with, or none. `ValueError` for one that
        is not inside its camera's picture or grows past `MAX_CLOSE_UP_PX`."""
        if window is not None:
            camera = next((c for c in self.cameras if c.name == window.camera), None)
            if camera is None:
                names = ", ".join(c.name for c in self.cameras) or "none"
                raise ValueError(f"no camera is called {window.camera!r}: there are {names}")
            sides = (window.left, window.top, window.width, window.height, window.scale)
            if not all(_count(n) for n in sides):
                raise ValueError("a close-up is whole pixels, enlarged a whole number of times")
            if (
                min(window.left, window.top) < 0
                or min(window.width, window.height, window.scale) < 1
                or window.left + window.width > camera.width
                or window.top + window.height > camera.height
            ):
                raise ValueError(
                    f"a close-up lies inside {camera.name}'s {camera.width} by {camera.height} "
                    "pixels"
                )
            if max(window.width, window.height) * window.scale > MAX_CLOSE_UP_PX:
                raise ValueError(f"a close-up is at most {MAX_CLOSE_UP_PX} pixels a side")
        self._window = window

    async def look(self) -> Seen:
        """Every camera's picture of now. Costs no simulated time; a segment still playing for a
        verb that has ended is waited for."""
        async with self._turn:
            await self._ready()
            seen = await self._observe(None)
            self._read_off(seen.state)
            self._seen = seen
            return seen

    async def get_frames(self) -> list[CameraFrame]:
        """`look()` as the pictures the pilot sees. No picture is an empty list, and
        `camera_error` says why."""
        try:
            seen = await self.look()
        except TransportError as e:
            self.camera_error = str(e)
            return []
        frames = [
            CameraFrame(name, _picture(camera.rgb), primary=name == self.cameras[0].name)
            for name, camera in seen.cameras.items()
        ]
        missing = [camera.name for camera in self.cameras if camera.name not in seen.cameras]
        if (window := self._window) is not None:
            from_camera = seen.cameras.get(window.camera)
            cut = None if from_camera is None else _close_up(from_camera, window)
            if cut is None:
                missing.append(CLOSE_UP)
            else:
                frames.append(CameraFrame(CLOSE_UP, cut))
        self.camera_error = f"no picture came from {', '.join(missing)}" if missing else None
        return frames

    async def get_frame(self) -> Image.Image | None:
        """The primary camera's picture, or None."""
        return next((frame.image for frame in await self.get_frames() if frame.primary), None)

    # ── the rest of the protocol ────────────────────────────────────────────────────────────

    async def heartbeat(self) -> None:
        """Ask the far end's status, which its wire answers whatever the engine does. Once the
        episode is over there is nothing left to watch and nothing to raise: every tool says so
        itself, and a far end that has gone by then has only finished."""
        if self._over and not self._closed:
            return
        try:
            self._note(await self._status())
        except EpisodeOver:
            return
        except TransportError as e:
            raise HeartbeatError(str(e)) from e

    async def subscribe(self, topic: str) -> AsyncIterator[dict[str, Any]]:
        """The state every `SUBSCRIBE_S` of wall clock, which moves nothing."""
        while not self._closed:
            await asyncio.sleep(SUBSCRIBE_S)
            yield {"topic": topic, **(await self.get_state()).model_dump()}

    @property
    def close_bound_s(self) -> float:
        """How long a close can take: the connection's, and the far end's own where this
        transport started it."""
        return CLOSE_S + (self.world.close_bound_s if self.world is not None else 0.0)

    async def close(self) -> None:
        """Let go of the connection, and end the far end where this transport started it. The
        episode is left as it is: ending it is for whoever runs the episodes. Safe to call
        twice."""
        self._closed = True
        link, self._link = self._link, None
        try:
            if link is not None:
                await link.close()
        finally:
            if self.world is not None:
                await self.world.close()


# ── small helpers ────────────────────────────────────────────────────────────────────────────


def _numbers(values: np.ndarray) -> list[float] | None:
    """Plain floats, or None where any is not a number."""
    return [float(v) for v in values] if np.isfinite(values).all() else None


def _measured(tool: np.ndarray) -> list[float] | None:
    """A measured pose as it was read, or None where it is none: not all of it is numbers, or
    its quaternion has no length and is no rotation."""
    try:
        as_pose(tool)
    except ValueError:
        return None
    return _numbers(tool)


def _segment_in(intent: Intent) -> _Segment:
    """What a `pose` or a `gripper` intent asks for, or `_No` in words."""
    params = intent.params
    if intent.kind not in ("pose", "gripper"):
        raise _No(f"this arm takes pose and gripper intents, not {intent.kind}")
    steps = params.get("steps")
    if steps is None or not _count(steps) or not 1 <= steps <= MAX_SEGMENT_STEPS:
        raise _No(f"steps is a whole number from 1 to {MAX_SEGMENT_STEPS}, not {_said(steps, 40)}")
    if intent.kind == "gripper":
        if not isinstance(params.get("open"), bool):
            raise _No("open is true to open the gripper or false to close it")
        return _Segment(steps=steps, closed=not params["open"], load_n=_load_in(params))
    if not isinstance(params.get("closed"), bool):
        raise _No("closed is true to hold the gripper closed on the way or false to hold it open")
    try:
        tool = as_pose(params.get("tool"))  # type: ignore[arg-type]  # it refuses what is no pose
    except (TypeError, ValueError, OverflowError) as e:
        raise _No(f"tool is seven numbers, x, y, z, qw, qx, qy and qz: {_said(e, 200)}") from e
    joints = _angles(params.get("joints"), steps)
    speeds = _speeds(params.get("speeds"), steps)
    reckoned = params.get("reckoned") is True
    asked = _Segment(steps, tool, params["closed"], joints, speeds, reckoned)
    return dataclasses.replace(asked, load_n=_load_in(params))


def _load_in(params: Mapping[str, Any]) -> float | None:
    """What hangs from the hand, newtons, or None where the intent does not say."""
    given = params.get("load_n")
    if given is None:
        return None
    if not _finite(given) or not 0 <= given <= kinematics.LOAD_MAX_N:
        most = f"from 0 to {kinematics.LOAD_MAX_N:g}"
        raise _No(f"load_n is what hangs from the hand, {most} newtons, not {_said(given, 40)}")
    return float(given)


def _angles(given: Any, steps: int) -> np.ndarray | None:
    """The joints that came with a pose, a row for each step, or None where none did."""
    if given is None:
        return None
    try:
        rows = np.asarray(given, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        rows = np.empty(0)
    if rows.shape != (steps, 7) or not np.isfinite(rows).all():
        raise _No(f"joints is seven angles in radians for each of the {steps} steps")
    return rows


def _speeds(given: Any, steps: int) -> np.ndarray | None:
    """The joint speeds that came with a pose, a row for each step, or None where none did or
    where they are none that a joint turns at. The line is the same without them."""
    try:
        rows = np.asarray(given, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    fastest = kinematics.SPEED_RAD_S + ROUNDED_RAD / kinematics.STEP_S
    return rows if rows.shape == (steps, 7) and (np.abs(rows) <= fastest).all() else None


def _ahead(line: np.ndarray, speeds: np.ndarray | None, up: np.ndarray | None) -> np.ndarray:
    """What is sent for the joints to keep to `line` themselves: ahead of it by what they would
    trail it by, and off it by what a weight bends them. None is sent past its limit: near there it
    has less of a lead, and comes to its row a little later."""
    if speeds is None and up is None:
        return line
    lead = 0.0 if speeds is None else kinematics.LEAD_S * speeds
    low, high = kinematics.LIMITS_RAD.T
    return np.asarray(np.clip(line + lead + (0.0 if up is None else up), low, high))


def _fit(joints: np.ndarray, poses: np.ndarray, seed: np.ndarray, step_s: float) -> bool:
    """Whether the arm can be sent through these poses by these joints, a row for each, from the
    joints `seed`."""
    low, high = kinematics.LIMITS_RAD.T
    if (joints < low).any() or (joints > high).any():
        return False
    strides = np.abs(np.diff(joints, axis=0, prepend=seed[None]))
    strides[0] -= OFF_START_RAD
    if (strides > kinematics.SPEED_RAD_S * step_s + ROUNDED_RAD).any():
        return False
    for row, pose in zip(joints, poses, strict=True):
        there = kinematics.forward(row)
        if math.dist(there[:3], pose[:3]) > OFF_LINE_M:
            return False
        if angle_between(there[3:], pose[3:]) > OFF_LINE_RAD:
            return False
    return True


def _picture(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(rgb))


def _close_up(camera: Camera, window: Window) -> Image.Image | None:
    """The window cut out of this camera's picture and enlarged by its whole number, smoothly and
    without sharpening, so it shows nothing the camera did not see. None where the picture came
    smaller than the welcome said."""
    height, width = camera.rgb.shape[:2]
    right, bottom = window.left + window.width, window.top + window.height
    if right > width or bottom > height:
        return None
    cut = _picture(camera.rgb[window.top : bottom, window.left : right])
    if window.scale == 1:
        return cut
    return cut.resize(
        (window.width * window.scale, window.height * window.scale), Image.Resampling.BILINEAR
    )


__all__ = [
    "CLOSE_UP",
    "DEFAULT_PORT",
    "EPISODE_OVER",
    "EPISODE_WAIT_S",
    "MAX_SEGMENT_STEPS",
    "Address",
    "EpisodeOver",
    "RoboLabTransport",
    "Seen",
    "World",
    "parse_address",
]
