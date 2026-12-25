"""EXPERIMENTAL: the real AlohaMini, over the ZeroMQ host protocol it already ships.

Roboglot connects PUSH to the command port and DEALER to the observation port, which is
request/reply rather than a stream: nothing arrives unasked
(`upstream_api.OBSERVATION_REQUEST_REPLY`). Nothing from the fork is imported; every name here
is in `upstream_api.py`.

Robots run two kinds of host, and a stop is another thing on each. Upstream's host since 2026-09-11
checks a command whole before it takes any of it, and is told by the `_safety` in its state
(`up.SAFETY_STATUS`), which no host from before sends. Roboglot speaks to either in words it takes
(`AlohaMiniZmq.guarded`), and to one that has not answered yet as to an older one.

Five properties of that protocol shape this file, and the first three decide whether a stop is
real:

- **All three `.vel` keys are in every payload.** An older host's `send_action` indexes them with no
  default, so omitting one raises before the lift is touched and before any bus write: the
  whole action is discarded, arms included, and the watchdog is never refreshed. The newer one
  reads one left out as zero (`up.BASE_VEL_KEYS_DEFAULT_TO_ZERO`).
- **The lift latches, and only one thing clears it.** A payload with neither of its two keys leaves
  its register untouched and the lift travelling. On an older host a velocity zero clears it, and
  with both keys the velocity wins and the lift is frozen, so to move it Roboglot sends the height
  alone and to stop it the velocity zero. The newer one refuses a whole command that names the
  velocity (`up.COMMAND_IS_CHECKED_WHOLE`), and writes a zero only for a height within a millimetre
  of where the lift is in that cycle. So there it is stopped as upstream's own client stops it
  (`up.CLIENT_HOLDS_THE_LIFT_WHERE_IT_READS`), held at its last measured height, and the host is
  told again until it is still (`_settling`). `_payload()` is the only place the key is chosen, and
  a height the lift is held at is read again as it is written (`_send_locked`).
- **The newer host takes one client's commands at a time**, drops another's without a word, and
  says who has control (`up.CONTROL_OWNER`). Roboglot gives no name, as every client before did, so
  one Roboglot can stop what another started, and reads whose the robot is before it says it did
  something (`_anothers`).
- **The host exits on its own**, after 6000 s or after an over-current trip that calls
  `sys.exit(1)`: a wheel's or the lift's, and on a host from before 92b05d1 (2026-12-17) an arm's
  as well (`up.ARM_OVERCURRENT_IS_ONLY_WARNED_OF`). Both look the same from here, so both surface
  as staleness.
- **Nothing Roboglot reads is timestamped**, and upstream's own client serves its cache on a
  timeout, where the cached state starts empty. Roboglot tracks a sequence and only surfaces a
  reading that actually advanced it.

Never run against a robot by us.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, field, replace
from io import BytesIO
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError

from roboglot.adapters.base import AdapterNotInstalled
from roboglot.transport.base import (
    CLOSE_STOP_NOTE,
    Ack,
    HeartbeatError,
    Intent,
    RobotState,
    TransportError,
    check_frame_pixels,
    frame_header_guard,
)
from roboglot_alohamini import upstream_api as up
from roboglot_alohamini.verbs import (
    ARMS,
    DEFAULT_MODEL,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    LIFT_MAX_MM,
    another_client,
    goal_refused,
    height_refused,
    joints_for,
    model_from_keys,
)

log = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
CMD_PORT = int(up.PORT_ZMQ_CMD.name)
OBS_PORT = int(up.PORT_ZMQ_OBSERVATIONS.name)
"""Both from `upstream_api`, not retyped here. `upstream_api.py` is the one file to
edit when an upstream moves, and a port spelled twice can disagree with itself."""
WATCHDOG_MS = float(up.WATCHDOG_TIMEOUT_MS.name)
"""The host's own watchdog window, from `upstream_api`, not retyped. By the time an
observation is this old the host has stopped the base and the lift if its loop still runs, since
the watchdog runs in that loop, so this is the moment a cached reading stops being a reading."""
POLL_MS = 200
"""Upstream's own client poll window: it must exceed one host cycle (`up.MAX_LOOP_FREQ_HZ`)."""
CONNECT_TIMEOUT_S = 5.0
CALL_TIMEOUT_S = 3.0
STOP_REPEATS = 3
"""How many times a stop to an older host says its payload, one host cycle apart
(`OLDER_HOST_CYCLE_S`). `stop_base` writes with num_retry=0 and shares a bus with the lift, so one
lost serial packet loses the stop (`up.STOP_BASE_IS_NOT_RETRIED`), and the host's command socket
keeps only the newest message (`up.CMD_SOCKET_CONFLATE`). Said one after the other, the three left
within one host cycle and the host made one write of them, so one lost packet left the base and the
lift to its watchdog, a second after the last command it took (`WATCHDOG_MS`). A cycle apart, each
is taken in a cycle of its own. The second and the third are not said where a verb's word has been
written since, which they would undo, where the link has been closed since, or where an answer
meanwhile says that the host is a newer one, which refuses these words and is stopped in its own
(`_stop_a_newer_host`). A stop to a newer host is said again after each answer, which is a cycle of
its own (`_settling`)."""
OLDER_HOST_CYCLE_S = 1.0 / min(
    float(up.MAX_LOOP_FREQ_HZ.name), float(up.OLDER_MAX_LOOP_FREQ_HZ.name)
)
"""One cycle of the slowest host a stop is said to in an older host's words: those ran at 30 Hz
on main until 2026-09-09 and at 50 since (`up.OLDER_MAX_LOOP_FREQ_HZ`, `up.MAX_LOOP_FREQ_HZ`), and
a host that has not answered yet is spoken to as one of them. Each takes the newest command once a
cycle, so two words of one stop this far apart are taken in two cycles, whichever host it is."""
HOLD_READ_S = 0.2
"""How long a stop looks for a reading from after it began, once the wheels and the lift are
stopped: a request and its reply, where an older host answers one request a cycle at 30 Hz and a
newer one at 50. The arm goes on meanwhile, and past this it goes on to its goal."""
HOLD_READ_POLL_MS = 20
HOLD_READ_ANSWERS = 2
"""Which answer after the stop a hold is built from. The host reads its motors once a cycle and
answers from that, and can stick in between, so the first answer can hold a reading from before the
stop, with the servo gone on since. The second's motors were read after the first went out."""
ASK_AGAIN_S = POLL_MS / 1000.0
"""How long a stop to a newer host waits for an answer before it asks again: as long as upstream's
own client does (`up.CLIENT_POLLING_TIMEOUT_MS`). One answer lost cost the stop all of its time."""
REQUESTS_KEPT = 64
"""How many requests are remembered by when they went out, for the age of what answers one
(`_height`): some seconds of them, and an answer to one from before that is as old as no height is
held from."""
ANSWERS_SURE_TO_FIT = 3
"""How many answers nobody has read yet the observation socket is sure to hold
(`_PyZmqLink.open`). More wait behind it, where a look does not see them (`_behind`)."""
ARM_GOALS_KEPT_S = WATCHDOG_MS / 2000.0
"""How long an arm's goal goes on being said with whatever is said after it, from the first word
that carries it (`_standing`). The host's command socket keeps the newest message alone, so
one that overtakes the goal there has to carry it, and half of the host's watchdog window is many
of its cycles. Counted from when it was asked for, a hold whose word waited for the link that long
was never said, and the stop that made it said the arm was held while it went on. After the whole
of the window a host from 2026-09-08 on has put where the joint reads in the goal's place
(`up.WATCHDOG_HOLDS_THE_ARMS`), and a goal said then would set an arm off that stands still. Every
host keeps a goal it has taken by itself, until then or for good, so a joint nothing names goes on
to it, or stays. Each goal has a clock of its own, though kept beside others asked for after it."""
WHEELS_STILL = {"x.vel": 0.0075, "y.vel": 0.0075, "theta.vel": 2.25}
"""How fast the base may read for its wheels to be still, in the wire's m/s and degrees a second: a
twentieth of the slowest that upstream's own client drives it (`up.SPEED_LEVELS`). It is the wheels'
own speed, which the host reads each cycle (`up.BASE_SPEED_IS_READ`)."""
LIFT_ON_TARGET_MM = 1.0
"""How near the height it is sent the lift has to be for the host to write its register a zero
(`up.LIFT_CONTROL_GAINS`, on_target_mm). Anywhere else the register drives it, until the next
command or the watchdog."""
LIFT_HELD_MM = LIFT_ON_TARGET_MM / 2
"""How far a stop to a newer host may move the height it holds the lift at, to where two answers
find it at rest, and be over without the host being heard to take the new one (`_settling`). The
lift reads at the new one, so it is within this of either, and has the other half of the host's
millimetre to go on in before the host takes the next. A hold moved by nearly all of it left none:
the host took the old one with the lift just past it, and wrote a step."""
LIFT_STILL_SPEED = 150.0
"""How fast the lift's own servo may say it turns for the lift to be still, in the units of the
register that drives it (`up.LIFT_SPEED_IN_THE_STATE`): half of the slowest a height drives it at,
which is kp_vel times on_target_mm (`up.LIFT_CONTROL_GAINS`)."""
LIFT_STILL_ANSWERS = 2
"""How many answers running have to find the wheels still, and the lift no faster than
`LIFT_STILL_SPEED` and within `LIFT_ON_TARGET_MM` of where it was held as they were asked for,
before a stop to a newer host is over. One can find the lift as it passes, with the command that
drives it past still standing. The next is asked for after another command, which the host takes
with the lift where this one found it, or so near that it writes the zero."""
LIFT_SETTLE_S = (WATCHDOG_MS + HOLD_READ_POLL_MS) / 1000.0
"""How long a stop to a newer host is said for while the lift is not still: as long as the host's
own watchdog takes to stop it once nothing is said, and one poll more, so that a host that answered
nothing all that while reads as silent (`_unheard`) on a clock of any grain. Past it the stop says
so, and leaves it to that watchdog."""
STOP_STANDS_S = 2 * WATCHDOG_MS / 1000.0
"""How long a stop that a newer host has answered nothing to is not said again (`_stop_stands`).
That host's watchdog stops the lift a window after the last command it took, and the other window is
for that command to have got there. Past the two another stop puts nothing off, and it goes out:
whatever moves the robot by then is somebody else."""
UNNAMED_CLIENT = "legacy"
"""What a newer host calls a client that gives no name (`up.UNNAMED_CLIENT_IS_LEGACY`)."""
CAMERAS_AT_MOST = 6
"""The most cameras a host of upstream's has, every one enabled: an alohamini2edu's six of its own,
small ones, one more than the five positions upstream's config declares for any other AlohaMini
(`up.CAMERAS_CONFIG`). Each is a name and a JPEG in a reply (`up.OBSERVATION_MULTIPART`), and a
name past this many is left out with the warning that says so."""
CAMERA_MAX_PIXELS = 1920 * 1080
"""The largest frame one of them is taken to send: a 1080p webcam, the largest a USB webcam
commonly gives, as the LeRobot adapter bounds a policy's camera. The host's config sets each
camera's size in Python on the robot, and nothing on the wire says what it is."""
OBSERVATION_MAX_BYTES = CAMERAS_AT_MOST * CAMERA_MAX_PIXELS * 3 + (1 << 20)
"""The largest reply the host may send, 38,373,376 bytes: every camera's JPEG at the raw size of
its frame, three bytes a pixel, and a megabyte for the token, the state as JSON and the names,
which take a few kilobytes. The host's JPEG at quality 70 stays under that raw size even for a
frame of noise, the worst picture for JPEG, so no reply of the world comes near it. A frame past it
is refused before any of it is read, and a reply whose frames come to more before it is parsed
(`_PyZmqLink`), and the host is said to be refused rather than silent (`_refused`)."""
_SMALLER = "Make its cameras fewer or smaller on the robot, then connect again."
"""What can be done about a host whose observations are refused (`_refused`): its cameras are
configured on the robot, and the link that refused one stays closed."""
CAMERA_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
"""A camera's name as Roboglot repeats it, to the manifest and so to the system prompt: the slug
rule of `roboglot.adapters.manifest`, capitals allowed, since a name is its owner's config key and
is repeated as it is. Upstream's own fit it (`forward` and `wrist_right`, `up.CAMERAS_CONFIG`).
Anything else, a newline among it, is left out, and so is a name past `CAMERAS_AT_MOST`."""

VEL_KEYS = ("x.vel", "y.vel", "theta.vel")
LIFT_HEIGHT_KEY = "lift_axis.height_mm"
LIFT_VEL_KEY = "lift_axis.vel"
LIFT_SOFT_MIN_MM = 0.0
"""The lowest height the host holds a target to, and `LIFT_MAX_MM` the highest (`up.LIFT_LIMITS`). A
lift can stand past either: at the top one that went on, at the bottom one whose homing met
something on its way."""


class HostLink(Protocol):
    """The socket pair, injectable so tests drive the mapping without pyzmq."""

    def open(self, host: str, cmd_port: int, obs_port: int) -> None: ...

    def send(self, text: str) -> None: ...

    def request(self, token: bytes, timeout_ms: int) -> list[bytes] | None: ...

    def answer(self, timeout_ms: int) -> list[bytes] | None: ...

    def close(self) -> None: ...


class _PyZmqLink:
    """The real sockets. Built only inside `connect()`, so a machine without the extra can
    still list, validate and mock this robot."""

    def __init__(self) -> None:
        try:
            import zmq
            from zmq.utils.monitor import recv_monitor_message
        except ImportError as e:  # pragma: no cover - exercised by tests/test_extras_absent
            raise AdapterNotInstalled("alohamini", "roboglot[alohamini]") from e
        self._zmq = zmq
        self._event = recv_monitor_message
        self._ctx: Any = None
        self._cmd: Any = None
        self._obs: Any = None
        self._watch: Any = None
        self._up = False
        self._closed = False
        """Whether libzmq closed the link on a frame past the bound (`_watched`)."""
        self._too_large = False
        """Whether `answer` refused a reply whose frames came to more than the bound."""

    @property
    def refused(self) -> bool:
        """Whether a reply past `OBSERVATION_MAX_BYTES` was refused, after which nothing more is
        asked of the host or read from its observation port, so that nothing more comes from a
        host that is still answering."""
        return self._closed or self._too_large

    def open(self, host: str, cmd_port: int, obs_port: int) -> None:
        zmq = self._zmq
        # this link's, where the last one's outlived its close
        self._up = self._closed = self._too_large = False
        self._ctx = zmq.Context()
        # LINGER 0 at creation, not only on the close() path. A context that is garbage
        # collected with a socket still holding a message to a peer that has gone calls
        # term() with the default linger, which is forever: that held a macOS test run
        # alive for six hours after one failed test skipped its close().
        self._cmd = self._ctx.socket(zmq.PUSH)
        self._cmd.setsockopt(zmq.LINGER, 0)
        self._cmd.setsockopt(zmq.CONFLATE, 1)  # as upstream's host sets on its PULL
        self._cmd.connect(f"tcp://{host}:{cmd_port}")
        self._obs = self._ctx.socket(zmq.DEALER)
        self._obs.setsockopt(zmq.LINGER, 0)
        self._obs.setsockopt(zmq.SNDHWM, 3)  # upstream's observation_request_window
        # libzmq takes what was read off its queue only with every second one, so one that is sure
        # to hold three is four long (measured on 4.3.5)
        self._obs.setsockopt(zmq.RCVHWM, ANSWERS_SURE_TO_FIT + 1)
        # Refused by libzmq from its header, before any of it is read. Without it each reply was
        # taken whole however large, as many at a time as fit. libzmq holds each frame of a reply
        # to it, and not their sum, which `answer` holds; it closes the link on such a frame and
        # never opens it again, and says so only to a monitor (`_watched`).
        self._obs.setsockopt(zmq.MAXMSGSIZE, OBSERVATION_MAX_BYTES)
        self._watch = self._obs.get_monitor_socket(
            zmq.EVENT_HANDSHAKE_SUCCEEDED | zmq.EVENT_DISCONNECTED | zmq.EVENT_CONNECT_RETRIED
        )
        self._watch.setsockopt(zmq.LINGER, 0)
        self._obs.connect(f"tcp://{host}:{obs_port}")

    def send(self, text: str) -> None:
        self._cmd.send_string(text, flags=self._zmq.NOBLOCK)

    def request(self, token: bytes, timeout_ms: int) -> list[bytes] | None:
        self._watched()
        if self.refused:
            return None  # nothing more is asked of a host whose reply was refused
        try:
            self._obs.send(token, flags=self._zmq.NOBLOCK)
        except self._zmq.Again:
            # a link libzmq closed on a reply past the bound has no peer to send to: what says
            # so may have come since it was read above
            self._watched()
            if self.refused:
                return None
            raise
        return self.answer(timeout_ms)

    def answer(self, timeout_ms: int) -> list[bytes] | None:
        parts: list[bytes] | None = None
        if self._obs.poll(timeout_ms):
            parts = self._obs.recv_multipart()
        self._watched()
        if parts is not None and sum(map(len, parts)) > OBSERVATION_MAX_BYTES:
            # every frame within the bound, which is all libzmq holds them to, and more together:
            # refused before anything reads it, as libzmq refuses a frame past it
            self._too_large = True
        return None if self.refused else parts

    def _watched(self) -> None:
        """Read what the observation link has done since it was last asked, in the thread that
        receives on it. A link libzmq closed on a frame past the bound is closed after its
        handshake with nothing after it, where one the host closed is tried again at once
        (`EVENT_CONNECT_RETRIED`), so the one is told from the other."""
        zmq = self._zmq
        while self._watch.poll(0):
            event = self._event(self._watch)["event"]
            if event == zmq.EVENT_HANDSHAKE_SUCCEEDED:
                self._up, self._closed = True, False
            elif event == zmq.EVENT_DISCONNECTED:
                self._closed, self._up = self._up, False
                if self._closed:
                    # a link it goes on to try says so a moment later: waited for as long as it
                    # waits before the try, or a host that has just exited reads as one refused
                    self._watch.poll(self._obs.getsockopt(zmq.RECONNECT_IVL))
            elif event == zmq.EVENT_CONNECT_RETRIED:
                self._closed = False

    def close(self) -> None:
        if self._obs is not None and self._watch is not None:
            self._obs.disable_monitor()
        for sock in (self._cmd, self._obs, self._watch):
            if sock is not None:
                sock.close(linger=0)
        if self._ctx is not None:
            self._ctx.term()
        self._cmd = self._obs = self._watch = self._ctx = None


@dataclass(frozen=True)
class _Reply:
    """A reply as the worker that received it read it: the token it answers, its state parsed, the
    cameras it names that Roboglot repeats, each one's JPEG by that name, how many names it left out
    (`CAMERA_NAME`), and when the link was last known to hold no reply before this one was read, so
    that it came after that (`AlohaMiniZmq._emptied`)."""

    token: bytes
    observation: dict[str, Any]
    frames: dict[str, bytes]
    cameras: tuple[str, ...]
    left_out: int
    after: float


_Word = tuple[str | None, bool]
"""What a stop says of itself as it ends, its `stop_error` and its `stop_unconfirmed`
(`AlohaMiniZmq.stop`)."""


@dataclass(eq=False)
class _Stop:
    """A stop that a settle on a newer host is for (`AlohaMiniZmq._settling`), the one that began it
    or one that came while it went on: the last request asked before it began, when that was, until
    when it gives the host to answer, until when its caller waits for the settle at most, and how
    many answers since have been to a request sent after it began. The arms are held from the second
    of those (`HOLD_READ_ANSWERS`). Then what stands for it and since when it was said: the lift
    where it is held, and the arms held for it, not those held for a stop that came later, which
    are no more its own than they would have been alone. How many answers running found everything
    still with that taken, whether the last found it at rest, whether its caller still waits, and
    what it says of itself where the settle is over (`AlohaMiniZmq._word`)."""

    asked: int
    began: float
    by: float
    until: float
    answers: int = 0
    since: float | None = None
    still: int = 0
    at_rest: bool = False
    waits: bool = True
    word: _Word | None = None


@dataclass
class _Settle:
    """A settle under way on a newer host (`AlohaMiniZmq._settling`): the stops it is for, the first
    the one that began it. Then where it stands, which each step goes on from: the height the last
    answer read, the height the lift was last said to be held at and when what stands was first
    said, how many answers have come and how many running found everything still, what the last and
    what any did not, what it met, and whether it is over or was cut short. Last, whether one of its
    stops is taking a step, and what the others wait on for it to end."""

    stops: list[_Stop]
    last: float | None
    about: float | None
    since: float | None
    answers: int = 0
    still: int = 0
    going: tuple[str, ...] = ("the lift",)
    not_still: tuple[str, ...] = ("the lift",)
    trouble: str = ""
    over: bool = False
    cut: bool = False
    stepping: bool = False
    stepped: asyncio.Event = field(default_factory=asyncio.Event)


class _Goals(dict[str, float]):
    """The arms' goals by the wire's keys (`AlohaMiniZmq._arm_goals`), each with the stamp it was
    given as it was asked for (`stamps`), one of its own. A goal kept beside others asked for after
    it keeps its stamp, and lapses on the clock of the first word that carried it
    (`AlohaMiniZmq._standing`). The link puts them in place whole, and changes them no more."""

    def __init__(
        self, goals: Mapping[str, float] | None = None, stamps: Mapping[str, int] | None = None
    ) -> None:
        super().__init__(goals or {})
        self.stamps: dict[str, int] = dict(stamps or {})
        """Each goal's stamp, by its key. One without goes by 0."""


def _read(parts: list[bytes] | None, after: float) -> _Reply | None:
    """What a reply that came `after` a time says, read in the worker that received it, or None for
    no reply or one that does not decode: the state is JSON as long as a host makes it, and parsed
    on the event loop it held every other task for as long as that took. Nothing here keeps
    anything, which the loop does (`AlohaMiniZmq._took`).

    The cameras are the host's `_images` list, or with none the names of the frames it sent, as
    they always were, of which only those `CAMERA_NAME` takes are kept, `CAMERAS_AT_MOST` at most:
    the names reach the system prompt, and any count, length or character a host wrote went
    there."""
    if not parts or len(parts) < 2:
        return None
    try:
        observation = dict(json.loads(parts[1]))
    except (ValueError, TypeError):
        return None
    if observation.get("_image_encoding") not in (None, "jpeg"):
        raise TransportError(
            f"alohamini: this host encodes images as "
            f"{observation.get('_image_encoding')!r}, which Roboglot does not read"
        )
    sent: dict[str, bytes] = {}
    for i in range(2, len(parts) - 1, 2):
        sent[parts[i].decode("utf-8", "replace")] = parts[i + 1]
    listed = observation.get("_images")
    named: list[object] = list(listed) if isinstance(listed, list) and listed else list(sent)
    cameras = [n for n in named if isinstance(n, str) and CAMERA_NAME.fullmatch(n)]
    cameras = cameras[:CAMERAS_AT_MOST]
    frames = {name: sent[name] for name in cameras if name in sent}
    left_out = len(named) - len(cameras)
    return _Reply(parts[0], observation, frames, tuple(cameras), left_out, after)


def _taken_ago(safety: dict[str, Any]) -> float | None:
    """How many seconds before it said this a newer host last wrote arm goals, on its own clock, or
    None where it does not say (`up.COMMAND_WRITES_THE_ARMS`). Each command it takes does once it
    has any, and it has from its first watchdog on at the latest. So does its current protection
    between two commands, where it changes a goal."""
    now, then = safety.get("sampled_at_monotonic_s"), safety.get("accepted_at_monotonic_s")
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        return None
    if isinstance(then, bool) or not isinstance(then, (int, float)):
        return None
    return float(now) - float(then)


def split_address(address: str | None) -> tuple[str, int, int]:
    """`tcp://host:5555` -> (host, 5555, 5556); `?obs=NNNN` overrides the observation port."""
    if not address:
        return DEFAULT_HOST, CMD_PORT, OBS_PORT
    parts = urlsplit(address if "://" in address else f"tcp://{address}")
    host = parts.hostname or DEFAULT_HOST
    cmd = parts.port or CMD_PORT
    wanted = parse_qs(parts.query).get("obs", [""])[0]
    return host, cmd, int(wanted) if wanted.isdigit() else cmd + 1


class AlohaMiniZmq:
    name = "zmq"
    mobility = "wheeled"

    def __init__(
        self,
        *,
        address: str | None = None,
        model: str = DEFAULT_MODEL,
        client: HostLink | None = None,
        stale_limit_ms: float = WATCHDOG_MS,
        timeout_s: float = CALL_TIMEOUT_S,
        connect_timeout_s: float = CONNECT_TIMEOUT_S,
    ) -> None:
        self.host, self.cmd_port, self.obs_port = split_address(address)
        self.robot_model = model
        self.stale_limit_ms = stale_limit_ms
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self._link = client
        self._lock = threading.Lock()
        self._connected = False
        self._token = 0
        self.sequence = 0
        """Advances only when a reply actually decoded, which is the one honest freshness
        signal on this wire."""
        self._arm_goals = _Goals()
        """What the arms were last asked for, by the wire's keys, each stamped as it was asked for
        (`_ask_the_arms`)."""
        self._stamped = 0
        """The last stamp an arm's goal was given, a hold's and a hand's as well as a joint's."""
        self._arm_goals_said: dict[int, float] = {}
        """When the first word that carried each goal went out, by the goal's stamp, or minus
        infinity for a goal taken back as its own word failed (`_standing`, `_send_locked`). Noted
        by the thread that wrote that word, and made anew each time."""
        self._asks = 0
        """How many goals the arm joints have been sent (`send_intent`)."""
        self._asked_for: dict[str, int] = {}
        """Which of those last sent each arm joint a goal, by that count."""
        self._carried: dict[str, int] = {}
        """For each arm joint, the most goals sent before a word was built that carried its goal
        out (`_send_locked`), so a goal sent no later has gone out: the word read the goals as it
        was written, after it was built. A goal sent between the two went out with it and is not
        counted, so the joint stays on its way. Noted by the thread that wrote it."""
        self._vel: dict[str, float] = dict.fromkeys(VEL_KEYS, 0.0)
        self._lift_target_mm: float | None = None
        self._state: dict[str, float] = {}
        self._frames: dict[str, bytes] = {}
        self._rx_at: float | None = None
        """When the newest answer was read, or None before the first: the latest it can have come. A
        heartbeat goes by it (`_stale_ms`), so one that takes an answer that has waited does not
        fail."""
        self._heard_at: float | None = None
        """The earliest it can have come (`_took`), which a stop goes by where it says whether it is
        known to have reached the host (`_silent_ms`). One that comes just after a read has given up
        waits in the socket for the next, however long nothing asks. Counted as new when it was
        read, it made a host that had been stuck for over a second look alive to the close, which
        left out that its stop may not have landed and the arms may go on to their last goal."""
        self._empty_at = time.monotonic()
        """When the observation link was last known to hold no answer: before it was opened, or as a
        read since gave up on one (`_emptied`). Noted by the thread that read."""
        self._behind = 0
        """The last request that went out while more than `ANSWERS_SURE_TO_FIT` had no answer yet.
        Until it has been answered, answers can wait behind the socket's queue. They come in as the
        ones before them are read, and a look can find none a moment too early (`_emptied`)."""
        self._answered = 0
        """The newest request the host has answered. A DEALER keeps a reply that came in behind
        its time, so the one read can be the answer to an earlier request, however old, and
        `_reading_from_now_on` wants an answer to a request sent since it began."""
        self.guarded = False
        """Whether the host is one of upstream's since 2026-09-11, which its newest answer says
        (`up.SAFETY_STATUS`): one that refuses the lift's velocity zero, and a whole command with
        it, and takes one client's commands at a time."""
        self._owner: object = None
        """Who such a host says has control: nobody, a client that gives no name
        (`UNNAMED_CLIENT`), as Roboglot gives none, or the id of one that does."""
        self._taken_ago: float | None = None
        """How long before its newest answer such a host last took a command (`_taken_ago`)."""
        self._lift_hold_mm: float | None = None
        """Where a stop under way holds the lift on such a host (`_settling`)."""
        self._settle: _Settle | None = None
        """The settle under way on such a host, which a stop that comes meanwhile joins
        (`_stop_a_newer_host`)."""
        self._settled = False
        """Whether the last stop to such a host found the lift still."""
        self._stop_said: tuple[int, float] | None = None
        """`sequence` as a stop to such a host was last said, and when that was, or None where
        something else has been said since (`_stop_stands`). Noted by the thread that wrote it."""
        self._said_at: float | None = None
        """When the last command of any kind went out, or None before the first."""
        self._words = 0
        """How many commands of any kind have gone out, numbered as each went (`_send_locked`)."""
        self._verb_word = 0
        """The number of the last of them that was no stop's, a verb's, which a stop to an older
        host that is still to be said again would undo (`_stopped`)."""
        self._closes = 0
        """How many times the link has been closed, so a stop said again a cycle later is not said
        over a link closed meanwhile (`_stopped`)."""
        self._asked: deque[tuple[int, float]] = deque(maxlen=REQUESTS_KEPT)
        """The last requests, each by its token and when it went out."""
        self._read_at: float | None = None
        """When the request that the newest answer is to went out, which is how old what it says may
        be, or None where that is not known. When it came is another thing, and says whether the
        host is silent (`_rx_at`, `_heard_at`): an answer that waited out an outage came just now
        and is of before it."""
        self._unheld: set[str] = set()
        """The arm joints sent a goal that no stop has held since (`_hold_the_arms`)."""
        self._holds_tried = 0
        """How many times a stop has held the arms, or tried to (`_hold_the_arms`)."""
        self._unread_in: dict[str, int] = {}
        """For each arm joint, the last of those tries that found it on its way with no recent
        reading to hold it from, by that count (`_under_way`)."""
        self._stop_holds: dict[str, float] = {}
        """Where the stops under way have held joints, which every word of theirs names whatever
        has been asked for since (`_arms_said`). Made anew at each hold, and emptied as the last of
        those stops ends (`_under_way`)."""
        self._stops = 0
        """How many stops are under way."""
        self.stop_left_going: tuple[str, ...] = ()
        """The joints the last stop could not hold, for want of a recent reading, and those sent a
        goal again while it went on: any of them may go on to its goal."""
        self.stop_sent_meanwhile: tuple[str, ...] = ()
        """Those of them sent a goal while it went on that a stop under way held, or that no hold
        found on their way meanwhile with no reading to hold them from (`_under_way`)."""
        self.stop_error: str | None = None
        """Why the last stop could not be sent, or is not known to have reached the host, or
        None. A stop never raises: the core verbs and the executor read this instead."""
        self.stop_unconfirmed = False
        """Whether that stop went out, and only whether the host read it is not known."""
        self.close_note: str | None = None
        """What the close says of its own stop where it did not land (`CLOSE_STOP_NOTE`): nothing
        reads `stop_error` after a close, and a run, a goal, a team member and drive say this."""
        self.camera_available = False
        self.cameras: tuple[str, ...] = ()
        self._left_out = 0
        """How many camera names the last reply left out (`_read`), so it is warned of once."""
        self.arms_available = True
        self.arm_torque = False
        self.calibrated: bool | None = None
        """Whether the host says the robot is calibrated, or None while it says nothing."""
        self.holding: dict[str, bool] = dict.fromkeys(ARMS, False)

    # ── the payload, which is the whole safety story ────────────────────────────────

    def _payload(self) -> dict[str, float]:
        """The only place a payload is built, because there is only one way to build a safe one.

        Every payload carries all three velocity keys, or an older host discards the whole action.
        And every payload to one carries exactly one lift key: the height when Roboglot is
        deliberately driving the lift, and a velocity zero the rest of the time. Sending both would
        let the velocity branch overwrite the height branch and freeze the lift; sending neither
        would leave the register latched and the lift travelling.

        It names no arm. Every word names the arms as it is written (`_send_locked`): a stop from
        the holds as they stand then (`_arms_said`), and anything else from the goals as they stand
        then (`_arms_asked`), with which an arm's goal goes out with the command that asks for it
        and with what is said right after (`ARM_GOALS_KEPT_S`).

        A newer host (`guarded`) refuses a whole command for the lift's zero, so there it is the
        height the lift was last measured at, or is held at by a stop under way, and no key where
        there is none to go by (`_to_hold`). It refuses one for any key it does not know as well, so
        an arm's goal goes only with a joint its newest answer shows: restarted without its arms, it
        would refuse every stop for the goals it had."""
        payload = dict(self._vel)
        if self._lift_target_mm is not None:
            payload[LIFT_HEIGHT_KEY] = float(self._lift_target_mm)
        elif not self.guarded:
            payload[LIFT_VEL_KEY] = 0
        elif (held := self._held()) is not None:
            payload[LIFT_HEIGHT_KEY] = held
        return payload

    def _arms_said(self) -> tuple[dict[str, float], _Goals]:
        """What a stop says of the arms, read as it is written (`_send_locked`), and the goals it is
        read from: each joint where it is held (`_hold_the_arms`), and a gripper, which is never
        held, at the goal it has while that stands (`_standing`). A stop names no joint on its way,
        since the host goes on to the goal it has without being told, and one that has stopped the
        joint since would set it off again. Nor a joint's goal set after the stop began, which is no
        stop's to send.

        A joint that a stop under way has held is named at that hold, though a goal was asked for
        it since (`_stop_holds`). A verb's goal set between a hold and the hold's word put the joint
        on its way again, so that word left it out, and where the host kept that word in the verb's
        place, it kept the goal the stop had just held the joint short of. A hand is named at the
        goal it has as this is written, which shuts no hand again. Left out where a hand-back had
        opened it as a stop settled, it stayed shut, said to be open, where the host kept the stop's
        word in the open's place.

        The loop may change the goals, what is on its way and the holds while this reads them. The
        goals are put in place whole (`_ask_the_arms`), and all are read again where that happened
        between the reads, so goals from before a hold are never read with what is on its way after
        it. A joint is taken to be on its way before its goal is set (`send_intent`), and a hold is
        noted among the holds and in the goals before the joint is taken to be held
        (`_hold_the_arms`), so neither a goal set meanwhile nor the goal a joint has just been held
        short of is read as a hold."""
        while True:
            goals = self._arm_goals
            standing, unheld, holds = self._standing(goals), set(self._unheld), self._stop_holds
            if self._arm_goals is goals:
                break
        said = {key: goal for key, goal in standing.items() if key not in unheld}
        said.update(holds)
        state, guarded = self._state, self.guarded
        return {key: goal for key, goal in said.items() if key in state or not guarded}, goals

    def _arms_asked(self) -> tuple[dict[str, float], _Goals]:
        """What a word that is not a stop's says of the arms, read as it is written
        (`_send_locked`), and the goals it is read from: the arms' last goals that stand
        (`_standing`), each where the host's newest answer shows the joint, as `_payload` chooses
        the lift's key. Built with the payload before it waited for the link's lock, a verb's word
        that waited out a stop carried the goal the stop had held the arm short of, and written
        after the stop's last word it sent the arm on toward it until the next word. The goals are
        only ever put in place whole (`_ask_the_arms`), so this has all of one."""
        goals = self._arm_goals
        standing, state, guarded = self._standing(goals), self._state, self.guarded
        return {key: goal for key, goal in standing.items() if key in state or not guarded}, goals

    def _held(self) -> float | None:
        """The height a newer host is told to hold the lift at where nothing sends it anywhere:
        where a stop under way holds it (`_settling`), or else where it was last measured
        (`_to_hold`)."""
        return self._to_hold() if self._lift_hold_mm is None else self._lift_hold_mm

    def _standing(self, goals: _Goals) -> dict[str, float]:
        """Those of `goals`, the arms' last, that what is said now has to carry: each until a word
        has carried it, and for `ARM_GOALS_KEPT_S` after the first that did (`_send_locked`), on a
        clock of its own. Goals kept together lapsed together, from the first word that carried
        them: one kept beside a goal no word had carried stood again with it, and a stop after a
        quiet while named a hand at an open that had lapsed, which the host's watchdog had stopped
        it short of, and sent it on. And a stop's word that carried the hand's goal started the
        clock of a joint's it left out, on its way, which lapsed before its verb's word went out:
        that word named no arm, and the goal never reached the host."""
        said, now = self._arm_goals_said, time.monotonic()
        return {
            key: goal
            for key, goal in goals.items()
            if (at := said.get(goals.stamps.get(key, 0))) is None or now - at < ARM_GOALS_KEPT_S
        }

    def _ask_the_arms(self, goals: dict[str, float]) -> dict[str, int]:
        """Take `goals`, by their wire keys, beside those asked of the arms before that still stand
        (`_standing`), and the stamp each is taken under, by its key. Made anew and put in place
        whole, so a stop's thread that reads them as it writes reads all of one or all of the other
        (`_arms_said`), and no word has carried these yet. A goal kept beside them keeps its own
        stamp, and with it the clock of the first word that carried it."""
        before = self._arm_goals
        kept = self._standing(before)
        stamps = {key: before.stamps.get(key, 0) for key in kept}
        for key in goals:
            self._stamped += 1
            stamps[key] = self._stamped
        self._arm_goals = _Goals({**kept, **goals}, stamps)
        return {key: stamps[key] for key in goals}

    def _height(self) -> float | None:
        """The lift's last measured height, or None where there is none to go by: none has come, it
        is no number, or what it answers was asked longer ago than the host's watchdog window. Where
        the lift was then is no place to hold it now: the host has stopped it since, another client
        may have moved it the whole of its travel, and it would be driven back."""
        height = self._state.get(LIFT_HEIGHT_KEY)
        if height is None or not math.isfinite(height) or self._read_at is None:
            return None
        if (time.monotonic() - self._read_at) * 1000.0 > self.stale_limit_ms:
            return None
        return height

    def _to_hold(self) -> float | None:
        """The height a newer host is told to hold the lift at where nothing sends it anywhere, or
        None where there is none to go by (`_height`), and where the lift stands still past its
        travel: the host holds a height it is sent to its own limits, and would drive it back to
        one. A lift that moves there is named as it reads, since no other word stops it."""
        height = self._height()
        if height is None or LIFT_SOFT_MIN_MM <= height <= LIFT_MAX_MM:
            return height
        past = max(LIFT_SOFT_MIN_MM - height, height - LIFT_MAX_MM) > LIFT_ON_TARGET_MM
        return None if past and self._lift_slow() else height

    def _lift_slow(self) -> bool:
        """Whether the newest answer says that the lift's servo hardly turns. One that could not
        read its speed leaves it out, and that says nothing of a lift at rest."""
        return abs(self._state.get(LIFT_VEL_KEY, math.inf)) < LIFT_STILL_SPEED

    def _going(self, held: float | None) -> tuple[str, ...]:
        """What the newest answer does not show at rest, of the wheels and of the lift, which was
        held at `held` as it was asked for. What it does not say is not known to be."""
        going = []
        if not all(abs(self._state.get(k, math.inf)) < most for k, most in WHEELS_STILL.items()):
            going.append("the wheels")
        if {LIFT_HEIGHT_KEY, LIFT_VEL_KEY} & set(self._state):  # a robot with no lift says neither
            height = self._to_hold()
            off = height is not None and (held is None or abs(height - held) > LIFT_ON_TARGET_MM)
            if off or not self._lift_slow():
                going.append("the lift")
        return tuple(going)

    def _require_link(self) -> HostLink:
        if self._link is None:
            raise TransportError("alohamini: not connected")
        return self._link

    def _send_locked(
        self,
        payload: dict[str, float],
        ends: bool = False,
        holds: bool = False,
        stop: bool = False,
        asks: int = 0,
        own: frozenset[int] = frozenset(),
    ) -> int:
        """Write `payload` with the arms named in it, and note it as it is written: a cancel ends
        whoever waits for this and not this, so a note taken out there said that a stop was the
        last word where a twist had been written behind it. `ends` is whether it leaves nothing
        going (`_send`), and `own` the stamps of the goals it is the word of, if any
        (`send_intent`). Returns the number it went out under (`_words`).

        A payload is built before it waits for the lock, and other words, stops among them, are
        written meanwhile. So every word names the arms here, as it is written: a `stop` from the
        holds as they stand (`_arms_said`), anything else from the goals as they stand
        (`_arms_asked`). And `holds` is whether it holds the lift rather than sending it somewhere,
        when the height is read again here as well (`_held`). One built before a stop moved the
        hold, and written after, held the lift where that stop had moved it from, and the lift
        swung between the two. One built before a stop held an arm, and written after it, was the
        newest word the host had, which its socket keeps alone: the arm went on to the goal it had
        just been held short of, after that stop's caller was told it held. A second stop's word
        did so in the same cycle of the host's as the hold, and a verb's word written after the
        stop's last word until the next word.

        Whichever word first carries a goal, a stop's or another, is noted here before it is
        written, so that one that fails has had its turn (`_standing`), by the goal's stamp: a word
        starts the clock of the goals it carries, and of no other. Where it fails, its own goals
        that no word carried before it are taken back: no word carries them after, and the joints
        they sent on their way are put back as they were (`_take_back`). Left to lapse, they went
        out with whatever was said in their half second, after their verb was told they had been
        refused. Once one that is not a stop's is written, so is each joint whose goal it carried
        (`_carried`), by `asks`, how many goals had been sent as it was built (`send_intent`): all
        of those were in place by then, before it read them. A stop's never carries the goal of a
        joint on its way."""
        with self._lock:
            arms, goals = self._arms_said() if stop else self._arms_asked()
            payload = {**arms, **payload}
            if holds:
                payload = {key: value for key, value in payload.items() if key != LIFT_HEIGHT_KEY}
                if (held := self._held()) is not None:
                    payload[LIFT_HEIGHT_KEY] = held
            carried = [key for key, goal in goals.items() if payload.get(key) == goal]
            said, now = self._arm_goals_said, time.monotonic()
            first = {stamp for key in carried if (stamp := goals.stamps.get(key, 0)) not in said}
            if first:
                # only the stamps of goals that are still the arms' are kept, which are those of
                # the goals read here, or of any put in place since
                live = {0, *goals.stamps.values(), *self._arm_goals.stamps.values()}
                kept = {stamp: at for stamp, at in said.items() if stamp in live}
                self._arm_goals_said = {**kept, **dict.fromkeys(first, now)}
            self._stop_said = None
            try:
                self._require_link().send(json.dumps(payload))
            except Exception:
                if taken := first & own:
                    lapsed = dict.fromkeys(taken, -math.inf)
                    self._arm_goals_said = {**self._arm_goals_said, **lapsed}
                raise
            self._said_at = time.monotonic()
            self._words += 1
            if not stop:
                self._carried.update({key: max(self._carried.get(key, 0), asks) for key in carried})
                self._verb_word = self._words
            if ends:
                self._stop_said = (self.sequence, self._said_at)
            return self._words

    def _request_locked(self, timeout_ms: int) -> _Reply | None:
        with self._lock:
            self._token += 1
            if self._token - self._answered > ANSWERS_SURE_TO_FIT:
                self._behind = self._token
            began = time.monotonic()
            self._asked.append((self._token, began))
            parts = self._require_link().request(str(self._token).encode("ascii"), timeout_ms)
            after = self._emptied(parts, began, timeout_ms)
        return _read(parts, after)

    def _answer_locked(self, timeout_ms: int) -> _Reply | None:
        with self._lock:
            began = time.monotonic()
            parts = self._require_link().answer(timeout_ms)
            after = self._emptied(parts, began, timeout_ms)
        return _read(parts, after)

    def _emptied(self, parts: list[bytes] | None, began: float, timeout_ms: int) -> float:
        """When the observation link was last known to hold no answer, once a read that `began` then
        and waited `timeout_ms` at most has brought `parts`. One that brought none found none until
        its time was up, or until now where it gave up sooner. A thread kept waiting between the two
        would otherwise put that behind an answer that came meanwhile.

        Two that brought none say nothing of what there is. One is a look while answers can wait
        behind the socket's queue (`_behind`): of five left unread, as an outage leaves them, the
        first few were read, the look after them found none, and the rest passed for new. The other
        is at a link that refuses the host's answers, and one the host has just dropped reads as
        such a link until it is known to be tried again (`_PyZmqLink._watched`)."""
        if parts is None and self._answered >= self._behind and self._refused() is None:
            self._empty_at = min(time.monotonic(), began + timeout_ms / 1000.0)
        return self._empty_at

    def _open_locked(self) -> None:
        with self._lock:
            self._require_link().open(self.host, self.cmd_port, self.obs_port)

    def _close_locked(self) -> None:
        with self._lock:
            if self._link is not None:
                self._link.close()

    async def _call(self, fn: Any, *args: Any) -> Any:
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout=self.timeout_s)
        except TimeoutError as e:
            raise TransportError(f"alohamini: the host did not answer in {self.timeout_s}s") from e
        except TransportError:
            raise
        except Exception as e:
            # Refusal is data, never an exception. Whatever the socket raised (the host
            # exited on its own timer, the process died, the cable went), the pilot is
            # told the link is gone rather than handed a ZMQ error through the
            # executor's catch-all, which reads like a crash in Roboglot.
            raise TransportError(
                f"alohamini: the host at tcp://{self.host}:{self.cmd_port} stopped answering "
                f"({type(e).__name__}: {e}). It exits by itself after about 100 minutes, "
                "and also when a motor draws too much current, so check it on the robot."
            ) from e

    async def _send(self, *, stop: bool = False, own: frozenset[int] = frozenset()) -> int:
        """Send what stands now (`_payload`), as a `stop` where it is one, the arms named as it is
        written (`_send_locked`), as the word of the goals stamped `own`, if any, and return the
        number it went out under.

        Whether it stops a newer host, which is not told that again at once while it answers nothing
        (`_stop_stands`), is read from what goes out. A stop that still settles while the next verb
        has begun says that verb's speed, and one in an older host's words, with the lift's velocity
        zero, is refused."""
        asks = self._asks  # read on the loop, which alone sends goals (`_carried`)
        payload = self._payload()
        driven = self._lift_target_mm is not None or any(payload[key] for key in VEL_KEYS)
        ends = stop and not driven and LIFT_VEL_KEY not in payload
        holds = self.guarded and self._lift_target_mm is None  # as `_payload` chose
        word: int = await self._call(self._send_locked, payload, ends, holds, stop, asks, own)
        return word

    async def _pump(self, timeout_ms: int = POLL_MS) -> bool:
        """One request/reply round. Returns True only when a reply actually decoded. A reply behind
        its time is read past, or every read for the rest of the session would be that much older
        than it says."""
        took = self._took(await self._call(self._request_locked, timeout_ms))
        while took and self._answered < self._token:
            reply = await self._call(self._answer_locked, 0)
            if reply is None:
                break
            self._took(reply)
        return took

    def _took(self, reply: _Reply | None) -> bool:
        """Keep what a reply says (`_read`). True only where it decoded."""
        if reply is None:
            return False
        observation = reply.observation
        self._state = {
            k: float(v)
            for k, v in observation.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        self._frames = reply.frames
        self.cameras = reply.cameras
        self.camera_available = bool(self.cameras)
        if reply.left_out != self._left_out:  # once for each change, not once a reply
            self._left_out = reply.left_out
            if reply.left_out:
                log.warning(
                    "alohamini: left out %d camera name(s) the host sent: Roboglot repeats a "
                    "camera's name only as letters, digits, '_' and '-', 64 at most, and takes "
                    "%d cameras at most",
                    reply.left_out,
                    CAMERAS_AT_MOST,
                )
        self.robot_model = model_from_keys(self._state)
        self.arms_available = any(k.startswith("arm_") for k in self._state)
        # Roboglot's own host wrapper says both, as JSON booleans, and a stock host says neither:
        # it never enables arm torque, and what it never says of calibration is unknown, not
        # calibrated. A field that is there vouches only as JSON `true`: `false`, `0` and `null`
        # are not calibrated, as they always were, and so is any string, since `bool()` took
        # the string "false" for true
        self.arm_torque = observation.get("roboglot_arm_torque") is True
        if "roboglot_calibrated" in observation:
            self.calibrated = observation["roboglot_calibrated"] is True
        else:
            self.calibrated = None
        safety = observation.get("_safety")
        if isinstance(safety, dict):
            # one that says nothing of who has control is taken to hear Roboglot
            self.guarded, self._owner = True, safety.get("control_owner", UNNAMED_CLIENT)
            self._taken_ago = _taken_ago(safety)
        else:
            self.guarded, self._owner, self._taken_ago = False, None, None
        if self._is_anothers():
            # what that client last sent stands, and the host keeps it: a payload that carried
            # Roboglot's goals from before would move its arms and its lift back to them. Nor is a
            # hand still what Roboglot last told it to be
            self._arm_goals = _Goals()
            self._unheld.clear()
            self._stop_holds = {}
            self._lift_target_mm = None
            self.holding = dict.fromkeys(ARMS, False)
        self._rx_at = time.monotonic()
        token = int(reply.token) if reply.token.isdigit() else 0
        self._answered = max(self._answered, token)
        self._read_at = dict(list(self._asked)).get(token)
        # no earlier than its request went out, nor than the link was last found with none in it.
        # The latest of all stands, since the loop can take two that came in the other order
        no_earlier = (self._heard_at, self._read_at, reply.after)
        self._heard_at = max(at for at in no_earlier if at is not None)
        self.sequence += 1
        return True

    def _stale_ms(self) -> float:
        """How long ago the newest answer was read."""
        if self._rx_at is None:
            return float("inf")
        return (time.monotonic() - self._rx_at) * 1000.0

    def _silent_ms(self) -> float:
        """The longest the host can have been silent: since the earliest its newest answer can have
        come (`_heard_at`)."""
        if self._heard_at is None:
            return float("inf")
        return (time.monotonic() - self._heard_at) * 1000.0

    def _is_anothers(self) -> bool:
        """Whether the host's newest answer says that another client has control."""
        return self._owner is not None and self._owner != UNNAMED_CLIENT

    def _anothers(self) -> bool:
        """Whether another client has control now, as far as is known, so that nothing Roboglot
        sends is taken: an answer from before the host's watchdog window says nothing of now."""
        return self._is_anothers() and self._stale_ms() <= self.stale_limit_ms

    def _refused(self) -> str | None:
        """What to say where no answer comes because the host's are refused rather than missing: it
        sent one past `OBSERVATION_MAX_BYTES`, which the link refused unread
        (`_PyZmqLink.refused`). None while nothing was refused, and then a host that answers
        nothing is said to be silent, as it always was."""
        if getattr(self._link, "refused", False) is not True:
            return None
        return (
            "The host's observations are refused: it sent one larger than the "
            f"{OBSERVATION_MAX_BYTES:,} bytes Roboglot reads, and nothing more is read from its "
            "observation port."
        )

    # ── protocol ────────────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        if self._link is None:
            self._link = await asyncio.to_thread(_PyZmqLink)
        # Under the lock like every other socket call. A leftover worker from a timed-out
        # `_call` can still be inside poll() or send_string() on this socket, and ZeroMQ
        # sockets are not safe across threads.
        await self._call(self._open_locked)
        self._connected = True
        # nothing has said which host this is or who has it, whatever the last one met here was
        self.guarded, self._owner, self._settled = False, None, False
        # Before anything else: homing left full-speed descent in the lift's register and the
        # zeroing write after it is commented out upstream, so the lift is travelling right
        # now. The first thing Roboglot says to this robot is stop, as every older host takes it.
        await self.stop()
        deadline = time.monotonic() + self.connect_timeout_s
        while time.monotonic() < deadline:
            if await self._pump(POLL_MS):
                if self.guarded and not self._settled:
                    # A newer one refused that stop whole, and its watchdog clears the register
                    # only after a first command it takes. This is that one.
                    await self.stop()
                    if self.stop_error is not None:  # which nothing reads after a connect
                        log.warning("alohamini: the stop at the connect: %s", self.stop_error)
                return
            if (refused := self._refused()) is not None:
                raise TransportError(
                    f"alohamini: no observation from tcp://{self.host}:{self.obs_port}. "
                    f"{refused} {_SMALLER}"
                )
        raise TransportError(
            f"alohamini: no observation from tcp://{self.host}:{self.obs_port} in "
            f"{self.connect_timeout_s:.0f}s. Is the host running on the robot? It exits by "
            "itself after about 100 minutes, and also on an over-current trip."
        )

    async def close(self) -> None:
        self.close_note = None
        if self._link is not None and self._connected:
            # never upstream's disconnect(): it disables torque and a loaded arm falls
            await self.stop()
            if self.stop_error:
                self.close_note = f"{CLOSE_STOP_NOTE}{self.stop_error}"
            self._closes += 1  # a stop still to say its word again does not say it from here on
            with contextlib.suppress(Exception):
                # Under the lock: a worker left behind by a timed-out `_call` may still be
                # inside a poll on this socket, and closing it underneath one is undefined.
                await self._call(self._close_locked)
        self._connected = False

    async def get_frame(self) -> Image.Image | None:
        """The first camera the host actually sent, decoded with Pillow.

        The colour chain swaps twice on the way here and most likely lands back on RGB, so
        Roboglot does not swap again (`upstream_api.CAMERA_COLOUR_ORDER`)."""
        await self._pump()
        for name in self.cameras:
            raw = self._frames.get(name)
            if not raw:
                continue
            try:
                with frame_header_guard(raw), Image.open(BytesIO(raw), formats=["JPEG"]) as img:
                    # the header alone is read so far, and a JPEG of a few hundred bytes can
                    # claim a frame of hundreds of megabytes: one past the shared bound is no frame
                    check_frame_pixels(*img.size)
                    return img.convert("RGB")
            except (ValueError, OSError, UnidentifiedImageError):
                # FrameTooLarge is a ValueError, and the guard makes Pillow's own refusal one
                return None
        return None

    async def get_state(self) -> RobotState:
        # A real request with a real timeout. This wire is request/reply: nothing arrives
        # unasked, so polling for zero milliseconds would send a token, give up before any
        # reply could arrive, and serve the cache every single time.
        await self._pump()
        joints = {
            j: self._state[f"{j}.pos"]
            for j in joints_for(self.robot_model)
            if f"{j}.pos" in self._state
        }
        # there only while the host's observations are refused, for `host_fresh` to say so
        refused = {"observations_refused": why} if (why := self._refused()) is not None else {}
        # and this only from a host that says who has control, for `host_fresh` as well
        control = {"another_client_in_control": self._is_anothers()} if self.guarded else {}
        return RobotState(
            t=time.monotonic(),
            policy="idle",
            posture="unknown",
            fallen=False,
            battery_percent=None,
            # velocities only: there is no pose anywhere in this observation
            x=None,
            y=None,
            theta=None,
            holding=any(self.holding.values()),
            extras={
                "joints": {k: round(v, 1) for k, v in joints.items()},
                "holding": dict(self.holding),
                "twist": {
                    "vx": self._state.get("x.vel", 0.0),
                    "vy": self._state.get("y.vel", 0.0),
                    "wz": math.radians(self._state.get("theta.vel", 0.0)),
                },
                "lift_height_mm": self._state.get(LIFT_HEIGHT_KEY),
                "robot_model": self.robot_model,
                "arm_torque": self.arm_torque,
                "calibrated": self.calibrated,
                "cameras": list(self.cameras),
                "sequence": self.sequence,
                "stale_ms": round(self._stale_ms(), 1),
                "stale_limit_ms": self.stale_limit_ms,
                "host": f"tcp://{self.host}:{self.cmd_port}",
                **control,
                **refused,
            },
        )

    async def send_intent(self, intent: Intent) -> Ack:
        if not self._connected:
            return Ack(accepted=False, reason="alohamini: not connected")
        p = intent.params
        if intent.kind in ("move", "pose", "joint", "gripper") and self._anothers():
            # the host would drop it without a word, and this would answer that it was taken
            return Ack(accepted=False, reason=another_client(self.stale_limit_ms))
        own: dict[str, int] = {}
        was: dict[str, tuple[bool, int | None]] = {}
        match intent.kind:
            case "move":
                self._vel["x.vel"] = float(p.get("vx", 0.0))
                self._vel["y.vel"] = float(p.get("vy", 0.0))
                # Roboglot speaks rad/s, this wire is deg/s
                self._vel["theta.vel"] = math.degrees(float(p.get("wz", 0.0)))
            case "stop":
                with self._under_way():
                    return await self._stop_intent()
            case "pose":
                target = p.get("lift_height_mm")
                if target is None:
                    return Ack(accepted=False, reason="pose needs a lift_height_mm")
                if (unreachable := height_refused(float(target))) is not None:
                    return Ack(accepted=False, reason=unreachable)  # as `lift` itself refuses it
                self._lift_target_mm = float(target)
                self._zero_base()
            case "joint":
                if not self.arm_torque:
                    return Ack(accepted=False, reason="the arms have no torque on this host")
                goals = {str(k): float(v) for k, v in dict(p.get("positions", {})).items()}
                known = set(joints_for(self.robot_model))
                unknown = sorted(set(goals) - known)
                if unknown:
                    return Ack(accepted=False, reason=f"unknown joints {unknown}")
                # checked here as well as by `move_joints`, for whatever else hands a goal over:
                # past the range, an infinity or a NaN would go out as the arm's goal
                if refused := [why for k, v in goals.items() if (why := goal_refused(k, v))]:
                    return Ack(accepted=False, reason="; ".join(refused))
                # on its way before it has the goal, so a stop's thread never reads it as held
                going = [f"{k}.pos" for k in goals if not k.endswith("gripper")]
                was = {key: (key in self._unheld, self._asked_for.get(key)) for key in going}
                self._asks += 1
                self._unheld.update(going)
                self._asked_for.update(dict.fromkeys(going, self._asks))
                own = self._ask_the_arms({f"{k}.pos": v for k, v in goals.items()})
                self._zero_base()
            case "gripper":
                if not self.arm_torque:
                    return Ack(accepted=False, reason="the arms have no torque on this host")
                open_ = bool(p.get("open", True))
                sides = list(ARMS) if p.get("side") == "both" else [str(p.get("side", "right"))]
                for side in sides:
                    if side not in ARMS:
                        return Ack(accepted=False, reason=f"no {side!r} arm on this robot")
                goals = {str(k): float(v) for k, v in dict(p.get("positions", {})).items()}
                if not goals:
                    goals = {
                        f"arm_{side}_gripper": GRIPPER_OPEN if open_ else GRIPPER_CLOSED
                        for side in sides
                    }
                # the grippers of the sides it names, and no other joint: a body joint's goal
                # sent so would go unmarked (`_unheld`), and the next stop would not hold it
                hands = {f"arm_{side}_gripper" for side in sides}
                if others := sorted(set(goals) - hands):
                    return Ack(
                        accepted=False,
                        reason=f"a gripper intent takes goals for {' and '.join(sorted(hands))} "
                        f"only, not for {', '.join(others)}",
                    )
                # held to the range as the joint branch is: the goals come from whoever called
                if refused := [why for k, v in goals.items() if (why := goal_refused(k, v))]:
                    return Ack(accepted=False, reason="; ".join(refused))
                self._ask_the_arms({f"{k}.pos": v for k, v in goals.items()})
                for side in sides:
                    self.holding[side] = not open_  # commanded, never sensed
                self._zero_base()
            case "enable":
                if not p.get("on", True):
                    return Ack(accepted=False, reason="Roboglot never limps a robot")
                return Ack()
            case _:
                return Ack(accepted=False, reason=f"an AlohaMini cannot {intent.kind}")
        asks = self._asks
        try:
            await self._send(own=frozenset(own.values()))
        except TransportError as e:
            self._take_back(own, was, asks)
            return Ack(accepted=False, reason=str(e))
        return Ack()

    def _take_back(
        self, own: dict[str, int], was: dict[str, tuple[bool, int | None]], ask: int
    ) -> None:
        """Put back as they were the joints that goals stamped `own`, by key, sent on their way, if
        their word failed and no word had carried them before it, as it then took them back
        (`_send_locked`): no word carries them from then on. `was` is whether each joint was on its
        way before, and which goal it was last sent then, and `ask` the goal that sent it on its
        way, so a joint sent another since is left to that one. A stop that held such a joint and
        went on said it was sent a goal meanwhile and may go on to it, where its own words named the
        joint at its hold. Where it is not known that the word failed, as where `_call` gave up on
        its thread, it may still go out, and the joint stays on its way, which errs the safe way."""
        said = self._arm_goals_said
        for key, (going, asked) in was.items():
            if said.get(own.get(key, 0)) != -math.inf or self._asked_for.get(key) != ask:
                continue
            if asked is None:
                self._asked_for.pop(key, None)
            else:
                self._asked_for[key] = asked
            if not going:
                self._unheld.discard(key)

    async def _stop_intent(self) -> Ack:
        """A `stop` intent: to an older host the wheels and the lift at once, then the arms where
        they stand (`_stopping`), and that said once more, a host cycle after the first where that
        went out (`_a_cycle_after`). A newer host, or one whose answer says it is one, is stopped as
        `stop` stops it, and the intent is taken where that stop went out."""
        at: float | None = None
        if not self.guarded:
            _, at = await self._stopping()
        if self.guarded:  # or the answer it waited for said so
            await self.stop()
            return Ack(
                accepted=self.stop_error is None or self.stop_unconfirmed,
                reason=self.stop_error,
            )
        if at is not None:
            await self._a_cycle_after(at)
        try:
            await self._send(stop=True)
        except TransportError as e:
            return Ack(accepted=False, reason=str(e))
        return Ack()

    @contextlib.contextmanager
    def _under_way(self) -> Iterator[None]:
        """A stop under way, for as long as this lasts. The holds of the stops under way are said by
        each of their words until the last of them ends (`_stop_holds`), and as each ends it says
        which joints may go on (`stop_left_going`): those it could not hold, and those sent a goal
        again while it went on, which the verb's own word can still carry once the stops are over.
        Worked out only at the hold, it left those out, and a stop said such an arm was held. Those
        sent a goal since it began are told apart (`stop_sent_meanwhile`): held by a stop under way,
        whose words named them at that hold until the goal came, or going nowhere as the arms were
        held, they were said to have had no recent reading. One that a hold found on its way while
        this went on, with no reading to hold it from, and that no stop under way held, is still
        said to have had none (`_unread_in`), though a goal came for it meanwhile: the words of the
        stops left it out, and it goes on to whichever goal the host has."""
        self._stops += 1
        asks, tried = self._asks, self._holds_tried
        try:
            yield
        finally:
            self._stops -= 1
            holds = self._stop_holds
            if not self._stops:
                self._stop_holds = {}
            self.stop_left_going = tuple(sorted(k.removesuffix(".pos") for k in self._unheld))
            asked, unread = self._asked_for, self._unread_in
            sent = [
                key
                for key in self._unheld
                if asked.get(key, 0) > asks and (key in holds or unread.get(key, 0) <= tried)
            ]
            self.stop_sent_meanwhile = tuple(sorted(k.removesuffix(".pos") for k in sent))

    def _zero_base(self) -> None:
        for key in VEL_KEYS:
            self._vel[key] = 0.0

    def _halt(self) -> None:
        """Zero the wheels, and send the lift nowhere."""
        self._zero_base()
        self._lift_target_mm = None  # so `_payload` says what stops the lift on this host

    async def _stopping(self) -> tuple[bool, float | None]:
        """The wheels and the lift of an older host, at once, and then the arms where they stand;
        whether it asked the host for a reading to hold them by, and when on the transport's clock
        (`now`) its word for the wheels went out, or None where it said none.

        A stop that left the goals alone was a stop only for the base: an arm on its way
        somewhere got there, with a person's hand in the way or not. A reading here takes a
        request and a reply, so the base does not wait on it."""
        self._halt()
        fresh = asked = False
        at: float | None = None
        if self._unheld:
            with contextlib.suppress(Exception):
                await self._send(stop=True)
                at = self.now()
            fresh, asked = await self._reading_from_now_on(), True
        self._hold_the_arms(fresh)
        return asked, at

    async def _a_cycle_after(self, at: float) -> None:
        """Let one cycle of the slowest older host pass from `at` (`OLDER_HOST_CYCLE_S`), on the
        transport's own clock (`now`). It is read again after each pause, since an event loop wakes
        a timer early by as much as its clock's grain, which on Windows before Python 3.13 is
        15.6 ms, nearly half a cycle. A cancel goes on up from here."""
        end = at + OLDER_HOST_CYCLE_S
        while (left := end - self.now()) > 0:
            await self._pause(left)

    async def _pause(self, seconds: float) -> None:
        """The wait between two words of a stop (`_a_cycle_after`): the event loop's own sleep, and
        not `sleep`, which a verb waits with, so that a test can turn a host in step with the
        transport for it and beat no heartbeat inside a stop."""
        await asyncio.sleep(seconds)

    async def _reading_from_now_on(self) -> bool:
        """Whether the host has answered, `HOLD_READ_ANSWERS` times, requests sent after this
        began (`_answered_by`)."""
        end = time.monotonic() + HOLD_READ_S
        with contextlib.suppress(Exception):
            for _ in range(HOLD_READ_ANSWERS):
                if not await self._answered_by(end):
                    return False
            return True
        return False

    async def _answered_by(self, end: float) -> bool:
        """Whether the host has answered a request sent after this began, by `end`, on
        `time.monotonic`'s clock. One request at a time, read down to its answer: the host answers
        one a cycle, so asking again before it has answered only leaves replies behind for every
        read after this, each an older reading than the last, with the arm's position marked fresh.
        A heartbeat's request sent since then will do as well, whichever of the two reads the
        answer. Its own clock rather than `asyncio.timeout`, whose one cancel a call under it can
        take and answer, and then nothing ended this on a host that had gone quiet.

        A newer host is asked again where that takes as long as no answer should (`ASK_AGAIN_S`), as
        one lost with a connection that was made again never comes. Any answer since this began will
        do, and what is left behind is read past."""
        asked = self._token + 1
        self._took(await self._call(self._request_locked, HOLD_READ_POLL_MS))
        again = time.monotonic() + ASK_AGAIN_S
        while self._answered < asked:
            now = time.monotonic()
            if now >= end:
                return False
            if self.guarded and now >= again:
                again = now + ASK_AGAIN_S
                # a link that cannot take another says so to whoever listens on it next
                with contextlib.suppress(TransportError):
                    self._took(await self._call(self._request_locked, HOLD_READ_POLL_MS))
                continue
            self._took(await self._call(self._answer_locked, HOLD_READ_POLL_MS))
        return True

    async def _stop_a_newer_host(self) -> _Word:
        """`stop`, to a host that refuses the lift's velocity zero (`guarded`): the wheels at zero
        and the lift held at its last measured height, at once, and then again after each answer
        until both are still (`_settling`). What it says of itself.

        Stops at once, the heartbeat's, the verb's and the executor's on a link that fails, share
        one settle. Each says the stop at once all the same, and one that comes while another
        settles joins that one: it holds the arms again for the one that joined, and goes on for as
        long as that one would have alone (`_settling`). Each settled on its own before, and two
        split the host's answers between them, each moved the one hold on answers of its own, and
        the first to end cleared it under the other: the lift swung between their holds, and
        neither saw it still within its second. One that comes once the settle is over settles on
        its own, as one stop alone does.

        Each says what is true of itself (`_word`). Where the settle is over they end together, and
        one whose own time is up while it goes on for one that came later ends then, as it would
        have alone. Every caller was told what was true of the last to join, and waited for the
        last: stops that kept coming kept the first one's caller waiting past the `stop` verb's own
        time."""
        self._halt()
        # what the words have carried out is read before when the last of them went out, so a
        # word written between the two reads went out after the last this goes by as well. Read
        # the other way round, the goal of such a word was taken for one the host had had all
        # that while, and the stop named the joint at it and never held it
        out = dict(self._carried)
        said_at = self._said_at
        if said_at is not None and time.monotonic() - said_at >= STOP_STANDS_S:
            # its watchdog has put where they read in the place of every arm goal it had by now, and
            # held once more from there a loaded one would sink again (`_hold_the_arms`). A goal no
            # word is known to have carried out is none it had, though it was sent before the last
            # went out, as where that one was built before it (`_carried`): its own word may still
            # be on its way, and the joint is held as by a stop alone. Nor does a stop say a goal
            # the host had again: each lapses on the clock of the first word that carried it, which
            # went out before this quiet while (`_standing`), wherever it is kept beside others
            asked = self._asked_for
            self._unheld -= {key for key in self._unheld if asked.get(key, 0) <= out.get(key, 0)}
        if not self._stop_stands():
            try:
                await self._send(stop=True)
            except Exception as e:
                # Raising would turn a stop into a failed verb and hide that the stop failed
                self._hold_the_arms(False)
                return f"the stop could not be sent ({e}). {self._watchdog()}", False
        stop, cut = self._a_stop(), None
        while True:
            if (settle := self._settle) is None:
                settle = self._settle = self._a_settle(stop, cut)
            else:
                settle.stops.append(stop)
            if cut is None:
                stop.since = settle.since  # what stands as it joins, which its own words said again
            word = await self._settling(settle, stop)
            if word is not None:
                return word
            # cut short by a cancel of the stop that was taking its step: this one goes on in a
            # settle of its own, which holds the arms again, until its own time is up, with what it
            # has met so far. Begun anew, one at rest with its time all but up was told that the
            # lift may still be moving
            cut, stop = settle, replace(stop, waits=True)

    def _a_stop(self) -> _Stop:
        """A stop to a newer host that begins to wait for answers now. A host nothing was heard
        from for a while is given as long to answer it as an older one is (`HOLD_READ_S`), and the
        whole of `LIFT_SETTLE_S` once it has answered (`_settling`), which is as long as its caller
        waits for any settle, from its own start."""
        began = time.monotonic()
        stale = self._stale_ms() > self.stale_limit_ms
        until = began + LIFT_SETTLE_S
        return _Stop(self._token, began, began + HOLD_READ_S if stale else until, until)

    def _a_settle(self, stop: _Stop, cut: _Settle | None) -> _Settle:
        """A settle that `stop` begins (`_settling`): the lift is held at its last measured height
        to begin with. One that goes on from a settle `cut` short begins with what that one last
        found going and not still, which its stops' words are about (`_word`)."""
        self._settled = False
        held = self._lift_hold_mm = self._to_hold()
        settle = _Settle([stop], held, held, self._said_at)
        if cut is not None:
            settle.going, settle.not_still = cut.going, cut.not_still
        return settle

    def _end(self, settle: _Settle) -> None:
        """`settle` over: it holds nothing from now on, and a stop that comes next begins one of
        its own."""
        settle.over = True
        if self._settle is settle:
            self._settle = None
            self._lift_hold_mm = None

    def _stop_stands(self) -> bool:
        """Whether a stop is the last thing a newer host was told, less than `STOP_STANDS_S` ago,
        and it has answered nothing since, so that another is not said now.

        Every command such a host takes puts its watchdog off by another second, and while it
        answers nothing that watchdog is all that brings the lift to rest. A link that fails brings
        a stop of the heartbeat's, the verb's, the executor's and the close's, and each would keep a
        travelling lift going for a second more. The host is asked all the same, and an answer has
        it stopped again as it should be."""
        if self._stop_said is None:
            return False
        sequence, said_at = self._stop_said
        return sequence == self.sequence and time.monotonic() - said_at < STOP_STANDS_S

    async def _settling(self, settle: _Settle, me: _Stop) -> _Word | None:
        """Say the stop again after each answer, which is a cycle of the host's or more, until
        `LIFT_STILL_ANSWERS` of them running find the wheels still, the lift still where it is held
        (`_going`), and the host taking what Roboglot says, or `LIFT_SETTLE_S` is up. What `me`, one
        of the stops `settle` is for, says of itself (`_word`), or None where the settle was cut
        short.

        One command is one step toward a height, from where the lift is as the host takes it, and
        stands until the next: said once, it would leave the lift running for a second, back the
        way it had come. The height is the last measured one to begin with, then the first the host
        answers with, since the lift has gone on from the other, and it is kept while the lift
        travels. Upstream's own client holds it at the newest each time, which is as far behind the
        lift as an answer is old: from about a tenth of a second, as the host's law reads
        (`up.LIFT_CONTROL_GAINS`), each step overshoots by more than the last. Two answers running
        that agree, of a servo that hardly turns, are of a lift at rest, and it is held where they
        read it: one that has met something would be driven against it for as long as it was held
        elsewhere.

        The arms are held from the second answer, as on an older host (`_hold_the_arms`).

        A stop that comes meanwhile is one more of its stops, and this is its settle as well: the
        arms are held again from the second answer after it began, and this is not over before
        then, nor is its time up before it would have been on its own, counted from its own start.
        Held only from the first stop's answers, an arm sent somewhere after that hold went on to
        its goal, and nothing said so. One of its stops at a time takes its steps (`_settle_once`),
        each from where the last left it, and the others wait for each step to end, so whichever of
        them is cancelled or ends, the others go on with it. Each ends with what is true of itself
        (`_word`): all of them where it is over, and one whose own time is up (`_Stop.until`) at the
        end of the step it is up in, while the settle goes on for one that came later. A cancel of
        the one taking a step cuts it short, as that step is left half done, and the others go on in
        settles of their own, each with its own answers, rest and time, and what this one found.

        A word can wait out a lost packet and land after answers that show everything still, by the
        words before it. So the stop is not over while the host has written nothing since what
        stands was first said, the arms' holds and about this height (`_has_taken`), and what comes
        later than that names the same.

        Each command puts the host's watchdog off by another second. So one that would name no
        height, for want of any that can be used, is not said again while the lift is not known to
        be still: that watchdog is what stops it then."""
        try:
            while me.word is None and not settle.cut:
                if settle.stepping:
                    await settle.stepped.wait()
                    continue
                if time.monotonic() >= me.until:
                    me.word = self._word(settle, me)
                    break
                settle.stepping = True
                try:
                    await self._settle_once(settle)
                except asyncio.CancelledError:
                    settle.cut = True
                    self._end(settle)
                    raise
                finally:
                    settle.stepping = False
                    if not settle.cut:
                        self._said_after_a_step(settle)
                    settle.stepped.set()  # the others look at where it stands now
                    settle.stepped = asyncio.Event()
            return me.word
        finally:
            me.waits = False
            if not any(stop.waits for stop in settle.stops):
                self._end(settle)  # nobody is left to take its steps

    def _said_after_a_step(self, settle: _Settle) -> None:
        """What each stop of `settle` still waiting says of itself at the end of a step, where it
        is over or that stop's own time is up (`_settling`): at once, from where it stands then."""
        now = time.monotonic()
        if settle.over:
            self._end(settle)
        for stop in settle.stops:
            if stop.waits and stop.word is None and (settle.over or now >= stop.until):
                stop.word = self._word(settle, stop)

    async def _settle_once(self, settle: _Settle) -> None:
        """A step of `settle` (`_settling`): the next answer and the stop said again after it, or
        the time of one of its stops up, and whether it is over then (`_Settle.over`)."""
        stops = settle.stops
        try:
            # until the latest any of the stops gives the host, which one that comes meanwhile can
            # make later, and does where `_answered_by` has given up, and until the time of one
            # still waiting is up, so it is not waiting past it
            now, by = time.monotonic(), max(stop.by for stop in stops)
            if now >= by:
                settle.over = True
                return
            ends = [stop.until for stop in stops if stop.waits and now < stop.until < by]
            if not await self._answered_by(min([by, *ends])):
                return
            settle.answers += 1
            due = []
            for stop in stops:
                stop.at_rest = False
                if self._answered > stop.asked:  # to a request sent after it began
                    stop.answers, stop.by = stop.answers + 1, stop.began + LIFT_SETTLE_S
                    if stop.answers == HOLD_READ_ANSWERS:
                        due.append(stop)
            holds = bool(due) and self._hold_the_arms(True)
            if self._anothers() or not self.guarded:
                settle.over = True
                return
            height, held = self._height(), self._lift_hold_mm
            settle.going = self._going(held)
            settle.not_still = settle.going or settle.not_still
            ours = self._owner == UNNAMED_CLIENT and not settle.going
            settle.still = settle.still + 1 if ours and self._has_taken(settle.since) else 0
            for stop in stops:
                stop.still = stop.still + 1 if ours and self._has_taken(stop.since) else 0
            if height is not None:
                last = settle.last
                stands = last is not None and abs(height - last) <= LIFT_ON_TARGET_MM
                if settle.answers == 1 or held is None or (stands and self._lift_slow()):
                    self._lift_hold_mm = self._to_hold()
            settle.last, held = height, self._lift_hold_mm
            about = settle.about
            moved = held is not None and (about is None or abs(held - about) > LIFT_HELD_MM)
            if holds or held is not None or "the lift" not in settle.going:
                # after the last answer too: held where it was
                await self._send(stop=True)
            if holds or moved:
                settle.about, settle.since = held, self._said_at
            for stop in stops:
                # a hold for a stop that came later is no more this one's than it was alone
                if moved or (holds and stop in due):
                    stop.since = self._said_at
                else:
                    stop.at_rest = stop.still >= LIFT_STILL_ANSWERS
            at_rest = not (holds or moved) and settle.still >= LIFT_STILL_ANSWERS
            if at_rest and min(stop.answers for stop in stops) >= HOLD_READ_ANSWERS:
                self._settled = settle.over = True
        except Exception as e:
            settle.trouble = f" ({e})"  # a stop never raises: what it met is in what it says
            settle.over = True

    def _word(self, settle: _Settle, me: _Stop) -> _Word:
        """What `me`, one of the stops `settle` is for, says of itself: from what the host has
        answered since `me` began, and whether the last answer found it at rest with what stands for
        it taken (`_Stop`), not from where another of them stands. The arms of one the host has not
        answered twice since are named as going on (`_hold_the_arms`).

        What was said of every stop was what was true of the last to join. The first stop's caller,
        whose stop the host had answered twice, was told that it had answered nothing since that
        stop was asked for."""
        if me.answers < HOLD_READ_ANSWERS:
            self._hold_the_arms(False)
        if (unheard := self._unheard()) is not None:
            return unheard, True
        if self._anothers():
            # refused, and known to be: not a stop that may have landed
            return another_client(self.stale_limit_ms), False
        if me.at_rest and me.answers >= HOLD_READ_ANSWERS:
            return None, False
        trouble = settle.trouble
        if not me.answers:
            why = (
                f"the host has answered nothing since this stop was asked for{trouble}, so this "
                "stop is not known to have reached it"
            )
        elif self._owner is None or not (settle.going or self._has_taken(me.since)):
            why = f"the host answers, and has not taken this stop{trouble}"
        else:
            what = " and ".join(settle.not_still)
            why = (
                f"the host has not shown {what} still within {WATCHDOG_MS / 1000.0:g} s of this "
                f"stop, so {what} may still be moving{trouble}"
            )
        return f"{why}. {self._watchdog()}", True

    def _has_taken(self, since: float | None) -> bool:
        """Whether a newer host, as it gave its newest answer, had written the arms at `since` or
        later (`_taken_ago`). Where it had not, it has taken nothing said since then, so a stop is
        not over. The other way it shows less: a word said just before `since` can be taken after
        it, and the host's current protection writes the arms as well. Taken to be so where the
        host does not say. Its clock and Roboglot's need not agree: the answer is from no earlier
        than its request."""
        if since is None or self._taken_ago is None:
            return True
        return self._read_at is not None and self._read_at - self._taken_ago >= since

    def _hold_the_arms(self, fresh: bool) -> bool:
        """The reading becomes the goal, under three rules, each of which is about a stop that
        would otherwise move an arm. Whether it is the goal of any joint now, which the host has yet
        to be told.

        Only a reading taken after the stop began is used (`fresh`), since a goal built from an
        older one is a move of its own: a fake host caught a stop built from an observation that
        had not caught up, which sent the arm back to zero (ADR-0026), and one that had sat unread
        while the host stalled sent an arm back as far as it had travelled in the stall. Nor is one
        that is no finite number, for which a newer host refuses every command that carries it.
        Failing that, the joint goes on to the goal it was sent, the transport says so, and the next
        stop tries again. Each try is counted, and the joints it finds on their way with no reading
        to hold them from are noted by it (`_unread_in`): a stop that leaves one going says it had
        no reading to hold it from, though a goal came for it while the stop went on, unless a stop
        under way had held it (`_under_way`).

        A joint is held once for each goal it is sent. A servo under load reads below its goal,
        so sending it its reading lets it sink by that much, and every failed verb ends in a
        stop: held every time, an arm carrying something would walk down a stop at a time.

        A gripper is never held: sending it what it reads would open a hand that is squeezing
        something against its goal, so the goal it has stands.

        A hold is one of the holds every word of the stops under way names (`_stop_holds`), as well
        as the joint's goal, both before the joint is taken to be held (`_arms_said`)."""
        self._holds_tried += 1
        reads = {k: self._state[k] for k in self._unheld & set(self._state)} if fresh else {}
        if held := {k: reading for k, reading in reads.items() if math.isfinite(reading)}:
            self._stop_holds = {**self._stop_holds, **held}
            self._ask_the_arms(held)
            self._unheld -= set(held)
        self._unread_in.update(dict.fromkeys(self._unheld, self._holds_tried))
        self.stop_left_going = tuple(sorted(k.removesuffix(".pos") for k in self._unheld))
        return bool(held)

    async def stop(self) -> None:
        """Safe to call at any time, including when the link has already gone. Never raises: a
        stop that could not be sent, or that went to a host whose newest answer is older than its
        own watchdog window, says so in `stop_error`.

        A PUSH socket takes a send whether anything reads it or not, and ZMQ says nothing of a
        peer that has gone. This wire answers only what is asked, so what can be known is how old
        the newest answer is: the heartbeat's, or the one the stop waited for to hold the arms
        (`_reading_from_now_on`), each counted from the earliest it can have come (`_silent_ms`).
        Where that is older than the window and the stop asked nothing of its own, it asks the
        host after its sends, the same way, since a host that nothing asked for a while, as while
        a close waits out a pause, is not a silent one: one that still has not answered has
        stopped answering, and it may have stopped reading too.

        A newer host (`guarded`) is asked every time, since there a stop is over only once the lift
        is still, and its answers say whether it took the stop at all: where another client has
        control it did not, and `stop_error` says that (`_stop_a_newer_host`). Stops at once to
        such a host share one settle, and each says what is true of itself.

        It says so as it ends, in the step it returns in: `stop_error` and `stop_unconfirmed` are
        what the last stop to end found, set together then, so the caller of each stop reads its
        own, however many overlap. Set as each went, a stop that ended well left another's failure
        standing in them, and a stop that could not be sent read as one that went out. So is
        `stop_left_going`, which joints may go on (`_under_way`)."""
        with self._under_way():
            word = await self._stopped()
        self.stop_error, self.stop_unconfirmed = word

    async def _stopped(self) -> _Word:
        """`stop`, and what it says of itself."""
        if self.guarded:
            word = await self._stop_a_newer_host()
            if self.guarded:
                return word
            # restarted as an older one since, which takes other words
        asked, _ = await self._stopping()
        if self._link is None:
            return None, False
        closes, mine = self._closes, 0
        at: float | None = None
        for sent in range(STOP_REPEATS):  # how many went out before this one
            if at is not None:
                # a cycle of the host's after this stop's last word, or it takes one of the two.
                # The first waits for nothing: it says the wheels and the lift as well, so where
                # `_stopping` said them a moment ago it holds the arms that much sooner
                await self._a_cycle_after(at)
            if self.guarded:
                break  # an answer meanwhile says it is a newer host, stopped in its words below
            if sent and (self._verb_word > mine or self._closes != closes):
                break  # a verb's word since, which this would undo, or the link closed since
            try:
                mine = await self._send(stop=True)
            except Exception as e:
                # Raising would turn a stop into a failed verb and hide that the stop failed
                if not sent:
                    return f"the stop could not be sent ({e}). {self._watchdog()}", False
                break
            at = self.now()
        if not asked and self._silent_ms() > self.stale_limit_ms:
            await self._reading_from_now_on()  # asked after the stop went: what does it say now
        if self.guarded:
            # what answered is a newer host, which refused that stop whole for the lift's zero
            return await self._stop_a_newer_host()
        # it went out, and from a silent host only whether it read it is not known
        unheard = self._unheard()
        return unheard, unheard is not None

    def _unheard(self) -> str | None:
        """What a stop that has just gone out says of itself where the host's newest answer is not
        known to have come within its watchdog window (`_silent_ms`), beside `stop_unconfirmed`, or
        None where it is."""
        if (silent := self._silent_ms()) <= self.stale_limit_ms:
            return None
        heard = "since it connected" if self._heard_at is None else f"for {silent:.0f} ms"
        why = "" if (refused := self._refused()) is None else f"{refused} "
        return (
            f"no observation is known to have come from the host {heard}, past its "
            f"{self.stale_limit_ms:.0f} ms watchdog window, so this stop is not known to have "
            f"reached it. {why}{self._watchdog()}"
        )

    def _watchdog(self) -> str:
        """What the host's own watchdog does, and only that: it runs inside the host's one loop, so
        a host stuck in a cycle runs none, and nothing on this wire says which a silent host is. An
        older one's stops the base and the lift, not the arms. A newer one's sends every arm joint
        to where it reads as well, and counts from the last command it took, not the last it read
        (`up.WATCHDOG_ACTION`, `up.WATCHDOG_HOLDS_THE_ARMS`)."""
        window = f"{self.stale_limit_ms:.0f} ms, if its loop still runs"
        if self.guarded:
            return (
                "Its own watchdog stops the base and the lift, and holds the arms where they read, "
                f"once it has taken no command for {window}."
            )
        return (
            "Its own watchdog stops the base and the lift once it has read no command for "
            f"{window}; the arms keep their last goal."
        )

    async def subscribe(self, topic: str) -> AsyncIterator[dict[str, Any]]:  # type: ignore[override]
        while self._connected:
            await self.sleep(0.5)
            yield {"topic": topic, **(await self.get_state()).model_dump()}

    async def heartbeat(self) -> None:
        await self._pump(POLL_MS)
        stale = self._stale_ms()
        if stale > self.stale_limit_ms:
            said = (
                f"alohamini: no fresh observation for {stale:.0f} ms (limit "
                f"{self.stale_limit_ms:.0f}). "
            )
            if (refused := self._refused()) is not None:
                raise HeartbeatError(f"{said}{refused} {_SMALLER}")
            raise HeartbeatError(
                f"{said}The host has stopped answering; it exits by "
                "itself after about 100 minutes, and also on an over-current trip."
            )

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


__all__ = [
    "CMD_PORT",
    "LIFT_HEIGHT_KEY",
    "LIFT_VEL_KEY",
    "OBS_PORT",
    "STOP_REPEATS",
    "VEL_KEYS",
    "AlohaMiniZmq",
    "HostLink",
    "split_address",
]
