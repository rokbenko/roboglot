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
  `sys.exit(1)`. Both look the same from here, so both surface as staleness.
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
from collections.abc import AsyncIterator
from dataclasses import dataclass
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
"""How many times a stop to an older host sends its payload, one after the other. `stop_base` writes
with num_retry=0 and shares a bus with the lift, so one lost serial packet loses the stop, but the
three leave within one host cycle on a socket that keeps only the newest message, into the host's,
which does the same (`up.CMD_SOCKET_CONFLATE`): as a rule the host takes one and makes one write of
it. If that packet is lost, what stops the base and the lift is the host's own watchdog, a second
after the last command it took (`WATCHDOG_MS`), if its loop still runs. A stop to a newer host is
said again after each answer, which is a cycle of its own (`_settling`)."""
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
ARM_GOALS_KEPT_S = WATCHDOG_MS / 2000.0
"""How long an arm's goal goes on being said with whatever is said after it. The host's command
socket keeps the newest message alone, so one that overtakes the goal there has to carry it, and
half of the host's watchdog window is many of its cycles. After the whole of it a host from
2026-09-08 on has put where the joint reads in the goal's place (`up.WATCHDOG_HOLDS_THE_ARMS`), and
a goal said then would set an arm off that stands still. Every host keeps a goal it has taken by
itself, until then or for good, so a joint nothing names goes on to it, or stays."""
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
CAMERAS_AT_MOST = 5
"""The camera positions upstream's config declares (`up.CAMERAS_CONFIG`), every one enabled. Each
is a name and a JPEG in a reply (`up.OBSERVATION_MULTIPART`). An alohamini2edu has six of its own,
small ones, and the sixth is left out with the warning that says so."""
CAMERA_MAX_PIXELS = 1920 * 1080
"""The largest frame one of them is taken to send: a 1080p webcam, the largest a USB webcam
commonly gives, as the LeRobot adapter bounds a policy's camera. The host's config sets each
camera's size in Python on the robot, and nothing on the wire says what it is."""
OBSERVATION_MAX_BYTES = CAMERAS_AT_MOST * CAMERA_MAX_PIXELS * 3 + (1 << 20)
"""The largest reply the host may send, 32,152,576 bytes: every camera's JPEG at the raw size of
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
        self._obs.setsockopt(zmq.RCVHWM, 3)
        # Refused by libzmq from its header, before any of it is read. Without it each reply was
        # taken whole however large, three of them at a time. libzmq holds each frame of a reply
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
    cameras it names that Roboglot repeats, each one's JPEG by that name, and how many names it left
    out (`CAMERA_NAME`)."""

    token: bytes
    observation: dict[str, Any]
    frames: dict[str, bytes]
    cameras: tuple[str, ...]
    left_out: int


@dataclass
class _Stop:
    """A stop that a settle on a newer host is for (`_settling`), the one that began it or one that
    came while it went on: the last request asked before it began, when that was, until when it
    gives the host to answer, and how many answers since have been to a request sent after it
    began. The arms are held from the second of those (`HOLD_READ_ANSWERS`)."""

    asked: int
    began: float
    by: float
    answers: int = 0


@dataclass
class _Settle:
    """A settle under way on a newer host: the stops it is for, the first the one that began it, and
    what it found as it ended, `stop_error` and `stop_unconfirmed`, or None where it was cut short
    (`AlohaMiniZmq._stop_a_newer_host`)."""

    stops: list[_Stop]
    ended: asyncio.Future[tuple[str | None, bool] | None]


def _read(parts: list[bytes] | None) -> _Reply | None:
    """What a reply says, read in the worker that received it, or None for no reply or one that
    does not decode: the state is JSON as long as a host makes it, and parsed on the event loop it
    held every other task for as long as that took. Nothing here keeps anything, which the loop
    does (`AlohaMiniZmq._took`).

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
    return _Reply(parts[0], observation, frames, tuple(cameras), len(named) - len(cameras))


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
        self._arm_goals: dict[str, float] = {}
        """What the arms were last asked for, by the wire's keys, and when (`_ask_the_arms`)."""
        self._arm_goals_at = -math.inf
        self._vel: dict[str, float] = dict.fromkeys(VEL_KEYS, 0.0)
        self._lift_target_mm: float | None = None
        self._state: dict[str, float] = {}
        self._frames: dict[str, bytes] = {}
        self._rx_at: float | None = None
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
        self._asked: deque[tuple[int, float]] = deque(maxlen=REQUESTS_KEPT)
        """The last requests, each by its token and when it went out."""
        self._read_at: float | None = None
        """When the request that the newest answer is to went out, which is how old what it says may
        be, or None where that is not known. `_rx_at` is when it came, and says whether the host is
        silent: an answer that waited out an outage came just now and is of before it."""
        self._unheld: set[str] = set()
        """The arm joints sent a goal that no stop has held since (`_hold_the_arms`)."""
        self.stop_left_going: tuple[str, ...] = ()
        """The joints the last stop could not hold, for want of a recent reading."""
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

    def _payload(self, *, stop: bool = False) -> dict[str, float]:
        """The only place a payload is built, because there is only one way to build a safe one.

        Every payload carries all three velocity keys, or an older host discards the whole action.
        And every payload to one carries exactly one lift key: the height when Roboglot is
        deliberately driving the lift, and a velocity zero the rest of the time. Sending both would
        let the velocity branch overwrite the height branch and freeze the lift; sending neither
        would leave the register latched and the lift travelling.

        An arm's goal goes with the command that asks for it and with what is said right after
        (`ARM_GOALS_KEPT_S`). A `stop` names no joint on its way until it holds it
        (`_hold_the_arms`): the host goes on to the goal it has without being told, and one that has
        stopped the joint since would set it off again.

        A newer host (`guarded`) refuses a whole command for the lift's zero, so there it is the
        height the lift was last measured at, or is held at by a stop under way, and no key where
        there is none to go by (`_to_hold`). It refuses one for any key it does not know as well, so
        an arm's goal goes only with a joint its newest answer shows: restarted without its arms, it
        would refuse every stop for the goals it had."""
        arms = self._arm_goals if self._arm_goals_stand() else {}
        payload = {
            key: goal
            for key, goal in arms.items()
            if not (stop and key in self._unheld) and (key in self._state or not self.guarded)
        }
        payload.update(self._vel)
        if self._lift_target_mm is not None:
            payload[LIFT_HEIGHT_KEY] = float(self._lift_target_mm)
        elif not self.guarded:
            payload[LIFT_VEL_KEY] = 0
        elif (held := self._held()) is not None:
            payload[LIFT_HEIGHT_KEY] = held
        return payload

    def _held(self) -> float | None:
        """The height a newer host is told to hold the lift at where nothing sends it anywhere:
        where a stop under way holds it (`_settling`), or else where it was last measured
        (`_to_hold`)."""
        return self._to_hold() if self._lift_hold_mm is None else self._lift_hold_mm

    def _arm_goals_stand(self) -> bool:
        """Whether the arms were last asked for something so short a time ago that what is said now
        has to carry it (`ARM_GOALS_KEPT_S`)."""
        return time.monotonic() - self._arm_goals_at < ARM_GOALS_KEPT_S

    def _ask_the_arms(self, goals: dict[str, float]) -> None:
        """Take `goals`, by their wire keys, beside what was asked of the arms just before."""
        if not self._arm_goals_stand():
            self._arm_goals.clear()
        self._arm_goals.update(goals)
        self._arm_goals_at = time.monotonic()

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
        self, payload: dict[str, float], ends: bool = False, holds: bool = False
    ) -> None:
        """Write `payload`, and note it as it is written: a cancel ends whoever waits for this and
        not this, so a note taken out there said that a stop was the last word where a twist had
        been written behind it. `ends` is whether it leaves nothing going (`_send`).

        `holds` is whether it holds the lift rather than sending it somewhere, and then the height
        is read again here, as it is written (`_held`). A payload is built before it waits for the
        lock, and stops at once wait for it in turn: one built before another stop moved the hold,
        and written after, held the lift where that stop had moved it from, and the lift swung
        between the two."""
        with self._lock:
            if holds:
                payload = {key: value for key, value in payload.items() if key != LIFT_HEIGHT_KEY}
                if (held := self._held()) is not None:
                    payload[LIFT_HEIGHT_KEY] = held
            self._stop_said = None
            self._require_link().send(json.dumps(payload))
            self._said_at = time.monotonic()
            if ends:
                self._stop_said = (self.sequence, self._said_at)

    def _request_locked(self, timeout_ms: int) -> _Reply | None:
        with self._lock:
            self._token += 1
            self._asked.append((self._token, time.monotonic()))
            parts = self._require_link().request(str(self._token).encode("ascii"), timeout_ms)
        return _read(parts)

    def _answer_locked(self, timeout_ms: int) -> _Reply | None:
        with self._lock:
            parts = self._require_link().answer(timeout_ms)
        return _read(parts)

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

    async def _send(self, *, stop: bool = False) -> None:
        """Send what stands now, as a `stop` where it is one (`_payload`).

        Whether it stops a newer host, which is not told that again at once while it answers nothing
        (`_stop_stands`), is read from what goes out. A stop that still settles while the next verb
        has begun says that verb's speed, and one in an older host's words, with the lift's velocity
        zero, is refused."""
        payload = self._payload(stop=stop)
        driven = self._lift_target_mm is not None or any(payload[key] for key in VEL_KEYS)
        ends = stop and not driven and LIFT_VEL_KEY not in payload
        holds = self.guarded and self._lift_target_mm is None  # as `_payload` chose
        await self._call(self._send_locked, payload, ends, holds)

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
            self._arm_goals.clear()
            self._unheld.clear()
            self._lift_target_mm = None
            self.holding = dict.fromkeys(ARMS, False)
        self._rx_at = time.monotonic()
        token = int(reply.token) if reply.token.isdigit() else 0
        self._answered = max(self._answered, token)
        self._read_at = dict(list(self._asked)).get(token)
        self.sequence += 1
        return True

    def _stale_ms(self) -> float:
        if self._rx_at is None:
            return float("inf")
        return (time.monotonic() - self._rx_at) * 1000.0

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
        match intent.kind:
            case "move":
                self._vel["x.vel"] = float(p.get("vx", 0.0))
                self._vel["y.vel"] = float(p.get("vy", 0.0))
                # Roboglot speaks rad/s, this wire is deg/s
                self._vel["theta.vel"] = math.degrees(float(p.get("wz", 0.0)))
            case "stop":
                if not self.guarded:
                    await self._stopping()
                if self.guarded:  # or the answer it waited for said so
                    await self.stop()
                    return Ack(
                        accepted=self.stop_error is None or self.stop_unconfirmed,
                        reason=self.stop_error,
                    )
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
                self._ask_the_arms({f"{k}.pos": v for k, v in goals.items()})
                self._unheld.update(f"{k}.pos" for k in goals if not k.endswith("gripper"))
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
        try:
            await self._send(stop=intent.kind == "stop")
        except TransportError as e:
            return Ack(accepted=False, reason=str(e))
        return Ack()

    def _zero_base(self) -> None:
        for key in VEL_KEYS:
            self._vel[key] = 0.0

    def _halt(self) -> None:
        """Zero the wheels, and send the lift nowhere."""
        self._zero_base()
        self._lift_target_mm = None  # so `_payload` says what stops the lift on this host

    async def _stopping(self) -> bool:
        """The wheels and the lift of an older host, at once, and then the arms where they stand;
        whether it asked the host for a reading to hold them by.

        A stop that left the goals alone was a stop only for the base: an arm on its way
        somewhere got there, with a person's hand in the way or not. A reading here takes a
        request and a reply, so the base does not wait on it."""
        self._halt()
        fresh = asked = False
        if self._unheld:
            with contextlib.suppress(Exception):
                await self._send(stop=True)
            fresh, asked = await self._reading_from_now_on(), True
        self._hold_the_arms(fresh)
        return asked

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
        answer. Its own clock rather than `asyncio.timeout`, whose one cancel a `wait_for` under it
        can swallow on 3.11, and then nothing ended this on a host that had gone quiet.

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

    async def _stop_a_newer_host(self) -> None:
        """`stop`, to a host that refuses the lift's velocity zero (`guarded`): the wheels at zero
        and the lift held at its last measured height, at once, and then again after each answer
        until both are still (`_settling`).

        Stops at once, the heartbeat's, the verb's and the executor's on a link that fails, share
        one settle. Each says the stop at once all the same, and one that comes while another
        settles joins that one and takes what it found: both end then, stopped or with the same
        `stop_error`. That settle holds the arms again for the one that joined, and goes on for as
        long as that one would have alone (`_settling`). Each settled on its own before, and two
        split the host's answers between them, each moved the one hold on answers of its own, and
        the first to end cleared it under the other: the lift swung between their holds, and
        neither saw it still within its second. One that comes once the settle is over settles on
        its own, as one stop alone does."""
        self._halt()
        if self._said_at is not None and time.monotonic() - self._said_at >= STOP_STANDS_S:
            # its watchdog has put where they read in the place of every arm goal by now, and held
            # once more from there a loaded one would sink again (`_hold_the_arms`)
            self._unheld.clear()
        if not self._stop_stands():
            try:
                await self._send(stop=True)
            except Exception as e:
                # Raising would turn a stop into a failed verb and hide that the stop failed
                self._hold_the_arms(False)
                self.stop_error = f"the stop could not be sent ({e}). {self._watchdog()}"
                return
        while (settle := self._settle) is not None:
            settle.stops.append(self._a_stop())
            found = await asyncio.shield(settle.ended)
            if found is not None:
                self.stop_error, self.stop_unconfirmed = found
                return
            # cut short by a cancel of the stop it was for: the next is this one's own, or that of
            # a stop that woke before this one did
        ended = asyncio.get_running_loop().create_future()
        self._settle = settle = _Settle([self._a_stop()], ended)
        found = None
        try:
            unsettled = await self._settling(settle.stops)
            self.stop_error, self.stop_unconfirmed = None, False
            if not self._unheard():  # which says so itself where it is
                if self._anothers():
                    # refused, and known to be: not a stop that may have landed
                    self.stop_error = another_client(self.stale_limit_ms)
                elif unsettled is not None:
                    self.stop_unconfirmed = True
                    self.stop_error = f"{unsettled}. {self._watchdog()}"
            found = (self.stop_error, self.stop_unconfirmed)
        finally:
            # cleared before it is answered, so a stop that wakes on a settle cut short begins one
            self._settle = None
            ended.set_result(found)

    def _a_stop(self) -> _Stop:
        """A stop to a newer host that begins to wait for answers now. A host nothing was heard
        from for a while is given as long to answer it as an older one is (`HOLD_READ_S`), and the
        whole of `LIFT_SETTLE_S` once it has answered (`_settling`)."""
        began = time.monotonic()
        stale = self._stale_ms() > self.stale_limit_ms
        return _Stop(self._token, began, began + (HOLD_READ_S if stale else LIFT_SETTLE_S))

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

    async def _settling(self, stops: list[_Stop]) -> str | None:
        """Say the stop again after each answer, which is a cycle of the host's or more, until
        `LIFT_STILL_ANSWERS` of them running find the wheels still, the lift still where it is held
        (`_going`), and the host taking what Roboglot says, or `LIFT_SETTLE_S` is up. None where
        they did, and otherwise what is not known.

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

        A stop that comes meanwhile is one more of `stops`, and this is its settle as well: the
        arms are held again from the second answer after it began, and this is not over before
        then, nor is its time up before it would have been on its own, counted from its own start.
        Held only from the first stop's answers, an arm sent somewhere after that hold went on to
        its goal, and nothing said so. What is said of the stops is said of the last of them, which
        the host has answered least since.

        A word can wait out a lost packet and land after answers that show everything still, by the
        words before it. So the stop is not over while the host has written nothing since what
        stands was first said, the arms' holds and about this height (`_has_taken`), and what comes
        later than that names the same.

        Each command puts the host's watchdog off by another second. So one that would name no
        height, for want of any that can be used, is not said again while the lift is not known to
        be still: that watchdog is what stops it then."""
        self._settled = False
        last = self._lift_hold_mm = self._to_hold()
        about, since = last, self._said_at
        answers = still = 0
        going: tuple[str, ...] = ("the lift",)
        not_still = going
        trouble = ""
        try:
            # until the latest any of the stops gives the host, which one that comes meanwhile can
            # make later, and does where `_answered_by` has given up
            while time.monotonic() < (by := max(stop.by for stop in stops)):
                if not await self._answered_by(by):
                    continue
                answers += 1
                due = False
                for stop in stops:
                    if self._answered > stop.asked:  # to a request sent after it began
                        stop.answers, stop.by = stop.answers + 1, stop.began + LIFT_SETTLE_S
                        due = due or stop.answers == HOLD_READ_ANSWERS
                holds = due and self._hold_the_arms(True)
                if self._anothers() or not self.guarded:
                    break
                height, held = self._height(), self._lift_hold_mm
                going = self._going(held)
                not_still = going or not_still
                heard = self._owner == UNNAMED_CLIENT and self._has_taken(since)
                still = still + 1 if heard and not going else 0
                if height is not None:
                    stands = last is not None and abs(height - last) <= LIFT_ON_TARGET_MM
                    if answers == 1 or held is None or (stands and self._lift_slow()):
                        self._lift_hold_mm = self._to_hold()
                last, held = height, self._lift_hold_mm
                moved = held is not None and (about is None or abs(held - about) > LIFT_HELD_MM)
                if holds or held is not None or "the lift" not in going:
                    await self._send(stop=True)  # after the last answer too: held where it was
                if holds or moved:
                    about, since = held, self._said_at
                elif still >= LIFT_STILL_ANSWERS and stops[-1].answers >= HOLD_READ_ANSWERS:
                    self._settled = True
                    break
        except Exception as e:
            trouble = f" ({e})"  # a stop never raises: what it met is in what it says
        finally:
            self._lift_hold_mm = None
        if stops[-1].answers < HOLD_READ_ANSWERS:
            self._hold_the_arms(False)
        if self._settled:
            return None
        if not stops[-1].answers:
            return (
                f"the host has answered nothing since this stop was asked for{trouble}, so this "
                "stop is not known to have reached it"
            )
        if self._owner is None or not (going or self._has_taken(since)):
            return f"the host answers, and has not taken this stop{trouble}"
        what = " and ".join(not_still)
        return (
            f"the host has not shown {what} still within {WATCHDOG_MS / 1000.0:g} s of this stop, "
            f"so {what} may still be moving{trouble}"
        )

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
        stop tries again.

        A joint is held once for each goal it is sent. A servo under load reads below its goal,
        so sending it its reading lets it sink by that much, and every failed verb ends in a
        stop: held every time, an arm carrying something would walk down a stop at a time.

        A gripper is never held: sending it what it reads would open a hand that is squeezing
        something against its goal, so the goal it has stands."""
        reads = {k: self._state[k] for k in self._unheld & set(self._state)} if fresh else {}
        if held := {k: reading for k, reading in reads.items() if math.isfinite(reading)}:
            self._ask_the_arms(held)
            self._unheld -= set(held)
        self.stop_left_going = tuple(sorted(k.removesuffix(".pos") for k in self._unheld))
        return bool(held)

    async def stop(self) -> None:
        """Safe to call at any time, including when the link has already gone. Never raises: a
        stop that could not be sent, or that went to a host whose newest answer is older than its
        own watchdog window, says so in `stop_error`.

        A PUSH socket takes a send whether anything reads it or not, and ZMQ says nothing of a
        peer that has gone. This wire answers only what is asked, so what can be known is how old
        the newest answer is: the heartbeat's, or the one the stop waited for to hold the arms
        (`_reading_from_now_on`). Where that is older than the window and the stop asked nothing
        of its own, it asks the host after its sends, the same way, since a host that nothing
        asked for a while, as while a close waits out a pause, is not a silent one: one that
        still has not answered has stopped answering, and it may have stopped reading too.

        A newer host (`guarded`) is asked every time, since there a stop is over only once the lift
        is still, and its answers say whether it took the stop at all: where another client has
        control it did not, and `stop_error` says that (`_stop_a_newer_host`). Stops at once to
        such a host share one settle, and end together on what it found."""
        self.stop_error, self.stop_unconfirmed = None, False
        if self.guarded:
            await self._stop_a_newer_host()
            if self.guarded:
                return
            # restarted as an older one since, which takes other words
            self.stop_error, self.stop_unconfirmed = None, False
        asked = await self._stopping()
        if self._link is None:
            return
        for sent in range(STOP_REPEATS):  # how many went out before this one
            try:
                await self._send(stop=True)
            except Exception as e:
                # Raising would turn a stop into a failed verb and hide that the stop failed
                if not sent:
                    self.stop_error = f"the stop could not be sent ({e}). {self._watchdog()}"
                    return
                break
        if not asked and self._stale_ms() > self.stale_limit_ms:
            await self._reading_from_now_on()  # asked after the stop went: what does it say now
        if self.guarded:
            # what answered is a newer host, which refused that stop whole for the lift's zero
            await self._stop_a_newer_host()
            return
        self._unheard()

    def _unheard(self) -> bool:
        """Whether the host's newest answer is older than its watchdog window, and then what the
        stop that has just gone out says of itself."""
        if (stale := self._stale_ms()) <= self.stale_limit_ms:
            return False
        heard = "since it connected" if self._rx_at is None else f"for {stale:.0f} ms"
        why = "" if (refused := self._refused()) is None else f"{refused} "
        self.stop_unconfirmed = True  # it went out; only whether the host read it is unknown
        self.stop_error = (
            f"no observation has come from the host {heard}, past its "
            f"{self.stale_limit_ms:.0f} ms watchdog window, so this stop is not known to have "
            f"reached it. {why}{self._watchdog()}"
        )
        return True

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
