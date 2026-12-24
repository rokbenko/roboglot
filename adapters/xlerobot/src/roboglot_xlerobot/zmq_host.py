"""EXPERIMENTAL: the real XLeRobot, over the ZeroMQ host protocol it already ships.

Roboglot connects PUSH to the host's command port and PULL to its observation port, and speaks
the flat JSON dict upstream's `send_action` and `get_observation` already use
(`upstream_api.WIRE_FORMAT`). Nothing from XLeRobot is imported: its documented install is from
a clone of its repository, with LeRobot, so there is no name here that is not in `upstream_api.py`.

Three properties of that protocol shape this file:

- **`zmq.CONFLATE` keeps only the newest message**, so two sends in one host cycle silently
  lose the first. This backend therefore holds one desired action and re-sends the whole of
  it, so a dropped message is recovered by the next one rather than lost.
- **An action carrying no velocity keys commands zero base velocity**, because upstream writes
  the wheels unconditionally. That is faithfully reproduced: a joint or gripper command zeroes
  the desired velocity, so moving an arm stops the cart, exactly as it would on the robot.
- **Nothing on the wire is timestamped**, and upstream's own client answers a poll timeout with
  its cached frames. This one stamps on arrival instead and calls a reading older than the
  host's own watchdog window a heartbeat failure, which is also how the host's one-hour
  self-termination becomes legible rather than a hang.

Never run against a cart by us.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import math
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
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
from roboglot_xlerobot import upstream_api as up
from roboglot_xlerobot.verbs import ARMS, GRIPPER_CLOSED, GRIPPER_OPEN, JOINTS

DEFAULT_HOST = "127.0.0.1"
CMD_PORT = int(up.PORT_ZMQ_CMD.name)
OBS_PORT = int(up.PORT_ZMQ_OBSERVATIONS.name)
"""Both from `upstream_api`, not retyped here. A port spelled twice is a port that
can disagree with itself, and this one is read from upstream's own host config."""
STALE_LIMIT_MS = float(up.WATCHDOG_TIMEOUT_MS.name)
"""The host's own watchdog window, from `upstream_api`, not retyped. By the time an
observation is this old the host has stopped the base if its loop still runs, since the watchdog
runs in that loop, so this is the moment a cached reading stops being a reading. A number spelled
twice can disagree with itself."""
POLL_MS = 50
HOLD_READ_S = 0.2
"""How long a stop looks for a reading from after it began, once the wheels are stopped: six of the
host's cycles at 30 Hz. The arm goes on meanwhile, and past this it goes on to its goal, since a
host that has stopped publishing leaves nothing to say where the arm is."""
HOLD_READ_POLL_MS = 20
HOLD_READ_MESSAGES = 2
"""Which message after the stop a hold is built from. The host reads its motors, then its cameras,
and publishes, and can stick anywhere in that, so the first to come in can hold a reading from
before the stop, with the servo gone on since. The second's motors were read after the first went
out."""
CONNECT_TIMEOUT_S = 5.0
CALL_TIMEOUT_S = 2.0
CAMERAS_AT_MOST = 3
"""The colour cameras of the reference build (the note in the package's `DATASHEET`), each one more
key of the one observation once its owner enables it in the host's config."""
CAMERA_MAX_PIXELS = 1920 * 1080
"""The largest frame one of them is taken to send: a 1080p webcam, the largest a USB webcam
commonly gives, as the LeRobot adapter bounds a policy's camera. The host's config sets each
camera's size in Python on the robot, and nothing on the wire says what it is."""
OBSERVATION_MAX_BYTES = CAMERAS_AT_MOST * 4 * ((CAMERA_MAX_PIXELS * 3 + 2) // 3) + (1 << 20)
"""The largest observation the host may send, 25,931,776 bytes: every camera's frame at its raw
size, three bytes a pixel, as base64 writes it, and a megabyte for the seventeen floats and the
keys, which take under one. The host's JPEG at quality 90 stays under that raw size even for a
frame of noise, the worst picture for JPEG, so no observation of the world comes near it. A larger
one is refused before any of it is read (`_PyZmqLink.open`), and the host is said to be refused
rather than silent (`_refused`)."""
_SMALLER = "Make its cameras fewer or smaller on the robot, then connect again."
"""What can be done about a host whose observations are refused (`_refused`): its cameras are
configured on the robot, and the link that refused one stays closed."""

_VEL_KEYS = ("x.vel", "y.vel", "theta.vel")


class HostLink(Protocol):
    """The socket pair, injectable so tests drive the mapping without pyzmq."""

    def open(self, host: str, cmd_port: int, obs_port: int) -> None: ...

    def send(self, text: str) -> None: ...

    def recv(self, timeout_ms: int) -> str | None: ...

    def close(self) -> None: ...


class _PyZmqLink:
    """The real sockets. Built only inside `connect()`, so a machine without the extra can
    still list, validate and mock this robot."""

    def __init__(self) -> None:
        try:
            import zmq
            from zmq.utils.monitor import recv_monitor_message
        except ImportError as e:  # pragma: no cover - exercised by tests/test_extras_absent
            raise AdapterNotInstalled("xlerobot", "roboglot[xlerobot]") from e
        self._zmq = zmq
        self._event = recv_monitor_message
        self._ctx: Any = None
        self._cmd: Any = None
        self._obs: Any = None
        self._watch: Any = None
        self._up = False
        self.refused = False
        """Whether the observation link was closed on a message past `OBSERVATION_MAX_BYTES`, which
        it never opens again, so that nothing more comes from a host that is still sending."""

    def open(self, host: str, cmd_port: int, obs_port: int) -> None:
        zmq = self._zmq
        self._up = self.refused = False  # this link's, where the last one's outlived its close
        self._ctx = zmq.Context()
        # the host BINDS both sockets, so Roboglot connects; CONFLATE on each, as upstream sets
        # LINGER 0 at creation, not only on the close() path. A context that is garbage
        # collected with a socket still holding a message to a peer that has gone calls
        # term() with the default linger, which is forever: that held a macOS test run
        # alive for six hours after one failed test skipped its close().
        self._cmd = self._ctx.socket(zmq.PUSH)
        self._cmd.setsockopt(zmq.LINGER, 0)
        self._cmd.setsockopt(zmq.CONFLATE, 1)
        self._cmd.connect(f"tcp://{host}:{cmd_port}")
        self._obs = self._ctx.socket(zmq.PULL)
        self._obs.setsockopt(zmq.LINGER, 0)
        self._obs.setsockopt(zmq.CONFLATE, 1)
        # Refused by libzmq from its header, before any of it is read. Without it the newest
        # message was taken whole however large, since CONFLATE drops a message only once it has
        # been received. libzmq closes the link on such a message and never opens it again, and
        # says so only to a monitor (`_watched`).
        self._obs.setsockopt(zmq.MAXMSGSIZE, OBSERVATION_MAX_BYTES)
        self._watch = self._obs.get_monitor_socket(
            zmq.EVENT_HANDSHAKE_SUCCEEDED | zmq.EVENT_DISCONNECTED | zmq.EVENT_CONNECT_RETRIED
        )
        self._watch.setsockopt(zmq.LINGER, 0)
        self._obs.connect(f"tcp://{host}:{obs_port}")

    def send(self, text: str) -> None:
        self._cmd.send_string(text, flags=self._zmq.NOBLOCK)

    def recv(self, timeout_ms: int) -> str | None:
        text = str(self._obs.recv_string()) if self._obs.poll(timeout_ms) else None
        self._watched()
        return text

    def _watched(self) -> None:
        """Read what the observation link has done since it was last asked, in the thread that
        receives on it. A link libzmq closed on a message past the bound is closed after its
        handshake with nothing after it, where one the host closed is tried again at once
        (`EVENT_CONNECT_RETRIED`), so the one is told from the other."""
        zmq = self._zmq
        while self._watch.poll(0):
            event = self._event(self._watch)["event"]
            if event == zmq.EVENT_HANDSHAKE_SUCCEEDED:
                self._up, self.refused = True, False
            elif event == zmq.EVENT_DISCONNECTED:
                self.refused, self._up = self._up, False
                if self.refused:
                    # a link it goes on to try says so a moment later: waited for as long as it
                    # waits before the try, or a host that has just exited reads as one refused
                    self._watch.poll(self._obs.getsockopt(zmq.RECONNECT_IVL))
            elif event == zmq.EVENT_CONNECT_RETRIED:
                self.refused = False

    def close(self) -> None:
        if self._obs is not None and self._watch is not None:
            self._obs.disable_monitor()
        for sock in (self._cmd, self._obs, self._watch):
            if sock is not None:
                sock.close(linger=0)
        if self._ctx is not None:
            self._ctx.term()
        self._cmd = self._obs = self._watch = self._ctx = None


def split_address(address: str | None) -> tuple[str, int, int]:
    """`tcp://host:5555` -> (host, 5555, 5556).

    The observation port defaults to the command port plus one, which is what upstream's two
    defaults are. `?obs=NNNN` overrides it, for a host whose ports were assigned rather than
    configured."""
    if not address:
        return DEFAULT_HOST, CMD_PORT, OBS_PORT
    parts = urlsplit(address if "://" in address else f"tcp://{address}")
    host = parts.hostname or DEFAULT_HOST
    cmd = parts.port or CMD_PORT
    wanted = parse_qs(parts.query).get("obs", [""])[0]
    obs = int(wanted) if wanted.isdigit() else cmd + 1
    return host, cmd, obs


def pick_camera(observation: dict[str, Any]) -> str | None:
    """Which key is a camera. The seventeen state keys are floats and the host writes each
    camera as a base64 string, so a string value is the marker (`upstream_api.CAMERA_KEY_SHAPE`).

    A head camera is preferred over a wrist one: a wrist view answers `observe` but gives a
    bearing that means nothing for navigation."""
    names = sorted(k for k, v in observation.items() if isinstance(v, str))
    if not names:
        return None
    return next((n for n in names if "head" in n.lower()), names[0])


class XLerobotZmq:
    name = "zmq"
    mobility = "wheeled"

    def __init__(
        self,
        *,
        address: str | None = None,
        variant: str = "omni3",
        client: HostLink | None = None,
        stale_limit_ms: float = STALE_LIMIT_MS,
        timeout_s: float = CALL_TIMEOUT_S,
        connect_timeout_s: float = CONNECT_TIMEOUT_S,
        swap_colour: bool = True,
    ) -> None:
        self.host, self.cmd_port, self.obs_port = split_address(address)
        self.variant = variant
        self.stale_limit_ms = stale_limit_ms
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self.swap_colour = swap_colour
        self._link = client
        self._lock = threading.Lock()
        self._connected = False
        # what Roboglot wants the robot to be doing; re-sent whole so a conflated drop recovers
        self._desired: dict[str, float] = dict.fromkeys(_VEL_KEYS, 0.0)
        self._state: dict[str, float] = {}
        self._frame_b64: str | None = None
        self._rx_at: float | None = None
        self._arrived = 0
        """How many observations have been read off the socket, whoever read them and what for. A
        stop waits for one more (`_quiet_ms`). Counted by the thread that reads each, under the
        lock, so that one still being parsed counts, and one that a hold throws away."""
        self._arrived_at = -math.inf
        """When the newest of them was read, the latest it can have come. Set before it is counted,
        so that whoever sees the count sees this as well."""
        self.camera_available = False
        self.camera_key: str | None = None
        self.holding: dict[str, bool] = dict.fromkeys(ARMS, False)
        self._unheld: set[str] = set()
        """The arm joints sent a goal that no stop has held since (`_hold_the_arms`)."""
        self._holds_tried = 0
        """How many times a stop has held the arms, or tried to (`_hold_the_arms`)."""
        self._unread_in: dict[str, int] = {}
        """For each arm joint, the last of those tries that found it on its way with no recent
        reading to hold it from, by that count (`_under_way`)."""
        self._asks = 0
        """How many goals the arm joints have been sent (`send_intent`)."""
        self._asked_for: dict[str, int] = {}
        """Which of those last sent each arm joint a goal, by that count (`_under_way`)."""
        self._stop_holds: dict[str, float] = {}
        """Where the stops under way have held joints, which every word of theirs names whatever
        has been asked for since (`_stop_locked`). Made anew at each hold, and emptied once the last
        of those stops has said its last word (`_under_way`)."""
        self._stops = 0
        """How many stops are under way that have a word still to say."""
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

    # ── the link ────────────────────────────────────────────────────────────────────

    def _require_link(self) -> HostLink:
        if self._link is None:
            raise TransportError("xlerobot: not connected")
        return self._link

    def _send_locked(self, wheels: dict[str, float]) -> None:
        """Write a word that is not a stop's: the wheels as it was asked for (`wheels`), and the
        arms as what Roboglot wants of them stands as it is written (`_desired`). Built before it
        waited for the lock, a verb's word that waited out a stop carried the goal the stop had held
        the arm short of, and written after the stop's last word it was the newest the host had: the
        arm went on toward that goal until the next word, after the stop's caller was told it was
        held. A stop's own word is built as it is written too (`_stop_locked`)."""
        with self._lock:
            payload = {**self._desired, **wheels}
            self._require_link().send(json.dumps(payload))

    def _stop_locked(self, began: dict[str, float]) -> None:
        """Write a stop, built here, as it is written, with the wheels at zero: what Roboglot wants
        of the arms as it stands then (`_desired`), where that is a hold (`_hold_the_arms`), a
        gripper's goal, or the goal the joint had as the stop began (`began`). A payload is built
        before it waits for the lock, and stops at once wait for it in turn: one built before the
        other stop held an arm, and written after, sent the arm on to the goal it had just been
        stopped short of.

        Built as it is written, it carried a goal a verb had set while it waited for the lock, which
        is no stop's to send for a joint: a joint so is left out, and the host keeps the goal it
        has. A gripper is never held, and is named at the goal it has as this is written: a
        hand-back opens a hand past the executor, after a stop that went on by itself, and said at
        its old goal the hand was shut again on whoever had reached in.

        A joint that a stop under way has held is named at that hold, though a goal was asked for
        it since (`_stop_holds`). A verb's goal set between a hold and the hold's word put the joint
        on its way again, and the word left it out, or named the goal again where it was the one
        the joint had as the stop began: the host kept or took the goal the stop had just held the
        joint short of.

        The loop may change the goals, what is on its way and the holds while this reads them. A
        hold notes itself among the holds and puts the goals in place whole before it takes the
        joints to be held (`_hold_the_arms`), and all are read again where the goals were put in
        place between the reads, so goals from before a hold are never read with what is on its way
        after it. A joint is taken to be on its way before its goal is set (`send_intent`), so
        neither a goal set meanwhile nor the goal a joint has just been held short of is read as a
        hold."""
        with self._lock:
            while True:
                seen = self._desired
                desired, unheld, holds = dict(seen), set(self._unheld), self._stop_holds
                if self._desired is seen:
                    break
            payload = {
                key: goal
                for key, goal in desired.items()
                if key not in unheld or goal == began.get(key)
            }
            payload.update(holds)
            payload.update(dict.fromkeys(_VEL_KEYS, 0.0))
            self._require_link().send(json.dumps(payload))

    def _recv_locked(self, timeout_ms: int) -> dict[str, Any] | None:
        """The newest observation waiting, parsed, or None for none or one that does not parse.
        Parsed here, in the worker that received it: an observation carries every camera as
        base64, and parsed on the event loop it held every other task for as long as that took."""
        with self._lock:
            raw = self._require_link().recv(timeout_ms)
            if raw is not None:
                self._arrived_at = time.monotonic()
                self._arrived += 1
        if raw is None:
            return None
        try:
            return dict(json.loads(raw))
        except (ValueError, TypeError):
            return None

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
            raise TransportError(f"xlerobot: the host did not answer in {self.timeout_s}s") from e
        except TransportError:
            raise
        except Exception as e:
            # Refusal is data, never an exception. Whatever the socket raised (the host
            # exited on its own timer, the process died, the cable went), the pilot is
            # told the link is gone rather than handed a ZMQ error through the
            # executor's catch-all, which reads like a crash in Roboglot.
            raise TransportError(
                f"xlerobot: the host at tcp://{self.host}:{self.cmd_port} stopped answering "
                f"({type(e).__name__}: {e}). It exits by itself after an hour, so if it "
                "has been running a while, restart it on the robot."
            ) from e

    async def _pump(self, timeout_ms: int = POLL_MS) -> bool:
        """Take the newest observation if one is waiting. Stamps on arrival: nothing on the
        wire carries a time, and a cached reading served as fresh is how a stopped robot looks
        like a moving one."""
        observation: dict[str, Any] | None = await self._call(self._recv_locked, timeout_ms)
        if observation is None:
            return False
        # bool is a subclass of int, so an added flag would otherwise read back as state
        floats = {
            k: float(v)
            for k, v in observation.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        key = pick_camera(observation)
        if key is not None:
            self.camera_available = True
            self.camera_key = key
            frame = observation.get(key)
            self._frame_b64 = frame if isinstance(frame, str) and frame else None
        self._state = floats
        self._rx_at = time.monotonic()
        return True

    def _stale_ms(self) -> float:
        if self._rx_at is None:
            return float("inf")
        return (time.monotonic() - self._rx_at) * 1000.0

    def _refused(self) -> str | None:
        """What to say where no observation comes because the host's are refused rather than
        missing: it sent one past `OBSERVATION_MAX_BYTES`, which the link refused unread and closed
        on (`_PyZmqLink.refused`). None while nothing was refused, and then a host that sends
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
        # the handshake is "did an observation come back": there is no hello on this wire
        deadline = time.monotonic() + self.connect_timeout_s
        while time.monotonic() < deadline:
            if await self._pump(POLL_MS):
                return
            if (refused := self._refused()) is not None:
                raise TransportError(
                    f"xlerobot: no observation from tcp://{self.host}:{self.obs_port}. {refused} "
                    f"{_SMALLER}"
                )
        raise TransportError(
            f"xlerobot: no observation from tcp://{self.host}:{self.obs_port} in "
            f"{self.connect_timeout_s:.0f}s. Is the host running on the robot? It is commented "
            "out of upstream's package by default, and it exits by itself after an hour."
        )

    async def close(self) -> None:
        self.close_note = None
        if self._link is not None and self._connected:
            # never upstream's disconnect(): that disables torque and the arms drop
            await self.stop()
            if self.stop_error:
                self.close_note = f"{CLOSE_STOP_NOTE}{self.stop_error}"
            with contextlib.suppress(Exception):
                # closing a socket that is already gone is not a failure worth propagating
                # Under the lock: a worker left behind by a timed-out `_call` may still be
                # inside a poll on this socket, and closing it underneath one is undefined.
                await self._call(self._close_locked)
        self._connected = False

    async def get_frame(self) -> Image.Image | None:
        await self._pump(0)
        if not self._frame_b64:
            return None
        try:
            data = base64.b64decode(self._frame_b64, validate=True)
            with frame_header_guard(data), Image.open(BytesIO(data), formats=["JPEG"]) as opened:
                # the header alone is read so far, and a JPEG of a few hundred bytes can claim a
                # frame of hundreds of megabytes: one past the shared bound is no frame
                check_frame_pixels(*opened.size)
                img: Image.Image = opened.convert("RGB")
        except (binascii.Error, ValueError, OSError, UnidentifiedImageError):
            # FrameTooLarge is a ValueError, and the guard makes Pillow's own refusal one
            return None
        if self.swap_colour:
            # the host encodes an RGB array with a call that assumes BGR, so the stored order
            # is swapped and swapping back is what recovers it (upstream_api.CAMERA_COLOR_ORDER)
            b, g, r = img.split()
            img = Image.merge("RGB", (r, g, b))
        return img

    async def get_state(self) -> RobotState:
        await self._pump(0)
        joints = {j: self._state[f"{j}.pos"] for j in JOINTS if f"{j}.pos" in self._state}
        wz_deg = self._state.get("theta.vel", 0.0)
        # there only while the host's observations are refused, for `link_fresh` to say so
        refused = {"observations_refused": why} if (why := self._refused()) is not None else {}
        return RobotState(
            t=time.monotonic(),
            policy="idle",
            posture="unknown",
            fallen=False,
            # no data link to the power station: this is unknowable, not merely unknown
            battery_percent=None,
            # no odometry anywhere in the observation: velocities only, never a pose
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
                    "wz": math.radians(wz_deg),
                },
                "variant": self.variant,
                "camera_key": self.camera_key,
                "stale_ms": round(self._stale_ms(), 1),
                "stale_limit_ms": self.stale_limit_ms,
                "host": f"tcp://{self.host}:{self.cmd_port}",
                **refused,
            },
        )

    async def send_intent(self, intent: Intent) -> Ack:
        if not self._connected:
            return Ack(accepted=False, reason="xlerobot: not connected")
        p = intent.params
        match intent.kind:
            case "move":
                vy = float(p.get("vy", 0.0))
                if self.variant != "omni3" and vy:
                    return Ack(
                        accepted=False,
                        reason=f"this robot's {self.variant} base cannot strafe; vy is ignored "
                        "by the robot, so Roboglot refuses rather than promising the move",
                    )
                self._desired["x.vel"] = float(p.get("vx", 0.0))
                self._desired["y.vel"] = vy
                # Roboglot speaks rad/s, the wire is deg/s (upstream_api.THETA_VEL_IS_DEGPS)
                self._desired["theta.vel"] = math.degrees(float(p.get("wz", 0.0)))
            case "stop":
                with self._under_way():
                    return await self._stop_intent(dict(self._desired))
            case "joint":
                goals = {str(k): float(v) for k, v in dict(p.get("positions", {})).items()}
                unknown = sorted(set(goals) - set(JOINTS))
                if unknown:
                    return Ack(accepted=False, reason=f"unknown joints {unknown}")
                # on its way before it has the goal, so a stop's thread never reads it as held
                going = [f"{k}.pos" for k in goals if not k.endswith("gripper")]
                self._asks += 1
                self._unheld.update(going)
                self._asked_for.update(dict.fromkeys(going, self._asks))
                self._desired.update({f"{k}.pos": v for k, v in goals.items()})
                self._halt_base()  # upstream writes the wheels on every action
            case "gripper":
                open_ = bool(p.get("open", True))
                sides = list(ARMS) if p.get("side") == "both" else [str(p.get("side", "right"))]
                for side in sides:
                    if side not in ARMS:
                        return Ack(accepted=False, reason=f"no {side!r} arm on this robot")
                # the verb supplies goals; a bare Intent.gripper(open=...) does not, and a
                # gripper that moved nothing while reporting `holding` would be a lie, so the
                # goal is derived here rather than trusted from the caller
                goals = {str(k): float(v) for k, v in dict(p.get("positions", {})).items()}
                if not goals:
                    goals = {
                        f"{side}_arm_gripper": GRIPPER_OPEN if open_ else GRIPPER_CLOSED
                        for side in sides
                    }
                self._desired.update({f"{k}.pos": v for k, v in goals.items()})
                for side in sides:
                    self.holding[side] = not open_  # commanded, never sensed
                self._halt_base()
            case "enable":
                if not p.get("on", True):
                    return Ack(accepted=False, reason="Roboglot never limps a robot")
                return Ack()
            case _:
                return Ack(accepted=False, reason=f"an XLeRobot cannot {intent.kind}")
        try:
            # the wheels as this leaves them, and the arms as they stand when it is written
            await self._call(self._send_locked, {key: self._desired[key] for key in _VEL_KEYS})
        except TransportError as e:
            return Ack(accepted=False, reason=str(e))
        return Ack()

    async def _stop_intent(self, began: dict[str, float]) -> Ack:
        """A `stop` intent: the wheels at once, then the arms where they stand (`_stopping`), and
        that said once more, `began` being what Roboglot wanted as it began (`_stop_locked`)."""
        await self._stopping(began)
        try:
            await self._send_stop(began)
        except TransportError as e:
            return Ack(accepted=False, reason=str(e))
        return Ack()

    @contextlib.contextmanager
    def _under_way(self) -> Iterator[Callable[[], None]]:
        """A stop under way, for as long as this lasts. The holds of the stops under way are said by
        each of their words until the last of them has said its last word (`_stop_holds`), which a
        stop tells by calling what this gives it. After that a stop only waits to hear of its host
        (`_quiet_ms`). Kept through that wait too, its hold would be named by a stop that comes
        meanwhile, and send an arm back from the goal a verb has sent it on to. As each ends it says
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
        holds: list[dict[str, float]] = []

        def all_said() -> None:
            if not holds:
                self._stops -= 1
                holds.append(self._stop_holds)
                if not self._stops:
                    self._stop_holds = {}

        try:
            yield all_said
        finally:
            all_said()
            self.stop_left_going = tuple(sorted(k.removesuffix(".pos") for k in self._unheld))
            asked, unread = self._asked_for, self._unread_in
            sent = [
                key
                for key in self._unheld
                if asked.get(key, 0) > asks and (key in holds[0] or unread.get(key, 0) <= tried)
            ]
            self.stop_sent_meanwhile = tuple(sorted(k.removesuffix(".pos") for k in sent))

    def _halt_base(self) -> None:
        for key in _VEL_KEYS:
            self._desired[key] = 0.0

    async def _send_stop(self, began: dict[str, float]) -> None:
        """Every word of a stop goes out this way, built as it is written (`_stop_locked`), `began`
        being what Roboglot wanted as the stop began."""
        await self._call(self._stop_locked, began)

    async def _stopping(self, began: dict[str, float]) -> None:
        """Stop zeroes the wheels and holds the arm where it stands, `began` being what Roboglot
        wanted as the stop began (`_stop_locked`).

        A stop that left the goals alone was a stop only for the wheels: an arm on its way
        somewhere got there, with a person's hand in the way or not, as upstream's `stop_base`
        lets it. So each joint with a goal no stop has held since is sent where it reads, as
        the SO-101's stop does (`_hold_the_arms`). A reading takes up to a cycle of the host's to
        come, so the wheels do not wait on it. Roboglot never sends the disconnect that would
        disable torque and drop whatever is held."""
        self._halt_base()
        fresh = False
        if self._unheld:
            with contextlib.suppress(Exception):
                await self._send_stop(began)
            fresh = await self._reading_from_now_on()
        self._hold_the_arms(fresh)

    async def _reading_from_now_on(self) -> bool:
        """Whether a reading taken after this began has come in. The socket keeps the newest
        message however long it has sat there, and nothing on the wire says how old it is, so
        what is waiting is thrown away and `HOLD_READ_MESSAGES` more are waited for. A heartbeat
        that takes one first leaves the next, a cycle later. Its own clock rather than
        `asyncio.timeout`, whose one cancel a call under it can take and answer, and then
        nothing ended this on a host that had gone quiet."""
        end = time.monotonic() + HOLD_READ_S
        got = 0
        with contextlib.suppress(Exception):
            await self._call(self._recv_locked, 0)
            while got < HOLD_READ_MESSAGES and time.monotonic() < end:
                got += 1 if await self._pump(HOLD_READ_POLL_MS) else 0
        return got >= HOLD_READ_MESSAGES

    def _hold_the_arms(self, fresh: bool) -> None:
        """The reading becomes the goal, under three rules, each of which is about a stop that
        would otherwise move an arm.

        Only a reading taken after the stop began is used (`fresh`), since a goal built from an
        older one is a move of its own: a fake host caught a stop built from an observation that
        had not caught up, which sent the arm back to zero (ADR-0026), and one that had sat unread
        while the host stalled sent an arm back as far as it had travelled in the stall. Failing
        that, the joint goes on to the goal it was sent, the transport says so, and the next stop
        tries again. Each try is counted, and the joints it finds on their way with no reading to
        hold them from are noted by it (`_unread_in`): a stop that leaves one going says it had no
        reading to hold it from, though a goal came for it while the stop went on, unless a stop
        under way had held it (`_under_way`).

        A joint is held once for each goal it is sent. A servo under load reads below its goal,
        so sending it its reading lets it sink by that much, and every failed verb ends in a
        stop: held every time, an arm carrying something would walk down a stop at a time.

        A gripper is never held: sending it what it reads would open a hand that is squeezing
        something against its goal. The goal it has stands, as on the SO-101, and the head has
        no goal here unless a verb sent it one.

        The goals are made anew and put in place whole. A stop's thread copies them as it writes
        (`_stop_locked`), and one written a joint at a time could be copied halfway, one joint held
        and the next still on its way. A hold is one of the holds every word of the stops under way
        names (`_stop_holds`), noted there first."""
        self._holds_tried += 1
        if fresh:
            held = {key: self._state[key] for key in self._unheld & set(self._state)}
            self._stop_holds = {**self._stop_holds, **held}
            self._desired = {**self._desired, **held}
            self._unheld -= set(self._state)
        self._unread_in.update(dict.fromkeys(self._unheld, self._holds_tried))
        self.stop_left_going = tuple(sorted(k.removesuffix(".pos") for k in self._unheld))

    async def subscribe(self, topic: str) -> AsyncIterator[dict[str, Any]]:  # type: ignore[override]
        while self._connected:
            await self.sleep(0.5)
            yield {"topic": topic, **(await self.get_state()).model_dump()}

    async def heartbeat(self) -> None:
        await self._pump(POLL_MS)
        stale = self._stale_ms()
        if stale > self.stale_limit_ms:
            said = (
                f"xlerobot: no observation for {stale:.0f} ms (limit {self.stale_limit_ms:.0f}). "
            )
            if (refused := self._refused()) is not None:
                raise HeartbeatError(f"{said}{refused} {_SMALLER} {self._watchdog()}")
            raise HeartbeatError(
                f"{said}The host has stopped answering; it exits by itself an hour after it was "
                f"started. {self._watchdog()}"
            )

    def _watchdog(self) -> str:
        """What the host's own watchdog does, and only that: it runs inside the host's one loop
        (`up.WATCHDOG_ACTION`), so a host stuck in a cycle runs none, and nothing on this wire
        says which a silent host is."""
        return (
            f"Its own watchdog stops the base once it has read no command for "
            f"{self.stale_limit_ms:.0f} ms, if its loop still runs."
        )

    async def stop(self) -> None:
        """Safe to call many times, from anywhere, at any time - including when the link is
        already gone, which is exactly when the executor calls it. Never raises: a stop that
        could not be sent, or that went to a host which has published nothing within its own
        watchdog window, says so in `stop_error`.

        A PUSH socket takes a send whether anything reads it or not, and ZMQ says nothing of a
        peer that has gone. What can be known is whether the host still publishes, so the stop
        waits for an observation that comes in after it went out, which sends nothing and takes a
        cycle of the host's at most, and a host that has sent none for its whole window has stopped
        reading too (`_quiet_ms`).

        It says so as it ends, in the step it returns in: `stop_error` and `stop_unconfirmed` are
        what the last stop to end found, set together then, so the caller of each stop reads its
        own, however many overlap. Set as each went, a stop that began while another read cleared
        the other's flag, which then read as a stop that did not go out, and a stop that ended well
        left the other's failure standing in them. So is `stop_left_going`, which joints may go on
        (`_under_way`)."""
        began = dict(self._desired)
        with self._under_way() as all_said:
            word = await self._stopped(began, all_said)
        self.stop_error, self.stop_unconfirmed = word

    async def _stopped(
        self, began: dict[str, float], all_said: Callable[[], None]
    ) -> tuple[str | None, bool]:
        """`stop`, and what it says of itself, its `stop_error` and its `stop_unconfirmed`,
        `began` being what Roboglot wanted as it began (`_stop_locked`), and `all_said` what it
        calls once its last word is out (`_under_way`)."""
        await self._stopping(began)
        if self._link is None:
            return None, False
        try:
            await self._send_stop(began)
        except Exception as e:
            # Deliberately broad. A dead socket raises its own library's error, not ours.
            # Raising here would turn a stop into a failed verb and hide that the stop failed
            return f"the stop could not be sent ({e}). {self._watchdog()}", False
        # from here on it went out, and what is not known is only whether the host read it
        all_said()
        try:
            quiet = await self._quiet_ms()
        except Exception as e:  # as broad: what a host sends can raise anything as it is read
            return (
                f"the stop was sent and no observation could be read after it ({e}), so it is not "
                f"known to have reached the host. {self._watchdog()}"
            ), True
        if quiet is None:
            return None, False  # a host still publishing: nothing to say
        heard = "since it connected" if quiet == math.inf else f"for {quiet:.0f} ms"
        why = "" if (refused := self._refused()) is None else f"{refused} "
        return (
            f"no observation has come from the host {heard}, past its "
            f"{self.stale_limit_ms:.0f} ms watchdog window, so this stop is not known to have "
            f"reached it. {why}{self._watchdog()}"
        ), True

    async def _quiet_ms(self) -> float | None:
        """None as soon as an observation has come in after this began, or, once the host has sent
        none for its whole watchdog window, how long that has been: `inf` where none ever came.

        One that is waiting as this begins is taken, and says nothing of the host now. The socket
        keeps the newest however long it has sat there, and a host that hangs leaves its last one
        there as a rule. Read as new, it told a stop that the host was publishing, and `stop` said
        `stopped (velocity zeroed)` over wheels that went on turning. One still on its way as the
        host hung comes in after this began all the same, and nothing on the wire says when it was
        sent. That takes as long as a message travels, or as what a full link has queued.

        How long is counted from when the newest was read (`_arrived_at`). The window is looked at
        before the socket is, so what came in while a busy machine kept this waiting is read before
        the host is called quiet. A host already quiet for that long is not waited for again."""
        await self._pump(0)
        before = self._arrived
        while True:
            newest = self._arrived_at
            over = (time.monotonic() - newest) * 1000.0 > self.stale_limit_ms
            await self._pump(0 if over else HOLD_READ_POLL_MS)
            if self._arrived != before:
                return None
            if over:
                return (time.monotonic() - newest) * 1000.0

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


__all__ = [
    "CMD_PORT",
    "OBS_PORT",
    "STALE_LIMIT_MS",
    "HostLink",
    "XLerobotZmq",
    "pick_camera",
    "split_address",
]
