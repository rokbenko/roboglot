"""A fake robotd over TCP loopback, and a stand-in body of its family with a shim that is a robotd
with less.

`FakeRobotd` answers as a robotd at the pin does (`upstream_api.RELEASE`): its hello and its
subscribe answer, a state frame of that release's shape every tick, reporting the twist it was
last asked for, and params decoded the way robotd decodes them, where a member it does not know
is refused by name. Switches make it a robotd of another release: another API version, calls it
does not have, a `robot.move` it does not take, no pick-up detector, no `frames`. Others put one
of robotd's own drivers on the duck, as its control loop does at the pin: laser tracking,
autonomous soccer and the follower, which share the legs and the head with the clients, and the
duck's own brain, which is a client.

The Microduck is the only robot of its family Roboglot ships, and the family's code is written
for any body that answers robotd's calls. `STAND_IN` is such a body, which only the tests build:
one with less, with no gaze, no pose, no mediad and no map, its skill verbs gated on what its
robot lists, and words of its own. It keeps the generic code covered for a body that is not the
Microduck. `FakeShim` is its fake, the robotd above with what the stand-in's shim does not answer
taken away, and `StandInAdapter` drives it.

`tests/test_jsonrpc.py` and `tests/test_microduck_body.py` drive Roboglot against these, and what
they prove is Roboglot's framing, handshake, deadman feeding and error handling against what
upstream's source says, not that a real duck agrees.

A test about times runs on a clock that skips to whatever is due next (`in_no_time`), where the
fake is reached over a link held in memory, as slow as the test says.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import itertools
import json
import math
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import pytest

from roboglot.adapters.manifest import Datasheet
from roboglot_microduck import MicroduckAdapter
from roboglot_microduck import upstream_api as up
from roboglot_microduck.body import (
    GO_TO_TEXT,
    KICK_SKILLS,
    MICRODUCK,
    MOVE_TEXT,
    SEARCH_SCAN_TEXT,
    SIT_TOGGLE,
    Body,
    OwnDriver,
    Words,
)
from roboglot_microduck.transports import jsonrpc_unix
from roboglot_microduck.transports.jsonrpc_unix import JsonRpcUnixTransport
from tests.support import SkippingLoop

#: The skills a stock robot answers `robot.subscribe` with.
STOCK_SKILLS = ["roulade", "kick_left", "kick_right"]
#: What else a stock robot at the pin answers `robot.subscribe` with: the walk it loads
#: (`up.VELSTAND`) and no standing network, then the sit-stand and ground-pick files that
#: robotd-params names for the walk mode.
STOCK_POLICIES = {
    "walk": up.VELSTAND.name,
    "sitstand": "alpha_sitstand.onnx",
    "ground_pick": "alpha_ground_pick.onnx",
}
#: The order `robot.state.joints` is indexed in, `JOINT_NAMES` in duck-ipc-proto.
JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
#: `HeadParams` and `LookResult.head`, in the order `robot.state.head` carries them.
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
#: Each call Roboglot makes that takes params, with every member its params type declares at the
#: pin and the ones that have no default. Every one of those types denies unknown fields, so a
#: member robotd does not know is INVALID_PARAMS naming it (the doc above `API_VERSION` in
#: lib.rs says why).
PARAMS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "hello": (frozenset({"api_version", "client"}), frozenset({"api_version"})),
    "robot.move": (frozenset({"vx", "vy", "vyaw"}), frozenset()),
    "robot.head": (frozenset({*HEAD, "alpha"}), frozenset()),
    "robot.look": (frozenset({"x", "y", "z", "neck_pitch"}), frozenset()),
    "robot.enable": (frozenset({"on", "toggle"}), frozenset({"on"})),
    "robot.do": (frozenset({"skill"}), frozenset({"skill"})),
    "robot.pose": (frozenset({"z", "roll", "pitch", "active"}), frozenset()),
    "robot.sound": (frozenset({"tag", "hold"}), frozenset({"tag"})),
    "robot.subscribe": (frozenset({"hz"}), frozenset()),
}
#: The members of those that came with API 60, which a robotd before it refuses by name ("A v59
#: `robotd` refuses", lib.rs): who the client is, and a head target's own smoothing rate.
SINCE_60 = {"hello": "client", "robot.head": "alpha"}
#: The calls Roboglot makes that take no params, which robotd answers whatever arrives with them.
NO_PARAMS = frozenset({"robot.stop", "robot.health"})


CURRENT_API = int(up.API_VERSION.name)
FLOOR = int(up.API_FLOOR.name)
NO_VERSION = object()
"""A hello answer with no `api_version` at all, for `FakeRobotd(api_version=...)`."""
NO_HEAD = object()
"""A `robot.look` answer with no `head` at all, for `FakeRobotd.look_head`."""
#: A robot on its feet, and one on the floor, each as a `safety` block every frame carries.
UPRIGHT = {"fallen": False, "picked_up": False, "limp": False}
DOWN_ON_THE_FLOOR = {"fallen": True, "picked_up": False, "limp": False}


Quat = tuple[float, float, float, float]
"""A rotation as a scalar-first quaternion, `[w, x, y, z]`, the way robotd's own
`RobotState.frames` has it."""

#: `frames.camera` looking straight ahead. The camera frame is OpenCV's (+x right, +y down, +z
#: along the optical axis) and the pose is in the trunk frame (x forward, y left, z up), so the
#: optical axis is the trunk's +x, the camera's +x is the trunk's -y and its +y the trunk's -z.
AHEAD: Quat = (0.5, -0.5, 0.5, -0.5)


def _turned(axis: tuple[float, float, float], angle: float) -> Quat:
    """A turn of `angle` radians about the unit `axis`, right-handed."""
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s)


def _then(a: Quat, b: Quat) -> Quat:
    """`b`, then `a`: the Hamilton product `a * b`."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def camera_pose(yaw: float, pitch: float = 0.0) -> dict[str, list[float]]:
    """`frames.camera` for a camera turned `yaw` radians to the left of straight ahead and tilted
    `pitch` radians up: `AHEAD`, tilted up about the trunk's +y, which takes a negative angle,
    then turned about the trunk's +z. Built from the turns rather than from the angles Roboglot
    reads back, so that reading them back is something the test checks."""
    quat = _then(_turned((0.0, 0.0, 1.0), yaw), _then(_turned((0.0, 1.0, 0.0), -pitch), AHEAD))
    return {"pos": [0.05, 0.0, 0.1], "quat": list(quat)}


class Chase(NamedTuple):
    """What laser tracking, autonomous soccer or the follower asks robotd's loop for on every tick:
    a head to look at its dot, its ball or its duck with, and a twist to walk there, each None
    while it asks for none, as both are of laser tracking with no dot in sight."""

    head: list[float] | None = None
    twist: list[float] | None = None


class _Way:
    """One way of a link held in memory, and what a stream writer is to whoever writes into it, as
    far as the transport and the fake ask anything of one.

    Each piece reaches the far reader `delay` seconds after it was written, in the order written,
    and nothing is lost, as over an ssh tunnel to a duck. The delay is read as each piece is passed
    on, so a test can connect over a quick link and slow it afterwards, and nothing overtakes
    anything when it does."""

    def __init__(self, far: asyncio.StreamReader, fake: FakeRobotd) -> None:
        self.far, self.fake = far, fake
        self._written: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()
        self._closed = False
        self._carrying = asyncio.create_task(self._carry())

    async def _carry(self) -> None:
        clock = asyncio.get_running_loop()
        while True:
            at, piece = await self._written.get()
            if (wait := at + self.fake.delay - clock.time()) > 0:
                await asyncio.sleep(wait)
            if not piece:
                self.far.feed_eof()
                return
            self.far.feed_data(piece)

    @property
    def transport(self) -> _Way:
        return self

    def write(self, data: bytes) -> None:
        if not self._closed:
            self._written.put_nowait((asyncio.get_running_loop().time(), data))

    async def drain(self) -> None:
        if self._closed:
            raise ConnectionResetError("the link is closed")
        await asyncio.sleep(0)

    def is_closing(self) -> bool:
        return self._closed

    def close(self) -> None:
        self.write(b"")
        self._closed = True

    async def wait_closed(self) -> None:
        return

    def abort(self) -> None:
        self._closed = True
        self._carrying.cancel()
        self.far.feed_eof()


_IN_MEMORY: dict[int, FakeRobotd] = {}
"""The fakes started on a clock that skips ahead, by the port each is reached on (`in_no_time`)."""
_PORTS = itertools.count(1)


async def _dial(
    host: str, port: int, *, limit: int = 2**16
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """`asyncio.open_connection` to a fake started on a clock that skips ahead."""
    fake = _IN_MEMORY.get(port)
    if fake is None:
        raise ConnectionRefusedError(f"nothing is started on {host}:{port}")
    here, there = asyncio.StreamReader(limit=limit), asyncio.StreamReader()
    to_fake: Any = _Way(there, fake)
    from_fake: Any = _Way(here, fake)
    fake.served.append(asyncio.create_task(fake._handle(there, from_fake)))
    return here, to_fake


def in_no_time(test: Callable[..., Coroutine[Any, Any, None]]) -> Callable[..., None]:
    """An async test run on a clock that skips to whatever is due next (`SkippingLoop`), which the
    transport and the fake both read the time on, and over a link held in memory. A minute of
    walking takes no time, nothing in it depends on how fast the machine is, and it ends the same
    every time.

    Such a test starts its own fakes, since an async fixture runs on pytest's loop and not on this
    one. Nothing in it may open a socket or wait for a thread (`SkippingLoop`)."""

    @functools.wraps(test)
    def run(**given: Any) -> None:
        with (
            pytest.MonkeyPatch.context() as patch,
            asyncio.Runner(loop_factory=SkippingLoop) as runner,
        ):
            loop = runner.get_loop()
            clock = SimpleNamespace(
                monotonic=loop.time, monotonic_ns=lambda: round(loop.time() * 1e9)
            )
            patch.setattr(jsonrpc_unix, "time", clock)
            patch.setattr(sys.modules[__name__], "time", clock)
            patch.setattr(asyncio, "open_connection", _dial)
            runner.run(test(**given))

    return run


class FakeRobotd:
    def __init__(
        self,
        *,
        api_version: object = CURRENT_API,
        healthy: bool = True,
        fallen: bool = False,
        policy: str | None = "walk",
        limp: bool = False,
        picked_up: bool | None = False,
        skills: list[str] | None = STOCK_SKILLS,
        lists_skills: bool = True,
        missing: frozenset[str] = frozenset(),
        drop_moves: bool = False,
        reports_frames: bool = True,
    ) -> None:
        self.api_version = api_version
        """What `hello` answers in `api_version`, NO_VERSION to leave it out."""
        self.daemon_version: Any = up.RELEASE.removeprefix("daemon-v")
        """What `hello` answers in `daemon_version`: the release Roboglot read, as robotd names
        it, by default."""
        self.revision: Any = up.PIN[:7]
        """What `hello` answers in `revision`: the commit Roboglot read, by default."""
        self.healthy = healthy
        # The duck as the next state frame will describe it. Each frame is built from these when
        # it is sent, so a test can pick the duck up, lay it down or start a skill mid-verb.
        self.fallen = fallen
        self.policy = policy
        self.limp = limp
        self.picked_up = picked_up
        """None leaves `safety.picked_up` out, as a robotd from before the pick-up detector,
        daemon-v0.15.2, does. One at the pin writes it on every frame, held or not."""
        self.skills = skills
        """What `robot.subscribe` answers in `skills`; None leaves the key out, as a robotd whose
        skills are not config yet does."""
        self.lists_skills = lists_skills
        """False leaves `skills` out of the `robot.subscribe` answer altogether, whatever the
        list holds, as a shim that does not list them does."""
        self.policies: dict[str, str] = dict(STOCK_POLICIES)
        """What `robot.subscribe` answers beside `accepted` and `skills`: the policy files a
        stock robot names, and nothing on a shim."""
        self.missing = missing
        """Calls this robotd answers METHOD_NOT_FOUND, as one from before they existed would."""
        self.params = dict(PARAMS)
        """The members each call's params take, this robotd's own copy, so a test can give one
        call the shape a newer robotd might. One before API 60 has none of `SINCE_60`'s."""
        if isinstance(api_version, int) and api_version < 60:
            for method, member in SINCE_60.items():
                known, required = self.params[method]
                self.params[method] = (known - {member}, required)
        self.drop_moves = drop_moves
        """Take no `robot.move` at all, as a robotd that cannot parse one does: it says nothing
        back, and `move.requested` goes on reporting what it was asked for before."""
        self.reports_frames = reports_frames
        """False leaves `frames` out of the state, as a robotd from before API 24 does."""
        self.reports_odom = True
        """False leaves `odom` out of the state, as a robotd from before the estimator does."""
        self.odom: dict[str, Any] = {"position": [0.0, 0.0, 0.0], "yaw": 0.0}
        """What every state frame reports as `odom`: where contact odometry puts the duck."""
        self.extra_state: dict[str, Any] = {}
        """Members added to every state frame, to make one as long as a test needs."""
        self.drop_state: set[str] = set()
        """Members left out of every state frame, as a robot that does not report one would."""
        self.safety_block: dict[str, Any] | None = None
        """Every frame's `safety` block exactly as given, in place of the one built from the
        attributes, for a robot that writes something other than true or false there, or no
        key at all."""
        self.gravity: list[float] | None = None
        """Every frame's `safety.gravity`, the world's down in the trunk frame, or None for the one
        `fallen` goes with: straight down the trunk of a duck on its feet, and across it of one on
        its side. robotd takes its verdict from it, so the two never disagree
        (`up.FALLEN_IS_A_REPORT`), but a duck can lie on its front and not be `fallen`."""
        self.rocking: Iterator[list[float]] | None = None
        """Where the frames' gravity comes from instead, one a frame, for a duck rocking as its
        policy works it upright; None while it is as `gravity` says."""
        self.autonomous = False
        """Whether the duck is switched to driving itself (`up.STATE_AUTONOMOUS`), which every
        frame says while it is, and none while it is not. What `autod` then sends is another
        client's, and a test writes it into the slots (`autod`)."""
        self.laser: Chase | None = None
        """What laser tracking asks for while it is on (`up.STATE_LASER`), or None while it is off,
        when no frame carries its block."""
        self.soccer: Chase | None = None
        """What autonomous soccer asks for while the robot plays by itself (`up.STATE_SOCCER`), or
        None while it does not."""
        self.soccer_by_hand = False
        """Soccer mode with nothing but the pad playing, whose block says only that it is on."""
        self.follow: Chase | None = None
        """What the follower asks for while it is on (`up.STATE_FOLLOW`), or None while it is off,
        when no frame carries its block."""
        self.stand_after_s: float | None = None
        """Stand a fallen robot up this long after `robot.enable` arrives, as its own software
        getting it up would, or never."""
        self.enabled_at: float | None = None
        """When the newest `robot.enable` arrived, which `stand_after_s` counts from."""
        self.frames_sent = 0
        self.battery: Any = {"volts": 7.4, "percent": 66.0}
        """What `robot.health` answers in `battery`."""
        self.unhealthy_reason = "control loop at 43.9 Hz"
        """What `robot.health` answers in `reason`, on a robot that is not healthy."""
        self.clock: Callable[[], float] = time.monotonic
        """The clock the twist and the head grow old on, which a test that moves time hands in."""
        self.twist = [0.0, 0.0, 0.0]
        """The twist robotd was last asked for, `[vx, vy, vyaw]`, which every state frame reports
        as `move.requested` (`up.MOVE_ECHO`), unless one of robotd's own drivers has the legs. A
        stop zeroes it; the deadman does not."""
        self.moved_at: float | None = None
        """When the newest `robot.move` was read, which robotd's deadman ages."""
        self.source: str | None = None
        """The name the client gave itself in `hello` whose `robot.move` is in the slot, which the
        frames report as `move.source`, or None for one that gave none, as Roboglot gives none."""
        self.emotion: str | None = None
        """The emotion robotd is playing, or None. While one plays every frame reports a zero
        twist in place of `twist`, which is kept as it was asked for, and nothing else in the
        frame says so, as robotd puts the emotion's zero in place of what its clients asked for
        on every tick of it (`up.MOVE_ECHO`)."""
        self.head = [0.0, 0.0, 0.0, 0.0]
        """The head slot, `[neck_pitch, head_pitch, head_yaw, head_roll]`: what the last
        `robot.look` or `robot.head` asked for, from anyone."""
        self.headed_at: float | None = None
        """When that was, which robotd's own drivers go by (`up.CLIENT_HEAD`)."""
        self.head_alpha = 1.0
        """How far each state frame's `head` moves toward the slot, the smoothing robotd applies
        every control tick. 1 reports the slot as it is."""
        self.shown = [0.0, 0.0, 0.0, 0.0]
        """The `head` the last state frame reported, which the joints and the camera follow."""
        self.steering: list[float] | None = None
        """Another client's head, written over the slot before every frame, the way a gamepad
        posing the head sends one at least ten times a second; None while nobody else does."""
        self.glance: list[float] = []
        """Yaw to add to the `head` the next frames report, one a frame, the way robotd adds an
        idle glance to the head slot while it fades one out."""
        self.look_head: Any = None
        """What `robot.look` answers in `head` instead of the head it turned to, when set, and
        NO_HEAD to leave `head` out."""
        self.looked_at: list[int] = []
        """How many notifications had arrived when each `robot.look` did."""
        self.arrived: list[tuple[float, str]] = []
        """When each call arrived, on this machine's monotonic clock, and which it was."""
        self.recover_on_enable = False
        """Stand a fallen duck up when `robot.enable` arrives, as the policy taking over would."""
        self.on_enable: dict[str, Any] = {}
        """What the duck is, attribute by attribute, in the frames after `robot.enable` arrives,
        as what robotd did meanwhile would leave it: a fall it caught, or a duck it handed back."""
        self.sits = False
        """Whether `sit_toggle` seats a duck on its feet and gets a seated one up, as a robot's
        does. A seated one's label is `sit` and its legs follow no twist, whoever asks
        (robotd/src/control.rs:740-761 at the pin). Most tests are about the call, and a duck that
        stays on its feet."""
        self.imu: dict[str, Any] | None = None
        """What `robot.health` answers in `imu`, which says whether the orientation filter has
        settled (`ready`), or None for a robotd that does not say."""
        self.notifications: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.rejected: list[tuple[str, str]] = []
        """Every call robotd would have refused, with why. A notification gets no answer, so this
        is the only place a refused `robot.move` shows up at all."""
        self.link = asyncio.Event()
        self.link.set()
        """Cleared, the link holds Roboglot's lines back, as one lost segment on an ssh tunnel does
        until it is sent again: the fake reads nothing more, while its state stream goes on, and
        once it is set again takes every line it was sent, in the order sent."""
        self.delay = 0.0
        """How long a piece takes to cross the link, each way, in seconds, on a clock that skips
        ahead, which alone can keep to it (`in_no_time`)."""
        self.served: list[asyncio.Task[None]] = []
        """The connections of a fake started on such a clock, each served by a task."""
        self.junk: list[str] = []
        """Lines written, in order, just before the next answer, each once."""
        self.answers: dict[str, Any] = {}
        """What a call is answered with instead of what robotd answers it with, by method, for
        an answer whose shape moved."""
        self.unanswered: set[str] = set()
        """Calls the fake carries out and then never answers, by method, as a robotd whose
        answer a link lost after it had read the call would look from Roboglot's end."""
        self.writers: list[asyncio.StreamWriter] = []
        self.server: asyncio.AbstractServer | None = None
        self.port = 0
        self._arrived = asyncio.Event()
        self._stream: asyncio.Task[None] | None = None
        self._streams: list[asyncio.Task[None]] = []
        self._t0 = time.monotonic()

    async def start(self) -> None:
        if isinstance(asyncio.get_running_loop(), SkippingLoop):
            self.port = next(_PORTS)
            _IN_MEMORY[self.port] = self
            return
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        for stream in (*self._streams, *self.served):
            stream.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stream
        self._stream = None
        if _IN_MEMORY.pop(self.port, None) is self:
            self.hang_up()
            return
        assert self.server is not None
        # From Python 3.12.1 `wait_closed` also waits for every connection the server took to
        # close, and a test that fails before it closes its transport leaves Roboglot's open, so
        # teardown waited until CI's job limit cancelled it, and the failure was never printed.
        # Hanging up first is what a robotd that exits does, and the bound is the backstop for a
        # connection that does not close when told.
        self.hang_up()
        self.server.close()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.server.wait_closed(), 2.0)

    def hang_up(self) -> None:
        """Close every connection from this end, as a robotd that exits does."""
        for writer in self.writers:
            writer.close()

    @property
    def address(self) -> str:
        return f"tcp://127.0.0.1:{self.port}"

    def methods(self) -> list[str]:
        """The name of every call that reached this fake, oldest first."""
        return [method for _at, method in self.arrived]

    async def wait_notifications(self, n: int, wait_s: float = 2.0) -> list[dict[str, Any]]:
        """Notifications have no reply, so the test must wait for the server to read them."""
        async with asyncio.timeout(wait_s):
            while len(self.notifications) < n:
                self._arrived.clear()
                await self._arrived.wait()
        return self.notifications

    def frame(self) -> dict[str, Any]:
        """The `robot.state` notification for this tick, from the attributes as they are now."""
        if (
            self.stand_after_s is not None
            and self.enabled_at is not None
            and time.monotonic() - self.enabled_at >= self.stand_after_s
        ):
            self.fallen, self.policy, self.enabled_at = False, "stand", None
        down = [1.0, 0.0, 0.0] if self.fallen else [0.0, 0.0, -1.0]
        gravity = self.gravity if self.rocking is None else next(self.rocking)
        safety: dict[str, Any] = {
            "fallen": self.fallen,
            "limp": self.limp,
            "gravity": down if gravity is None else list(gravity),
            "gain": 200,
        }
        if self.picked_up is not None:
            safety["picked_up"] = self.picked_up
        if self.safety_block is not None:
            safety = dict(self.safety_block)
        if self.steering is not None:
            self._head_to(self.steering)
        head, asked, drivers = self._driven()
        shown = zip(self.shown, head, strict=True)
        self.shown = [s + self.head_alpha * (h - s) for s, h in shown]
        joints = [0.0] * len(JOINTS)
        for name, angle in zip(HEAD, self.shown, strict=True):
            joints[JOINTS.index(name)] = angle
        reported = list(self.shown)
        reported[HEAD.index("head_yaw")] += self.glance.pop(0) if self.glance else 0.0
        t = time.monotonic() - self._t0
        # an emotion comes after robotd's own drivers in the loop, so it stills what they ask too
        twist = asked if self.emotion is None else [0.0, 0.0, 0.0]
        move: dict[str, Any] = {"requested": twist, "applied": self._applied(twist)}
        if self.source is not None:
            move["source"] = self.source
        params: dict[str, Any] = {
            "t": t,
            "move": move,
            "head": reported,
            "policy": self.policy,
            "safety": safety,
            "loop": {"hz": 50.0, "missed": 0},
            "joints": joints,
            "targets": joints,
            "t_ns": int(time.monotonic_ns()),
        }
        if self.reports_odom:
            params["odom"] = {"position": list(self.odom["position"]), "yaw": self.odom["yaw"]}
        if self.reports_frames:
            # the fake's own head: yaw turns the camera, and a positive head_pitch tilts it down,
            # the sign upstream's FK test pins (`up.HEAD_YAW_SIGN`)
            params["frames"] = {
                "camera": camera_pose(self.shown[2], -self.shown[1]),
                "tof": {"pos": [0.05, 0.0, 0.1], "quat": [1.0, 0.0, 0.0, 0.0]},
            }
        params |= drivers
        params |= self.extra_state
        for key in self.drop_state:
            params.pop(key, None)
        return {"jsonrpc": "2.0", "method": "robot.state", "params": params}

    def _driven(self) -> tuple[list[float], list[float], dict[str, Any]]:
        """The head and the twist robotd's loop goes by on this tick, and what its frame says of
        its own drivers, in the loop's order (robotd/src/main.rs:2914-3072 at the pin).

        Laser tracking takes each of the two unless a client is asking for it, and autonomous
        soccer and then the follower do the same after it, so neither takes what one before it
        took. A twist is a client's while it is younger than the deadman and not zero, and a head
        while it is younger than a second and not centred. The block says which of them it took,
        and leaves the other out, as robotd leaves out a false one. A driver that is off has no
        block, and neither has `autonomous` while it is off."""
        now = self.clock()
        head, twist = list(self.head), list(self.twist)
        head_age = math.inf if self.headed_at is None else now - self.headed_at
        twist_age = math.inf if self.moved_at is None else now - self.moved_at
        says: dict[str, Any] = {}
        playing = {"autonomous": True, "phase": "approaching", "kicks": 0}
        chasing = (("laser", self.laser), ("soccer", self.soccer), ("follow", self.follow))
        for name, chase in chasing:
            if chase is None:
                continue
            block: dict[str, Any] = {"camera": "looking at 15 Hz"}
            block |= playing if name == "soccer" else {}
            client_twist = twist_age < up.DEADMAN_S and any(twist)
            client_head = head_age < up.CLIENT_HEAD_S and any(abs(v) > 1e-3 for v in head)
            if chase.head is not None and not client_head:
                head, head_age, block["head"] = list(chase.head), 0.0, True
            if chase.twist is not None and not client_twist:
                twist, twist_age, block["walk"] = list(chase.twist), 0.0, True
            says[name] = block
        if self.soccer is None and self.soccer_by_hand:
            says["soccer"] = {"autonomous": False, "phase": "manual", "camera": "", "kicks": 0}
        if self.autonomous:
            says["autonomous"] = True
        return head, twist, says

    def autod(self, twist: list[float], head: list[float]) -> None:
        """One tick of the robot's own brain, which writes the twist and the head as any client
        does, under the name it gives itself in `hello` (`up.STATE_AUTONOMOUS`)."""
        self._take(
            "robot.move", dict(zip(("vx", "vy", "vyaw"), twist, strict=True)), client="autod"
        )
        self._take("robot.head", dict(zip(HEAD, head, strict=True)), client="autod")

    def _applied(self, twist: list[float]) -> list[float]:
        """What a state frame reports as `move.applied`, beside the `requested` it reports."""
        return list(twist)

    async def _publish(self, writer: asyncio.StreamWriter, hz: int) -> None:
        """Stream `robot.state` the way a real robotd does, until the connection goes away."""
        while not writer.is_closing():
            try:
                writer.write((json.dumps(self.frame()) + "\n").encode())
                await writer.drain()
            except (ConnectionError, OSError):
                return
            self.frames_sent += 1
            await asyncio.sleep(1.0 / max(1, hz))

    def _head_to(self, head: list[float]) -> None:
        """The head slot written, by a `robot.look` or a `robot.head` from anyone."""
        self.head, self.headed_at = list(head), self.clock()

    def _take(self, method: str, params: dict[str, Any], *, client: str | None = None) -> None:
        """A continuous intent robotd parsed, however it was framed (`apply_intent`), from the
        client that gave itself the name `client` in its `hello`, or gave none."""
        if method == "robot.head":
            self._head_to([float(params.get(k, 0.0)) for k in HEAD])
        elif method == "robot.move" and not self.drop_moves:
            self.twist = [float(params.get(k, 0.0)) for k in ("vx", "vy", "vyaw")]
            self.moved_at, self.source = self.clock(), client

    def refusal(self, method: str, params: Any) -> tuple[int, str] | None:
        """The error robotd answers this call with, or None when it would take it.

        In robotd's order (`Call::parse`): a method it does not have is METHOD_NOT_FOUND, then
        params are decoded, and a member the params type does not declare, one it requires and
        did not get, or a sound tag that is not one of the seven, is INVALID_PARAMS naming it, in
        serde's words."""
        if method in self.missing or method not in self.params.keys() | NO_PARAMS:
            return up.ERR_METHOD_NOT_FOUND, f"unknown method {json.dumps(method)}"
        if method in NO_PARAMS:
            return None
        known, required = self.params[method]
        if not isinstance(params, dict):
            return up.ERR_INVALID_PARAMS, f"invalid type: {json.dumps(params)}, expected a map"
        for member in params:
            if member not in known:
                expected = ", ".join(f"`{name}`" for name in sorted(known))
                return (
                    up.ERR_INVALID_PARAMS,
                    f"unknown field `{member}`, expected one of {expected}",
                )
        for member in sorted(required - params.keys()):
            return up.ERR_INVALID_PARAMS, f"missing field `{member}`"
        if method == "robot.sound" and params["tag"] not in up.SOUND_TAG_LIST:
            return up.ERR_INVALID_PARAMS, f"unknown variant `{params['tag']}`"
        return None

    def _takes_skill(self, skill: Any) -> bool:
        """Whether `robot.do` accepts this skill: every one robotd runs, listed or not, the
        two it keeps back from `skills` among them."""
        return skill in (
            "ground_pick",
            "kick_left",
            "kick_right",
            "sit_toggle",
            "roulade",
        )

    def _answer(self, writer: asyncio.StreamWriter, answer: dict[str, Any]) -> None:
        for junk in self.junk:
            writer.write((junk + "\n").encode())
        self.junk = []
        writer.write((json.dumps(answer) + "\n").encode())

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writers.append(writer)
        client: str | None = None  # what this connection called itself, which robotd remembers
        while line := await reader.readline():
            await self.link.wait()
            msg = json.loads(line)
            method, params = msg["method"], msg.get("params") or {}
            self.arrived.append((time.monotonic(), method))
            if "id" not in msg:
                self.notifications.append(msg)
                if (refused := self.refusal(method, params)) is not None:
                    # robotd drops a notification it cannot parse and says nothing back
                    self.rejected.append((method, refused[1]))
                else:
                    self._take(method, params, client=client)
                self._arrived.set()
                continue
            self.requests.append(msg)
            if method == "robot.neverAnswered":
                # A robotd that accepts a call and never replies, which is what a wedged
                # daemon looks like from here. Also feeds a junk line, to prove the pump
                # skips what it cannot parse instead of dying on it.
                writer.write(b"{not json at all\n")
                await writer.drain()
                continue
            if (refused := self.refusal(method, params)) is not None:
                self.rejected.append((method, refused[1]))
                code, message = refused
                error = {"code": code, "message": message}
                self._answer(writer, {"jsonrpc": "2.0", "id": msg["id"], "error": error})
                await writer.drain()
                continue
            result: Any
            if method == "hello":
                client = params.get("client")
                result = {"daemon_version": self.daemon_version, "revision": self.revision}
                if self.api_version is not NO_VERSION:
                    result["api_version"] = self.api_version
            elif method == "robot.health":
                result = {"healthy": self.healthy, "battery": self.battery}
                if self.imu is not None:
                    result["imu"] = dict(self.imu)
                if not self.healthy:
                    result["reason"] = self.unhealthy_reason
            elif method == "robot.stop":
                # It zeroes the twist its clients share, whoever sent it, and leaves their name
                # where it was. One of robotd's own drivers is asked nothing (`_driven`).
                self.twist, self.moved_at = [0.0, 0.0, 0.0], self.clock()
                result = {"accepted": True}
            elif method == "robot.enable":
                result = {"accepted": True, "reason": "enabled — driving"}
                if self.recover_on_enable:
                    self.fallen, self.policy = False, "stand"
                self.enabled_at = time.monotonic()
                for name, value in self.on_enable.items():
                    setattr(self, name, value)
            elif method == "robot.do":
                ok = self._takes_skill(params.get("skill"))
                result = {"accepted": ok, "reason": None if ok else "unknown skill"}
                if ok and self.sits and params.get("skill") == "sit_toggle":
                    self.policy = "walk" if self.policy == "sit" else "sit"
            elif method == "robot.look":
                # Turned toward the point, which is the fake's own head and not robotd's IK: a
                # client never has to know which way a positive head_yaw turns, upstream says.
                self.looked_at.append(len(self.notifications))
                x, y = float(params.get("x", 1.0)), float(params.get("y", 0.0))
                up_by = math.atan2(float(params.get("z", 0.0)), math.hypot(x, y))
                neck = float(params.get("neck_pitch", 0.0))
                self._head_to([neck, -up_by, math.atan2(y, x), 0.0])
                result = {"head": dict(zip(HEAD, self.head, strict=True)), "clamped": False}
                if self.look_head is NO_HEAD:
                    del result["head"]
                elif self.look_head is not None:
                    result["head"] = self.look_head
            elif method == "robot.sound":
                result = {"accepted": True}
            elif method == "robot.subscribe":
                result = {"accepted": True, **self.policies}
                if self.skills is not None and self.lists_skills:
                    result["skills"] = list(self.skills)
                # A real robotd streams until the connection ends. Sending one frame and
                # stopping made every posture assertion race the staleness window, which is
                # a flake on a loaded CI box and, worse, meant nothing ever exercised the
                # steady state, only the first 300 ms after connecting.
                self._stream = asyncio.create_task(self._publish(writer, params.get("hz") or 10))
                self._streams.append(self._stream)
            else:
                # A continuous intent sent with an id, which Roboglot never does. robotd takes it
                # the same as the notification and answers it, rather than ignoring a call for
                # its framing (`apply_intent` in robotd/src/main.rs).
                self._take(method, params, client=client)
                result = {"accepted": True}
            if method in self.unanswered:
                continue
            result = self.answers.get(method, result)
            self._answer(writer, {"jsonrpc": "2.0", "id": msg["id"], "result": result})
            await writer.drain()
        writer.close()


# ── the stand-in: a second body of the family, which only the tests build ───────────────────

STAND_IN_SKILLS: dict[str, tuple[str, ...]] = {
    "sit": (SIT_TOGGLE,),
    "stand": (SIT_TOGGLE,),
    "kick": tuple(KICK_SKILLS.values()),
}
"""Each verb that sends `robot.do` on the stand-in, and every skill it can send. A connected
stand-in offers one only when its shim's `robot.subscribe` answer lists every skill the verb
sends, so `kick` needs both legs' kicks, since either may be asked for."""

STAND_IN_LOOK_REFUSED = (
    "the stand-in's shim does not answer robot.look, so Roboglot sends it no look"
)
"""What a look is answered with on the stand-in, before anything is written."""

_NO_LOOK = "its shim does not answer robot.look, so Roboglot turns no head on it"

#: What each of robotd's labels that neither stands nor seats it means, in words that name no duck.
STAND_IN_NOT_STANDING = {
    "rise": "the sit-stand network is getting the robot up off its seat",
    "ground_pick": "the ground pick is scooping at the floor",
    "skill": "a skill whose definition could not be found is running",
    "held": "no network is driving the legs: none is enabled, a pick-up paused it, or it failed",
    "homing": "the joints are ramping to the home pose",
    "rest": "the robot is easing into its rest pose to shut down",
    "limp_fall": "the robot is riding a fall down at limp gain",
    "limp_pose": "the robot is ramping to its pose after a fall",
}


def _shim_line(shim: dict[str, Any]) -> str:
    """`API v41, build 0.1.0, revision none`: the stand-in's own row on `doctor`'s screen, so a
    body that words its health record otherwise than the Microduck's is tested to."""
    build = jsonrpc_unix.peer_words(shim.get("daemon_version") or "none named")
    revision = jsonrpc_unix.peer_words(shim.get("revision") or "none")
    return f"API v{shim.get('api_version')}, build {build}, revision {revision}"


def _claims_deadman(backend: str) -> bool:
    """A robot nobody has seen stop by itself claims no deadman in its description, and the mock,
    which is not a robot, claims what every offline backend claims."""
    return backend == "mock"


STAND_IN = Body(
    name="standin",
    vendor="roboglot-tests",
    model="standin",
    blurb="a stand-in for a small biped of the Microduck's family, which only the tests build",
    datasheet=Datasheet(
        manipulator="none",
        tethered=None,
        cannot=["carry or push anything: it has no arms", "climb or descend a step"],
        notes=[
            "The speed caps are Roboglot's own clamp on the twists it sends, not a measured "
            "hardware maximum"
        ],
    ),
    backends=("mock", "jsonrpc"),
    intents=("twist", "skill", "sound"),
    sensors=("tof", "microphone"),
    limits=MappingProxyType({"max_vx": 0.15, "max_vy": 0.1, "max_wz": 0.75}),
    # No `gaze` or `watch`, since its shim does not answer `robot.look`, and no `grab`, so that a
    # body with less is offered less.
    verbs=frozenset({"sit", "stand", "kick", "stand_up", "quack", "say"}),
    core_texts=MappingProxyType(
        {
            "move": MOVE_TEXT,
            "go_to": GO_TO_TEXT,
            "search_scan": SEARCH_SCAN_TEXT,
            # The core's wording offers `kick, grab`, and the stand-in has no `grab`.
            "approach_and": (
                "walk_to a target, then run another verb (e.g. kick), only once the camera puts "
                "the target within stop_distance."
            ),
        }
    ),
    words=Words(
        noun="the stand-in",
        it="it",
        peer="the shim",
        peer_s="the shim's",
        named_peer="the stand-in's shim",
        this_peer="this shim",
        skew_subject="the stand-in's shim",
        a_peer="a peer",
        build="build",
        limp="the stand-in's gains are dropped so it yields (safety.limp)",
        forward=(
            "forward the shim's socket with `ssh -L 9870:<socket> <robot>` and use "
            "--address tcp://127.0.0.1:9870"
        ),
        floor_advice=(
            "the stand-in's shim is asked to answer with API v{version}, the version Roboglot "
            "read at {release}"
        ),
        newer_advice="The shim is asked to answer with API v{version}.",
        older_advice="The shim is asked to answer with API v{version}.",
        no_hello="the stand-in's shim: point --address at the socket the shim listens on",
        no_subscribe=(
            " and not a shim Roboglot can drive: the stand-in's shim has to answer it, since no "
            "state arrives until it does"
        ),
        same_version="so it does not answer this call as robotd does",
        other_client="",
        zero_twist="",
        unhealthy="the stand-in's shim says it is unhealthy",
        no_stop=(
            "What stops the stand-in now is its own deadman, which zeroes velocity once "
            "robot.move stops arriving, if its shim keeps one as robotd does."
        ),
        sit_unknown=(
            "the protocol has one sit_toggle rather than a sit and a stand, so Roboglot would be "
            "guessing which way it goes."
        ),
        ask="ask it to drive",
        asked="asked the stand-in to drive",
        no_pickup=(
            "cannot stand_up: this robot does not report whether somebody is holding it (no "
            "safety.picked_up), so Roboglot will not ask it to drive legs that may be in "
            "somebody's hands. Stand it up by hand"
        ),
        fall=(
            "asked the stand-in to drive, but it is still answering a fall itself ({fall}), "
            "{waited} s on. Run stand_up again in a moment to see whether it is up"
        ),
        down=(
            "asked the stand-in to drive, and it is still down {waited} s later: nobody has said "
            "it gets up from a fall by itself, so it may need a hand"
        ),
        kick_text=(
            "Kick forward with one leg, at a ball close and roughly ahead. How close is the "
            "stand-in's own to say."
        ),
        kick_done="the kick finished; the robot reports nothing about the ball.",
        stand_up_text=(
            "Ask the robot to get up after a fall. It may not manage: the result says whether it "
            "is upright within 10 s, or that it is still answering the fall itself."
        ),
        # robotd's four, said the stand-in's way. None says what a stop does about it, and none
        # has a `past`, so none gives way to Roboglot (`OwnDriver.past`): that is the branch the
        # Microduck's own drivers never take.
        own_drivers=MappingProxyType(
            {
                "autonomous": OwnDriver(
                    what=(
                        "the stand-in's own behaviours are on, as its state says (autonomous), "
                        "so it drives itself"
                    ),
                    end="Ask whoever is with the stand-in to switch its own behaviours off",
                ),
                "soccer": OwnDriver(
                    what=(
                        "the stand-in's state says it is playing soccer by itself "
                        "(soccer.autonomous)"
                    ),
                    end="Ask whoever is with the stand-in to end the game",
                ),
                "laser": OwnDriver(
                    what=(
                        "the stand-in's state says laser tracking has it, with its legs or its "
                        "head following a dot"
                    ),
                    end=(
                        "Ask whoever is with the stand-in to take the laser away or to switch "
                        "the tracking off"
                    ),
                ),
                "follow": OwnDriver(
                    what=(
                        "the stand-in's state says its follower has it, with its legs or its "
                        "head following what it sees"
                    ),
                    end="Ask whoever is with the stand-in to switch the following off",
                ),
            }
        ),
    ),
    not_standing=MappingProxyType(STAND_IN_NOT_STANDING),
    health_key="shim",
    health_line=_shim_line,
    assumptions=(
        "stand_up asks the stand-in's shim to drive (robot.enable), which nobody has said gets "
        "a fallen stand-in up",
    ),
    no_address=(
        "standin:jsonrpc needs --address: Roboglot knows no default for the stand-in's shim. "
        "Forward the shim's socket over ssh, `ssh -L 9870:<socket> <robot>`, then pass "
        "--address tcp://127.0.0.1:9870"
    ),
    look_refused=STAND_IN_LOOK_REFUSED,
    skill_verbs=MappingProxyType(STAND_IN_SKILLS),
    claims_deadman=_claims_deadman,
    withheld=MappingProxyType(
        {
            "gaze": _NO_LOOK,
            "watch": _NO_LOOK,
            "grab": "nobody has said what ground_pick does on the stand-in",
        }
    ),
)
"""A body of the Microduck's family with less than the Microduck: no gaze, no pose, no mediad, no
map, no default address and no get-up, its skill verbs gated on its robot's list, and its own
words. No robot of the family but the Microduck ships, so this is what holds the family's code to
what it does for any other body."""


class StandInAdapter(MicroduckAdapter):
    """The family's adapter for the stand-in, as a package for another body would subclass it."""

    name = "standin"
    body = STAND_IN


#: Every skill a verb sends, which a shim that has them all lists.
ALL_SKILLS = sorted({skill for skills in STAND_IN_SKILLS.values() for skill in skills})
#: The calls a Microduck's robotd answers that the stand-in's shim does not.
_NOT_ON_THE_SHIM = frozenset({up.ROBOT_LOOK.name, up.ROBOT_HEAD.name, up.ROBOT_POSE.name})


class FakeShim(FakeRobotd):
    """The stand-in's shim, over TCP loopback: the robotd above with less of it. It answers as
    robotd does at the pin Roboglot read it at, and nothing else: `robot.look`, `robot.head` and
    `robot.pose` are `METHOD_NOT_FOUND`. Its state has no `frames` and no odometry, its `skills`
    are every skill the stand-in's verbs send, `sit_toggle` among them, and it keeps a deadman of
    its own (`driving`), as robotd does."""

    def __init__(
        self,
        *,
        skills: list[str] | None = None,
        missing: frozenset[str] = frozenset(),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            skills=list(ALL_SKILLS if skills is None else skills),
            missing=_NOT_ON_THE_SHIM | missing,
            **kwargs,
        )
        self.daemon_version = "0.1.0"
        self.revision = None
        self.policies = {}
        self.battery = {"percent": 71.0}
        self.unhealthy_reason = "servo bus timeout"
        self.reports_frames = False
        self.reports_odom = False

    def driving(self) -> list[float]:
        """The twist the legs are on now: the newest one asked for, until a stop, or until
        robotd's deadman finds it older than `up.DEADMAN_S`, which a shim of the family keeps as
        robotd does."""
        if self.moved_at is None or self.clock() - self.moved_at > up.DEADMAN_S:
            return [0.0, 0.0, 0.0]
        return list(self.twist)

    def _applied(self, twist: list[float]) -> list[float]:
        return self.driving()

    def _takes_skill(self, skill: Any) -> bool:
        """Whether `robot.do` accepts this skill: only one the shim listed."""
        return skill in (self.skills or ())


class Member(NamedTuple):
    """One body of the Microduck's family, for a test that holds the Microduck and the stand-in to
    one behaviour: the fake that answers for it, its `Body`, and the adapter that drives it over
    its transport."""

    fake: type[FakeRobotd]
    body: Body
    adapter: type[MicroduckAdapter]

    async def connected(self, fake: FakeRobotd, **transport: Any) -> MicroduckAdapter:
        """This body's adapter, connected to `fake` the way a run connects it."""
        adapter = self.adapter(JsonRpcUnixTransport(fake.address, body=self.body, **transport))
        await adapter.connect()
        return adapter


MEMBERS = (
    Member(FakeRobotd, MICRODUCK, MicroduckAdapter),
    Member(FakeShim, STAND_IN, StandInAdapter),
)
"""The bodies the family's transport drives, each with the fake that answers for it: the Microduck,
and the stand-in for any other body of its family."""

THEIR_TWIST = [0.1, 0.0, 0.2]
"""Where one of the robot's own drivers walks it (`driven_by`)."""
THEIR_HEAD = [0.0, 0.2, 0.3, 0.0]
"""And where it turns its head."""
AUTOD_TICK_S = 0.02
"""How often the robot's own brain writes the two (autod/src/main.rs:61 at the pin)."""


@contextlib.asynccontextmanager
async def serving(fake: FakeRobotd) -> AsyncIterator[FakeRobotd]:
    """`fake`, started, for as long as the block lasts."""
    await fake.start()
    try:
        yield fake
    finally:
        await fake.stop()


@contextlib.asynccontextmanager
async def driven_by(fake: FakeRobotd, driver: str) -> AsyncIterator[None]:
    """One of the robot's own drivers walking it for as long as the block lasts, named by the key
    its frames say so under. Laser tracking, soccer and the follower ask robotd's loop on every
    tick. Its own brain is a client, and writes the twist and the head on every tick of its own."""
    brain: asyncio.Task[None] | None = None

    async def autod() -> None:
        while True:
            fake.autod(list(THEIR_TWIST), list(THEIR_HEAD))
            await asyncio.sleep(AUTOD_TICK_S)

    if driver == "autonomous":
        fake.autonomous, brain = True, asyncio.create_task(autod())
    else:
        setattr(fake, driver, Chase(head=list(THEIR_HEAD), twist=list(THEIR_TWIST)))
    try:
        yield
    finally:
        fake.autonomous, fake.laser, fake.soccer, fake.follow = False, None, None, None
        if brain is not None:
            brain.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await brain


@contextlib.contextmanager
def on_its_own_loop(kind: type[FakeRobotd] = FakeRobotd, **kwargs: Any) -> Iterator[FakeRobotd]:
    """A fake serving from a loop in a thread of its own, for code that runs a loop of its own,
    as `asyncio.run` and `doctor.probe` do."""
    loop = asyncio.new_event_loop()
    started: list[FakeRobotd] = []
    ready = threading.Event()

    def serve() -> None:
        asyncio.set_event_loop(loop)
        fake = kind(**kwargs)
        loop.run_until_complete(fake.start())
        started.append(fake)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=serve, name="fake-robotd", daemon=True)
    thread.start()
    assert ready.wait(30), "the fake never started"
    try:
        yield started[0]
    finally:
        asyncio.run_coroutine_threadsafe(started[0].stop(), loop).result(30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(30)
        loop.close()
