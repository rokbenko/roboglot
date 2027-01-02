"""The thin tools for RoboLab's arm, each driven through a real `Executor` over a fake transport.

`FakeArm` keeps the transport's contract (`roboglot_robolab/transport.py`) and has just enough of
an arm behind it for the tools to be judged by: drives that trail their target by 0.2 s, and in
`joint` are sent ahead of it where the joints' speeds came along, fingers that need 19 steps to
close and stop on what is between them, a wall that nothing passes, an episode that ends when its
time is up, and cameras over a table with one block on it. It raises on anything sent after the end,
so no test has to remember to look.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import BaseModel

pytest.importorskip("roboglot_robolab")

from roboglot.safety import Executor
from roboglot.transport.base import Ack, CameraFrame, Intent, RobotState
from roboglot.verbs.core import CORE
from roboglot.verbs.registry import STOP_ENDED, VerbRegistry, VerbResult
from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics, play
from roboglot_robolab.farend.wirecodec import Camera, State
from roboglot_robolab.movements import MOVEMENTS
from roboglot_robolab.transport import EPISODE_OVER, MAX_SEGMENT_STEPS, Seen
from roboglot_robolab.wrist import Wrist

STEP = 1.0 / 15.0
START = np.array([0.45, 0.0, 0.30])
"""Where the tool point stands when a test begins, fingers straight down and open."""
START_HIGH = verbs.START["z"]
"""And how high it stands where the arm begins as the simulator's does."""
BLOCK = (np.array([0.47, 0.08, 0.0]), np.array([0.53, 0.12, 0.05]))
"""The one thing on the table: its lowest and its highest corner."""


def looking(name: str, at: tuple[float, ...], to: tuple[float, ...]) -> Camera:
    """A camera at `at` that looks at `to` with the horizon level."""
    z = np.array(to) - np.array(at)
    z = z / np.linalg.norm(z)
    x = np.cross(z, (0.0, 0.0, 1.0))
    x = np.array([0.0, -1.0, 0.0]) if np.linalg.norm(x) < 1e-6 else x / np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = at
    return seen_from(name, pose)


def seen_from(name: str, pose: np.ndarray, f: float = 250.0) -> Camera:
    """What a camera of 320 by 180 pixels sees from there of the table (z = 0) and the block."""
    eye, wide, high = pose[:3, 3], 320, 180
    k = np.array([[f, 0.0, wide / 2], [0.0, f, high / 2], [0.0, 0.0, 1.0]])
    u, v = np.meshgrid(np.arange(wide), np.arange(high))
    rays = np.stack(((u - k[0, 2] + 0.5) / f, (v - k[1, 2] + 0.5) / f, np.ones(u.shape)), axis=-1)
    ways = rays @ pose[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        table = -eye[2] / ways[..., 2]
        one, other = (BLOCK[0] - eye) / ways, (BLOCK[1] - eye) / ways
    enters, leaves = np.minimum(one, other).max(axis=-1), np.maximum(one, other).min(axis=-1)
    depth = np.where(table > 0, table, np.inf)
    depth = np.where((enters > 0) & (enters < leaves) & (enters < depth), enters, depth)
    return Camera(name, np.zeros((high, wide, 3), np.uint8), depth.astype(np.float32), k, pose)


HAND_CAMERA = play.WRIST_POSE
"""Where on the hand its camera is, as on RoboLab's: beside the fingers, and looking along them."""


@dataclass
class FakeArm:
    """See the module's docstring."""

    limit: float = 60.0
    wall: Callable[[np.ndarray], np.ndarray] = lambda point: point
    """Where the tool point ends up that the drives would take to a place."""
    thing_mm: float = 0.0
    """How thick the thing between the pads is."""
    shuts: float = 1 / 19
    """By how much of their way the fingers close in a step."""
    tips_on: float | None = None
    """How high the table is that stops the fingertips, 19 mm past the tool point, and with them the
    fingers, for as long as the hand comes no higher."""
    refusals: dict[int, str] = field(default_factory=dict)
    """Why the intent of that number is refused."""
    space: str | None = None
    """An action space, for an arm that says its joints too, by the real chain."""
    leads: bool = True
    """Whether a joint that comes with its speed is sent ahead by what it trails."""
    name: str = "fake"
    step_s: float = STEP
    hand: bool = False
    """Whether it has a camera on its hand beside the two that stand still."""

    def __post_init__(self) -> None:
        self.move_lock = asyncio.Lock()
        self.commanded = g.base_for_point(START, g.DOWN, g.pad_forward(0.0))
        self.tool = self.commanded.copy()
        self.closed, self.closure = False, 0.0
        self.steps, self.over, self.readable = 0, False, True
        self.sent: list[Intent] = []
        self.window: g.Window | None = None
        self.last_look: Seen | None = None
        self.cameras = {
            "side": looking("side", (0.05, 0.57, 0.66), (0.5, 0.0, 0.0)),
            "top": looking("top", (0.5, 0.1, 0.6), (0.5, 0.1, 0.0)),
        }
        self.camera_error: str | None = None
        """Why no picture comes, for as long as none does."""
        self.blind = ""
        """The one camera of which that tells, where the others still give pictures."""
        self.beside: Callable[[], Any] | None = None
        """Run after each intent, as something that happens beside the tool."""
        self.q = self.joints_at(self.tool, kinematics.START_RAD) if self.space else None
        self.q_sent: np.ndarray | None = None
        """In `joint`, the joints last sent, or the ones of the step being played."""
        self.q_ahead: np.ndarray | None = None
        """What the drives are sent for them, where that is not the same."""
        self.let_go = 0
        """How often what was sent last was brought back to where the arm stands."""
        self.load_n = self.load_told = 0.0
        """What the drives held up in the last step, newtons, and what they are to come to."""

    # ── the arm ────────────────────────────────────────────────────────────────────────────

    @property
    def t(self) -> float:
        return self.steps * STEP

    @property
    def point(self) -> np.ndarray:
        return g.point_ahead(self.tool, g.pad_forward(self.closure))

    @property
    def held(self) -> float:
        """How far the gripper is closed where its pads meet the thing."""
        return float(np.interp(self.thing_mm / 1000, g.PAD_GAP_M[::-1], g.PAD_CLOSURE[::-1]))

    def told(self, i: int) -> np.ndarray:
        """Where the pose of intent `i` puts the tool point of open fingers."""
        return g.point_ahead(np.array(self.sent[i].params["tool"]), g.pad_forward(0.0))

    def _step(self, target: np.ndarray) -> None:
        self.commanded = target
        share = 1.0 - math.exp(-STEP / 0.2)
        ahead = g.pad_forward(self.closure)
        if self.q_ahead is not None:
            target = kinematics.forward(self.q_ahead)
        turn = g.slerp(self.tool[3:], target[3:], share)
        base = self.tool[:3] + share * (target[:3] - self.tool[:3])
        free = g.point_ahead(np.concatenate((base, turn)), ahead)
        self.tool = g.base_for_point(self.wall(free), turn, ahead)
        if not self.closed:
            self.closure = max(0.0, self.closure - self.shuts)
        elif self.closure < self.held:
            self.closure = min(self.held, self.closure + self.shuts, self._until_the_table())
        self.steps += 1
        self.over = self.t >= self.limit - 1e-6

    def _until_the_table(self) -> float:
        """How far the fingers may close from here before their tips stand on it."""
        if self.tips_on is None:
            return 1.0
        down = -float(g.matrix(self.tool[3:])[2, 0])
        room = (self.tool[2] - self.tips_on) / down - 0.019
        return max(self.closure, float(np.interp(room, g.PAD_FORWARD_M, g.PAD_CLOSURE)))

    @staticmethod
    def joints_at(tool: np.ndarray, seed: Any) -> np.ndarray:
        found = kinematics.inverse(tool, seed)
        assert isinstance(found, kinematics.Solved)
        return found.q

    # ── the transport's contract ───────────────────────────────────────────────────────────

    async def send_intent(self, intent: Intent) -> Ack:
        assert not self.over, f"sent after the episode was over: {intent.describe()}"
        await asyncio.sleep(0)
        if (why := self.refusals.get(len(self.sent))) is not None:
            return Ack(accepted=False, reason=why)
        self.sent.append(intent)
        steps = intent.params["steps"]
        assert isinstance(steps, int) and 1 <= steps <= MAX_SEGMENT_STEPS
        joints: list[Any] = [None] * steps
        speeds: Any = joints
        if intent.kind == "pose":
            self.closed = intent.params["closed"]
            path = g.segment(self.commanded, np.array(intent.params["tool"]), steps)
            if self.space == "joint":
                joints = self._joints_for(path, intent.params.get("joints"))
                speeds = self._speeds_for(steps, intent.params)
            else:
                assert not {"joints", "speeds"} & set(intent.params)
                assert intent.params["reckoned"] is True
        else:
            assert intent.kind == "gripper"
            self.closed = not intent.params["open"]
            path = np.repeat(self.commanded[None], steps, axis=0)
        if (load := intent.params.get("load_n")) is not None:
            assert self.space == "joint" and 0 <= load <= 30
            self.load_told = load
        if not self.closed:
            self.load_n = self.load_told = 0.0
        began = self.steps
        for row, told, speed in zip(path, joints, speeds, strict=True):
            self.q_sent = self.q_sent if told is None else told
            self.q_ahead = None
            self.load_n += min(max(self.load_told - self.load_n, -7.5), 7.5)
            if speed is not None or self.load_n:
                assert self.q_sent is not None
                up = self.load_n * self.levers(self.q_sent)[2] / 400
                lead = 0.0 if speed is None else kinematics.LEAD_S * speed
                self.q_ahead = np.clip(self.q_sent + lead + up, *kinematics.LIMITS_RAD.T)
            self._step(row)
            if self.over:
                break
        if self.beside is not None:
            await self.beside()
        self._read_joints()
        if self.steps - began < steps:  # as the transport answers one the end cut short
            return Ack(accepted=False, reason=EPISODE_OVER)
        return Ack()

    def _joints_for(self, path: np.ndarray, given: Any) -> list[Any]:
        """The joints that come with a segment are its own: one row for each step, on the line,
        inside the limits, and none faster than a joint turns. Where none come, the transport
        finds them."""
        last = self.q if self.q_sent is None else self.q_sent
        assert last is not None
        if given is None:
            found = kinematics.follow(path, last)
            assert not isinstance(found, kinematics.Unreachable), found.why
            return list(found)
        joints = np.array(given)
        assert joints.shape == (len(path), 7)
        assert (joints >= kinematics.LIMITS_RAD[:, 0]).all()
        assert (joints <= kinematics.LIMITS_RAD[:, 1]).all()
        for row, pose in zip(joints, path, strict=True):
            there = kinematics.forward(row)
            assert np.linalg.norm(there[:3] - pose[:3]) < 0.0015
            assert g.angle_between(there[3:], pose[3:]) < 0.015
        strides = np.abs(np.diff(np.vstack((last, joints)), axis=0))
        assert (strides <= kinematics.SPEED_RAD_S * STEP + 1e-4).all()
        return list(joints)

    def _speeds_for(self, steps: int, params: dict[str, Any]) -> Any:
        """How fast each joint turns, a row for each step, and never without the joints."""
        speeds = params.get("speeds")
        assert ("joints" in params) is (speeds is not None)
        if speeds is None or not self.leads:
            return [None] * steps
        assert np.shape(speeds) == (steps, 7)
        assert (np.abs(speeds) <= kinematics.SPEED_RAD_S + 1e-3).all()
        return np.array(speeds)

    def _read_joints(self) -> None:
        if self.q is not None:
            self.q = self.joints_at(self.tool, self.q)

    def levers(self, q: np.ndarray) -> np.ndarray:
        """How the tool point moves with each joint, `(3, 7)`."""
        columns = kinematics.jacobian(q)
        reach = g.pad_forward(self.closure) * g.matrix(kinematics.forward(q)[3:])[:, 0]
        return columns[:3] + np.array([np.cross(turn, reach) for turn in columns[3:].T]).T

    def let_off(self, load_n: float | None = None) -> None:
        assert not self.over
        self.let_go += 1
        if load_n is not None:
            self.load_n = self.load_told = load_n
        self.commanded, self.q_ahead = self.tool.copy(), None
        self.q_sent = self.q if self.space == "joint" else None

    async def get_state(self) -> RobotState:
        return RobotState(
            t=self.t,
            extras={
                "tool": self.tool.tolist() if self.readable else None,
                "commanded": self.commanded.tolist(),
                "closed": self.closed,
                "gripper": self.closure if self.readable else None,
                "q": None if self.q is None or not self.readable else self.q.tolist(),
                "q_sent": None if self.q_sent is None else self.q_sent.tolist(),
                "lead_s": kinematics.LEAD_S if self.space == "joint" and self.leads else 0.0,
                "load_n": self.load_n if self.space == "joint" else None,
                "time_limit_s": self.limit,
                "seconds_left": self.limit - self.t,
                "episode": 1,
                "over": self.over,
                "instruction": "do what was asked",
                "action_space": self.space or "abs_ik",
            },
        )

    async def look(self) -> Seen:
        tool = self.tool if self.readable else np.full(7, np.nan)
        state = State(self.t, self.steps, tool.copy(), np.zeros(7), self.closure)
        self.last_look = Seen(state, dict(self.cameras))
        if self.hand:
            self.last_look.cameras["hand"] = seen_from("hand", g.pose_matrix(tool) @ HAND_CAMERA)
        return self.last_look

    async def get_frames(self) -> list[CameraFrame]:
        from PIL import Image

        if self.camera_error is not None and not self.blind:
            return []
        seen = await self.look()
        frames = [
            CameraFrame(name, Image.fromarray(camera.rgb), primary=i == 0)
            for i, (name, camera) in enumerate(seen.cameras.items())
            if name != self.blind
        ]
        if self.window is not None:
            frames.append(CameraFrame("close_up", Image.new("RGB", (320, 180))))
        return frames

    def set_window(self, window: g.Window | None) -> None:
        self.window = window

    async def stop(self) -> None:
        pass

    def now(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        raise AssertionError("no tool here sleeps: simulated time passes in an intent")


HEAVY = 3.5
"""What the arm's second joint has to turn with the hand 0.75 m out, kg m2, and no joint more: read
off MuJoCo Menagerie's Panda with the 2F-85 on it."""


WRIST = (3.0, 0.8, -1.8)
"""What turns joints 5 to 7 of RoboLab's own arm by itself while its fingers press on something, in
N m: as much as in one of ten of the carries that others recorded."""
THIN = (33.0, 5.0, -12.0)
"""And as much as in the middle one of those with something thin, on which they read wholly shut."""


class SolvedArm(FakeArm):
    """An arm of seven joints that end at their limits, moved as the simulator moves it at each of
    its 8 physics steps: in `joint` towards the joints it is sent, and in `abs_ik` as Isaac Lab's
    damped least squares take it to a pose, which know of no limit."""

    def __init__(
        self,
        space: str,
        *,
        q: Any = kinematics.START_RAD,
        kilos: float = 0.0,
        hung: float = 0.0,
        inertia: float = 0.0,
        lag: float = kinematics.LAG_S,
        stands: bool = False,
        wrist: Any = (0.0, 0.0, 0.0),
        **options: Any,
    ) -> None:
        super().__init__(space=space, limit=1e6, **options)
        self.kilos = kilos
        """How heavy the thing is that the pads hold, whose weight the arm's springs give way to."""
        self.hung = hung
        """And what hangs on the hand however wide it is open."""
        if stands:
            self.wall = self._stands
        self.inertia = inertia
        """What every joint has to turn, kg m2. One with nothing to turn goes at once as fast as its
        drive's spring and damper say, and never runs past what it is sent."""
        self.lag = lag
        """What such a joint trails its row by, seconds: its damper against its spring."""
        self.wrist = np.array([0.0, 0.0, 0.0, 0.0, *wrist])
        """What turns joints 5 to 7 while the fingers press on something, N m, and nothing on the
        hand makes (`verbs.TELLS`)."""
        self.reads = Wrist()
        self.turning = np.zeros(7)
        self.q = np.array(q, dtype=float)
        self.tool = kinematics.forward(self.q)
        self.commanded = self.tool.copy()

    def _step(self, target: np.ndarray) -> None:
        q = began = np.array(self.q)
        super()._step(target)
        told = self.q_sent if self.q_ahead is None else self.q_ahead
        if told is not None and self.closed:  # as the transport sends them
            told = self.reads.against(told)
        for _ in range(8):
            if self.space == "joint":
                way = np.zeros(7) if told is None else told - q
            else:
                here, columns = kinematics.forward(q), kinematics.jacobian(q)
                turn = g.multiply(target[3:], g.conjugate(here[3:]))
                half = float(np.linalg.norm(turn[1:]))
                angle = 2 * math.atan2(half, abs(float(turn[0]))) * math.copysign(1, turn[0])
                error = np.append(target[:3] - here[:3], turn[1:] / max(half, 1e-12) * angle)
                way = columns.T @ np.linalg.solve(columns @ columns.T + 1e-4 * np.eye(6), error)
            if bears := self.hung + (self.kilos if self.grips else 0.0):
                way = way + self.levers(q)[2] * -9.81 * bears / 400
            if self.grips:
                way = way + self.wrist / 400
            most = kinematics.SPEED_RAD_S
            speed = way / self.lag
            if self.inertia:  # a spring of 400 and a damper of 80, solved as PhysX solves them
                held = 400 * self.lag / 120 + 400 / 120**2
                speed = (self.inertia * self.turning + 400 * way / 120) / (self.inertia + held)
            self.turning = np.clip(speed, -most, most)
            q = np.clip(q + self.turning / 120, *kinematics.LIMITS_RAD.T)
        self.q, self.tool = q, kinematics.forward(q)
        if np.any((held := self.wall(self.point)) != self.point):
            for _ in range(4):  # what stops the tool point pushes there, and every joint yields
                moves = self.levers(self.q)
                self.q = self.q + moves.T @ np.linalg.solve(moves @ moves.T, held - self.point)
                self.tool = kinematics.forward(self.q)
        if told is None or not self.closed:
            self.reads.forget()
        elif self.space == "joint":
            self.reads.feel(began, told, self.q, self.closure, STEP)

    async def get_state(self) -> RobotState:
        state = await super().get_state()
        state.extras["pinches"] = self.reads.pinches if self.space == "joint" else False
        return state

    async def look(self) -> Seen:
        self.last_look = replace(await super().look(), pinches=bool(self.reads.pinches))
        return self.last_look

    @property
    def grips(self) -> bool:
        return self.closed and self.thing_mm > 0 and self.closure >= self.held

    def _stands(self, point: np.ndarray) -> np.ndarray:
        """Where the thing stood when the hand closed on it there is something under it, and
        friction keeps it there, and the hand with it, until the arm bears all of its weight."""
        if not self.grips:
            self.foot = point[2]
        if not self.grips or point[2] > self.foot:
            self.stood = point
        return np.array([*self.stood[:2], max(self.foot, self.stood[2])])

    def _read_joints(self) -> None:
        pass


def slides(arm: SolvedArm, way: np.ndarray, at: float, newtons: float) -> Any:
    """Something light across this way of the tool point, `at` so far along it. It pushes back with
    so many newtons and no more, and slides on before the hand."""
    stands = arm.wall

    def wall(point: np.ndarray) -> np.ndarray:
        nonlocal at
        point = stands(point)
        moves = way @ arm.levers(arm.q)
        yields = newtons * float(moves @ moves) / kinematics.STIFFNESS_NM
        at = max(at, float(point @ way) - yields)
        return np.asarray(point - max(0.0, float(point @ way) - at) * way)

    return wall


MINUS_ZERO = re.compile(r"-0(?:\.0*)?(?![.\d])")
"""What no answer may hold: a hand that was pushed back by a hair came on by 0.0 cm, not by -0.0."""


class Pilot:
    """What an MCP session does with the tools, and nothing else: calls them and reads."""

    loops: ClassVar[list[asyncio.Runner]] = []
    """One for each pilot, since an executor and a lock belong to the loop they first wait on."""

    def __init__(self, arm: FakeArm | None = None, **options: Any) -> None:
        self.loops.append(asyncio.Runner())
        self.run = self.loops[-1].run
        self.arm = arm or FakeArm()
        registry = VerbRegistry()
        for verb in (*verbs.robolab_verbs().values(), CORE["stop"]):
            registry.register(verb)
        self.pictures: list[list[str]] = []
        options.setdefault(
            "on_frames", lambda frames, _: self.pictures.append([f.name for f in frames])
        )
        self.executor = Executor(registry=registry, transport=self.arm, **options)  # type: ignore[arg-type]

    def __call__(self, verb: str, /, **params: Any) -> VerbResult:
        result = self.run(self.executor.run_verb(verb, params))
        assert not MINUS_ZERO.search(result.summary), result.summary
        return result

    def ok(self, verb: str, /, **params: Any) -> str:
        result = self(verb, **params)
        assert result.ok, result.summary
        return result.summary

    def no(self, verb: str, /, **params: Any) -> str:
        result = self(verb, **params)
        assert not result.ok, result.summary
        return result.summary


@pytest.fixture(autouse=True)
def _loops_closed() -> Iterator[None]:
    yield
    while Pilot.loops:
        Pilot.loops.pop().close()


def point_in(text: str) -> np.ndarray:
    """The first point a tool's words give."""
    found = re.search(r"\((-?\d\.\d{3}), (-?\d\.\d{3}), (-?\d\.\d{3})\)", text)
    assert found is not None, text
    return np.array([float(v) for v in found.groups()])


def cost_in(text: str) -> float:
    found = re.search(r"took (\d+\.\d) s", text)
    assert found is not None, text
    return float(found.group(1))


def floor(height: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda point: np.array([point[0], point[1], max(point[2], height)])


# ── the state line, and what a tool costs ────────────────────────────────────────────────────


def test_every_answer_ends_with_where_the_arm_is_and_the_time_left() -> None:
    fly = Pilot()
    line = (
        "Tool point (0.450, 0.000, 0.300), pitch 90, yaw 0, gripper open at 85 mm, "
        "60.0 of 60 s left."
    )
    assert fly.ok("report_state") == f"{line} The instruction: do what was asked"
    assert line in fly.ok("observe")
    assert fly.arm.t == 0, "looking takes no simulated time"
    said = fly.ok("move_tool", z=0.2)
    assert re.fullmatch(
        r"Reached, took 0\.\d s\. Tool point \(0\.450, 0\.000, 0\.20\d\), pitch 90, yaw 0, "
        r"gripper open at 85 mm, 59\.\d of 60 s left\.",
        said,
    ), said
    assert said.endswith(f"{60 - fly.arm.t:.1f} of 60 s left.")
    assert cost_in(said) == pytest.approx(fly.arm.t, abs=0.051)


def test_a_long_move_and_a_grip_are_brisk() -> None:
    """The simulated seconds are what a task runs out of: 40 cm in about 1.4 s with the arrival in
    it, and a grip that ends as soon as the reading has."""
    fly = Pilot(FakeArm(thing_mm=40))
    fly.ok("move_tool", y=0.4)
    assert 1.2 <= fly.arm.t <= 1.5
    before = fly.arm.t
    assert "Closed on 40 mm" in fly.ok("gripper", action="close")
    assert fly.arm.t - before <= 1.05


# ── moving ───────────────────────────────────────────────────────────────────────────────────


def test_a_move_is_one_straight_line_at_the_speed_asked_for() -> None:
    fly = Pilot()
    goal = np.array([0.60, 0.20, 0.10])
    fly.ok("move_tool", x=0.6, y=0.2, z=0.1, speed=0.3)
    told = [START, *(fly.arm.told(i) for i in range(len(fly.arm.sent)))]
    way = (goal - START) / np.linalg.norm(goal - START)
    for point in told:
        beside = (point - START) - np.dot(point - START, way) * way
        assert np.linalg.norm(beside) < 1e-4
    strides = [
        float(np.linalg.norm(b - a)) / intent.params["steps"]
        for a, b, intent in zip(told, told[1:], fly.arm.sent, strict=False)
    ]
    assert max(strides) <= 0.3 * STEP + 1e-4
    assert strides[0] < 0.6 * max(strides), "it starts slower"
    assert np.linalg.norm(fly.arm.point - goal) <= verbs.ARRIVED_M


def test_what_is_left_out_stays_as_it_was_asked_for_and_not_as_it_reads() -> None:
    fly = Pilot()
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2, yaw=30)
    assert np.linalg.norm(fly.arm.point - (0.5, 0.1, 0.2)) > 1e-3, "it is still closing in"
    fly.ok("move_tool", z=0.3)
    assert fly.arm.told(-1) == pytest.approx([0.5, 0.1, 0.3], abs=1e-4)
    yaw, pitch, roll = verbs.angles_of(np.array(fly.arm.sent[-1].params["tool"][3:]))
    assert (yaw, pitch, roll) == pytest.approx((30, 90, 0), abs=0.01)


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
def test_after_a_blocked_move_the_next_begins_where_the_arm_stands(space: str) -> None:
    """And not from the place it did not get to: what is left out stays as the state line gives it,
    and the line is straight from there."""
    fly = Pilot(FakeArm(wall=floor(0.1), space=space))
    fly.no("move_tool", z=0.0)
    stood, sent = fly.arm.point.copy(), len(fly.arm.sent)
    assert stood[2] == pytest.approx(0.1) and fly.arm.told(-1)[2] < 0.08
    assert fly.arm.let_go == 1, "it holds there, as the answer says"
    said = fly.ok("move_tool", x=0.6)
    told = [fly.arm.told(i) for i in range(sent, len(fly.arm.sent))]
    assert told[-1] == pytest.approx([0.6, stood[1], stood[2]], abs=1e-4)
    assert all(point[2] == pytest.approx(0.1, abs=1e-4) for point in told)
    assert "0.100), pitch 90" in said


def test_a_hand_that_was_pushed_askew_goes_back_to_the_turn_it_was_told() -> None:
    """Eight degrees off is something it leans on, and the pilot thinks in the angles it asked for.
    Fifty is a turn that never got there, and to go on from there needs the hand as it is."""

    class Pushed(FakeArm):
        askew = 8.0

        def _step(self, target: np.ndarray) -> None:
            super()._step(target)
            if self.point[2] < 0.2:
                turn = verbs.rotation_of(0, 90 + self.askew, 0)
                self.tool = g.base_for_point(self.point, turn, g.pad_forward(self.closure))

    def after(askew: float) -> float:
        fly = Pilot(Pushed())
        fly.arm.askew = askew  # type: ignore[attr-defined]
        said = fly.no("move_tool", z=0.1)
        assert f", turned {askew:.0f} degrees off, and holds there." in said
        assert ("give pitch, yaw and roll with the next move" in said) is (askew > 15)
        fly("move_tool", y=0.1, z=0.3)
        return verbs.angles_of(np.array(fly.arm.sent[-1].params["tool"][3:]))[1]

    assert after(8) == pytest.approx(90, abs=0.1)
    assert after(50) == pytest.approx(140, abs=0.1)


def test_an_arm_that_hangs_by_the_weight_it_holds_has_arrived() -> None:
    """Its drives are springs, and in this space nobody tells them of it. A path with something
    heavy goes on to its end, the answer says how the arm stands, and moves that leave the height
    out do not go down, each from the last."""
    fly = Pilot(SolvedArm("abs_ik", kilos=0.7, thing_mm=36))
    said = fly.ok(
        "move_tool_path",
        waypoints=[{"x": 0.5, "z": 0.03, "grip": "close"}, {"z": 0.2}, {"x": 0.55, "y": 0.2}],
    )
    assert "closed on 36 mm at 1; at 3 with its load it stands " in said
    assert re.search(r"stands \d mm back, \d mm right and \d mm down from there\. Tool", said), said
    hangs = fly.arm.point[2]
    assert 0.187 < hangs < 0.195
    for x, y in ((0.5, 0.0), (0.6, 0.15), (0.5, -0.25), (0.55, 0.0)):
        assert "; with its load it stands " in fly.ok("move_tool", x=x, y=y)
        assert fly.arm.point[2] == pytest.approx(hangs, abs=0.004), "and no lower with each"
    said = fly.ok("move_tool_path", waypoints=[{"z": 0.1, "grip": "open"}, {"z": 0.3}])
    assert "at 1 with its load" in said and "; opened to 85 mm at 1." in said
    assert fly.arm.point[2] == pytest.approx(0.3, abs=verbs.ARRIVED_M)


def holding(kilos: float, arm: type[SolvedArm] = SolvedArm, **options: Any) -> Pilot:
    """A pilot whose hand has just closed on something that heavy, which stands on something."""
    options = {"thing_mm": 36, "stands": True, **options}
    fly = Pilot(arm("joint", kilos=kilos, **options))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.05)
    fly.ok("gripper", action="close")
    return fly


def carries(said: str) -> float | None:
    """How many kilograms an answer says hang from the hand."""
    found = re.search(
        r"; carries about (\d\.\d) kg(, which slides out by some \d+ mm a second in motion"
        r"|, which may slide out by some \d+ mm a second in motion, though the hand leans)?\. T",
        said,
    )
    assert (found is None) is ("carries" not in said), said
    return float(found[1]) if found else None


def every_step(arm: FakeArm) -> list[np.ndarray]:
    """Where the hand is after each step from here on."""
    seen: list[np.ndarray] = []
    step = arm._step

    def watched(target: np.ndarray) -> None:
        step(target)
        seen.append(arm.tool[:3].copy())

    arm._step = watched  # type: ignore[method-assign]
    return seen


@pytest.mark.parametrize("kilos", [0.3, 1.0, 2.3])
@pytest.mark.parametrize(("inertia", "lag"), [(0.0, kinematics.LAG_S), (1.0, 0.155)])
def test_the_arm_makes_up_for_a_weight_in_the_hand(
    kilos: float, inertia: float, lag: float
) -> None:
    """It would hang by 15 mm for every kilogram. The first move is by 2 cm, which pulls with less
    than the heaviest of these weighs, and takes it up all the same."""
    fly = holding(kilos, inertia=inertia, lag=lag)
    arm = fly.arm
    said = fly.ok("move_tool", z=0.07)
    assert carries(said) == pytest.approx(kilos, abs=0.11)
    assert (took := re.search(r"took (\d\.\d) s;", said)) and float(took[1]) <= 1.0
    told = arm.load_n
    for hold in (("wait", {"seconds": 1}), ("gripper", {"action": "close"})):
        assert "carries" not in fly.ok(hold[0], **hold[1])
        assert arm.load_n == told and arm.point == pytest.approx([0.5, -0.1, 0.07], abs=0.002)
    for x, y, z in ((0.5, -0.1, 0.3), (0.6, 0.15, 0.2), (0.45, 0.15, 0.12)):
        said = fly.ok("move_tool", x=x, y=y, z=z)
        assert carries(said) in (None, pytest.approx(kilos, abs=0.11))
        assert carries(said) or kilos < 0.4, "what a move does not show it does not say"
        fly.ok("wait", seconds=1)
        assert arm.point == pytest.approx([x, y, z], abs=0.0025)


@pytest.mark.parametrize(("kilos", "slides"), [(0.4, None), (0.7, 7), (1.0, 15), (2.3, 49)])
def test_an_answer_says_how_fast_a_weight_slides_out_and_that_it_may_where_the_hand_leans(
    kilos: float, slides: int | None
) -> None:
    fly = holding(kilos)
    said = fly.ok("move_tool", z=0.25)
    found = re.search(r" kg, which slides out by some (\d+) mm a second in motion\. Tool", said)
    assert (found is None) is (slides is None), said
    if found is None:
        return
    assert int(found[1]) == pytest.approx(slides, abs=4)
    # leaned over one finger, as `carry` leans it, which mostly holds it but not always, and then
    # along the pads, which helps nothing
    over = fly.ok("move_tool", z=0.3, pitch=60, yaw=90, roll=90)
    assert carries(over) == pytest.approx(kilos, abs=0.15) and "slides" not in over
    may = re.search(r"may slide out by some (\d+) mm a second in motion, though the hand", over)
    assert may and int(may[1]) == pytest.approx(slides, abs=4), over
    along = fly.ok("move_tool", z=0.25, pitch=60, yaw=0, roll=0)
    assert carries(along) == pytest.approx(kilos, abs=0.15) and "slides out" in along


def hangs(said: str) -> float | None:
    """How many kilograms an answer says hang on a hand that grips nothing."""
    found = re.search(r"omething of about (\d\.\d) kg hangs on the hand, or holds it down", said)
    assert (found is None) is ("hangs" not in said), said
    return float(found[1]) if found else None


@pytest.mark.parametrize(
    ("kilos", "closed", "inertia"), [(0.2, False, 0.0), (0.3, True, 1.0), (0.7, False, HEAVY)]
)
def test_an_answer_says_that_something_hangs_on_a_hand_that_grips_nothing(
    kilos: float, closed: bool, inertia: float
) -> None:
    fly = Pilot(SolvedArm("joint", inertia=inertia, lag=0.155 if inertia else kinematics.LAG_S))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.05)
    if closed:
        fly.ok("gripper", action="close")
    fly.arm.hung = kilos  # a handle that has hooked onto a finger
    for ask in ({"z": 0.2}, {"x": 0.55, "y": 0.0}):
        answer = fly("move_tool", **ask)
        assert hangs(answer.summary) == pytest.approx(kilos, abs=0.11), answer.summary
        # over 5 mm lower than it was sent the hand has not arrived, and is told why
        assert answer.ok or ("mm down from there" in answer.summary and kilos > 0.3)
    fly.arm.hung = 0.0
    assert hangs(fly.ok("move_tool", z=0.25)) is None


def opened_with(hung: float, thing_mm: float) -> tuple[Pilot, str]:
    """The hand 24 cm up after it has closed on something so wide and opened, with so many kilograms
    of it still hanging there, and what it was told."""
    fly = Pilot(SolvedArm("joint", thing_mm=thing_mm, kilos=hung))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.05, yaw=30)
    fly("gripper", action="close")
    fly.ok("move_tool", z=0.24)
    fly.arm.hung = hung
    return fly, fly.ok("gripper", action="open")


@pytest.mark.parametrize("kilos", [0.2, 0.5])
def test_a_hand_that_opened_says_what_is_as_wide_as_it_and_stays_and_how_it_falls_off(
    kilos: float,
) -> None:
    """The gap reads 85 mm with it and without, and in our practice flights the answer was no more
    than that: the pilots carried it on, or shook it. What let go of it was a level hand."""
    fly, said = opened_with(kilos, 85)
    for wide in ("as wide as it opens", "as wide as it opens, or hooked on a finger"):
        found = re.search(
            rf", but about (\d\.\d) kg still hangs on the hand, {wide}\. This turns the hand level "
            r"with one finger under it, .*: `move_tool` (\{.*?\})\. Tool point ",
            said,
        )
        assert found is not None, said
        assert float(found[1]) == pytest.approx(kilos, abs=0.11), said
        level = json.loads(found[2])
        said = fly.ok("gripper", action="open")
        assert said.startswith("Nothing sent: it is open already, but about ")
    assert level == {"z": pytest.approx(0.34, abs=0.02), "pitch": 0, "roll": level["roll"]}
    fly("move_tool", **level)
    closes = g.matrix(fly.arm.tool[3:])[:, 1]
    assert abs(closes[2]) == pytest.approx(1.0, abs=0.02), "one finger is under it, one above"
    fly.arm.hung = 0.0
    for action in ("open", "close", "open"):
        assert "hangs" not in fly.ok("gripper", action=action)


def test_a_hand_that_opened_says_what_is_hooked_on_a_finger_and_how_it_comes_free() -> None:
    """What was between the fingers with room to spare does not jam there."""
    _, said = opened_with(0.3, 36)
    found = re.search(
        r"^Opened to 85 mm, took \d\.\d s, but about 0\.[234] kg still hangs on the hand, hooked "
        r"on a finger\. .*: `set_down` (\{.*?\})\. Tool point ",
        said,
    )
    assert found is not None, said
    assert json.loads(found[1]) == {"down_cm": pytest.approx(25, abs=2), "turn": 45}


def test_nothing_hangs_on_a_hand_that_is_free_or_pushed() -> None:
    """Over fast moves of an arm that swings a little past its place, and against a wall."""
    fly = Pilot(SolvedArm("joint", inertia=HEAVY, lag=0.155))
    for x, y, z, speed in ((0.6, 0.2, 0.1, 0.8), (0.45, -0.1, 0.3, 0.8), (0.5, 0.0, 0.2, 0.5)):
        assert hangs(fly.ok("move_tool", x=x, y=y, z=z, speed=speed)) is None
    fly.arm.wall = lambda point: np.minimum(point, [0.54, 9, 9])
    assert hangs(fly.no("move_tool", x=0.55)) is None


def test_a_free_hand_is_watched_no_longer_than_its_way_and_one_with_something_on_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It was one step more at the end of each way. Down it goes without a look at that."""

    def steps(hung: float, **ask: float) -> int:
        fly = Pilot(SolvedArm("joint", hung=hung))
        seen = every_step(fly.arm)
        fly.ok("move_tool", **ask)
        return len(seen)

    ways = ({"z": 0.36}, {"y": 0.02}, {"z": 0.32})
    asked = [(kilos, ask) for kilos in (0.0, 0.2) for ask in ways]
    watched = [steps(kilos, **ask) for kilos, ask in asked]
    monkeypatch.setattr(verbs, "HUNG_STEPS", 0)
    more = [n - steps(kilos, **ask) for n, (kilos, ask) in zip(watched, asked, strict=True)]
    assert more[:3] == [0, 0, 0] and min(more[3:5]) >= 2 and more[5] == 0


def test_a_weight_that_was_known_is_weighed_anew_by_two_quiet_readings_in_a_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A heavy arm swings a few millimetres past its place, which reads as more weight and then as
    less, and for a moment in between as rest: half a kilogram was kept as 0.8 after a fast move."""
    fly = holding(0.5, lag=0.2)
    fly.ok("move_tool", z=0.2)
    told = fly.arm.load_n
    swing = [(3.0, told + 1.5), (0.5, None), (-3.0, told), (0.2, None), (0.1, None)]
    monkeypatch.setattr(verbs, "_weighed", lambda *_: swing.pop(0))
    fly.ok("move_tool", x=0.6, y=0.1, z=0.3, speed=0.8)
    assert not swing and fly.arm.load_n == told


def test_an_arm_that_still_swings_beside_its_place_has_not_stopped_there() -> None:
    """In free air: it hung 5 mm low, came no nearer for two steps and was called stopped."""
    fly = Pilot(SolvedArm("joint", kilos=0.5, thing_mm=30, inertia=HEAVY, stands=True))
    fly.ok("move_tool", x=0.52, y=0.1, z=0.05)
    fly.ok("gripper", action="close")
    way = [{"z": 0.2}, {"x": 0.5, "y": -0.01, "z": 0.31}, {"x": 0.47, "y": -0.12, "z": 0.28}]
    said = fly.ok("move_tool_path", waypoints=[{**point, "speed": 0.4} for point in way])
    assert carries(said) == pytest.approx(0.5, abs=0.21)


def test_a_path_with_something_heavy_passes_its_points_and_goes_to_its_end() -> None:
    way = [
        {"z": 0.05, "grip": "close"},
        {"z": 0.2},
        {"x": 0.55, "y": 0.1},
        {"y": 0.25, "z": 0.15},
    ]
    fly = Pilot(SolvedArm("joint", kilos=2.3, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.05)
    hand = every_step(fly.arm)
    said = fly.ok("move_tool_path", waypoints=way)
    assert "All 4 reached" in said and carries(said) == pytest.approx(2.3, abs=0.11)
    assert fly.arm.point == pytest.approx([0.55, 0.25, 0.15], abs=verbs.ARRIVED_M)
    open_or_closed = fly.arm.tool[2] - fly.arm.point[2]
    for x, y, z in ((0.5, -0.1, 0.2), (0.55, 0.1, 0.2)):
        passed = min(math.dist(at, (x, y, z + open_or_closed)) for at in hand)
        assert passed <= verbs.PASSED_M + 0.001, (x, y, z)


def test_what_holds_the_hand_up_is_no_lighter_weight() -> None:
    """Pressed onto something, the arm goes on bearing the thing, and the next move lifts it."""
    fly = holding(2.3)
    fly.ok("move_tool", z=0.15)
    told = fly.arm.load_n
    assert told > 20
    said = fly.no("move_tool", z=0.03)
    assert re.search(r"NOT reached, .* mm up from there, and holds there\.", said), said
    assert fly.arm.load_n == told and "carries" not in said
    hand = every_step(fly.arm)
    assert carries(fly.ok("move_tool", z=0.15)) == pytest.approx(2.3, abs=0.11)
    assert all(b[2] > a[2] - 0.001 for a, b in itertools.pairwise(hand)), "at once, and no lower"


@pytest.mark.parametrize(
    ("to", "stops", "says"),
    [
        ({"x": 0.65}, lambda p: np.array([min(p[0], 0.55), p[1], p[2]]), "mm back"),
        ({"y": 0.1}, lambda p: np.array([p[0], min(p[1], 0.0), p[2]]), "mm right"),
        ({"z": 0.3}, lambda p: np.array([p[0], p[1], min(p[2], 0.2)]), "mm down"),
    ],
)
@pytest.mark.parametrize("kilos", [0.3, 2.3])
def test_what_stops_the_hand_is_no_weight(
    kilos: float, to: dict[str, float], stops: Any, says: str
) -> None:
    """From in front, from the side and from above. The drives hold up no more than before."""
    fly = holding(kilos, stands=False)
    fly.ok("move_tool", z=0.15)
    told = fly.arm.load_n
    fly.arm.wall = stops
    said = fly.no("move_tool", **to)
    assert says in said and "carries" not in said, said
    assert fly.arm.load_n == pytest.approx(told, abs=1.0)
    stood = fly.arm.point
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(stood, abs=0.003), "and it stays there"


def test_a_weight_is_told_from_what_stops_the_hand_by_where_that_takes_it() -> None:
    """Down, and where the thing drags on something or hangs far off the pads a little aside. The
    first four are how far off its place the arm stood in flights on our own engine."""
    fly = holding(1.0)
    fly.ok("move_tool", z=0.15)
    arm = verbs.Arm.of(fly.run(fly.arm.get_state()))
    assert arm is not None and arm.load_n is not None
    moves = fly.arm.levers(np.array(arm.q_sent))

    def told(*off_mm: float, least_n: float = 0.0) -> float | None:
        """What the drives are to hold up where the hand rests that far off its place, by what each
        joint gives way to."""
        off = np.array(off_mm) / 1000
        bent = arm.q_sent + moves.T @ np.linalg.solve(moves @ moves.T, off)
        rests = replace(arm, q=bent)
        goal = verbs._Goal(arm.at - off, arm.turn, (0, 90, 0), 0.2)
        return verbs._weighed(rests, rests, goal, STEP, least_n)[1]

    for off in ((-7, -6, -26), (-4, -8, -33), (-12, 0, -17), (-4, -2, -16), (0, 0, -20)):
        more = told(*off)
        assert more is not None and more > arm.load_n + 3, off
    for off in ((-30, 0, -10), (0, 25, -8), (20, 0, 0), (-4, 2, -1)):
        assert told(*off) is None, off
    less = told(0, 0, 8)
    assert less is not None and less < arm.load_n - 1, "it has become lighter"
    assert told(0, 0, 8, least_n=arm.load_n) is None, "or, sent down, stands on something"


def test_what_does_not_come_along_is_let_go_of_as_it_was_found() -> None:
    """The hand has closed on something that is fast, or heavier than the arm may carry."""
    fly = holding(4.0)
    said = fly.no("move_tool", z=0.07)
    assert "NOT reached" in said and "carries" not in said
    assert fly.arm.load_n == 0
    said = fly.no("move_tool", z=0.09)
    assert "NOT reached" in said and fly.arm.load_n == 0


@pytest.mark.parametrize("z", [0.05, 0.2])
def test_the_hand_lets_go_of_a_weight_without_a_jump(z: float) -> None:
    """Set down, where something else bears it from then on, and in the air."""
    fly = holding(2.3)
    fly.ok("move_tool", z=0.15)
    fly.ok("move_tool", z=z, speed=0.1)
    fly.ok("wait", seconds=1)
    assert fly.arm.load_n > 20
    stood, hand = fly.arm.tool[:3].copy(), every_step(fly.arm)
    fly.ok("gripper", action="open")
    assert fly.arm.load_n == 0 and len(hand) > 3
    assert max(math.dist(at, stood) for at in hand) < 0.003
    fly.ok("move_tool", z=0.25)
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.25], abs=verbs.ARRIVED_M)


class Loses(SolvedArm):
    """One that loses what it holds, or a part of it, as it comes above a height."""

    above, left = 0.2, (0.0, 0.0)

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        if self.grips and self.point[2] > self.above:
            self.kilos, self.thing_mm = self.left


def test_what_was_torn_out_of_the_hand_does_not_hang_on_it() -> None:
    fly = holding(1.0, Loses)
    fly.ok("move_tool", z=0.1)
    fly.arm.wall = lambda point: np.minimum(point, [9, 9, 0.45])  # a board over the empty hand
    for why in ("the gap went from 36 to 2 mm just past", "NOT reached"):
        said = fly.no("move_tool", z=0.55)
        assert why in said and "hangs" not in said and "carries" not in said, said


def test_a_weight_that_is_lost_is_held_up_no_longer() -> None:
    fly = holding(2.3, Loses)
    fly.ok("move_tool", z=0.1)
    assert fly.arm.load_n > 20
    said = fly.no("move_tool", z=0.4)
    assert "the gap went from 36 to 2 mm" in said and "carries" not in said
    stood = fly.arm.point.copy()
    fly.ok("wait", seconds=1)
    assert fly.arm.load_n == 0 and fly.arm.point == pytest.approx(stood, abs=0.003), "it rose"
    assert "carries" not in fly.ok("move_tool", z=0.35)
    assert fly.arm.point == pytest.approx([*stood[:2], 0.35], abs=verbs.ARRIVED_M)
    # while time passes, too, and a hand that still holds something else comes down to its place
    fly = holding(2.3, Loses)
    fly.ok("move_tool", z=0.1)
    fly.arm.above = 0.05  # type: ignore[attr-defined]
    fly.ok("wait", seconds=2)
    assert fly.arm.load_n == 0
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.1], abs=0.003)
    fly = holding(2.3, Loses)
    fly.arm.left = (0.2, 36.0)  # type: ignore[attr-defined]
    fly.ok("move_tool", z=0.1)
    assert carries(fly.ok("move_tool", z=0.35)) in (None, 0.2)
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.35], abs=0.003)


def test_only_a_weight_is_taken_for_one() -> None:
    """A table holds the hand up, and a wall holds it back: neither is the way a weight bends the
    arm, and an empty hand holds none."""
    arm = SolvedArm("joint", kilos=0.7, thing_mm=36)
    fly = Pilot(arm)
    fly.ok("move_tool", x=0.5, z=0.15)
    assert "pushed" not in fly.ok("gripper", action="close"), "it went down by the weight"
    fly.ok("move_tool", z=0.15)
    state = fly.run(arm.get_state())
    reads = verbs.Arm.of(state)
    assert reads is not None
    levers = arm.levers(np.array(arm.q))
    down = -(levers @ levers[2]) / np.linalg.norm(levers @ levers[2])
    assert down[2] < -0.7, "mostly down"

    def there(off: np.ndarray, **changed: Any) -> bool:
        return replace(reads, **changed).there(reads.at - off, reads.turn)

    assert there(0.012 * down) and there(0.018 * down)
    assert not there(0.012 * down, closed=False, closure=0.0), "an empty hand"
    assert not there(0.012 * down, closure=1.0), "closed on nothing"
    assert not there(0.025 * down), "more than a weight does"
    assert not there(np.array([0.0, 0.0, 0.008])), "held up from below"
    assert not there(np.array([-0.012, 0.0, -0.002])), "held back from in front"
    assert not there(np.array([0.0, 0.008, 0.0])), "held from the side"
    assert there(np.array([-0.003, 0.0, 0.003])), "near enough whatever keeps it"


def test_a_held_thing_that_is_pressed_onto_the_table_is_not_taken_for_a_weight() -> None:
    fly = Pilot(SolvedArm("joint", kilos=0.7, thing_mm=36, wall=floor(0.05)))
    fly.ok("move_tool", x=0.5, z=0.1)
    fly.ok("gripper", action="close")
    said = fly.no("move_tool", z=0.035)
    assert re.search(r"NOT reached, .* mm up from there, and holds there\.", said), said


def test_an_arm_that_runs_as_fast_as_it_can_is_not_called_blocked() -> None:
    """Where the line asks more of a joint than it has, the hand falls behind and even strays, and
    that ends by itself. Only the joints tell it from something in the way."""

    class Slow(FakeArm):
        speed, known = 0.18, True  # metres a second, less than a quarter of what is asked

        def _step(self, target: np.ndarray) -> None:
            was = self.tool.copy()
            super()._step(target)
            far = float(np.linalg.norm(self.tool[:3] - was[:3]))
            share = min(1.0, self.speed * STEP / max(far, 1e-9))
            self.tool = np.concatenate((was[:3] + share * (self.tool[:3] - was[:3]), was[3:]))

        async def get_state(self) -> RobotState:
            state = await super().get_state()
            ran = kinematics.SPEED_RAD_S[0] * self.t if self.known else 0.0
            q = [(ran + 1) % 2 - 1, *kinematics.START_RAD[1:]] if self.steps else None
            return state.model_copy(update={"extras": {**state.extras, "q": q}})

    assert "Reached" in Pilot(Slow()).ok("move_tool", y=0.3, speed=0.8)
    stopped = Slow()
    stopped.known = False
    assert "NOT reached" in Pilot(stopped).no("move_tool", y=0.3, speed=0.8)


@pytest.mark.parametrize(
    ("asked", "fingers", "across"),
    [
        # straight down: the pads part left and right, and at yaw 90 front and back
        ({"pitch": 90, "yaw": 0}, (0, 0, -1), (0, 1, 0)),
        ({"pitch": 90, "yaw": 90}, (0, 0, -1), (-1, 0, 0)),
        # level: forward, to the left, and with the pads one above the other
        ({"pitch": 0, "yaw": 0}, (1, 0, 0), (0, 1, 0)),
        ({"pitch": 0, "yaw": 90}, (0, 1, 0), (-1, 0, 0)),
        ({"pitch": 0, "yaw": 0, "roll": 90}, (1, 0, 0), (0, 0, 1)),
        # straight down roll is one more yaw, and nothing is above or below
        ({"pitch": 90, "yaw": 0, "roll": 90}, (0, 0, -1), (1, 0, 0)),
        # past straight down they lean back from the way yaw faces, not always toward the base
        ({"pitch": 120, "yaw": 0}, (-0.5, 0, -math.sqrt(0.75)), (0, 1, 0)),
        ({"pitch": 120, "yaw": 90}, (0, -0.5, -math.sqrt(0.75)), (-1, 0, 0)),
    ],
)
def test_the_angles_mean_what_the_card_says_at_both_extremes(
    asked: dict[str, float], fingers: tuple[float, ...], across: tuple[float, ...]
) -> None:
    fly = Pilot()
    said = fly.ok("move_tool", **asked)
    if fly.arm.sent:
        hand = g.matrix(np.array(fly.arm.sent[-1].params["tool"][3:]))
        assert np.linalg.norm(fly.arm.told(-1) - START) < 1e-4, "it turns about the tool point"
    else:  # straight down with yaw 0 is how it stood
        hand = g.matrix(fly.arm.commanded[3:])
    assert hand[:, 0] == pytest.approx(fingers, abs=1e-4)
    assert hand[:, 1] == pytest.approx(across, abs=1e-4)
    assert np.linalg.norm(point_in(said) - START) <= verbs.ARRIVED_M + 1e-3


def test_the_angles_read_back_are_the_ones_asked_for() -> None:
    for yaw in range(-170, 181, 35):
        for pitch in (-60, 0, 40, 85, 95, 130):
            for roll in (0, -45, 80):
                back = verbs.angles_of(verbs.rotation_of(yaw, pitch, roll))
                assert back[1:] == pytest.approx((pitch, roll), abs=1e-6)
                assert math.cos(math.radians(back[0] - yaw)) == pytest.approx(1)
        # straight down there is one turn, about the vertical, and it is called yaw
        back = verbs.angles_of(verbs.rotation_of(yaw, 90, 20))
        assert back[1:] == pytest.approx((90, 0), abs=1e-6)
        assert math.cos(math.radians(back[0] - (yaw - 20))) == pytest.approx(1)
    assert verbs.angles_of(g.DOWN) == pytest.approx((0, 90, 0), abs=1e-9)
    # a turn past the half circle is said the short way, and the half circle in one way only
    assert verbs.angles_of(verbs.rotation_of(190, 90, 0))[0] == pytest.approx(-170)
    for yaw in (-180, -179.9, 179.9, 180):
        assert verbs._facing(verbs.rotation_of(yaw, 60, 0)) == "pitch 60, yaw 180"


def test_a_turn_keeps_the_name_the_pilot_gave_it() -> None:
    """Every turn has two, and a pilot who changes one number of three means the ones it gave."""

    def named(said: str) -> list[float]:
        found = re.search(r"pitch (-?\d+), yaw (-?\d+), roll (-?\d+), gripper", said)
        assert found is not None, said
        return [float(v) for v in found.groups()]

    fly = Pilot()
    said = fly.ok("move_tool", pitch=0, yaw=90, roll=180)
    assert named(said) == pytest.approx((0, 90, 180), abs=3.5)
    assert named(fly.ok("move_tool", pitch=30)) == pytest.approx((30, 90, 180), abs=3.5)
    fingers = g.matrix(fly.arm.commanded[3:])[:, 0]
    assert fingers == pytest.approx((0, math.cos(math.pi / 6), -0.5), abs=1e-4), "still left"
    assert named(fly.ok("move_tool", pitch=90)) == pytest.approx((90, 90, 180), abs=3.5)
    # fingers that point up have only the one name a call would take
    for like in (None, (0.0, 170.0, 0.0)):
        assert verbs.angles_of(verbs.rotation_of(0, -20, 180), like) == pytest.approx((0, -20, 180))


def test_a_blocked_move_ends_there_and_says_how_far_short_and_which_way() -> None:
    fly = Pilot(FakeArm(wall=floor(0.1)))
    result = fly("move_tool", y=0.05, z=0.0, speed=0.2)
    assert not result.ok
    said = result.summary
    assert re.match(r"NOT reached, took \d\.\d s: the arm stopped .*100 mm up from there", said)
    assert "from there, and holds there. Tool point (0.450, 0.0" in said
    assert "0.100), pitch 90" in said
    assert fly.arm.commanded == pytest.approx(fly.arm.tool), "and presses on nothing"
    # it did not run on into what stopped it: the last target is within the arm's own trailing, the
    # margin and one segment of where it stands
    past = fly.arm.point[2] - fly.arm.told(-1)[2]
    assert past <= 0.2 * kinematics.LAG_S + verbs.STALL_M + verbs.SEGMENT_M


def test_a_close_after_a_move_that_ended_short_finds_an_arm_that_is_let_off() -> None:
    """Fingers that are pressed onto something do not close, and an arm that goes on pressing tips
    over what stopped it."""
    fly = Pilot(FakeArm(wall=floor(0.1)))
    fly.no("move_tool", z=0.0)
    fly.ok("gripper", action="close")
    first = next(i for i in fly.arm.sent if i.params.get("closed"))
    assert first.params["steps"] == 1
    assert fly.arm.let_go == 1 and fly.arm.commanded[:3] == pytest.approx(
        fly.arm.tool[:3], abs=0.015
    )


@pytest.mark.parametrize(
    ("leads", "stuck"), [(False, None), (True, None), (True, 3), (True, 5), (False, 5)]
)
def test_a_turn_on_the_spot_is_held_against_where_the_joints_would_be_by_now(
    leads: bool, stuck: int | None
) -> None:
    """Each joint trails what it is sent on its own, so on the way the tool point leaves its place
    by two or three centimetres where none is sent ahead for it, and that is no reason to say that
    the arm stopped. A joint that something holds is one, and soon."""

    class Held(SolvedArm):
        def _step(self, target: np.ndarray) -> None:
            was = self.q
            super()._step(target)
            if stuck is not None and self.steps > held_from:
                self.q[stuck] = was[stuck]
                self.tool = kinematics.forward(self.q)

    held_from = 10**9
    fly = Pilot(Held("joint", leads=leads))
    fly.ok("move_tool", x=0.69, y=0.02, z=0.13, yaw=60)
    held_from = fly.arm.steps
    off: list[float] = []

    async def beside() -> None:
        off.append(float(np.linalg.norm(fly.arm.point - (0.69, 0.02, 0.13))))

    fly.arm.beside = beside
    result = fly("move_tool", pitch=30, yaw=22)
    if stuck is None:
        assert result.ok, result.summary
        assert max(off) > verbs.STALL_M, (
            "or this shows nothing: one ends too near its limit to lead"
        )
    else:
        assert not result.ok and cost_in(result.summary) < 0.7, result.summary


def test_joints_that_are_sent_ahead_keep_the_tool_point_where_the_hand_turns_about_it() -> None:
    swings = {}
    for leads in (False, True):
        fly = Pilot(SolvedArm("joint", leads=leads))
        fly.ok("move_tool", x=0.69, y=0.02, z=0.13, yaw=60)
        fly.ok("wait", seconds=1)
        off: list[float] = []

        async def beside(arm: FakeArm = fly.arm, off: list[float] = off) -> None:
            off.append(float(np.linalg.norm(arm.point - (0.69, 0.02, 0.13))))

        fly.arm.beside = beside
        fly.ok("move_tool", pitch=0, yaw=40)
        swings[leads] = max(off)
    assert swings[False] > 0.015 and swings[True] < 0.006


def test_only_where_the_arm_is_to_rest_is_a_joint_not_sent_ahead() -> None:
    """One sent ahead there would run past the end, and one that is not at a point it only passes
    would fall behind its line there."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool_path", waypoints=[{"y": 0.2}, {"z": 0.2}, {"z": 0.2, "grip": "close"}])
    moves = [i.params for i in fly.arm.sent if "speeds" in i.params and not i.params["closed"]]
    ends = [np.abs(move["speeds"][-1]).max() for move in moves]
    assert [i for i, speed in enumerate(ends) if speed == 0] == [len(ends) - 1]
    over = fly.arm.told(len(ends) - 1) - fly.arm.told(len(ends) - 2)
    assert over[2] < 0 and min(ends[:-1]) > 0.1


@pytest.mark.parametrize("inertia", [0.0, HEAVY])
@pytest.mark.parametrize("speed", [verbs.SPEED_M_S, verbs.SPEED_MAX_M_S])
def test_joints_that_are_sent_ahead_keep_to_their_rows_and_do_not_run_past_the_end(
    speed: float, inertia: float
) -> None:
    """What is sent is held for a whole step. Joints sent ahead by all of their lag ran 11 to 25 mm
    ahead of their rows here, and those with much to turn 9 to 13 mm past the end. On MuJoCo an
    arm that did so was said to have stopped there."""
    arm = SolvedArm("joint", inertia=inertia)
    fly = Pilot(arm)
    fly.ok("move_tool", x=0.5, y=-0.25, z=0.3)
    fly.ok("wait", seconds=1)
    first, went, rows = len(arm.sent), [], []

    async def beside() -> None:
        went.append(float(arm.point[1]))
        rows.append(float(arm.told(-1)[1]))

    arm.beside = beside
    fly.ok("move_tool", y=0.25, speed=speed)
    assert max(went) < 0.25 + 0.004
    middle = [i for i, row in enumerate(rows) if -0.05 < row < 0.10]
    assert len(middle) >= 2 and first + len(rows) == len(arm.sent)
    assert max(abs(went[i] - rows[i]) for i in middle) < 0.01


@pytest.mark.parametrize("asked", [{"y": 0.2}, {"yaw": 90}], ids=["a way", "a turn"])
def test_an_arm_that_runs_past_its_point_is_not_called_blocked(asked: dict[str, float]) -> None:
    """Drives that trail by less than was read bring a heavy arm ahead of where it was due, and
    past its point, from where it comes back by itself. While it goes further off nothing holds
    it."""
    off: list[tuple[float, float]] = []
    arm = SolvedArm("joint", inertia=HEAVY, lag=0.14)
    fly = Pilot(arm)
    assert fly.ok("move_tool", x=0.5, y=-0.2, z=0.3).startswith("Reached")
    fly.ok("wait", seconds=1)
    goal = np.array([0.5, 0.2 if "y" in asked else -0.2, 0.3])
    turn = verbs.rotation_of(asked.get("yaw", 0), 90, 0)

    async def beside() -> None:
        gone = g.angle_between(arm.tool[3:], turn)
        off.append((float(np.linalg.norm(arm.point - goal)), gone))

    arm.beside = beside
    assert fly.ok("move_tool", speed=0.5, **asked).startswith("Reached")
    which = 0 if "y" in asked else 1
    away = [b[which] - a[which] for a, b in pairwise(off)]
    assert max(away) > (0.005, 0.02)[which], ("it never went away from there again", off)


def test_a_move_of_the_joints_is_as_long_as_its_way_and_a_little_more() -> None:
    """Drives that trail cost no time where they are sent ahead for it, and what is left at the end
    is a few steps."""
    took = {}
    for leads in (False, True):
        fly = Pilot(SolvedArm("joint", leads=leads))
        took[leads] = cost_in(fly.ok("move_tool", y=0.3, z=0.2))
    assert took[True] <= took[False] - 0.3
    assert took[True] <= math.dist((0.0, START_HIGH), (0.3, 0.2)) / verbs.SPEED_M_S + 0.35


def test_a_move_away_from_what_blocked_it_is_not_called_blocked() -> None:
    fly = Pilot(FakeArm(wall=floor(0.1)))
    fly.no("move_tool", z=-0.3, speed=0.8)
    assert fly.arm.point[2] - fly.arm.told(-1)[2] > 0.15, "it was sent far past it"
    assert "Reached" in fly.ok("move_tool", z=0.3)


def test_a_touch_at_the_very_end_is_told_from_an_arrival() -> None:
    """Eight millimetres short is not 5: the hand rests on something, and the pilot is told."""
    fly = Pilot(FakeArm(wall=floor(0.108)))
    said = fly.no("move_tool", z=0.1)
    assert "8 mm up from there" in said
    assert fly.arm.t < 1.5, "an arm that has stopped is not waited for"


def test_a_hand_that_cannot_turn_is_blocked_too() -> None:
    class Stuck(FakeArm):
        def _step(self, target: np.ndarray) -> None:
            super()._step(target)
            self.tool = g.base_for_point(self.point, g.DOWN, g.pad_forward(self.closure))

    said = Pilot(Stuck()).no("move_tool", yaw=90)
    assert "the arm stopped at the point, turned 90 degrees off, and holds there." in said
    assert "give pitch, yaw and roll with the next move, or it keeps the ones it has" in said


def test_nothing_is_sent_for_a_move_to_where_it_is() -> None:
    fly = Pilot()
    assert "Reached, took 0.0 s" in fly.ok("move_tool", x=0.45, y=0, z=0.3, yaw=0, pitch=90)
    assert not fly.arm.sent


def test_a_refused_segment_is_passed_on_whole() -> None:
    why = "the arm cannot hold this pose here: turn the hand 40 degrees and ask again"
    fly = Pilot(FakeArm(refusals={3: why}))
    said = fly.no("move_tool", y=0.4)
    assert said.startswith(f"Stopped: {why}. Tool point (0.450, 0.")
    assert len(fly.arm.sent) == 3


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
def test_what_the_arm_cannot_do_is_refused_before_anything_moves(space: str) -> None:
    fly = Pilot(FakeArm(space=space))
    far = "he point is 0.18 m past the arm's reach. It goes with "
    said = fly.no("move_tool", x=0.95)
    assert said.startswith(f"Not moved. T{far}pitch 45, or with x 0.75. Tool point (0.450, 0."), (
        said
    )
    said = fly.no("move_tool_path", waypoints=[{"z": 0.2}, {"x": 0.95, "z": 0.3}, {"x": 0.4}])
    assert said.startswith(f"Not moved. Waypoint 2: t{far}"), said
    assert "with x 0.75 at waypoint 2. Tool point" in said
    assert not fly.arm.sent and fly.arm.t == 0


def advised(said: str, asked: list[dict[str, Any]]) -> Iterator[list[list[dict[str, Any]]]]:
    """For each thing a refusal says to do instead, the calls that do it, one after the other and
    each of them its waypoints, as a pilot would read them out of the words alone."""

    def numbers(text: str) -> dict[str, Any]:
        return {n: float(v) for n, v in re.findall(r"(x|y|z|yaw|pitch|roll) (-?[\d.]+)", text)}

    def changed(text: str) -> list[dict[str, Any]]:
        what, _, where = text.partition(" at waypoint")
        at = [int(n) - 1 for n in re.findall(r"\d+", where)] or [0]
        return [{**w, **numbers(what)} if n in at else w for n, w in enumerate(asked)]

    assert said.startswith("Not moved. "), said
    if found := re.search(r"\. With (.*) it goes, and that is the same grip\. Tool point", said):
        yield [changed(found[1])]
        return
    found = re.search(r"\. It goes (.*)\. Tool point", said)
    assert found is not None, said
    for way in found[1].split(", or "):
        if by := re.match(r"from the start pose: go to (.*), then ask for this again(.*)", way):
            yield [[numbers(by[1])], [{**asked[0], **numbers(by[2])}, *asked[1:]]]
        else:
            yield [changed(way)]


def asked_for(fly: Pilot, call: list[dict[str, Any]]) -> VerbResult:
    if len(call) > 1:
        return fly("move_tool_path", waypoints=call)
    return fly("move_tool", **call[0])


BEGAN = tuple(kinematics.START_RAD.tolist())
CORNERS = [
    # where chains of leaning moves ended that no straight line leads home from
    (1.97, 0.43, -1.67, -2.55, -2.86, 3.75, -1.98),
    # and one where turning every joint home at once would put the hand on the table
    (-1.42, 1.55, 1.23, -2.1, -2.85, 3.75, 1.03),
]


@pytest.mark.parametrize(
    ("q", "asked", "says"),
    [
        (BEGAN, [{"x": 0.45, "z": 0.2, "pitch": 0}], ["the same grip"]),
        (
            BEGAN,
            [{"z": 0.2}, {"x": 0.5, "z": 0.1, "pitch": 0}, {"z": 0.25, "yaw": -20}],
            ["the same grip"],
        ),
        (CORNERS[0], [{"pitch": 90}], ["the start pose"]),
    ],
)
def test_what_a_refusal_says_to_do_is_done_and_not_refused_in_its_turn(
    q: tuple[float, ...], asked: list[dict[str, Any]], says: list[str]
) -> None:
    first = Pilot(SolvedArm("joint", q=q))
    said = asked_for(first, asked).summary
    assert not first.arm.sent
    ways = list(advised(said, asked))
    assert len(ways) == len(says) and all(word in said for word in says), said
    for calls in ways:
        fly = Pilot(SolvedArm("joint", q=q))
        for call in calls:
            result = asked_for(fly, call)
            assert result.ok, (said, call, result.summary)


@pytest.mark.parametrize(
    ("asked", "loaded"),
    [
        ([{"x": 0.45, "z": 0.2, "pitch": 0}], True),
        ([{"z": 0.2, "grip": "close"}, {"x": 0.45, "pitch": 0}], True),
        # turned before it closes, the hand has the thing the other way round and turns nothing
        ([{"x": 0.45, "z": 0.2, "pitch": 0, "grip": "close"}, {"z": 0.25}], False),
    ],
)
def test_half_a_turn_is_not_the_same_to_what_the_hand_holds(
    asked: list[dict[str, Any]], loaded: bool
) -> None:
    """The pads change over and grip as before, but the thing between them turns too. So it is
    told, and beside it a way that leaves the thing the way it was asked for."""

    def holding() -> Pilot:
        fly = Pilot(SolvedArm("joint", thing_mm=30))
        if len(asked) == 1:
            fly.ok("gripper", action="close")
        return fly

    said = asked_for(holding(), asked).summary
    assert ("but then what the hand holds is the other way round" in said) is loaded, said
    assert ("the same grip" in said) is not loaded, said
    across, sides = verbs.rotation_of(0, 0, 0), []
    for calls in advised(said, asked):
        fly = holding()
        for call in calls:
            result = asked_for(fly, call)
            assert result.ok, (said, call, result.summary)
        sides.append(float(g.matrix(fly.arm.tool[3:])[:, 1] @ g.matrix(across)[:, 1]))
    assert [side > 0 for side in sides] == ([True, False] if loaded else [False]), said


def watched(arm: FakeArm) -> list[np.ndarray]:
    """Every turn the hand stands at from now on, after each of the tools' intents."""
    turns: list[np.ndarray] = []

    async def beside() -> None:
        turns.append(arm.tool[3:].copy())

    arm.beside = beside
    return turns


def went_by(said: str, turns: list[np.ndarray]) -> bool:
    """Whether the hand stood about where the words say that its half turn led. On the other way
    round it is a right angle from there and more."""
    found = re.search(r"the hand turned by way of pitch (-?\d+), yaw (-?\d+)", said)
    assert found is not None, said
    pitch, yaw = map(int, found.groups())
    return min(g.angle_between(t, verbs.rotation_of(yaw, pitch, 0)) for t in turns) < 0.3


@pytest.mark.parametrize("path", [False, True])
def test_half_a_turn_says_by_which_side_it_went(path: bool) -> None:
    """Neither way is the shorter, and what the hand holds swings through one side or the other."""
    arm = FakeArm()
    fly = Pilot(arm)
    fly.ok("move_tool", yaw=120)
    turns = watched(arm)
    if path:
        said = fly.ok("move_tool_path", waypoints=[{"z": 0.3}, {"yaw": -60}])
        assert "on the way to 2 the hand turned" in said, said
    else:
        said = fly.ok("move_tool", yaw=-60)
    assert went_by(said, turns), said
    assert "by way of" not in fly.ok("move_tool", yaw=100), "one way is plainly the shorter"


@pytest.mark.parametrize(
    ("space", "yaw", "to"),
    [("joint", 120, -60), ("joint", -150, 30), ("joint", 150, -35), ("abs_ik", 120, -60)],
)
def test_half_a_turn_goes_the_way_round_that_the_wrist_has_left(
    space: str, yaw: float, to: float
) -> None:
    """Both ways are as long, and only one of them is within the wrist's reach. Which one that is
    depends on what the arm did before, so the pilot cannot know."""
    arm = SolvedArm(space)
    fly = Pilot(arm)
    fly.ok("move_tool", x=0.5, y=-0.05, z=0.15, yaw=yaw)
    wrist, turns = float(arm.q[6]), watched(arm)
    said = fly.ok("move_tool", yaw=to)
    assert said.startswith("Reached") and cost_in(said) < 2.2, said
    assert went_by(said, turns), said
    assert g.angle_between(arm.tool[3:], verbs.rotation_of(to, 90, 0)) <= verbs.ARRIVED_RAD
    assert wrist * float(arm.q[6]) < 0, "it went by the middle of the wrist's range"
    assert arm.point == pytest.approx((0.5, -0.05, 0.15), abs=verbs.ARRIVED_M), "on the spot"


def test_the_other_way_round_is_never_the_first_one_again() -> None:
    """Which way an exact half turn goes is decided by a rounding, so both ways have to go by the
    same one. A hand's turn may be written with either sign."""
    at = np.array([0.5, -0.05, 0.15])
    for yaw in range(-180, 180):
        start, there = verbs.rotation_of(yaw, 90, 0), verbs.rotation_of(yaw + 180, 90, 0)
        for end in (there, -there):
            goal = verbs._Goal(at, end, (yaw + 180, 90, 0), 0.2)
            one, other = (
                verbs._laid_out(at, start, goal, 0.0, STEP, long_way=way) for way in (False, True)
            )
            assert g.angle_between(one.where(0.5)[1], other.where(0.5)[1]) > 3.1, yaw
            assert g.angle_between(other.where(1.0)[1], end) < 1e-6, yaw


@pytest.mark.parametrize("q", CORNERS)
def test_the_start_pose_is_refused_from_nowhere(q: tuple[float, ...]) -> None:
    arm = SolvedArm("joint", q=q)
    fly = Pilot(arm)

    def lowest() -> float:
        tips = g.point_ahead(arm.tool, g.pad_forward(arm.closure) + verbs.TIP_M)
        return float(min(tips[2], arm.tool[2]))

    async def beside() -> None:
        low.append(lowest())

    low, arm.beside = [lowest()], beside
    said = fly.ok("move_tool", **verbs.START)
    assert "by its joints and on a curve, since no straight line leads there" in said
    assert arm.point == pytest.approx(verbs.START_AT, abs=verbs.ARRIVED_M)
    assert min(low) > min(low[0], verbs.CLEAR_M) - 0.005, "no lower than it stood"


def test_a_chain_of_leaning_moves_never_ends_in_a_corner() -> None:
    """Whatever comes before, a refusal's own words are followed and not refused again, and the arm
    gets home: from every third state on a copy of the arm, which the chain goes on from."""
    dice = random.Random(3)
    fly = Pilot(SolvedArm("joint"))
    refused = 0
    for state in range(9):
        asked = [
            {
                "x": round(dice.uniform(0.35, 0.65), 2),
                "y": round(dice.uniform(-0.3, 0.3), 2),
                "z": round(dice.uniform(0.05, 0.3), 2),
                "pitch": dice.choice([75, 60, 45, 30, 15, 0]),
                "yaw": dice.randint(-90, 90),
                "roll": dice.choice([0, 180]),
            }
        ]
        result = asked_for(fly, asked)
        if not result.ok:
            refused += 1
            said = result.summary
            for call in next(advised(said, asked)):
                result = asked_for(fly, call)
                assert result.ok, (said, call, result.summary)
        if state % 3 == 2:
            home = Pilot(SolvedArm("joint", q=fly.arm.q))
            assert "Reached" in home.ok("move_tool", **verbs.START)
    assert 2 <= refused <= 7


def test_a_line_too_fast_for_a_joint_goes_as_asked_or_in_the_time_it_needs() -> None:
    """The simulator's own solver catches up by itself. Joints sent from here have nothing to catch
    up for them, so there the move takes longer, and either way it is not refused."""
    line = {}
    for space in ("abs_ik", "joint"):
        fly = Pilot(FakeArm(space=space))
        fly.ok("move_tool", x=0.5, y=0.2, z=0.15, yaw=90, pitch=0)
        given = ["joints" in intent.params for intent in fly.arm.sent]
        assert given[0] is (space == "joint")
        assert fly.arm.point == pytest.approx([0.5, 0.2, 0.15], abs=verbs.ARRIVED_M)
        there = [
            np.allclose(fly.arm.told(i), (0.5, 0.2, 0.15), atol=1e-4) for i in range(len(given))
        ]
        line[space] = sum(i.params["steps"] for i in fly.arm.sent[: there.index(True) + 1])
    assert line["joint"] >= line["abs_ik"] + 3


def test_the_joints_go_on_where_a_grip_moved_the_pads() -> None:
    """`FakeArm` holds every row of joints to its pose, so this fails where any leg after a grip is
    still the one laid out before it, for pads that were 14 mm further back."""
    fly = Pilot(FakeArm(space="joint", thing_mm=3))
    fly.ok(
        "move_tool_path",
        waypoints=[{"z": 0.1, "grip": "close"}, {"y": 0.2, "z": 0.2}, {"x": 0.55}, {"z": 0.15}],
    )
    sent = [intent.params for intent in fly.arm.sent]
    after = [p for i, p in enumerate(sent) if p["closed"] and fly.arm.told(i)[2] > 0.13]
    assert all("joints" in params for params in after[:5]) and len(after) > 5
    assert fly.arm.point == pytest.approx([0.55, 0.2, 0.15], abs=verbs.ARRIVED_M)


def test_a_path_that_cannot_go_on_after_a_grip_says_so_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pads have moved, and what the arm was just able to do it may not be any more."""
    laid = verbs._laid

    def short(start: Any, goals: Any, closure: float, *rest: Any) -> Any:
        if not closure:
            return laid(start, goals, closure, *rest)
        no = verbs._No("the point is 0.01 m past the arm's reach: turn the hand")
        no.waypoint = 1
        raise no

    monkeypatch.setattr(verbs, "_laid", short)
    fly = Pilot(FakeArm(space="joint", thing_mm=30))
    said = fly.no(
        "move_tool_path",
        waypoints=[{"z": 0.1, "grip": "close"}, {"z": 0.2}, {"y": 0.2}, {"z": 0.1}],
    )
    assert said.startswith(
        "Stopped at waypoint 1: from here the arm cannot go to waypoint 3, the point is 0.01 m "
        "past the arm's reach. Before that: closed on 30 mm at 1. Tool point (0.450, 0.000, 0."
    ), said
    assert "gripper closed at 30 mm" in said


def test_a_joint_at_its_limit_is_named_where_a_move_ends_short() -> None:
    class Folded(FakeArm):
        q6 = float(kinematics.LIMITS_RAD[5, 1]) - 0.01

        async def get_state(self) -> RobotState:
            state = await super().get_state()
            q = [*kinematics.START_RAD[:5], self.q6, 0.0] if self.steps else None
            return state.model_copy(update={"extras": {**state.extras, "q": q}})

    words = "Joint 6 is at its limit, so it may be the arm that goes no further"
    arm = Folded(wall=floor(0.1))
    assert words in Pilot(arm).no("move_tool", z=0.05)
    arm = Folded(wall=floor(0.1))
    arm.q6 = 2.0
    assert "limit" not in Pilot(arm).no("move_tool", z=0.05)


def test_the_forearm_hangs_as_low_behind_a_level_hand_as_the_card_says() -> None:
    rng, under = np.random.default_rng(5), {0: [0.0], 45: [0.0]}
    for pitch in [0, 45] * 60:
        x, y, z = rng.uniform((0.35, -0.4, 0.12), (0.7, 0.4, 0.4))
        turn = verbs.rotation_of(math.degrees(math.atan2(y, x)) + rng.uniform(-90, 90), pitch, 90)
        pose = g.base_for_point(np.array([x, y, z]), turn, g.pad_forward(0.0))
        solved = kinematics.inverse(pose, kinematics.START_RAD)
        if isinstance(solved, kinematics.Solved):
            fore, wrist = kinematics.link_points(solved.q)[4:6]
            # its skin is 6.5 cm from its middle, and near the elbow it is no longer behind the hand
            line = [fore + share * (wrist - fore) for share in np.linspace(0, 1, 21)]
            low = min(p[2] for p in line if math.dist(p[:2], (x, y)) < 0.45)
            under[pitch].append(100 * (z - low + 0.065))
    assert verbs.FOREARM_UNDER_CM - 6 < max(under[0]) <= verbs.FOREARM_UNDER_CM + 1
    assert max(under[45]) == 0.0


@pytest.mark.parametrize(
    ("verb", "params", "words"),
    [
        ("move_tool", {}, "give at least one of x, y, z, yaw, pitch and roll"),
        ("move_tool", {"speed": 0.1}, "give at least one of x, y, z, yaw, pitch and roll"),
        ("move_tool", {"x": 0.5, "speed": 3}, "speed: Input should be less than or equal to 0.8"),
        ("move_tool", {"x": float("nan")}, "x: Input should be a finite number"),
        ("move_tool", {"x": 0.5, "tilt": 3}, "tilt: Extra inputs are not permitted"),
        ("move_tool_path", {"waypoints": []}, "waypoints: List should have at least 1 item"),
        ("move_tool_path", {"waypoints": [{"speed": 0.1}]}, "waypoints.0: Value error, give at"),
        ("move_tool_path", {"waypoints": [{"z": 0.2}] * 7}, "at most 6 items"),
        ("gripper", {"action": "shut"}, "action: Input should be 'open' or 'close'"),
        ("wait", {"seconds": 60}, "seconds: Input should be less than or equal to 5"),
        ("zoom", {"camera": "top"}, "Field required"),
        ("locate", {"camera": "top", "points": [[1]]}, "points.0: List should have at least 2"),
    ],
)
def test_a_call_that_makes_no_sense_says_why(verb: str, params: Any, words: str) -> None:
    fly = Pilot()
    said = fly.no(verb, **params)
    assert said.startswith(f"invalid params for {verb}: ") and words in said, said
    assert not fly.arm.sent


# ── a path ───────────────────────────────────────────────────────────────────────────────────


def test_a_path_passes_the_points_between_and_stops_where_it_grips_and_at_the_end() -> None:
    fly = Pilot(FakeArm(thing_mm=30))
    said = fly.ok(
        "move_tool_path",
        waypoints=[
            {"x": 0.5, "y": 0.1, "z": 0.2, "yaw": 45},
            {"z": 0.04, "speed": 0.2, "grip": "close"},
            {"z": 0.25},
        ],
    )
    assert re.match(r"All 3 reached, took \d\.\d s; closed on 30 mm at 2\. Tool point \(0\.5", said)
    told = [fly.arm.told(i) for i, intent in enumerate(fly.arm.sent) if intent.kind == "pose"]
    assert any(np.linalg.norm(p - (0.5, 0.1, 0.2)) < 1e-4 for p in told)
    assert any(np.linalg.norm(p - (0.5, 0.1, 0.04)) < 1e-4 for p in told)
    # yaw, left out by the last two, stays as the first one had it
    last = np.array(fly.arm.sent[-1].params["tool"][3:])
    assert verbs.angles_of(last)[0] == pytest.approx(45, abs=0.01)
    assert fly.arm.sent[-1].params["closed"] is True, "a move keeps the gripper as it was told"


def test_passing_a_point_is_faster_than_stopping_at_it() -> None:
    way = [{"y": 0.2}, {"y": 0.2, "z": 0.1}, {"y": 0.0, "z": 0.1}]
    through, single = Pilot(), Pilot()
    through.ok("move_tool_path", waypoints=way)
    for point in way:
        single.ok("move_tool", **point)
    assert through.arm.t <= single.arm.t - 0.4
    assert np.linalg.norm(through.arm.point - single.arm.point) < 2 * verbs.ARRIVED_M


def test_a_path_ends_at_the_first_point_it_does_not_reach() -> None:
    fly = Pilot(FakeArm(wall=floor(0.1)))
    said = fly.no(
        "move_tool_path", waypoints=[{"z": 0.2}, {"z": 0.02, "speed": 0.1}, {"y": 0.3}, {"z": 0.3}]
    )
    assert said.startswith("Waypoint 2 NOT reached, took ")
    assert "80 mm up from there" in said and "Nothing after waypoint 2 was tried." in said
    assert all(abs(fly.arm.told(i)[1]) < 1e-4 for i in range(len(fly.arm.sent)))
    assert "The hand did not" not in said, "none was asked of it there"


@pytest.mark.parametrize("grip", ["open", "close"])
def test_an_answer_says_that_the_hand_did_nothing_at_a_place_it_did_not_reach(grip: str) -> None:
    """In our flights one put-down in five ended a little early, and eight times the next call
    carried the thing off again as if it had been let go of."""
    fly = Pilot(FakeArm(wall=floor(0.1)))
    said = fly.no("move_tool_path", waypoints=[{"z": 0.2}, {"z": 0.02, "grip": grip}, {"z": 0.3}])
    assert f"and holds there. The hand did not {grip}. Nothing after waypoint 2 was" in said
    assert not any(intent.kind == "gripper" for intent in fly.arm.sent)


class Drops(FakeArm):
    """A hand out of which slips what it holds above a height, all of it or to a thinner end."""

    def __init__(self, above: float, left_mm: float = 0.0, **options: Any) -> None:
        super().__init__(thing_mm=30, **options)
        self.above, self.left_mm = above, left_mm

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        if self.closed and self.closure >= self.held and self.point[2] > self.above:
            self.thing_mm = self.left_mm


def test_a_grip_that_slips_is_said_wherever_it_shows() -> None:
    fly = Pilot(Drops(0.2, left_mm=12))
    fly.ok("move_tool", z=0.05)
    fly.ok("gripper", action="close")
    assert "on the way the gap went from 30 to 12 mm" in fly.ok("move_tool", z=0.5, speed=0.2)


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
@pytest.mark.parametrize("shuts", [1 / 19, 0.55])
def test_a_move_ends_where_it_has_lost_what_it_held(space: str, shuts: float) -> None:
    """Going on would carry nothing, and cost the seconds for it. It ends in the step that shows it,
    says where the fingers last stood on something, and the arm presses on nowhere."""
    gone = r"the gap went from 30 to 2 mm just past \(0\.4[45]\d, 0\.000, (0\.1\d\d)\), so the "
    way = [{"z": 0.05, "grip": "close"}, {"z": 0.45}, {"y": 0.2}, {"z": 0.2, "grip": "open"}]
    fly = Pilot(Drops(0.1, space=space, shuts=shuts))
    said = fly.no("move_tool_path", waypoints=way)
    found = re.match(
        r"Nothing is held any more, took \d\.\d s: on the way to waypoint 2 " + gone + "path ends "
        r"there\. Nothing after waypoint 2 was tried\. Before that: closed on 30 mm at 1\. Tool ",
        said,
    )
    assert found is not None, said
    fingers = math.ceil((1 - 0.6) / shuts) + 1
    assert float(found[1]) == pytest.approx(0.1, abs=0.03)
    assert fly.arm.point[2] < 0.1 + (fingers + 3) * verbs.HOLDING_M_S * STEP
    stood = point_in(said[said.index("Tool point") :])
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(stood, abs=0.006) and fly.arm.closed
    # what it held as the call began counts too, in a single move and in a path
    stuck = r" It had shown no weight: [^.]*\." if space == "joint" else ""
    for call, words in (
        (("move_tool", {"z": 0.45}), r": " + gone + rf"move ends there\.{stuck} Tool "),
        (("move_tool_path", {"waypoints": [{"z": 0.06}, {"z": 0.45}]}), "waypoint 2 " + gone),
    ):
        fly = Pilot(Drops(0.1, space=space, shuts=shuts))
        fly.ok("move_tool", z=0.05)
        fly.ok("gripper", action="close")
        said = fly.no(call[0], **call[1])
        assert re.search(words, said) and "Before that" not in said, said


@pytest.mark.parametrize("thing_mm", [0.0, 2.3])
def test_a_path_ends_where_a_grip_closes_fully_and_may_hold_something_thin(thing_mm: float) -> None:
    way = [{"z": 0.15}, {"z": 0.05, "grip": "close"}, {"z": 0.3}, {"y": 0.2, "grip": "open"}]
    fly = Pilot(FakeArm(thing_mm=thing_mm))
    said = fly.no("move_tool_path", waypoints=way)
    assert re.match(
        r"Closed to 2 mm, on nothing at waypoint 2, took \d\.\d s, or on something thinner than "
        r"the reading can tell, so the path ends there: look which it is\. Nothing after "
        r"waypoint 2 was tried\. Tool point \(0\.450, 0\.000, 0\.0",
        said,
    ), said
    # telling a closed hand to close is no grip, and at the last waypoint nothing is left to try
    again = [{"z": 0.15, "grip": "close"}, {"y": 0.1}, {"y": 0.0}]
    assert "All 3 reached" in fly.ok("move_tool_path", waypoints=again)
    said = Pilot(FakeArm(thing_mm=thing_mm)).ok("move_tool_path", waypoints=way[:2])
    assert "; closed to 2 mm, on nothing at 2, or on something thinner than the reading" in said


def test_a_path_goes_on_with_something_thin_that_the_wrist_tells_of() -> None:
    """RoboLab's own fingers read shut on what is up to 13 mm thick, and turn the wrist with it."""
    way = [{"z": 0.05, "grip": "close"}, {"z": 0.3}, {"y": 0.2, "grip": "open"}]
    said = Pilot(SolvedArm("joint", thing_mm=1, wrist=THIN)).ok("move_tool_path", waypoints=way)
    assert "All 3 reached" in said and "; closed on something thin at 1; " in said, said
    lost = Pilot(Loses("joint", thing_mm=1, wrist=THIN)).no("move_tool_path", waypoints=way)
    assert re.search(
        r"^Nothing is held any more, took \d\.\d s: on the way to waypoint 2 the wrist read "
        r"nothing thin between the fingers any more just past "
        r"\(0\.36\d, -?0\.00\d, 0\.2\d\d\), so ",
        lost,
    ), lost


def misreads(arm: SolvedArm, steps: range, gap_mm: float | None = None) -> None:
    """In these steps from here on, and in no others, shut fingers read as if something were between
    them: by the wrist, which a push on the tips turns and a fast way through free air, or by their
    own gap."""
    feel, began = Wrist.feel.__get__(arm.reads), arm.steps

    def reads(*row: Any) -> None:
        feel(*row)
        now = arm.steps - began in steps
        arm.reads.pinches = now and gap_mm is None
        if now and gap_mm is not None:
            arm.closure = float(np.interp(gap_mm / 1000, g.PAD_GAP_M[::-1], g.PAD_CLOSURE[::-1]))

    arm.reads.feel = reads  # type: ignore[method-assign]


@pytest.mark.parametrize("gap_mm", [None, 3.0])
@pytest.mark.parametrize(
    ("verb", "asked"),
    [
        ("move_tool", {"y": 0.3, "pitch": 60}),
        ("move_tool_path", {"waypoints": [{"z": 0.35, "pitch": 60}, {"y": 0.1}]}),
    ],
)
def test_a_hand_that_is_shut_on_nothing_loses_nothing_on_its_way(
    verb: str, asked: dict[str, Any], gap_mm: float | None
) -> None:
    """In our practice flights 7 calls ended there, in 7 flights, and all of these were lost."""
    fly = Pilot(SolvedArm("joint"))
    assert "Closed to 2 mm, on nothing" in fly.ok("gripper", action="close")
    misreads(fly.arm, range(4, 10), gap_mm)
    said = fly.ok(verb, **asked)
    assert "eached" in said and "gripper closed at 2 mm, " in said and "thin" not in said, said


@pytest.mark.parametrize("gap_mm", [None, 3.0])
def test_what_a_hand_reads_that_was_shut_on_nothing_is_not_held_in_the_next_call_either(
    gap_mm: float | None,
) -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("gripper", action="close")
    misreads(fly.arm, range(4, 1000), gap_mm)
    for y in (0.1, 0.0):  # with the reading there as the second begins
        said = fly.ok("move_tool", y=y)
        assert f"gripper closed at {gap_mm or 2:.0f} mm, " in said and "thin" not in said, said
    misreads(fly.arm, range(5), gap_mm)
    said = fly.ok("move_tool", y=0.1)
    assert "gripper closed at 2 mm, " in said and "thin" not in said, said


def test_what_was_lost_is_not_lost_once_more_in_the_next_call() -> None:
    """The wrist has yet to tell then whether something thin is left. In our practice flights 2 of
    the 5 answers that told of something thin which was not there came right after a loss."""
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.1)
    assert "the gap went from 36 to 2 mm" in fly.no("move_tool", z=0.4)
    assert fly.arm.reads.pinches is None
    misreads(fly.arm, range(5, 11))
    said = fly.ok("move_tool", x=0.4, y=0.2, z=0.45)
    assert "Reached" in said and "gripper closed at 2 mm, " in said and "thin" not in said, said


def test_a_hand_that_has_run_shut_after_a_loss_is_empty_and_one_on_something_else_is_not() -> None:
    """In our practice flights a hand that had lost what it held was called closed on something
    thin, and the next `take` was refused for that 13 times."""
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.1)
    assert "the gap went from 36 to 2 mm" in fly.no("move_tool", z=0.4)
    fly.arm.wrist[4:] = 0, 6, 0  # as it reads where something thin is between the pads
    assert "thin" not in fly("move_tool", y=0.1).summary
    assert verbs._MEMORIES[fly.arm.move_lock].bare
    # a part of it may be left between the pads, and the hand holds that
    fly = holding(0.5, Loses)
    fly.arm.left = (0.1, 12.0)  # type: ignore[attr-defined]
    fly.ok("move_tool", z=0.1)
    assert "the gap went from 36 to 12 mm" in fly.ok("move_tool", z=0.4)
    assert not verbs._MEMORIES[fly.arm.move_lock].bare


def test_a_hand_that_was_shut_on_nothing_holds_what_it_closes_on_next() -> None:
    fly = Pilot(SolvedArm("joint", wrist=THIN))
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=0.2)
    fly.ok("gripper", action="open")
    fly.arm.thing_mm = 1
    assert fly.ok("gripper", action="close").startswith("Closed on something thin, ")
    assert "closed at 2 mm, on something thin, " in fly.ok("move_tool", z=0.3)
    fly.arm.thing_mm = 0
    assert "the wrist read nothing thin between the fingers any more" in fly.no("move_tool", z=0.1)


def test_what_has_forced_shut_fingers_apart_is_held_from_the_next_call_on() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("gripper", action="close")
    fly.ok("move_tool", z=0.2)
    fly.arm.thing_mm = 30
    fly.arm.closure = fly.arm.held
    assert "gripper closed at 30 mm" in fly.ok("move_tool", z=0.3)
    fly.arm.thing_mm = 0
    assert "the gap went from 30 to 2 mm just past" in fly.no("move_tool", z=0.1)


def test_what_had_shown_no_weight_may_never_have_been_held() -> None:
    """Fingers that stop on nothing go on closing as the arm moves. In our practice flights 25 of 83
    answers were of such a hand where no weight had been told, and 3 of 46 where one had."""
    fly = Pilot(Loses("joint", thing_mm=24))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.05)
    fly.ok("gripper", action="close")
    for call, params in (
        ("move_tool", {"z": 0.4}),
        ("move_tool_path", {"waypoints": [{"z": 0.1}, {"z": 0.4}]}),
    ):
        said = fly.no(call, **params)
        assert " ends there. It had shown no weight: the fingers may only have stuck, " in said
        assert "stuck" not in fly.ok("move_tool", z=0.1), "nothing is lost there"
        fly.ok("gripper", action="open")
        fly.arm.thing_mm = 24
        fly.ok("gripper", action="close")
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.1)
    said = fly.no("move_tool", z=0.4)
    assert "Nothing is held any more" in said and "stuck" not in said, said


@pytest.mark.parametrize("high", [0.008, 0.016])
def test_a_weight_that_was_told_has_shown_whatever_pushed_the_arm_up_since(high: float) -> None:
    """A move that ends on something forgets how heavy the thing is, and not that it is there."""
    fly = holding(0.5, Loses, stands=False)
    fly.arm.above = 9.0  # type: ignore[attr-defined]
    assert "carries about 0.5 kg" in fly.ok("move_tool", z=0.2)
    fly.arm.wall = lambda p: np.array(
        [p[0], p[1], max(p[2], 0.2 + high * min((p[0] - 0.52) / 0.05, 1.0))]
    )
    assert f"{1000 * high:.0f} mm up from there" in fly.no("move_tool", x=0.6)
    fly.arm.wall, fly.arm.above = lambda p: p, 0.0  # type: ignore[attr-defined]
    said = fly.no("move_tool", x=0.5, y=0.1)
    assert "Nothing is held any more" in said and "stuck" not in said, said


@pytest.mark.parametrize("verb", ["move_tool", "carry"])
def test_fingers_that_read_shut_on_something_thin_did_not_only_stick(verb: str) -> None:
    """They have closed all the way, and what the wrist told of there weighs little."""
    fly = Pilot(Loses("joint", thing_mm=1, wrist=THIN))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.05)
    assert "Closed on something thin" in fly.ok("gripper", action="close")
    said = fly.no(verb, x=0.5, y=0.1, z=0.4)
    assert re.match("Nothing is held any more|What the hand held is gone", said), said
    assert "stuck" not in said, said


def test_a_rim_of_three_millimetres_is_held() -> None:
    fly = Pilot(FakeArm(thing_mm=3))
    said = fly.ok("move_tool_path", waypoints=[{"z": 0.05, "grip": "close"}, {"z": 0.3}])
    assert "All 2 reached" in said and "closed on 3 mm at 1. Tool" in said


def test_with_something_in_the_hand_a_move_is_slower_unless_it_is_told_a_speed() -> None:
    def fastest(fly: Pilot, verb: str, **params: Any) -> list[float]:
        """The longest stride with the hand told open and with it closed, metres a second."""
        fly.arm.sent.clear()
        was = fly.arm.commanded[:3]
        fly.ok(verb, **params)
        most = {False: 0.0, True: 0.0}
        for intent in fly.arm.sent:
            if intent.kind == "pose":
                to, steps = np.array(intent.params["tool"][:3]), intent.params["steps"]
                far = float(np.linalg.norm(to - was)) / steps / STEP
                most[intent.params["closed"]] = max(most[intent.params["closed"]], far)
                was = to
        return [round(most[False], 1), round(most[True], 1)]

    fly = Pilot(FakeArm(thing_mm=30))
    assert fastest(fly, "move_tool", y=0.3) == [0.5, 0]
    fly.ok("gripper", action="close")
    assert fastest(fly, "move_tool", y=0) == [0, 0.3]
    assert fastest(fly, "move_tool", y=0.3, speed=0.6) == [0, 0.6]
    # what a path will have in the hand is not known before, so a close counts as a grip
    fly = Pilot(FakeArm(thing_mm=30))
    way = [{"z": 0.1, "grip": "close"}, {"z": 0.4}, {"y": 0.3, "grip": "open"}, {"y": 0}]
    assert fastest(fly, "move_tool_path", waypoints=way) == [0.5, 0.3]
    empty = Pilot()
    empty.ok("gripper", action="close")
    assert fastest(empty, "move_tool", y=0.3) == [0, 0.5], "closed on nothing it is free"


# ── the gripper, and waiting ─────────────────────────────────────────────────────────────────


def test_closing_says_what_the_gap_proves_and_what_it_does_not() -> None:
    fly = Pilot(FakeArm(thing_mm=31))
    said = fly.ok("gripper", action="close")
    assert said.startswith("Closed on 31 mm, took ") and cost_in(said) <= 1.1
    assert "something that thick is between the pads, or the fingers stick until" in said
    assert "If it lies loose, `take` from right here tells which, and a look tells what" in said
    assert "gripper closed at 31 mm" in said
    empty = Pilot()
    said = empty.ok("gripper", action="close")
    assert said.startswith("Closed to 2 mm, on nothing, took 1.")
    assert "or on something thinner than the reading can tell" in said


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
@pytest.mark.parametrize("thing_mm", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("pitch", [90, 60])
def test_the_tool_point_stays_while_the_fingers_close(
    space: str, thing_mm: float, pitch: float
) -> None:
    """The pads swing 14 mm forward as they close, and the hand draws back by as much. That takes no
    step more than the fingers do, and the next move goes on from there."""
    fly = Pilot(SolvedArm(space, thing_mm=thing_mm, shuts=0.14))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2, pitch=pitch)
    fly.ok("wait", seconds=1)
    stood, hand, points = fly.arm.point, fly.arm.tool[:3].copy(), []
    fly.arm.beside = beside = points_of(fly.arm, points)
    assert beside is not None
    began = fly.arm.steps
    fly.ok("gripper", action="close")
    off = np.linalg.norm(np.array(points) - stood, axis=1)
    # as the simulator's own solver moves the joints the hand still has up to 2 mm to go by then
    ends = 0.0015 if space == "joint" else 0.002
    assert off.max() < (0.003 if space == "joint" else 0.008) and off[-1] < ends
    drawn = g.pad_forward(fly.arm.closure) - g.pad_forward(0.0)
    assert np.linalg.norm(fly.arm.tool[:3] - hand) == pytest.approx(drawn, abs=ends)
    shut = math.ceil(fly.arm.closure / 0.14)
    assert fly.arm.steps - began == shut + verbs.GRIP_STILL_STEPS
    fly.ok("move_tool", z=0.3)
    assert fly.arm.point[:2] == pytest.approx(stood[:2], abs=0.003)


def points_of(arm: FakeArm, points: list[np.ndarray]) -> Callable[[], Any]:
    async def beside() -> None:
        points.append(arm.point)

    return beside


@pytest.mark.parametrize("shuts", [0.14, 0.55])
@pytest.mark.parametrize(("thing_mm", "high"), [(0.0, 0.021), (20.0, 0.021), (20.0, 0.027)])
def test_tips_that_stand_on_a_table_are_lifted_off_it_until_the_fingers_have_closed(
    shuts: float, thing_mm: float, high: float
) -> None:
    """Tips that touch a table stop the fingers wide open, and there they stay until the hand
    rises."""
    fly = Pilot(SolvedArm("joint", thing_mm=thing_mm, shuts=shuts, tips_on=0.0))
    fly.ok("move_tool", x=0.5, y=0.1, z=high)
    fly.ok("wait", seconds=1)
    said = fly.ok("gripper", action="close")
    assert f"losed {'on' if thing_mm else 'to'} {thing_mm or 2:.0f} mm" in said, said
    assert cost_in(said) <= 0.8
    assert high - 0.009 <= fly.arm.point[2] <= high + 0.002


@pytest.mark.parametrize("thing_mm", [20.0, 45.0, 75.0])
def test_a_hand_whose_fingers_stand_on_a_thing_does_not_lift_it(thing_mm: float) -> None:
    """Fingers that shut in two steps are there before the hand is drawn back. It tries by 2 mm
    whether that lets them go on, takes those back, and leaves the thing where they met it."""
    arm = SolvedArm("joint", thing_mm=thing_mm, shuts=0.55)
    fly, hand = Pilot(arm), []
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2)
    fly.ok("wait", seconds=1)

    async def beside() -> None:
        hand.append((float(arm.tool[2]), arm.closure))

    arm.beside = beside
    fly.ok("gripper", action="close")
    met = next(i for i, (_, closure) in enumerate(hand) if closure == hand[-1][1])
    rose = [high - hand[met][0] for high, _ in hand[met:]]
    assert max(rose) < 0.0045 and abs(rose[-1]) < 0.0025, rose


class Rubs(SolvedArm):
    """An arm on springs over a table at z 0, that the tips of its fingers rub on: while they press
    on it with over a millimetre of its springs they stick. That fades over some steps once the
    hand is sent back, as a drive's push does."""

    def __init__(self, **options: Any) -> None:
        super().__init__("joint", wall=floor(verbs.TIP_M), **options)
        self.pressed_m = 0.0

    def _until_the_table(self) -> float:
        return self.closure if self.pressed_m > 0.001 else 1.0

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        sent = g.point_ahead(self.commanded, g.pad_forward(self.closure))
        self.pressed_m += (max(0.0, verbs.TIP_M - float(sent[2])) - self.pressed_m) / 2


@pytest.mark.parametrize("shuts", [0.14, 0.2, 0.3, 0.55])
@pytest.mark.parametrize("thing_mm", [0.0, 25.0, 45.0])
def test_a_closing_hand_gives_way_to_a_table_that_its_tips_stick_on(
    shuts: float, thing_mm: float
) -> None:
    """In 9 of 111 grips of our practice flights the fingers stood 57 to 61 mm apart at first and
    closed only as the hand rose, by when it held less of the thing, or nothing."""
    fly = Pilot(Rubs(thing_mm=thing_mm, shuts=shuts))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.021)
    fly.ok("wait", seconds=1)
    said = fly.ok("gripper", action="close")
    assert f"losed {'on' if thing_mm else 'to'} {thing_mm or 2:.0f} mm" in said, said
    assert fly.arm.pressed_m <= 0.001, "it went on pressing"
    assert 0.018 < fly.arm.point[2] < 0.023 and cost_in(said) <= 1.0


@pytest.mark.parametrize("shuts", [0.14, 0.3, 0.55])
@pytest.mark.parametrize("thing_mm", [0.0, 25.0, 66.0])
@pytest.mark.parametrize("low", [0.016, 0.0175])
def test_a_hand_that_was_sent_too_low_rises_off_its_tips_and_closes(
    shuts: float, thing_mm: float, low: float
) -> None:
    """It stands on them, and what it presses with holds the fingers. In our practice flights 7 of
    13 hops that began so with something thin set off with the fingers 74 to 85 mm apart, and they
    shut over its edge, or over nothing, as the hand went up."""
    fly = Pilot(Rubs(thing_mm=thing_mm, shuts=shuts))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.04)
    fly.ok("move_tool", z=low)
    fly.ok("wait", seconds=1)
    assert fly.arm.pressed_m > 0.001
    said = fly.ok("gripper", action="close")
    assert f"losed {'on' if thing_mm else 'to'} {thing_mm or 2:.0f} mm" in said, said
    assert 0.018 < fly.arm.point[2] < 0.023 and cost_in(said) <= 1.9


def test_a_hand_as_wide_as_what_is_jammed_in_it_comes_back_to_where_it_stood() -> None:
    """It rises by 2 mm to see whether that frees its tips, and takes those back."""
    fly = Pilot(SolvedArm("joint", thing_mm=84.0))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2)
    fly.ok("wait", seconds=1)
    said = fly.ok("gripper", action="close")
    assert "Told to close, still 84 mm open" in said and cost_in(said) <= 1.4, said
    fly.ok("wait", seconds=1)
    assert fly.arm.point[2] == pytest.approx(0.2, abs=0.001)


def test_where_the_arm_cannot_draw_the_hand_back_the_fingers_close_all_the_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly = Pilot(SolvedArm("joint", thing_mm=30))
    monkeypatch.setattr(kinematics, "follow", lambda *_: kinematics.Unreachable("too far"))
    assert "Closed on 30 mm" in fly.ok("gripper", action="close")
    assert {i.kind for i in fly.arm.sent} == {"gripper"}


def slippery_table(point: np.ndarray) -> np.ndarray:
    """One 25 mm below the tool point of a hand that pushes it, on which the hand slides."""
    into = max(0.0, 0.025 - point[2])
    return np.array([point[0] + into, point[1], point[2] + into])


@pytest.mark.parametrize("space", [None, "joint"])
def test_a_hand_pushed_away_while_it_closes_is_told_so(space: str | None) -> None:
    """What does not give way between the pads moves the hand, and the state line alone would read
    as if it had been aimed there."""

    def flies(wall: Callable[[FakeArm, np.ndarray], np.ndarray]) -> Pilot:
        arm = FakeArm(thing_mm=31, space=space)
        arm.wall = lambda point: wall(arm, point)
        return Pilot(arm)

    def aside(arm: FakeArm, point: np.ndarray) -> np.ndarray:
        """A thing that stands fast, 11 mm to the left of the middle of the open hand."""
        left = max(point[1], 0.011 * min(1.0, arm.closure / arm.held))
        return np.array([point[0], left, point[2]])

    fly = flies(aside)
    fly.ok("move_tool", z=0.025)
    fly.ok("wait", seconds=1)
    said = fly.ok("gripper", action="close")
    pushed = "omething pushed the hand 11 mm left meanwhile"
    assert f"a look tells what it is. S{pushed}. Tool point " in said, said
    assert "pushed" not in fly.ok("gripper", action="open"), "letting go pushes nothing"
    way = [{"z": 0.025, "grip": "close"}, {"z": 0.2}]
    said = flies(aside)("move_tool_path", waypoints=way).summary
    assert f"closed on 31 mm at 1, and s{pushed}. Tool" in said, said
    # over a table that the pads would swing into, or with room below it, the hand stays
    for wall in (lambda _, point: slippery_table(point), lambda _, point: point):
        said = flies(wall).ok("move_tool_path", waypoints=way)
        assert "closed on 31 mm at 1. Tool" in said, said


class Sticks(FakeArm):
    """Fingers that stop on nothing at a gap, as RoboLab's own do at times, stay there however long
    they are waited for, and go on when the arm moves."""

    def __init__(self, at_mm: float, **options: Any) -> None:
        super().__init__(**options)
        self.at = float(np.interp(at_mm / 1000, g.PAD_GAP_M[::-1], g.PAD_CLOSURE[::-1]))
        self.free = False

    def _step(self, target: np.ndarray) -> None:
        was = self.tool.copy()
        super()._step(target)
        moved = float(np.linalg.norm(self.tool[:3] - was[:3])) > 3e-3
        self.free = self.free or (self.closed and moved)
        if self.closed and not self.free:
            self.closure = min(self.closure, self.at)


def test_fingers_that_stick_are_not_taken_for_a_grip() -> None:
    fly = Pilot(Sticks(40))
    said = fly.ok("gripper", action="close")
    assert said.startswith("Closed on 40 mm, took ")
    assert "or the fingers stick until the arm moves. If it lies loose, `take` from right" in said
    sent = len(fly.arm.sent)
    said = fly.ok("gripper", action="close")
    assert said.startswith("Nothing sent: it is closing already. Fingers that stick go on as ")
    assert len(fly.arm.sent) == sent
    said = fly.no("move_tool", z=0.4)
    assert "the gap went from 40 to 2 mm just past (0.450, 0.000, 0.3" in said
    assert "so the move ends there" in said and "gripper closed at 2 mm" in said


@pytest.mark.parametrize("space", ["abs_ik", "joint"])
def test_a_move_ends_with_fingers_that_have_stopped(space: str) -> None:
    """The gap after a short lift is what tells a grip from fingers that had only stuck, so it is
    not read while they still close. The joints of the lift go on fitting its line meanwhile, which
    `FakeArm` looks at in every row."""
    fly = Pilot(Sticks(84, thing_mm=20, space=space))
    fly.ok("gripper", action="close")
    said = fly.ok("move_tool", z=0.32)
    assert "on the way the gap went from 84 to 20 mm" in said and "closed at 20 mm" in said
    assert fly.arm.point[2] == pytest.approx(0.32, abs=verbs.ARRIVED_M)
    fly = Pilot(Sticks(84, thing_mm=20, space=space))
    said = fly.ok(
        "move_tool_path", waypoints=[{"z": 0.2, "grip": "close"}, {"z": 0.23}, {"y": 0.1}]
    )
    assert "still 84 mm open at 1; on the way the gap went from 84 to 20 mm" in said
    assert fly.arm.point == pytest.approx((0.45, 0.1, 0.23), abs=verbs.ARRIVED_M)
    empty = Pilot(FakeArm(space=space))
    empty.ok("gripper", action="close")
    fly = Pilot(FakeArm(space=space))
    for one in (empty, fly):
        before = one.arm.t
        one.ok("move_tool", y=0.1)
        one.arm.took = one.arm.t - before  # type: ignore[attr-defined]
    assert empty.arm.took <= fly.arm.took + STEP, "no time where nothing closes"  # type: ignore[attr-defined]


def test_fingers_that_hardly_move_are_not_called_closed() -> None:
    fly = Pilot(Sticks(84))
    said = fly.ok("gripper", action="close")
    assert said.startswith("Told to close, still 84 mm open, took 0.2 s: the tips press on ")
    assert "or something as wide as the hand is jammed between them, which opening may not" in said
    assert " let go. Raise the hand 2 cm and look. Tool point" in said
    fly = Pilot(Sticks(84))
    said = fly.no("move_tool_path", waypoints=[{"z": 0.2, "grip": "close"}, {"z": 0.7}])
    assert "on the way to waypoint 2 the gap went from 84 to 2 mm just past (0.4" in said
    assert "Before that: told to close, still 84 mm open at 1." in said


def test_the_hand_stays_while_the_fingers_open_and_the_tool_point_goes_with_the_pads() -> None:
    """They draw back by 13.6 mm from what they held, and the palm comes no nearer to it. A move
    that follows aims the open pads and not where the closed ones were."""
    fly = Pilot()
    assert point_in(fly.ok("gripper", action="close")) == pytest.approx([0.45, 0, 0.3], abs=1e-3)
    hand = fly.arm.tool.copy()
    said = fly.ok("gripper", action="open")
    assert fly.arm.tool == pytest.approx(hand, abs=1e-3)
    assert point_in(said) == pytest.approx([0.45, 0.0, 0.30 + 0.01356], abs=1e-3)
    fly.ok("move_tool", z=0.2)
    assert fly.arm.point[2] == pytest.approx(0.2, abs=verbs.ARRIVED_M)


@pytest.mark.parametrize(("late", "quick"), [(0, 7), (4, 7), (4, 19)])
def test_fingers_that_begin_late_or_close_fast_are_judged_by_what_they_read(
    late: int, quick: int
) -> None:
    """RoboLab's own episode closes in 7 steps, and silos-0's gripper in 19."""

    class Fingers(FakeArm):
        def _step(self, target: np.ndarray) -> None:
            was, begun = self.closure, self.closed and self.steps >= late
            super()._step(target)
            held = 1.0 if not self.thing_mm else self.closure
            self.closure = min(max(held, was), was + 1 / quick) if begun else was

    said = Pilot(Fingers()).ok("gripper", action="close")
    assert said.startswith("Closed to 2 mm, on nothing, took "), said
    assert cost_in(said) == pytest.approx((late + quick + verbs.GRIP_STILL_STEPS) * STEP, abs=0.08)


def test_the_wrist_tells_something_thin_from_nothing_and_has_the_hand_back_by_then() -> None:
    fly = Pilot(SolvedArm("joint", thing_mm=1, wrist=THIN))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2, pitch=60)
    stood = fly.arm.point
    said = fly.ok("gripper", action="close")
    assert re.match(
        r"Closed on something thin, took [12]\.\d s, as the wrist reads: the fingers read shut on "
        r"what is up to 13 mm thick\. Tool point .*, gripper closed at 2 mm, on something thin, ",
        said,
    ), said
    assert fly.arm.point == pytest.approx(stood, abs=0.004), "15 mm off, but for what is sent"
    assert fly.ok("move_tool", z=0.3).startswith("Reached, ")
    fly.ok("gripper", action="open")
    fly.arm.thing_mm = 0.0
    said = fly.ok("gripper", action="close")
    assert said.startswith("Closed to 2 mm, on nothing, took 1.") and "thinner than the" in said


def test_how_many_joints_tell_what_pushes_goes_by_what_is_between_the_fingers() -> None:
    arm = verbs.Arm(0.0, START, g.DOWN, START, g.DOWN, 0.0, False)
    assert arm.tells == 7, "an open hand"
    assert replace(arm, closure=0.5, closed=True).tells == 4
    shut = replace(arm, closure=1.0, closed=True, pinches=None)
    assert shut.asks and shut.tells == 4 and not shut.holds
    assert replace(shut, pinches=True).tells == 4 and replace(shut, pinches=True).holds
    empty = replace(shut, pinches=False)
    assert empty.tells == 7 and not empty.holds and not empty.asks


def test_a_gripper_already_told_so_is_not_told_again() -> None:
    fly = Pilot(FakeArm(thing_mm=31))
    assert fly.ok("gripper", action="open").startswith("Nothing sent: it is open already.")
    fly.ok("gripper", action="close")
    sent = len(fly.arm.sent)
    assert fly.ok("gripper", action="close").startswith("Nothing sent: it is closing already.")
    assert len(fly.arm.sent) == sent
    said = fly.ok("gripper", action="open")
    assert said.startswith("Opened to 85 mm, took ") and cost_in(said) <= 1.1


def test_waiting_costs_what_was_asked_for() -> None:
    fly = Pilot()
    said = fly.ok("wait", seconds=1)
    assert said.startswith("Held, took 1.0 s. Tool point (0.450, 0.000, 0.300)")
    assert fly.arm.steps == 15


# ── ends that come from outside ──────────────────────────────────────────────────────────────

MOVES: list[tuple[str, dict[str, Any]]] = [
    ("move_tool", {"y": 0.4}),
    ("move_tool_path", {"waypoints": [{"y": 0.4}, {"y": 0.0, "grip": "close"}]}),
    ("gripper", {"action": "close"}),
    ("wait", {"seconds": 5}),
    ("travel", {"y": 0.4}),
    ("feel", {"y": 0.4}),
    ("take", {"y": 0.4}),
    ("carry", {"y": 0.4, "z": 0.35}),
    ("set_down", {}),
    ("lay_down", {"z": 0.02}),
    ("stand_up", {"x": 0.45, "y": 0.15, "z": 0.25}),
    ("give", {}),
    ("swing", {"x": 0.45, "y": 0.1, "z": 0.3, "degrees": 60}),
    ("tip_over", {"x": 0.45, "y": 0.4, "z": 0.2, "anyway": True}),
    ("push", {"y": 0.4}),
    ("press", {"y": 0.4}),
    ("wipe", {"y": 0.4}),
    ("pull", {"y": 0.4}),
    ("twist", {"degrees": 90}),
    ("look_at", {"x": 0.5, "y": 0.1, "z": 0.05, "yaw": 90, "pitch": 45}),
]


def arm_for(verb: str, limit: float = 60.0) -> FakeArm:
    """The arm, and in its hand what `give` and `stand_up` have to have there."""
    arm = FakeArm(limit=limit, hand=True)
    if verb in ("give", "stand_up"):
        arm.thing_mm, arm.closed = 40.0, True
        arm.closure = arm.held
    return arm


@pytest.mark.parametrize(("verb", "params"), MOVES)
def test_a_stop_ends_a_tool_between_two_segments(verb: str, params: dict[str, Any]) -> None:
    arm = arm_for(verb)
    fly = Pilot(arm)
    fly.ok("observe")

    async def beside() -> None:
        if len(arm.sent) == 3:
            await fly.executor.run_verb("stop", {})

    arm.beside = beside
    result = fly(verb, **params)
    assert not result.ok and result.data["ended_by"] == STOP_ENDED
    assert "a stop was sent while it ran, so nothing more was sent" in result.summary
    assert len(arm.sent) == 3


def test_a_stopped_arm_stays_where_its_answer_says_it_is() -> None:
    """It trails what it was sent by up to 16 cm, and whatever passes time next would let it run
    on there."""
    arm = FakeArm()
    fly = Pilot(arm)

    async def beside() -> None:
        if len(arm.sent) == 5:
            await fly.executor.run_verb("stop", {})

    arm.beside = beside
    said = fly.no("move_tool", y=0.4)
    assert np.linalg.norm(arm.told(-1) - arm.point) > 0.05, "it was on its way"
    stood = point_in(said)
    assert "Held" in fly.ok("wait", seconds=1)
    assert arm.point == pytest.approx(stood, abs=0.001)


@pytest.mark.parametrize(("verb", "params"), MOVES)
def test_the_end_of_the_episode_ends_a_tool_and_nothing_is_sent_after_it(
    verb: str, params: dict[str, Any]
) -> None:
    fly = Pilot(arm_for(verb, limit=0.4))
    fly.ok("observe")
    said = fly.no(verb, **params)
    assert said == verbs.ENDED and "it ended during this call. Write one closing sentence" in said
    sent = len(fly.arm.sent)
    looks: list[tuple[str, dict[str, Any]]] = [
        ("observe", {}),
        ("locate", {"camera": "top", "points": [[1, 1]]}),
        ("zoom", {"camera": "top", "u": 1, "v": 1}),
        ("report_state", {}),
        ("measure", {"camera": "top", "u": 1, "v": 1}),
        ("room", {"camera": "top", "u": 1, "v": 1, "length_cm": 5}),
    ]
    for name, given in looks + MOVES:
        assert EPISODE_OVER in fly.no(name, **given), name
    assert len(fly.arm.sent) == sent


def test_an_arm_that_cannot_be_read_is_not_moved() -> None:
    fly = Pilot()
    fly.arm.readable = False
    assert "is not a number, so no move can be worked out" in fly.no("move_tool", z=0.2)
    assert "is not a number" in fly.no("gripper", action="close")
    assert "The arm's reading is not a number now; 60.0 of 60 s left." in fly.ok("report_state")
    assert not fly.arm.sent


@pytest.mark.parametrize("closed", [False, True])
def test_a_wait_goes_without_a_reading_and_brings_the_next(closed: bool) -> None:
    """A reading is of the last step that was played, so for one that was no number to be read
    again some time has to pass, and nothing else would let it."""
    arm = FakeArm(thing_mm=30)
    fly = Pilot(arm)
    if closed:
        fly.ok("gripper", action="close")
    stood, arm.readable = arm.point, False
    said = fly.no("move_tool", z=0.2)
    assert "so no move can be worked out: a short wait reads it again. The arm's reading" in said
    said = fly.ok("wait", seconds=0.2)
    assert said.startswith("Held, took 0.2 s. The arm's reading is not a number now; "), said

    async def beside() -> None:
        arm.readable = True

    arm.beside = beside
    said = fly.ok("wait", seconds=1)
    assert said.startswith("Held, took 1.0 s. Tool point (0.450, 0.000, "), said
    assert arm.closed is closed and arm.point == pytest.approx(stood, abs=1e-6), "it held"
    assert "Reached" in fly.ok("move_tool", z=0.2)


def test_calls_asked_for_together_happen_one_after_the_other() -> None:
    """A move and the look after it can come in one reply, whatever the client does with them."""
    fly = Pilot()

    async def together() -> list[VerbResult]:
        run = fly.executor.run_verb
        return await asyncio.gather(
            run("move_tool", {"y": 0.3}), run("observe", {}), run("move_tool", {"y": 0.0})
        )

    there, look, back = fly.run(together())
    assert there.ok and look.ok and back.ok
    assert np.linalg.norm(point_in(look.summary) - (0.45, 0.3, 0.3)) <= verbs.ARRIVED_M + 1e-3


# ── looking ──────────────────────────────────────────────────────────────────────────────────


def test_a_look_names_the_pictures_and_says_where_the_tool_point_is_in_each() -> None:
    fly = Pilot()
    said = fly.ok("observe")
    assert said.startswith("frames captured from side, top; Tool point ")
    assert fly.pictures == [["side", "top"]]
    u, v, _ = g.pixel_of(fly.arm.cameras["side"], START)
    assert f"side: tool point at [{u:.0f}, {v:.0f}], +x runs up-left, +y down-left." in said
    # the one that looks straight down has the robot's right to its right, so forward is up
    fly.ok("move_tool", x=0.5, y=0.1)
    said = fly.ok("observe")
    assert re.search(r"top: tool point at \[\d+, \d+\], \+x runs up, \+y left\.", said), said


@pytest.mark.parametrize("name", [play.SHOULDER, play.WRIST])
def test_the_tool_points_pixel_shows_a_place_well_beside_the_one_below(name: str) -> None:
    """From 10 cm up, in both cameras where RoboLab has them, by as much as the card says or
    more. A pilot who went by that pixel would come down beside the thing."""
    fly = Pilot()
    fly.ok("move_tool", z=0.1)
    fly.ok("wait", seconds=1)
    hand = np.eye(4)
    hand[:3, :3], hand[:3, 3] = g.matrix(fly.arm.tool[3:]), fly.arm.tool[:3]
    pose = play.SHOULDER_POSE if name == play.SHOULDER else hand @ play.WRIST_POSE
    fly.arm.cameras = {name: seen_from(name, pose, play.FOCAL[name] / play.APERTURE[0] * 320)}
    pixel = re.search(r"tool point at \[(\d+), (\d+)\]", fly.ok("observe"))
    assert pixel is not None
    there = point_in(fly.ok("locate", camera=name, points=[[int(v) for v in pixel.groups()]]))
    assert there[2] == pytest.approx(0, abs=0.002), "it is the table's"
    beside = float(np.linalg.norm(there[:2] - fly.arm.point[:2]))
    assert beside >= verbs.BESIDE_CM / 100 - 0.005
    assert f"10 cm above a table, that is {verbs.BESIDE_CM} cm beside or more" in verbs.OBSERVE


def test_a_look_that_fails_says_why_and_what_to_do() -> None:
    fly = Pilot()
    fly.arm.camera_error = "the simulator would not show it"
    for _ in range(2):  # the first of a session, and one after a look that worked
        said = fly.no("observe")
        assert said.startswith(
            "No picture came: the simulator would not show it. Nothing has moved, so look again. "
            "Tool point (0.450, 0.000, 0.300), pitch 90"
        ), said
        fly.arm.camera_error = None
        assert "side: tool point at" in fly.ok("observe")
        fly.ok("wait", seconds=0.2)
        fly.arm.camera_error = "the simulator would not show it"


def test_a_close_up_does_not_hide_a_camera_that_gave_no_picture_the_last_time() -> None:
    fly = Pilot()
    fly.arm.camera_error, fly.arm.blind = "no picture came from top", "top"
    assert "No picture came from top." in fly.ok("observe") and fly.pictures[-1] == ["side"]
    fly.arm.camera_error, fly.arm.blind = None, ""
    fly.ok("zoom", camera="side", u=150, v=90, factor=3)
    fly.ok("observe")
    assert fly.pictures[-1] == ["side", "top", "close_up"]


def test_readings_that_are_no_numbers_are_called_unknown() -> None:
    fly = Pilot()
    fly.arm.readable = False
    said = fly.ok("observe")
    assert "The arm's reading is not a number now; 60.0 of 60 s left." in said
    assert "side: +x runs up-left, +y down-left." in said and "tool point" not in said
    fly = Pilot()
    lost = fly.arm.cameras["top"]
    fly.arm.cameras["top"] = replace(lost, pose=np.full((4, 4), np.nan))
    said = fly.ok("observe")
    assert "side: tool point at" in said
    assert (
        "top: the simulator gave no numbers for where this camera is, so its pixels cannot" in said
    )
    said = fly.no("locate", camera="top", points=[[100, 100]])
    assert said.startswith("The simulator gave no numbers for where this camera is")
    assert said.endswith("Look again, or use another camera.")
    assert "nan" not in fly.ok("locate", camera="side", points=[[100, 100]])


def test_pixels_are_read_in_the_picture_the_pilot_was_given() -> None:
    """And not in one that was taken since and never reached it."""
    fly = Pilot()
    fly.ok("observe")
    at = pixel(fly.arm.cameras["top"], (0.50, 0.10, 0.05))
    fly.ok("move_tool", y=0.2)
    fly.arm.cameras["top"] = looking("top", (0.4, 0.0, 0.8), (0.4, 0.0, 0.0))  # it stands elsewhere
    fly.run(fly.arm.look())
    said = fly.ok("locate", camera="top", points=[at])
    assert point_in(said) == pytest.approx((0.50, 0.10, 0.05), abs=0.004)
    assert "s old: what moved since is no longer there." in said


def test_observe_run_as_a_verb_over_mcp_takes_no_picture_that_nobody_sees() -> None:
    from types import SimpleNamespace

    from roboglot import mcp_server

    session: Any = SimpleNamespace(last_frames=[])
    fly = Pilot(on_frames=mcp_server._stash_frames(session))
    said = fly.no("observe")
    assert said == (
        "No picture was taken: run as a verb, observe cannot bring any. Call robot_observe."
    )
    assert fly.arm.last_look is None and not session.last_frames
    given: list[CameraFrame] = []

    async def robot_observe() -> VerbResult:
        mine = mcp_server._OBSERVED.set(given)
        try:
            return await fly.executor.run_verb("observe", {})
        finally:
            mcp_server._OBSERVED.reset(mine)

    assert fly.run(robot_observe()).ok and [frame.name for frame in given] == ["side", "top"]
    assert "table" not in fly.ok("locate", camera="top", points=[[100, 100]])


def test_an_axis_along_the_line_of_sight_runs_away_or_nearer() -> None:
    ahead = looking("ahead", (0.0, 0.0, 0.3), (1.0, 0.0, 0.3))
    assert verbs._runs(ahead, np.array([1.0, 0.0, 0.0])) == "away"
    assert verbs._runs(ahead, np.array([-1.0, 0.0, 0.0])) == "nearer"
    assert verbs._runs(ahead, np.array([0.0, 1.0, 0.0])) == "left"


def pixel(camera: Camera, point: Any) -> list[int]:
    u, v, _ = g.pixel_of(camera, np.array(point))
    return [round(u), round(v)]


def test_a_pixel_becomes_the_point_it_shows_and_back() -> None:
    fly = Pilot()
    fly.ok("observe")
    for name, camera in fly.arm.cameras.items():
        for point in ((0.50, 0.10, 0.05), (0.40, 0.10, 0.0), (0.60, 0.20, 0.0)):
            at = pixel(camera, point)
            said = fly.ok("locate", camera=name, points=[at])
            assert said.startswith(f"[{at[0]}, {at[1]}]: (") and "edge" not in said, said
            # half a pixel is up to 3 mm on the table from here
            assert point_in(said) == pytest.approx(point, abs=0.004)
            assert pixel(camera, point_in(said)) == at
            assert said.endswith("\n60.0 of 60 s left.")


def ends_at(said: str) -> tuple[list[int], list[float]]:
    """The pixel and the point at which an answer says that the nearer side ends."""
    found = re.search(r"on an edge: .* The nearer side ends at \[(\d+), (\d+)\]: (\(.*\))\.", said)
    assert found is not None, said
    return [int(found[1]), int(found[2])], [float(v) for v in point_in(found[3])]


def test_a_pixel_on_an_edge_says_so_and_where_the_nearer_side_ends() -> None:
    fly = Pilot()
    fly.ok("observe")
    # just off the block's edge, on the table beside it
    u, v = pixel(fly.arm.cameras["top"], (0.532, 0.10, 0.0))
    said = fly.ok("locate", camera="top", points=[[u, v]])
    assert "but on an edge: around it depths go from 0.55 to 0.60. The nearer side ends" in said
    last, point = ends_at(said)
    assert math.dist(last, (u, v)) <= verbs.EDGE_PX * 1.5
    assert point[2] == pytest.approx(0.05, abs=0.002)
    # the block's own last pixel: asked for itself it is still the same one
    assert ends_at(fly.ok("locate", camera="top", points=[last])) == (last, point)


def test_between_two_ends_lies_how_wide_a_thing_is() -> None:
    fly = Pilot()
    fly.ok("observe")
    camera = fly.arm.cameras["top"]
    a_pixel = 0.55 / float(camera.k[0, 0])
    for off in (-0.004, 0.0, 0.004):  # a pilot meets an outline by a pixel or two
        sides = [(0.50, 0.12 + off, 0.05), (0.50, 0.08 - off, 0.05)]
        ends = [
            ends_at(fly.ok("locate", camera="top", points=[pixel(camera, side)]))[1]
            for side in sides
        ]
        assert math.dist(ends[0], ends[1]) == pytest.approx(0.04, abs=2.1 * a_pixel), (off, ends)


def test_the_last_pixel_of_the_nearer_side_is_found_wherever_the_edge_lies() -> None:
    depth = np.full((40, 60), 0.60)
    depth[10:20, 30:34] = 0.50  # a rim four pixels wide
    assert verbs._last_of_nearer(depth, 36, 15) == (33, 15), "from the farther side"
    assert verbs._last_of_nearer(depth, 31, 15) == (30, 15), "from the nearer side"
    assert verbs._last_of_nearer(depth, 34, 21) == (33, 19), "from beyond a corner"
    depth[:, :2] = 0.40  # and one at the picture's border
    assert verbs._last_of_nearer(depth, 0, 0) == (1, 0)
    assert verbs._last_of_nearer(depth, 3, 39) == (1, 39)
    depth[:, 50:] = np.inf  # beyond the farther side there is nothing
    assert verbs._last_of_nearer(depth, 48, 5) == (49, 5)
    depth[:, 50:] = 0.0
    assert verbs._last_of_nearer(depth, 48, 5) == (49, 5)


def test_a_steep_surface_is_no_edge_and_a_step_is() -> None:
    steep = looking("steep", (0.0, 0.0, 0.10), (1.0, 0.0, 0.0))  # the table, almost edge on
    patch = verbs._around(steep.depth, 40, 120)
    assert patch.max() > 1.1 * patch.min(), "the depth runs away across the patch"
    assert verbs._off_plane(patch) < 0.002
    step = np.full((7, 7), 0.50)
    step[:, 4:] = 0.53
    assert verbs._off_plane(step) > verbs.EDGE_M


def test_locate_says_what_it_cannot_answer() -> None:
    fly = Pilot()
    said = fly.no("locate", camera="top", points=[[1, 1]])
    assert said == "There is no picture yet: observe first."
    fly.arm.cameras["sky"] = looking("sky", (0.0, 0.0, 0.5), (1.0, 0.0, 2.0))
    fly.ok("observe")
    said = fly.no("locate", camera="left", points=[[1, 1]])
    assert said == "There is no camera 'left': the last look has side, top, sky."
    said = fly.no("locate", camera="sky", points=[[100, 100], [400, 10]])
    assert "[100, 100]: nothing within the camera's range." in said
    assert "[400, 10]: outside the picture, which is 320 by 180." in said
    # one that shows something is worth an answer beside one that does not
    assert fly("locate", camera="top", points=[[400, 10], [100, 100]]).ok


def test_locate_says_how_old_the_picture_is() -> None:
    fly = Pilot()
    fly.ok("observe")
    fly.ok("move_tool", y=0.2)
    said = fly.ok("locate", camera="top", points=[[100, 100]])
    old = f"The picture is {fly.arm.t:.1f} s old: what moved since is no longer there.\n"
    assert said.startswith(old)
    fly.ok("observe")
    assert "old" not in fly.ok("locate", camera="top", points=[[100, 100]])


def test_a_close_up_comes_alone_until_something_moves_and_gives_the_same_points() -> None:
    fly = Pilot()
    fly.ok("observe")
    u, v = pixel(fly.arm.cameras["side"], (0.50, 0.10, 0.05))
    said = fly.ok("zoom", camera="side", u=u, v=v, factor=4)
    window = fly.arm.window
    assert window is not None
    assert said == (
        f"close_up is side from [{window.left}, {window.top}] to [{window.left + 80}, "
        f"{window.top + 45}], 4 times larger: observe to see it."
    )
    refused = fly.no("locate", camera="close_up", points=[[1, 1]])
    assert refused.startswith("You have not seen this close_up: zoom sets one, and the next ")
    said = fly.ok("observe")
    assert fly.pictures[-1] == ["close_up"], "the others have not changed"
    assert "close_up: side from [" in said
    # the same thing through the close-up and through the picture it was cut from
    cu, cv = (round(c) for c in verbs.into(window, u, v))
    assert window.source(cu, cv) == pytest.approx((u, v), abs=0.5)
    near = point_in(fly.ok("locate", camera="close_up", points=[[cu, cv]]))
    whole = point_in(fly.ok("locate", camera="side", points=[[u, v]]))
    assert near == pytest.approx(whole, abs=0.002)
    fly.ok("move_tool", z=0.25)
    fly.ok("zoom", camera="side", u=u, v=v, factor=3.5)
    assert "You have not seen this close_up" in fly.no("locate", camera="close_up", points=[[1, 1]])
    assert "4 times larger" in fly.ok("observe")
    assert fly.pictures[-1] == ["side", "top", "close_up"], "the arm has moved since the last look"
    assert fly("locate", camera="close_up", points=[[1, 1]]).ok
    # and it comes with that one look
    fly.ok("move_tool", z=0.2)
    fly.ok("observe")
    assert fly.pictures[-1] == ["side", "top"]
    assert "You have not seen this close_up" in fly.no("locate", camera="close_up", points=[[1, 1]])


def test_a_look_with_nothing_moved_since_the_last_answers_in_words() -> None:
    fly = Pilot()
    fly.ok("observe")
    assert fly.pictures == [["side", "top"]]
    said = fly.ok("observe")
    assert said.startswith("Nothing has moved since your last look: its pictures still hold. Tool")
    assert len(fly.pictures) == 1
    fly.ok("wait", seconds=0.2)  # the scene may have
    fly.ok("observe")
    assert fly.pictures == [["side", "top"]] * 2


def test_a_grip_alone_is_a_waypoint_where_the_hand_stands() -> None:
    fly = Pilot(FakeArm(thing_mm=30))
    said = fly.ok("move_tool_path", waypoints=[{"grip": "close"}, {"z": 0.35}, {"grip": "open"}])
    assert "closed on 30 mm at 1" in said and "opened to 85 mm at 3" in said
    assert fly.arm.point[:2] == pytest.approx((0.45, 0.0), abs=verbs.ARRIVED_M)


def test_an_edge_in_a_close_up_is_answered_in_the_close_ups_own_pixels() -> None:
    fly = Pilot()
    fly.ok("observe")
    u, v = pixel(fly.arm.cameras["top"], (0.532, 0.10, 0.0))
    fly.ok("zoom", camera="top", u=u, v=v, factor=8)
    window = fly.arm.window
    assert window is not None
    fly.ok("observe")
    cu, cv = verbs.into(window, u, v)
    said = fly.ok("locate", camera="close_up", points=[[cu, cv]])
    last, point = ends_at(said)
    assert math.dist(last, (cu, cv)) <= 8 * verbs.EDGE_PX * 1.5
    assert point[2] == pytest.approx(0.05, abs=0.002)
    assert ends_at(fly.ok("locate", camera="close_up", points=[last]))[1] == point


def test_a_close_up_stays_inside_its_picture_and_can_be_made_from_one() -> None:
    fly = Pilot()
    assert fly.no("zoom", camera="top", u=1, v=1) == "There is no picture yet: observe first."
    fly.ok("observe")
    fly.ok("zoom", camera="top", u=0, v=179, factor=2)
    assert fly.arm.window == g.Window("top", 0, 90, 160, 90, 2)
    fly.ok("observe")
    fly.ok("zoom", camera="close_up", u=319, v=0, factor=4)
    window = fly.arm.window
    assert window is not None and window.camera == "top"
    assert (window.left, window.top) == pytest.approx((120, 67), abs=1)
    assert "outside the picture, which is 320 by 180" in fly.no("zoom", camera="top", u=320, v=0)
    assert "There is no camera 'left'" in fly.no("zoom", camera="left", u=1, v=1)


def test_a_dry_run_shows_the_pictures_and_moves_nothing() -> None:
    fly = Pilot(dry_run=True)
    assert "60.0 of 60 s left" in fly.ok("observe")
    assert fly.pictures == [["side", "top"]]
    fly("move_tool", z=0.2)
    fly("zoom", camera="top", u=1, v=1)
    assert not fly.arm.sent


# ── the cards ────────────────────────────────────────────────────────────────────────────────


def test_the_tools_are_the_contracts_and_each_says_whether_it_moves() -> None:
    tools = verbs.robolab_verbs()
    looks = ["observe", "locate", "zoom", "report_state"]
    looks += [one.name for one in MOVEMENTS if one.looks]
    moves = ["move_tool", "move_tool_path", "gripper", "wait"]
    moves += [one.name for one in MOVEMENTS if not one.looks]
    assert list(tools) == [*looks, *moves]
    assert [name for name, verb in tools.items() if verb.read_only] == looks
    assert {name for name, verb in tools.items() if verb.core} == {"observe", "report_state"}
    over = RobotState(extras={"over": True})
    for verb in tools.values():
        assert [refuse(over) for refuse in verb.preconditions] == [EPISODE_OVER]
    assert verbs.conditions()["episode_running"](RobotState()) is None


def test_the_cards_say_the_numbers_the_tools_work_by_and_stay_short() -> None:
    text = verbs.cards()
    tools = verbs.robolab_verbs()
    for name, verb in tools.items():
        assert f"{name} {{" in text and verb.description in text
    assert "move_tool {x, y, z, yaw, pitch, roll, speed, anyway=false}" in text
    assert "waypoints: [{x, y, z, yaw, pitch, roll, speed, grip}, ...]" in text
    assert "0.02 to 0.8 metres a second. Left out it is 0.5, and 0.3 with something in" in text
    # what each angle means holds whichever way the hand faces
    assert "over 90 leans back from the way yaw faces" in text
    assert "level, at 90 the pads close from above and below" in text
    assert "still 9 cm above it; from pitch 30 on it gets to 2 cm" in text
    assert "behind a level hand, can hang 15 cm lower than the point; from pitch 45 on it" in text
    assert "makes up for a weight in the hand, up to 3 kg, and the answer says" in text
    # it is in every prompt of every episode: a word more here has to be worth it
    assert len(text) < 5300 + sum(len(one.card) + 150 for one in MOVEMENTS)
    schemas = json.dumps([verb.tool_schema()["input_schema"] for verb in tools.values()])
    assert not re.search(r'anyOf|"title"|null', schemas), schemas


def test_the_call_has_what_counts_for_a_value_that_is_left_out() -> None:
    """A movement ended at its own bound, and the pilot, who had given none, was never told how
    much that is."""

    class Params(BaseModel):
        x: float
        z: float | None = None
        speed: float = 0.06
        most_n: float = 25.0
        turn_hand: bool = True

    assert verbs._call("tap", Params) == "tap {x, z, speed=0.06, most_n=25, turn_hand=true}"
