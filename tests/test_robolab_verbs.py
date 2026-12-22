"""The thin tools for RoboLab's arm, each driven through a real `Executor` over a fake transport.

`FakeArm` keeps the transport's contract (`roboglot_robolab/transport.py`) and has just enough of
an arm behind it for the tools to be judged by: drives that trail their target by 0.2 s, fingers
that need 19 steps to close and stop on what is between them, a wall that nothing passes, an
episode that ends when its time is up, and cameras over a table with one block on it. It raises on
anything sent after the end, so no test has to remember to look.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot.safety import Executor
from roboglot.transport.base import Ack, CameraFrame, Intent, RobotState
from roboglot.verbs.core import CORE
from roboglot.verbs.registry import STOP_ENDED, VerbRegistry, VerbResult
from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.wirecodec import Camera, State
from roboglot_robolab.transport import EPISODE_OVER, MAX_SEGMENT_STEPS, Seen

STEP = 1.0 / 15.0
START = np.array([0.45, 0.0, 0.30])
"""Where the tool point stands when a test begins, fingers straight down and open."""
BLOCK = (np.array([0.47, 0.08, 0.0]), np.array([0.53, 0.12, 0.05]))
"""The one thing on the table: its lowest and its highest corner."""


def looking(name: str, at: tuple[float, ...], to: tuple[float, ...], f: float = 250.0) -> Camera:
    """A camera at `at` that looks at `to` with the horizon level, 320 by 180, and what it sees of
    the table (z = 0) and the block."""
    eye, z = np.array(at), np.array(to) - np.array(at)
    z = z / np.linalg.norm(z)
    x = np.cross(z, (0.0, 0.0, 1.0))
    x = np.array([0.0, -1.0, 0.0]) if np.linalg.norm(x) < 1e-6 else x / np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = eye
    wide, high = 320, 180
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


@dataclass
class FakeArm:
    """See the module's docstring."""

    limit: float = 60.0
    wall: Callable[[np.ndarray], np.ndarray] = lambda point: point
    """Where the tool point ends up that the drives would take to a place."""
    thing_mm: float = 0.0
    """How thick the thing between the pads is."""
    refusals: dict[int, str] = field(default_factory=dict)
    """Why the intent of that number is refused."""
    space: str | None = None
    """An action space, for an arm that says its joints too, by the real chain."""
    name: str = "fake"
    step_s: float = STEP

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
        self.beside: Callable[[], Any] | None = None
        """Run after each intent, as something that happens beside the tool."""
        self.q = self.joints_at(self.tool, kinematics.START_RAD) if self.space else None

    # ── the arm ────────────────────────────────────────────────────────────────────────────

    @property
    def t(self) -> float:
        return self.steps * STEP

    @property
    def point(self) -> np.ndarray:
        return g.point_ahead(self.tool, g.pad_forward(self.closure))

    def told(self, i: int) -> np.ndarray:
        """Where the pose of intent `i` puts the tool point of open fingers."""
        return g.point_ahead(np.array(self.sent[i].params["tool"]), g.pad_forward(0.0))

    def _step(self, target: np.ndarray) -> None:
        self.commanded = target
        share = 1.0 - math.exp(-STEP / 0.2)
        ahead = g.pad_forward(self.closure)
        turn = g.slerp(self.tool[3:], target[3:], share)
        base = self.tool[:3] + share * (target[:3] - self.tool[:3])
        free = g.point_ahead(np.concatenate((base, turn)), ahead)
        self.tool = g.base_for_point(self.wall(free), turn, ahead)
        held = float(np.interp(self.thing_mm / 1000, g.PAD_GAP_M[::-1], g.PAD_CLOSURE[::-1]))
        if not self.closed:
            self.closure = max(0.0, self.closure - 1 / 19)
        elif self.closure < held:
            self.closure = min(held, self.closure + 1 / 19)
        self.steps += 1
        self.over = self.t >= self.limit - 1e-6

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
        if intent.kind == "pose":
            self.closed = intent.params["closed"]
            path = g.segment(self.commanded, np.array(intent.params["tool"]), steps)
            if (joints := intent.params.get("joints")) is not None:
                self._hold_to(path, np.array(joints))
        else:
            assert intent.kind == "gripper"
            self.closed = not intent.params["open"]
            path = np.repeat(self.commanded[None], steps, axis=0)
        for row in path:
            self._step(row)
            if self.over:
                break
        if self.beside is not None:
            await self.beside()
        if self.q is not None and "joints" not in intent.params:
            self.q = self.joints_at(self.tool, self.q)
        return Ack()

    def _hold_to(self, path: np.ndarray, joints: np.ndarray) -> None:
        """The joints that come with a segment are its own: one row for each step, on the line,
        inside the limits, and none faster than a joint turns."""
        assert self.space == "joint" and joints.shape == (len(path), 7)
        assert self.q is not None
        for row, pose in zip(joints, path, strict=True):
            there = kinematics.forward(row)
            assert np.linalg.norm(there[:3] - pose[:3]) < 0.0015
            assert g.angle_between(there[3:], pose[3:]) < 0.015
        strides = np.abs(np.diff(np.vstack((self.q, joints)), axis=0))
        # the first is counted from where the arm stands, which is near where it was sent
        assert (strides[0] <= kinematics.SPEED_RAD_S * STEP + 0.05).all()
        assert (strides[1:] <= kinematics.SPEED_RAD_S * STEP + 1e-4).all()
        self.q = joints[-1]

    async def get_state(self) -> RobotState:
        return RobotState(
            t=self.t,
            extras={
                "tool": self.tool.tolist() if self.readable else None,
                "commanded": self.commanded.tolist(),
                "closed": self.closed,
                "gripper": self.closure if self.readable else None,
                "q": None if self.q is None or not self.readable else self.q.tolist(),
                "time_limit_s": self.limit,
                "seconds_left": self.limit - self.t,
                "episode": 1,
                "over": self.over,
                "instruction": "do what was asked",
                "action_space": self.space or "abs_ik",
            },
        )

    async def look(self) -> Seen:
        state = State(self.t, self.steps, self.tool.copy(), np.zeros(7), self.closure)
        self.last_look = Seen(state, dict(self.cameras))
        return self.last_look

    async def get_frames(self) -> list[CameraFrame]:
        from PIL import Image

        seen = await self.look()
        frames = [
            CameraFrame(name, Image.fromarray(camera.rgb), primary=i == 0)
            for i, (name, camera) in enumerate(seen.cameras.items())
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
        self.executor = Executor(
            registry=registry,
            transport=self.arm,  # type: ignore[arg-type]
            on_frames=lambda frames, _: self.pictures.append([f.name for f in frames]),
            **options,
        )

    def __call__(self, verb: str, /, **params: Any) -> VerbResult:
        return self.run(self.executor.run_verb(verb, params))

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
    assert fly.arm.t - before <= 0.9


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
    the pressing ends first, and the line is straight from there."""
    fly = Pilot(FakeArm(wall=floor(0.1), space=space))
    fly.no("move_tool", z=0.0)
    stood, sent = fly.arm.point.copy(), len(fly.arm.sent)
    assert stood[2] == pytest.approx(0.1) and fly.arm.told(-1)[2] < 0.08
    said = fly.ok("move_tool", x=0.6)
    told = [fly.arm.told(i) for i in range(sent, len(fly.arm.sent))]
    assert told[0] == pytest.approx(stood, abs=1e-4), "it lets go of what it pressed on"
    # it is there already, so one step does it, but joints sent from here may not jump
    assert (fly.arm.sent[sent].params["steps"] == 1) is (space == "abs_ik")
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
        assert f"turned {askew:.0f} degrees from there" in said
        assert ("give pitch, yaw and roll with the next move" in said) is (askew > 15)
        fly("move_tool", y=0.1, z=0.3)
        return verbs.angles_of(np.array(fly.arm.sent[-1].params["tool"][3:]))[1]

    assert after(8) == pytest.approx(90, abs=0.1)
    assert after(50) == pytest.approx(140, abs=0.1)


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


def test_letting_go_is_no_reason_to_be_stuck() -> None:
    """Where the transport will not take the arm back to where it stands, the move that was asked
    for still goes, from where the arm was sent."""
    fly = Pilot(FakeArm(wall=floor(0.1)))
    fly.no("move_tool", z=0.0)
    sent = fly.arm.told(-1)
    fly.arm.refusals[len(fly.arm.sent)] = "no"

    class Once(dict[int, str]):
        def get(self, key: int, default: Any = None) -> Any:
            return self.pop(key, default)

    fly.arm.refusals = Once(fly.arm.refusals)
    at = len(fly.arm.sent)
    assert "Reached" in fly.ok("move_tool", z=0.3)
    assert sent[2] < fly.arm.told(at)[2] < 0.1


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
        # past straight down they lean back toward the base
        ({"pitch": 120, "yaw": 0}, (-0.5, 0, -math.sqrt(0.75)), (0, 1, 0)),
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


def test_a_blocked_move_ends_there_and_says_how_far_short_and_which_way() -> None:
    fly = Pilot(FakeArm(wall=floor(0.1)))
    result = fly("move_tool", y=0.05, z=0.0, speed=0.2)
    assert not result.ok
    said = result.summary
    assert re.match(r"NOT reached, took \d\.\d s: the arm stopped .*100 mm up from there", said)
    assert "presses on toward it until you send it elsewhere" in said
    assert "Tool point (0.450, 0.0" in said and "0.100), pitch 90" in said
    # it did not run on into what stopped it: the last target is within the arm's own trailing, the
    # margin and one segment of where it stands
    past = fly.arm.point[2] - fly.arm.told(-1)[2]
    assert past <= 0.2 * verbs.LAG_S + verbs.STALL_M + verbs.SEGMENT_M
    # and what it was told last is what it was told last: nothing was corrected behind the pilot
    sent = len(fly.arm.sent)
    fly.ok("report_state")
    assert len(fly.arm.sent) == sent


def test_a_move_away_from_what_blocked_it_is_not_called_blocked() -> None:
    fly = Pilot(FakeArm(wall=floor(0.1)))
    fly.no("move_tool", z=-0.3, speed=0.8)
    assert fly.arm.point[2] - fly.arm.told(-1)[2] > 0.15, "it presses hard"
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
    assert "turned 90 degrees from there" in said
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
    """The place it cannot reach, and the line it cannot follow, in the kinematics' own words."""
    fly = Pilot(FakeArm(space=space))
    far = "he point is 0.18 m past the arm's reach: bring it 0.18 m back towards the base (x -0.18"
    said = fly.no("move_tool", x=0.95)
    assert said.startswith(f"Not moved. T{far}") and "Tool point (0.450, 0.000" in said, said
    said = fly.no("move_tool_path", waypoints=[{"z": 0.2}, {"x": 0.95, "z": 0.3}, {"x": 0.4}])
    assert said.startswith(f"Not moved. Waypoint 2: t{far}"), said
    said = fly.no("move_tool", x=0.5, z=0.15, pitch=0)
    assert "the wrist runs out of turn: turn the grasp by 180 degrees, which is the same" in said
    assert not fly.arm.sent and fly.arm.t == 0
    # and what it says to do instead does get there
    assert "Reached" in fly.ok("move_tool", x=0.5, z=0.15, pitch=0, roll=180)


def test_a_line_too_fast_for_a_joint_goes_as_asked_or_in_the_time_it_needs() -> None:
    """The simulator's own solver catches up by itself. Joints sent from here have nothing to catch
    up for them, so there the move takes longer, and either way it is not refused."""
    took = {}
    for space in ("abs_ik", "joint"):
        fly = Pilot(FakeArm(space=space))
        took[space] = cost_in(fly.ok("move_tool", x=0.5, y=0.2, z=0.15, yaw=90, pitch=0))
        given = ["joints" in intent.params for intent in fly.arm.sent]
        assert given[0] is (space == "joint")
        assert fly.arm.point == pytest.approx([0.5, 0.2, 0.15], abs=verbs.ARRIVED_M)
    assert took["joint"] > took["abs_ik"] + 0.1


def test_the_joints_go_on_where_a_grip_moved_the_pads() -> None:
    """`FakeArm` holds every row of joints to its pose, so this fails where a leg after a grip is
    still the one laid out before it, for pads that were 14 mm further back."""
    fly = Pilot(FakeArm(space="joint"))
    fly.ok("move_tool_path", waypoints=[{"z": 0.1, "grip": "close"}, {"y": 0.2, "z": 0.2}])
    kinds = [intent.kind for intent in fly.arm.sent]
    after = fly.arm.sent[len(kinds) - kinds[::-1].index("gripper") :]
    assert any("joints" in intent.params for intent in after)
    assert fly.arm.point == pytest.approx([0.45, 0.2, 0.2], abs=verbs.ARRIVED_M)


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


@pytest.mark.parametrize(
    ("verb", "params", "words"),
    [
        ("move_tool", {}, "give at least one of x, y, z, yaw, pitch and roll"),
        ("move_tool", {"speed": 0.1}, "give at least one of x, y, z, yaw, pitch and roll"),
        ("move_tool", {"x": 0.5, "speed": 3}, "speed: Input should be less than or equal to 0.8"),
        ("move_tool", {"x": float("nan")}, "x: Input should be a finite number"),
        ("move_tool", {"x": 0.5, "tilt": 3}, "tilt: Extra inputs are not permitted"),
        ("move_tool_path", {"waypoints": []}, "waypoints: List should have at least 1 item"),
        ("move_tool_path", {"waypoints": [{"grip": "open"}]}, "waypoints.0: Value error, give at"),
        ("move_tool_path", {"waypoints": [{"z": 0.2}] * 7}, "at most 6 items"),
        ("gripper", {"action": "shut"}, "action: Input should be 'open' or 'close'"),
        ("wait", {"seconds": 60}, "seconds: Input should be less than or equal to 5"),
        ("zoom", {"camera": "top"}, "give camera, u and v together, or nothing at all"),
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


def test_a_grip_that_slips_is_said_wherever_it_shows() -> None:
    class Loses(FakeArm):
        def _step(self, target: np.ndarray) -> None:
            super()._step(target)
            if self.closed and self.closure > 0.6 and self.point[2] > 0.2:
                self.thing_mm = 0.0

    fly = Pilot(Loses(thing_mm=30))
    said = fly.ok(
        "move_tool_path", waypoints=[{"z": 0.05, "grip": "close"}, {"z": 0.5, "speed": 0.2}]
    )
    assert "closed on 30 mm at 1; on the way the gap went from 30 to 2 mm" in said
    fly = Pilot(Loses(thing_mm=30))
    fly.ok("move_tool", z=0.05)
    fly.ok("gripper", action="close")
    assert "on the way the gap went from 30 to 2 mm" in fly.ok("move_tool", z=0.5, speed=0.2)


# ── the gripper, and waiting ─────────────────────────────────────────────────────────────────


def test_closing_says_what_the_gap_proves_and_what_it_does_not() -> None:
    fly = Pilot(FakeArm(thing_mm=31))
    said = fly.ok("gripper", action="close")
    assert said.startswith("Closed on 31 mm, took ") and cost_in(said) <= 1.0
    assert "something that thick is between the pads. Lift and look to see it hold." in said
    assert "gripper closed at 31 mm" in said
    empty = Pilot()
    said = empty.ok("gripper", action="close")
    assert said.startswith("Closed to 2 mm, on nothing, took 1.")
    assert "or on something thinner than the reading can tell" in said


def test_the_tool_point_moves_with_the_pads_as_they_close() -> None:
    """The mount stands still and the pads' midpoint goes 13.6 mm down, and a move that follows
    aims the closed pads and not where the open ones were."""
    fly = Pilot()
    said = fly.ok("gripper", action="close")
    assert point_in(said) == pytest.approx([0.45, 0.0, 0.30 - 0.01356], abs=1e-3)
    fly.ok("move_tool", z=0.2)
    assert fly.arm.point[2] == pytest.approx(0.2, abs=verbs.ARRIVED_M)


def test_a_gripper_already_told_so_is_not_told_again() -> None:
    fly = Pilot(FakeArm(thing_mm=31))
    assert fly.ok("gripper", action="open").startswith("Nothing sent: it is open already.")
    fly.ok("gripper", action="close")
    sent = len(fly.arm.sent)
    assert fly.ok("gripper", action="close").startswith("Nothing sent: it is closed already.")
    assert len(fly.arm.sent) == sent
    said = fly.ok("gripper", action="open")
    assert said.startswith("Opened to 85 mm, took ") and cost_in(said) <= 1.0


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
]


@pytest.mark.parametrize(("verb", "params"), MOVES)
def test_a_stop_ends_a_tool_between_two_segments(verb: str, params: dict[str, Any]) -> None:
    arm = FakeArm()
    fly = Pilot(arm)

    async def beside() -> None:
        if len(arm.sent) == 3:
            await fly.executor.run_verb("stop", {})

    arm.beside = beside
    result = fly(verb, **params)
    assert not result.ok and result.data["ended_by"] == STOP_ENDED
    assert "a stop was sent while it ran, so nothing more was sent" in result.summary
    assert len(arm.sent) == 3


@pytest.mark.parametrize(("verb", "params"), MOVES)
def test_the_end_of_the_episode_ends_a_tool_and_nothing_is_sent_after_it(
    verb: str, params: dict[str, Any]
) -> None:
    fly = Pilot(FakeArm(limit=0.4))
    assert fly.no(verb, **params) == EPISODE_OVER
    sent = len(fly.arm.sent)
    looks: list[tuple[str, dict[str, Any]]] = [
        ("observe", {}),
        ("locate", {"camera": "top", "points": [[1, 1]]}),
        ("zoom", {}),
        ("report_state", {}),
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


def test_a_pixel_on_an_edge_says_so_and_offers_one_that_is_clear() -> None:
    fly = Pilot()
    fly.ok("observe")
    # just off the block's edge, on the table beside it
    u, v = pixel(fly.arm.cameras["top"], (0.532, 0.10, 0.0))
    said = fly.ok("locate", camera="top", points=[[u, v]])
    found = re.search(
        r"but on an edge: around it depths go from 0\.55 to 0\.60\. The nearer side is clear at "
        r"\[(\d+), (\d+)\]: (\(.*\))\.",
        said,
    )
    assert found is not None, said
    clear = [int(found[1]), int(found[2])]
    assert math.dist(clear, (u, v)) <= verbs.CLEAR_PX * 1.5
    assert point_in(found[3])[2] == pytest.approx(0.05, abs=0.002)
    again = fly.ok("locate", camera="top", points=[clear])
    assert "edge" not in again and point_in(again)[2] == pytest.approx(0.05, abs=0.002)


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
    assert refused == "You have not seen this close_up yet: observe first."
    said = fly.ok("observe")
    assert fly.pictures[-1] == ["close_up"], "the others have not changed"
    assert "close_up: side from [" in said
    # the same thing through the close-up and through the picture it was cut from
    cu, cv = (round(c) for c in verbs.into(window, u, v))
    assert window.source(cu, cv) == pytest.approx((u, v), abs=0.5)
    near = point_in(fly.ok("locate", camera="close_up", points=[[cu, cv]]))
    whole = point_in(fly.ok("locate", camera="side", points=[[u, v]]))
    assert near == pytest.approx(whole, abs=0.002)
    # looked at again it is no news, so every picture comes
    fly.ok("observe")
    assert fly.pictures[-1] == ["side", "top", "close_up"]
    fly.ok("move_tool", z=0.25)
    fly.ok("zoom", camera="side", u=u, v=v)
    fly.ok("observe")
    assert fly.pictures[-1] == ["side", "top", "close_up"], "the arm has moved since the last look"
    fly.ok("zoom")
    fly.ok("observe")
    assert fly.pictures[-1] == ["side", "top"]
    assert "There is no close_up" in fly.no("locate", camera="close_up", points=[[1, 1]])


def test_an_edge_in_a_close_up_is_answered_in_the_close_ups_own_pixels() -> None:
    fly = Pilot()
    fly.ok("observe")
    u, v = pixel(fly.arm.cameras["top"], (0.532, 0.10, 0.0))
    fly.ok("zoom", camera="top", u=u, v=v, factor=8)
    fly.ok("observe")
    window = fly.arm.window
    assert window is not None
    cu, cv = verbs.into(window, u, v)
    said = fly.ok("locate", camera="close_up", points=[[cu, cv]])
    found = re.search(r"clear at \[(\d+), (\d+)\]", said)
    assert found is not None, said
    again = fly.ok("locate", camera="close_up", points=[[int(found[1]), int(found[2])]])
    assert "edge" not in again and point_in(again)[2] == pytest.approx(0.05, abs=0.002)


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
    fly("zoom")
    assert not fly.arm.sent


# ── the cards ────────────────────────────────────────────────────────────────────────────────


def test_the_tools_are_the_contracts_and_each_says_whether_it_moves() -> None:
    tools = verbs.robolab_verbs()
    looks = ["observe", "locate", "zoom", "report_state"]
    assert list(tools) == [*looks, "move_tool", "move_tool_path", "gripper", "wait"]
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
    assert "move_tool {x, y, z, yaw, pitch, roll, speed}" in text
    assert "waypoints: [{x, y, z, yaw, pitch, roll, speed, grip}, ...]" in text
    assert "0.5 if left out, 0.02 to 0.8" in text
    # it is in every prompt of every episode: a word more here has to be worth it
    assert len(text) < 5200
    schemas = json.dumps([verb.tool_schema()["input_schema"] for verb in tools.values()])
    assert not re.search(r'anyOf|"title"|null', schemas), schemas
