"""The thin tools: each does one thing the pilot asked for, or refuses and says why.

`robolab_verbs()` returns them by name and `conditions()` the named preconditions, as every
adapter's do; `__init__.py` builds the manifest from both. `cards()` is what the tools say of
themselves, for the pilot's prompt: over MCP a pilot is told of them only by `robot_list_verbs`.

| Tool | What it does | Simulated time |
|---|---|---|
| `observe` | a picture from every camera, and the close-up while one is set | none |
| `locate` | pixels of the last look to points in the robot's frame, by the camera's depth | none |
| `zoom` | sets or ends the close-up | none |
| `report_state` | the state line, and the instruction again | none |
| `move_tool` | one straight move of the tool point, to a pose the pilot chose | the move's |
| `move_tool_path` | up to six such moves in a row, with open or close on arrival | the moves' |
| `gripper` | open or close, and what it then reads | the fingers' |
| `wait` | holds still | what was asked |
| `stop` | the core's: between two segments nothing moves, so it only ends a running tool | none |

**Simulated seconds are what is scarce.** A task allows 20 to 300 of them (RoboLab's own limits),
the clock runs only while the arm is told to move, and thinking and looking are free. So no tool
here holds the arm for a fixed time: each watches a reading and answers as soon as it says enough,
every answer ends with the time left, and one that moved says what it cost.

**The tool point** is what the pilot speaks in: midway between the two pads at the closure they
have now, not the gripper's mount. Closing carries the pads up to 14 mm further along the fingers,
so the point moves with them while the mount stands still.

**A tool decides nothing.** It adds no waypoint, tries nothing twice and aims nowhere but where it
was told. A move that is blocked ends there and says how far short it is; the pose last sent stays
the command, so the arm goes on pressing toward it, and the answer says that too.

A move begins where the arm stands, whatever it was sent to before, and its whole way is worked
out before any of it is sent, so one the arm cannot make is refused and costs nothing. Then it goes
out in short segments, each one intent. Between two of them the tool looks at whether a stop came,
whether the episode is over and whether the arm still follows. The drives do the rest: RoboLab's
trail their targets like a first-order lag of 0.2 s, which rounds off every start and every stop, so
slowing down for one adds little smoothness and costs time (`RAMP_STEPS`).

The numbers below are from reading, some of them tried on an arm made of the same reading, and all
wait for the simulator (Gate 0).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from roboglot.transport.base import CameraFrame, Intent, RobotState, frames_of
from roboglot.verbs.registry import (
    STOP_ENDED,
    STOPPED,
    NoParams,
    Precondition,
    Verb,
    VerbContext,
    VerbResult,
)
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    Window,
    angle_between,
    as_pose,
    base_for_point,
    matrix,
    multiply,
    pad_forward,
    pad_gap,
    pixel_of,
    point_ahead,
    point_at,
    segment,
    slerp,
    turned,
)
from roboglot_robolab.farend.wirecodec import Camera

# ── how the arm is moved ─────────────────────────────────────────────────────────────────────

SPEED_M_S = 0.5
"""How fast the tool point goes when the pilot says nothing. The leading public entry on RoboLab
(silos-0 at e0f332ae, `configs/submission.yaml` and `kinematics.py`) plays moves of up to 0.35 m
in 12 control steps, 0.47 m/s on average and 0.7 at the fastest."""
SPEED_MIN_M_S = 0.02
SPEED_MAX_M_S = 0.8
"""The slowest and the fastest a pilot may ask for. Past this the arm trails its target by more
than 16 cm (`LAG_S`), and a blocked move is noticed only after the target has run on that far."""
TURN_RAD_S = 2.0
"""How fast the hand turns at most. Straight down a turn is one joint's alone, and RoboLab's wrist
joints do at most 2.61 (`robolab/robots/droid.py`), so a quarter is left to catch up with. RoboLab
holds its own LLM policies to 1.5 (`eef_execution_timing_prompt` in
`policies/ai_native/common/prompts.py`), which makes a turn of 90 degrees a quarter of a second
longer."""
LAG_S = 0.2
"""How far in time the arm trails its target: damping over stiffness, 80 / 400, of the arm's drives
in `robolab/robots/droid.py`."""

SEGMENT_STEPS = 8
SEGMENT_M = 0.07
SEGMENT_RAD = 0.27
"""One intent carries at most this many control steps, this far, and this much of a turn. A segment
is what a stop and a blocked arm wait for, and it costs one message on the loopback, under a
millisecond beside a simulator's step, so at speed the last two bound it, to two steps."""
RAMP_STEPS = 1
RAMP_SHARE = 0.5
"""The first and the last steps of a move that starts or ends at rest go at this share of its
speed. One step is enough beside the drives' own lag: each further one costs half a step of
simulated time at either end, and the arm's hardest pull barely changes."""

ARRIVED_M = 0.005
ARRIVED_RAD = math.radians(3.0)
"""Reached: the measured tool point is this near the one asked for, and the hand turned as asked to
this. silos-0 holds its moves to the same 5 mm and to 2.9 degrees. The arm is still closing in
then, so by the next picture it is nearer."""
PASSED_M = 0.02
PASSED_RAD = math.radians(10.0)
"""The same for a waypoint that is only passed. From 0.5 m/s it saves a quarter of a second."""
SETTLE_S = 1.5
"""The longest a move waits after its last segment for an arm that is still closing in. From the
lag of 10 cm at 0.5 m/s an arm in free air is within `ARRIVED_M` in 0.6 s."""
CREEP_M = 0.0005
CREEP_RAD = math.radians(0.3)
STILL_STEPS = 2
"""An arm that came nearer by less than this in each of so many control steps has stopped. In free
air one that is 5 mm short comes 1.4 mm nearer in a step."""
STALL_M = 0.02
STALL_RAD = math.radians(10.0)
STALL_SHARE = 0.25
"""Blocked: the arm trails its target by this much more than its lag explains, by more than one
segment ago, and has covered less than this share of the last segment."""
HURRY_SHARE = 0.9
"""And no joint ran at this share of its top speed meanwhile. One that does is what holds the hand
back, and the arm is catching up."""
TWIST_RAD = math.radians(15.0)
"""A hand this near to the turn it was told is held off it by what it touches, and the next move
takes it back there. One further off never got there, and the next move begins with it as it is."""
LIMIT_RAD = 0.03
"""A joint this near to a limit stands at it: 1.7 degrees, more than a reading strays from a hard
stop."""
STRETCHES = 3
"""How often a leg may be given more time before its line counts as one the arm cannot follow."""

# ── the gripper ──────────────────────────────────────────────────────────────────────────────

GRIP_STILL = 0.005
"""The fingers have stopped when their closure, 0 to 1, changed by less than this in each of
`STILL_STEPS` control steps. Closing on nothing they change by about 0.05 a step: 19 steps from
open to closed, by silos-0's note from RoboLab."""
GRIP_BEGIN_S = 0.4
"""How long a reading that has not moved at all is waited for before it counts as stopped."""
GRIP_MAX_S = 2.0
"""The longest the fingers are waited for: a close on nothing takes 1.3 s."""
NOTHING_MM = 4.0
"""Pads that closed to this gap or less have nothing between them, or something this thin: 1.8 mm
is their gap at full closure (`geometry.PAD_GAP_M`), and the reading is not exact."""
OPEN_MM = 80.0
"""Pads told to open that stand nearer than this are held by something: open is 85 mm."""
SLIPPED_MM = 2.0
"""A gap that changed by this much while the gripper was told to stay closed is worth saying."""
TIPS_PAST = "1 to 2 cm"
"""How far the fingertips reach past the tool point. Robotiq gives 162.8 mm from flange to tip with
the fingers closed, which is 19 mm past the pads' midpoint; silos-0 notes that in RoboLab its lowest
close left the mount 0.151 m above the table, which leaves 7."""
CLOSE_ABOVE_CM = 3
"""Closed from nearer to a table than this, fingers that point down run into it: the 19 mm of
Robotiq's drawing, and the 14 mm that closing carries the pads on."""
TIPS_ACROSS_CM, HAND_ACROSS_CM, HAND_BEHIND_CM = 11, 15, 2
"""How wide the open hand is, the way its pads part: at the fingertips, and from so far behind the
tool point on. Measured on MuJoCo Menagerie's meshes of the 2F-85, 109 to 115 and 148 mm. They put
the pads' midpoint 130.7 mm from the mount, and RoboLab's table 130.1."""

# ── looking ──────────────────────────────────────────────────────────────────────────────────

CLOSE_UP = "close_up"
"""What the picture `zoom` asked for is called, among the cameras' names."""
MAX_POINTS = 12
MAX_WAYPOINTS = 6
MAX_WAIT_S = 5.0
EDGE_PX = 3
"""How far around a pixel `locate` looks for a surface that disagrees with it. At 0.9 m from a
shoulder camera three pixels are 5 mm, and at the fingertips from the wrist camera 1.5 mm."""
EDGE_M = 0.01
"""How far the depths around a pixel may lie off one plane before the pixel counts as on an edge.
A slanted surface is a plane however steep it is, so only a step or a sharp bend counts."""
CLEAR_PX = 15
"""How far from a pixel on an edge `locate` looks for one that is clear of it."""

LOOK_TIMEOUT_S = 60.0
"""Wall time for a look: a simulator renders every camera for it."""
READ_TIMEOUT_S = 20.0
MOVE_TIMEOUT_S = 600.0
"""Wall time for a tool that moves: the longest Roboglot allows. The simulator may run well below
real time, and what bounds a move is its own simulated time."""


# ── what the pilot may say ───────────────────────────────────────────────────────────────────


def _short_schema(schema: dict[str, Any]) -> None:
    """A tool's parameters in as few words as say them: pydantic gives every one a title that
    repeats its name, and one that may be left out a second type and a default of null."""
    schema.pop("title", None)
    for entry in schema.get("properties", {}).values():
        entry.pop("title", None)
        kinds = [kind for kind in entry.pop("anyOf", ()) if kind.get("type") != "null"]
        for kind in kinds[:1]:
            entry.update(kind)
        if entry.get("default", "") is None:
            del entry["default"]


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra=_short_schema)


class LocateParams(_Params):
    camera: str
    points: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(
        min_length=1, max_length=MAX_POINTS
    )


class ZoomParams(_Params):
    camera: str | None = None
    u: float | None = None
    v: float | None = None
    factor: int = Field(default=4, ge=2, le=8)

    @model_validator(mode="after")
    def _all_or_nothing(self) -> ZoomParams:
        given = [value is not None for value in (self.camera, self.u, self.v)]
        if any(given) and not all(given):
            raise ValueError("give camera, u and v together, or nothing at all to end the close-up")
        return self


class MoveToolParams(_Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    yaw: float | None = Field(default=None, ge=-360, le=360)
    pitch: float | None = Field(default=None, ge=-90, le=180)
    roll: float | None = Field(default=None, ge=-180, le=180)
    speed: float = Field(default=SPEED_M_S, ge=SPEED_MIN_M_S, le=SPEED_MAX_M_S)

    @model_validator(mode="after")
    def _somewhere(self) -> MoveToolParams:
        if all(v is None for v in (self.x, self.y, self.z, self.yaw, self.pitch, self.roll)):
            raise ValueError("give at least one of x, y, z, yaw, pitch and roll")
        return self


class Waypoint(MoveToolParams):
    grip: Literal["open", "close"] | None = None


class MoveToolPathParams(_Params):
    waypoints: list[Waypoint] = Field(min_length=1, max_length=MAX_WAYPOINTS)


class GripperParams(_Params):
    action: Literal["open", "close"]


class WaitParams(_Params):
    seconds: float = Field(gt=0, le=MAX_WAIT_S)


# ── which way the hand points ────────────────────────────────────────────────────────────────

_X, _Y, _Z = np.eye(3)
_UPRIGHT_RAD = math.radians(3.0)
"""Fingers this near to straight up or down face nowhere: yaw and roll turn the hand about one
line there, and the whole of it is called yaw."""


def rotation_of(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """The hand's rotation from the three angles the pilot speaks in, degrees: twisted by `roll`
    about its own fingers, then dipped by `pitch` below level, then faced by `yaw`. These are the
    usual roll, pitch and yaw about the fixed x, y and z axes, of a body whose forward is the way
    the fingers point."""
    faced = turned(_Z, math.radians(yaw))
    dipped = turned(_Y, math.radians(pitch))
    return multiply(faced, multiply(dipped, turned(_X, math.radians(roll))))


def angles_of(rotation: np.ndarray) -> tuple[float, float, float]:
    """`rotation_of` backwards: yaw, pitch and roll in degrees, with roll within 90 degrees of
    level, so that fingers that lean back past straight down read as a pitch over 90 and not as a
    hand turned round and upside down."""
    r = matrix(rotation)
    fingers, across = r[:, 0], r[:, 1]
    level = math.hypot(fingers[0], fingers[1])
    if level < math.sin(_UPRIGHT_RAD):
        yaw = math.atan2(-across[0], across[1])
        ahead = fingers[0] * math.cos(yaw) + fingers[1] * math.sin(yaw)
        pitch, roll = math.atan2(-fingers[2], ahead), 0.0
    else:
        yaw = math.atan2(fingers[1], fingers[0])
        pitch, roll = math.atan2(-fingers[2], level), math.atan2(r[2, 1], r[2, 2])
        if abs(roll) > math.pi / 2 + 1e-6:
            yaw, pitch, roll = yaw + math.pi, math.pi - pitch, roll - math.copysign(math.pi, roll)
    return _wrapped(yaw), _wrapped(pitch), _wrapped(roll)


def _wrapped(radians: float) -> float:
    """The same angle in degrees, over -180 and up to 180."""
    return 180.0 - (180.0 - math.degrees(radians)) % 360.0


# ── one reading of the arm ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Arm:
    """The arm as the tools speak of it: by its tool point and not its mount."""

    t: float
    at: np.ndarray
    """The measured tool point."""
    turn: np.ndarray
    sent_at: np.ndarray
    """Where the pose last sent puts the tool point, at the closure the fingers have now."""
    sent_turn: np.ndarray
    closure: float
    closed: bool
    """Whether the gripper was last told to close, whatever it reads."""
    q: tuple[float, ...] | None = None
    """The seven joints, radians, where they could be read."""

    @classmethod
    def of(cls, state: RobotState) -> Arm | None:
        """None where the simulator's numbers for the arm are none."""
        tool, closure = state.extras.get("tool"), state.extras.get("gripper")
        if tool is None or closure is None:
            return None
        sent = state.extras.get("commanded")
        ahead = pad_forward(closure)
        measured, told = as_pose(tool), as_pose(tool if sent is None else sent)
        q = state.extras.get("q")
        return cls(
            t=state.t,
            at=point_ahead(measured, ahead),
            turn=measured[3:],
            sent_at=point_ahead(told, ahead),
            sent_turn=told[3:],
            closure=float(closure),
            closed=bool(state.extras.get("closed")),
            q=None if q is None else tuple(q),
        )

    @property
    def gap_mm(self) -> float:
        return 1000.0 * pad_gap(self.closure)

    def stands(self) -> tuple[np.ndarray, np.ndarray]:
        """Where a move begins and what it keeps: the tool point and the hand's turn as last sent,
        and as they read wherever the arm has not got to that. So lifting straight up does not
        copy a millimetre the arm was still short of, and an arm that something stopped goes on
        from where it is and not from where it was sent."""
        there = np.abs(self.at - self.sent_at) <= ARRIVED_M
        as_sent = angle_between(self.turn, self.sent_turn) <= TWIST_RAD
        return np.where(there, self.sent_at, self.at), self.sent_turn if as_sent else self.turn

    def off(self, at: np.ndarray, turn: np.ndarray) -> tuple[float, float]:
        """How far the measured tool point is from `at`, metres, and the hand from `turn`,
        radians."""
        return float(np.linalg.norm(self.at - at)), angle_between(self.turn, turn)


def _numbers(point: np.ndarray) -> str:
    """`(0.512, -0.103, 0.034)`: metres to the millimetre, and no minus zero."""
    return "(" + ", ".join(f"{round(float(v), 3) + 0.0:.3f}" for v in point) + ")"


def _facing(turn: np.ndarray) -> str:
    yaw, pitch, roll = (round(_wrapped(math.radians(round(a)))) for a in angles_of(turn))
    return f"pitch {pitch}, yaw {yaw}" + (f", roll {roll}" if roll else "")


def _left(state: RobotState) -> str:
    left, limit = state.extras.get("seconds_left"), state.extras.get("time_limit_s")
    if left is None or limit is None:
        return "the time left is not known"
    return f"{max(0.0, float(left)):.1f} of {float(limit):g} s left"


def state_line(state: RobotState) -> str:
    """The line every answer ends with: where the arm is, all of it measured, and how much time is
    left."""
    arm = Arm.of(state)
    if arm is None:
        return f"The arm's reading is not a number now; {_left(state)}."
    return (
        f"Tool point {_numbers(arm.at)}, {_facing(arm.turn)}, gripper "
        f"{'closed' if arm.closed else 'open'} at {arm.gap_mm:.0f} mm, {_left(state)}."
    )


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


# ── what ends a tool early ───────────────────────────────────────────────────────────────────


def _episode_running(state: RobotState) -> str | None:
    from roboglot_robolab.transport import EPISODE_OVER

    return EPISODE_OVER if state.extras.get("over") else None


def conditions() -> dict[str, Precondition]:
    return {"episode_running": _episode_running}


class _Cut(Exception):
    """What a tool was doing ended before its end: why, for the pilot, and what its result carries
    for the executor."""

    def __init__(self, why: str, **data: Any) -> None:
        super().__init__(why)
        self.why = why
        self.data = data


class _No(_Cut):
    """The arm cannot go where it was asked to, or its transport would not take it there."""


UNREADABLE = "the simulator's reading of the arm is not a number, so no move can be worked out"


async def _read(ctx: VerbContext) -> Arm:
    arm = Arm.of(await ctx.transport.get_state())
    if arm is None:
        raise _Cut(UNREADABLE)
    return arm


async def _played(ctx: VerbContext, intent: Intent) -> Arm:
    """Send one segment and read the arm after it."""
    if (why := ctx.interrupted()) is not None:
        ended = {"ended_by": STOP_ENDED} if why == STOPPED else {}
        raise _Cut(f"{why}, so nothing more was sent", interrupted=why, **ended)
    ack = await ctx.transport.send_intent(intent)
    state = await ctx.transport.get_state()
    if (over := _episode_running(state)) is not None:
        raise _Cut(over)
    if not ack.accepted:
        raise _No(ack.reason or "the move was refused, and no reason came with it")
    arm = Arm.of(state)
    if arm is None:
        raise _Cut(UNREADABLE)
    return arm


async def _failed(ctx: VerbContext, said: str, **data: Any) -> VerbResult:
    """A failure that ends with the state line, or that says only that the episode is over once it
    is: a pilot who is to stop needs no numbers."""
    state = await ctx.transport.get_state()
    if (over := _episode_running(state)) is not None:
        return VerbResult.fail(over)
    return VerbResult.fail(f"{said} {state_line(state)}", **data)


# ── moving ───────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Goal:
    """One waypoint with every number filled in, and whether the arm stands still before the leg to
    it and at its end."""

    at: np.ndarray
    turn: np.ndarray
    speed: float
    grip: str | None = None
    from_rest: bool = True
    to_rest: bool = True


def _goals(at: np.ndarray, turn: np.ndarray, asked: Sequence[MoveToolParams]) -> list[_Goal]:
    """What was asked for, each number left out taken from the waypoint before, and for the first
    from where the arm stands."""
    goals: list[_Goal] = []
    rests = True
    for i, point in enumerate(asked):
        given = (point.x, point.y, point.z)
        at = np.array([a if g is None else g for g, a in zip(given, at, strict=True)])
        angles = (point.yaw, point.pitch, point.roll)
        if any(angle is not None for angle in angles):
            now = angles_of(turn)
            turn = rotation_of(*(a if g is None else g for g, a in zip(angles, now, strict=True)))
        grip = getattr(point, "grip", None)
        stops = grip is not None or i == len(asked) - 1
        goals.append(_Goal(at, turn, point.speed, grip, rests, stops))
        rests = stops
    return goals


def _segments(
    strides: float, most: int, *, from_rest: bool, to_rest: bool
) -> Iterator[tuple[float, int]]:
    """A leg that is `strides` full strides long, as segments of at most `most` control steps, in
    equal strides each: the share of the leg covered at a segment's end, and its steps."""
    slow = RAMP_STEPS * RAMP_SHARE
    ends = slow * (from_rest + to_rest)
    if strides <= ends:
        parts = [(strides, max(1, math.ceil(strides / RAMP_SHARE - 1e-9)))]
    else:
        middle = strides - ends
        parts = [(slow, RAMP_STEPS)] if from_rest else []
        parts.append((middle, math.ceil(middle - 1e-9)))
        parts += [(slow, RAMP_STEPS)] if to_rest else []
    covered = 0.0
    for length, steps in parts:
        for done in range(0, steps, most):
            some = min(most, steps - done)
            covered += length * some / steps
            yield min(1.0, covered / strides), some


@dataclass(frozen=True)
class _Leg:
    """The straight way to a goal, cut into segments."""

    from_at: np.ndarray
    from_turn: np.ndarray
    goal: _Goal
    metres: float
    radians: float
    parts: tuple[tuple[float, int], ...]
    """For each segment how much of the way is behind the arm at its end, and its control steps."""
    stride: tuple[float, float]
    """What one full step covers, metres and radians."""
    joints: np.ndarray | None = None
    """In the `joint` action space the seven joints at every step, `(n, 7)`, which go with the
    segments. One segment does not show where the line goes on to: of the 497 lines `_leg` was
    tried on, 330 got to their end solved segment by segment, and 439 solved whole."""
    q: Any = None
    """The joints at its end, by reckoning, where any are known: the next leg begins there."""

    def where(self, upto: float) -> tuple[np.ndarray, np.ndarray]:
        at = self.from_at + upto * (self.goal.at - self.from_at)
        return at, slerp(self.from_turn, self.goal.turn, upto)

    def begins(self, arm: Arm) -> bool:
        """Whether it was laid out from where the arm was sent last. The pads move ahead as they
        close, so after a grip it was not."""
        far = float(np.linalg.norm(self.from_at - arm.sent_at))
        return max(far, angle_between(self.from_turn, arm.sent_turn)) < 1e-4

    def rows(self, closure: float) -> np.ndarray:
        """The mount's pose at every control step, as the transport will lay them out."""
        ahead, rows = pad_forward(closure), []
        last = base_for_point(self.from_at, self.from_turn, ahead)
        for upto, steps in self.parts:
            rows.append(segment(last, base_for_point(*self.where(upto), ahead), steps))
            last = rows[-1][-1]
        return np.concatenate(rows)


def _laid_out(
    at: np.ndarray, turn: np.ndarray, goal: _Goal, step: float, *, times: float = 1.0
) -> _Leg:
    """The leg from a point and a turn to a goal, `times` as long as its speed asks for."""
    metres, radians = float(np.linalg.norm(goal.at - at)), angle_between(goal.turn, turn)
    strides = times * max(metres / (goal.speed * step), radians / (TURN_RAD_S * step))
    if strides <= 1e-3:
        return _Leg(at, turn, goal, metres, radians, (), (0.0, 0.0))
    stride = (metres / strides, radians / strides)
    bounds = zip(stride, (SEGMENT_M, SEGMENT_RAD), strict=True)
    most = min(
        [SEGMENT_STEPS]
        + [max(1, math.floor(longest / one)) for one, longest in bounds if one > 1e-6]
    )
    parts = _segments(strides, most, from_rest=goal.from_rest, to_rest=goal.to_rest)
    return _Leg(at, turn, goal, metres, radians, tuple(parts), stride)


def _leg(
    at: np.ndarray,
    turn: np.ndarray,
    goal: _Goal,
    closure: float,
    q: Any,
    step: float,
    *,
    joint: bool,
) -> _Leg:
    """The leg with what the arm's joints make of it, or `_No` with the kinematics' words where they
    cannot follow: they name a way round that was tried and gets there, where there is one. `q` is
    where the joints were sent last; where nobody knows, nothing is refused.

    Both action spaces are held to the same line, `kinematics.follow`'s. Reckoned with the
    simulator's own solver in place of the simulator, over 497 poses: of 58 lines this refuses the
    solver got to the end of 3. Of 135 that only turn a joint faster than it can go it got to the
    end of 107 at the speed asked and of 108 in the time they need, so in `abs_ik` they go as
    asked. In `joint` nothing catches up for them, and the leg is given that time."""
    leg = _laid_out(at, turn, goal, step)
    if q is None or not leg.parts:
        return replace(leg, q=q)
    times, why = 1.0, ""
    for _ in range(1 + STRETCHES):
        way = kinematics.follow(leg.rows(closure), q)
        if not isinstance(way, kinematics.Unreachable):
            return replace(leg, joints=way if joint else None, q=way[-1])
        why = way.why
        if way.slower is None:
            break
        if not joint:
            end = base_for_point(goal.at, goal.turn, pad_forward(closure))
            return replace(leg, q=getattr(kinematics.inverse(end, q), "q", q))
        times *= way.slower
        leg = _laid_out(at, turn, goal, step, times=times)
    raise _No(why)


def _legs(
    at: np.ndarray, turn: np.ndarray, goals: Sequence[_Goal], arm: Arm, step: float, *, joint: bool
) -> tuple[list[_Leg], str | None]:
    """A leg to each goal, worked out before any of it is sent, and why there is none to the next
    where the arm cannot go there."""
    legs: list[_Leg] = []
    q: Any = arm.q
    for goal in goals:
        try:
            legs.append(_leg(at, turn, goal, arm.closure, q, step, joint=joint))
        except _No as no:
            return legs, no.why
        at, turn, q = goal.at, goal.turn, legs[-1].q
    return legs, None


def _pose_intent(
    at: np.ndarray, turn: np.ndarray, arm: Arm, steps: int, joints: np.ndarray | None = None
) -> Intent:
    pose = base_for_point(at, turn, pad_forward(arm.closure))
    # to a hundredth of a millimetre: the record and the log carry every one of these
    tool = [round(float(v), 5) for v in pose]
    params: dict[str, Any] = {"tool": tool, "closed": arm.closed, "steps": steps}
    if joints is not None:  # a row for every step, in the `joint` action space alone
        params["joints"] = np.round(joints, 5).tolist()
    return Intent(kind="pose", params=params)


def _step_s(ctx: VerbContext) -> float:
    """How long one control step is, as the far end said in its welcome."""
    return float(getattr(ctx.transport, "step_s", 0.0) or 1.0 / 15.0)


async def _let_off(
    ctx: VerbContext, arm: Arm, at: np.ndarray, turn: np.ndarray, *, joint: bool
) -> Arm:
    """Bring the pose last sent back to where the arm stands, if it is not there: an arm that was
    stopped short stops pressing, and the next line begins where the arm is. It is there already,
    so one step does it, but for `joint`, where a step too long for the joints is refused. One the
    transport will not take is left out, and the line begins where the arm was sent."""
    step = _step_s(ctx)
    strides = max(
        float(np.linalg.norm(at - arm.sent_at)) / (SPEED_M_S * step),
        angle_between(turn, arm.sent_turn) / (TURN_RAD_S * step),
    )
    if strides <= 1e-3:
        return arm
    steps = min(math.ceil(strides), SEGMENT_STEPS) if joint else 1
    try:
        return await _played(ctx, _pose_intent(at, turn, arm, steps))
    except _No:
        return arm


def _hurried(before: Arm, after: Arm) -> bool:
    """Whether a joint ran about as fast as it can from one reading to the next."""
    if before.q is None or after.q is None or after.t <= before.t:
        return False
    speeds = np.abs(np.subtract(after.q, before.q)) / (after.t - before.t)
    return bool((speeds >= HURRY_SHARE * kinematics.SPEED_RAD_S).any())


async def _go(ctx: VerbContext, arm: Arm, leg: _Leg) -> tuple[Arm, bool]:
    """Send a leg's segments, and say whether the arm got there: near enough to stop at, or to pass
    where the path goes on."""
    goal, step = leg.goal, _step_s(ctx)
    may_trail = [
        one / step * LAG_S + more
        for one, more in zip(leg.stride, (STALL_M, STALL_RAD), strict=True)
    ]
    share, trailed, sent = 0.0, arm.off(leg.from_at, leg.from_turn), 0
    for upto, steps in leg.parts:
        at, turn = leg.where(upto)
        last, before = arm, arm.off(goal.at, goal.turn)
        joints = None if leg.joints is None else leg.joints[sent : sent + steps]
        arm = await _played(ctx, _pose_intent(at, turn, arm, steps, joints))
        sent += steps
        now, trails = arm.off(goal.at, goal.turn), arm.off(at, turn)
        told = ((upto - share) * leg.metres, (upto - share) * leg.radians)
        if not _hurried(last, arm) and any(
            trails[i] > max(may_trail[i], trailed[i]) and before[i] - now[i] < STALL_SHARE * told[i]
            for i in (0, 1)
        ):
            return arm, False
        share, trailed = upto, trails
    near = (ARRIVED_M, ARRIVED_RAD) if goal.to_rest else (PASSED_M, PASSED_RAD)
    still, until = 0, arm.t + SETTLE_S
    off = arm.off(goal.at, goal.turn)
    while off[0] > near[0] or off[1] > near[1]:
        if still >= STILL_STEPS or arm.t >= until:
            return arm, False
        last, arm = arm, await _played(ctx, _pose_intent(goal.at, goal.turn, arm, 1))
        before, off = off, arm.off(goal.at, goal.turn)
        closing = before[0] - off[0] >= CREEP_M or before[1] - off[1] >= CREEP_RAD
        still = 0 if closing or _hurried(last, arm) else still + 1
    return arm, True


_WAYS = (("forward", "back"), ("left", "right"), ("up", "down"))


def _short_of(arm: Arm, goal: _Goal) -> str:
    """`38 mm up and 12 mm left of there`: where the arm is against where it was told to be, in the
    robot's own directions."""
    off = [round(1000.0 * float(v)) for v in arm.at - goal.at]
    said = [f"{abs(d)} mm {way[d < 0]}" for d, way in zip(off, _WAYS, strict=True) if abs(d) >= 2]
    turn = angle_between(arm.turn, goal.turn)
    if turn > ARRIVED_RAD:
        said.append(f"turned {math.degrees(turn):.0f} degrees")
    listed = " and ".join(filter(None, [", ".join(said[:-1]), *said[-1:]]))
    return f"{listed or 'a few mm'} from there"


async def move_tool(ctx: VerbContext, p: MoveToolParams) -> VerbResult:
    return await _move(ctx, [p], path=False)


async def move_tool_path(ctx: VerbContext, p: MoveToolPathParams) -> VerbResult:
    return await _move(ctx, p.waypoints, path=True)


async def _move(ctx: VerbContext, asked: Sequence[MoveToolParams], *, path: bool) -> VerbResult:
    transport: Any = ctx.transport
    step = _step_s(ctx)
    done: list[str] = []  # what the gripper did on the way
    i = 0
    async with transport.move_lock:
        try:
            began = arm = grip = await _read(ctx)
            joint = (await transport.get_state()).extras.get("action_space") == "joint"
            at, turn = arm.stands()
            goals = _goals(at, turn, asked)
            legs, why = _legs(at, turn, goals, arm, step, joint=joint)
            if why is not None:
                which = f"waypoint {len(legs) + 1}: " if path else ""
                return await _failed(ctx, f"Not moved. {_capital(which + why)}.")
            q: Any = arm.q
            arm = await _let_off(ctx, arm, at, turn, joint=joint)
            for i, (goal, leg) in enumerate(zip(goals, legs, strict=True)):
                if not leg.begins(arm):
                    at, turn = arm.sent_at, arm.sent_turn
                    leg = _leg(at, turn, goal, arm.closure, q, step, joint=joint)
                arm, there = await _go(ctx, arm, leg)
                q = leg.q
                if (slipped := _slipped(grip, arm)) is not None:
                    done.append(slipped)
                    grip = arm
                if not there:
                    return await _failed(ctx, _not_reached(goals, i, arm, began, done, path=path))
                if goal.grip is not None:
                    arm = grip = await _grip(ctx, arm, opened=goal.grip == "open")
                    done.append(f"{_gripped(arm)} at {i + 1}")
        except _Cut as cut:
            where = f" on the way to waypoint {i + 1}" if path else ""
            return await _failed(ctx, f"Stopped{where}: {cut.why}.{_before(done)}", **cut.data)
        took = f"took {arm.t - began.t:.1f} s"
        reached = f"All {len(goals)} reached" if path else "Reached"
        said = "; ".join([f"{reached}, {took}", *done])
        return VerbResult.success(f"{said}. {state_line(await transport.get_state())}")


def _not_reached(
    goals: Sequence[_Goal], i: int, arm: Arm, began: Arm, done: Sequence[str], *, path: bool
) -> str:
    named = f"Waypoint {i + 1} NOT reached" if path else "NOT reached"
    untried = f" Nothing after waypoint {i + 1} was tried." if i < len(goals) - 1 else ""
    _, turn = arm.stands()  # which is what the next move keeps of the angles it is not given
    askew = (
        " The hand is not turned as asked: give pitch, yaw and roll with the next move, or it "
        "keeps the ones it has."
        if angle_between(turn, goals[i].turn) > ARRIVED_RAD
        else ""
    )
    return (
        f"{named}, took {arm.t - began.t:.1f} s: the arm stopped {_short_of(arm, goals[i])}, and "
        f"presses on toward it until you send it elsewhere.{askew}{_folded(arm)}{untried}"
        f"{_before(done)}"
    )


def _folded(arm: Arm) -> str:
    """The joints that stand at a limit: with one there the arm may have stopped for nothing that a
    picture shows."""
    if arm.q is None:
        return ""
    q, low, high = np.array(arm.q), kinematics.LIMITS_RAD[:, 0], kinematics.LIMITS_RAD[:, 1]
    ends = [str(i + 1) for i in np.flatnonzero(np.minimum(q - low, high - q) < LIMIT_RAD)]
    if not ends:
        return ""
    one = len(ends) == 1
    return (
        f" Joint{'' if one else 's'} {' and '.join(ends)} {'is at its' if one else 'are at their'} "
        "limit, so it may be the arm that goes no further, with nothing in its way: go back, then "
        "ask for another angle or place."
    )


def _before(done: Sequence[str]) -> str:
    return f" Before that: {'; '.join(done)}." if done else ""


def _slipped(before: Arm, after: Arm) -> str | None:
    """What became of a grip since it was last looked at, where the reading says anything of it."""
    if not (before.closed and after.closed) or abs(before.gap_mm - after.gap_mm) < SLIPPED_MM:
        return None
    return f"on the way the gap went from {before.gap_mm:.0f} to {after.gap_mm:.0f} mm"


# ── the gripper, and waiting ─────────────────────────────────────────────────────────────────


async def _grip(ctx: VerbContext, arm: Arm, *, opened: bool) -> Arm:
    """Tell the gripper, and hold until its reading has stopped changing. One that was told the
    same before and has done it is not told again."""
    if arm.closed is not opened and (arm.closed or arm.gap_mm > OPEN_MM):
        return arm
    half_a_step = _step_s(ctx) / 2  # so that no bound turns on a rounding
    first, still = arm, 0
    while True:
        before = arm
        arm = await _played(ctx, Intent(kind="gripper", params={"open": opened, "steps": 1}))
        still = still + 1 if abs(arm.closure - before.closure) < GRIP_STILL else 0
        begun = abs(arm.closure - first.closure) >= GRIP_STILL
        held = arm.t - first.t + half_a_step
        if held >= GRIP_MAX_S or (still >= STILL_STEPS and (begun or held >= GRIP_BEGIN_S)):
            return arm


def _gripped(arm: Arm) -> str:
    if not arm.closed:
        return f"opened to {arm.gap_mm:.0f} mm"
    if arm.gap_mm <= NOTHING_MM:
        return f"closed to {arm.gap_mm:.0f} mm, on nothing"
    return f"closed on {arm.gap_mm:.0f} mm"


async def gripper(ctx: VerbContext, p: GripperParams) -> VerbResult:
    transport: Any = ctx.transport
    async with transport.move_lock:
        try:
            before = await _read(ctx)
            arm = await _grip(ctx, before, opened=p.action == "open")
        except _Cut as cut:
            return await _failed(ctx, f"Stopped: {cut.why}.", **cut.data)
        if arm is before:
            said = f"Nothing sent: it is {'closed' if arm.closed else 'open'} already"
        else:
            said = f"{_capital(_gripped(arm))}, took {arm.t - before.t:.1f} s"
            if not arm.closed:
                said += "" if arm.gap_mm > OPEN_MM else ": something holds the pads together"
            elif arm.gap_mm <= NOTHING_MM:
                said += ", or on something thinner than the reading can tell"
            else:
                said += ": something that thick is between the pads. Lift and look to see it hold"
        return VerbResult.success(f"{said}. {state_line(await transport.get_state())}")


async def wait(ctx: VerbContext, p: WaitParams) -> VerbResult:
    transport: Any = ctx.transport
    async with transport.move_lock:
        try:
            before = arm = await _read(ctx)
            steps = math.ceil(p.seconds / _step_s(ctx) - 1e-6)
            for done in range(0, steps, SEGMENT_STEPS):
                some = min(SEGMENT_STEPS, steps - done)
                arm = await _played(ctx, _pose_intent(arm.sent_at, arm.sent_turn, arm, some))
        except _Cut as cut:
            return await _failed(ctx, f"Stopped: {cut.why}.", **cut.data)
        said = "; ".join(
            filter(None, [f"Held, took {arm.t - before.t:.1f} s", _slipped(before, arm)])
        )
        return VerbResult.success(f"{said}. {state_line(await transport.get_state())}")


# ── looking ──────────────────────────────────────────────────────────────────────────────────


class ShownWindow(Window):
    """A close-up the pilot has been shown, as `observe` leaves it on the transport. `zoom` sets a
    plain `Window`, so a pixel of a close-up nobody has seen yet is told from one of the last."""


def into(window: Window, u: float, v: float) -> tuple[float, float]:
    """The close-up's pixel that shows the camera's pixel (u, v): `Window.source` backwards."""
    s = window.scale
    return (u - window.left + 0.5) * s - 0.5, (v - window.top + 0.5) * s - 0.5


_BEARINGS = ("right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right")


def _runs(camera: Camera, axis: np.ndarray) -> str:
    """Which way one of the robot's axes runs in a picture, at its middle: the wrist camera turns
    with the hand, and in no camera of an arm is forward simply up."""
    height, width = camera.depth.shape
    u, v = width / 2, height / 2
    deep = float(camera.depth[int(v), int(u)])
    deep = deep if math.isfinite(deep) and deep > 0 else 1.0
    short = 0.05 * deep
    u1, v1, ahead = pixel_of(camera, point_at(camera, u, v, deep) + short * axis)
    if math.hypot(u1 - u, v1 - v) < 0.35 * 0.05 * float(camera.k[0, 0]):
        return "away" if ahead > deep else "nearer"  # within 20 degrees of the line of sight
    return _BEARINGS[round(math.degrees(math.atan2(v - v1, u1 - u)) / 45.0) % 8]


def _window_words(w: Window) -> str:
    return (
        f"{w.camera} from [{w.left}, {w.top}] to [{w.left + w.width}, {w.top + w.height}], "
        f"{w.scale} times larger"
    )


def _picture_words(seen: Any, names: Sequence[str], window: Window | None) -> str:
    """For each picture: where the tool point falls in it, and which way x and y run."""
    point = None
    if seen.state.readable:
        point = point_ahead(seen.state.tool, pad_forward(seen.state.gripper))
    words = []
    for name in names:
        close = window if name == CLOSE_UP else None
        camera = seen.cameras.get(name if close is None else close.camera)
        if camera is None:
            continue
        said = [_window_words(close)] if close is not None else []
        if point is not None:
            u, v, deep = pixel_of(camera, point)
            wide, high = _size(camera, close)
            if deep > 0:
                u, v = into(close, u, v) if close is not None else (u, v)
                if 0 <= u < wide and 0 <= v < high:
                    said.append(f"tool point at [{u:.0f}, {v:.0f}]")
        if close is None:
            said.append(f"+x runs {_runs(camera, _X)}, +y {_runs(camera, _Y)}")
        words.append(f"{name}: {', '.join(said)}.")
    return " ".join(words)


def _size(camera: Camera, window: Window | None) -> tuple[int, int]:
    """How wide and how high the picture is that the pilot sees."""
    if window is not None:
        return window.width * window.scale, window.height * window.scale
    height, width = camera.depth.shape
    return width, height


async def observe(ctx: VerbContext, _: NoParams) -> VerbResult:
    transport: Any = ctx.transport
    if ctx.dry_run:  # which hands out pictures and states, and nothing that is not plain data
        frames = await frames_of(transport)
        return _shown(ctx, frames, state_line(await transport.get_state()))
    async with transport.move_lock:  # a look asked for beside a move is of its end
        before, window = transport.last_look, transport.window
        frames = await frames_of(transport)
        state = await transport.get_state()
        if (over := _episode_running(state)) is not None:
            return VerbResult.fail(over)
        seen = transport.last_look
        if window is not None and not isinstance(window, ShownWindow):
            alone = [frame for frame in frames if frame.name == CLOSE_UP]
            if alone and before is not None and before.state.steps == seen.state.steps:
                # the simulator has stood still since the pilot saw the others
                frames = [CameraFrame(CLOSE_UP, alone[0].image, primary=True)]
            transport.set_window(
                ShownWindow(
                    window.camera,
                    window.left,
                    window.top,
                    window.width,
                    window.height,
                    window.scale,
                )
            )
        words = _picture_words(seen, [frame.name for frame in frames], window)
        return _shown(ctx, frames, f"{state_line(state)} {words}")


def _shown(ctx: VerbContext, frames: Sequence[CameraFrame], words: str) -> VerbResult:
    """The pictures handed on, and the line about them, which starts as the core's `observe` does:
    the MCP server takes that start off and names the pictures itself."""
    if not frames:
        return VerbResult.fail(f"No camera gave a picture. {words}")
    primary = next((frame for frame in frames if frame.primary), frames[0])
    ctx.on_frame(primary.image, "observe")
    ctx.on_frames(list(frames), "observe")
    return VerbResult.success(f"frames captured from {', '.join(f.name for f in frames)}; {words}")


async def report_state(ctx: VerbContext, _: NoParams) -> VerbResult:
    state = await ctx.transport.get_state()
    instruction = state.extras.get("instruction")
    task = f" The instruction: {instruction}" if instruction else ""
    return VerbResult.success(f"{state_line(state)}{task}")


def _around(depth: np.ndarray, u: int, v: int) -> np.ndarray:
    """The depths around a pixel, cut off at the picture's border."""
    r = EDGE_PX
    return depth[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]


def _off_plane(patch: np.ndarray) -> float:
    """By how many metres the depths of a patch miss, at most, the one plane that fits them best. A
    plane's depth is not linear across a picture, but one over its depth is."""
    if not np.isfinite(patch).all() or (patch <= 0).any():
        return math.inf
    depths = patch.ravel().astype(np.float64)
    rows, columns = np.indices(patch.shape)
    a = np.column_stack((rows.ravel(), columns.ravel(), np.ones(patch.size)))
    fit, *_ = np.linalg.lstsq(a, 1.0 / depths, rcond=None)
    return float(np.abs((a @ fit - 1.0 / depths) * depths**2).max())


def _clear_of_edge(depth: np.ndarray, u: int, v: int) -> tuple[int, int] | None:
    """The pixel nearest to (u, v) that is on no edge and on the nearer of the surfaces that meet
    there, or None within `CLEAR_PX`. What stands in front is what a pilot points at."""
    height, width = depth.shape
    patch = _around(depth, u, v)
    seen = patch[np.isfinite(patch) & (patch > 0)]
    if not seen.size:
        return None
    middle = (float(seen.min()) + float(seen.max())) / 2
    reach = range(-CLEAR_PX, CLEAR_PX + 1)
    for du, dv in sorted(((a, b) for a in reach for b in reach), key=lambda d: math.hypot(*d)):
        a, b = u + du, v + dv
        inside = 0 <= a < width and 0 <= b < height
        if inside and depth[b, a] <= middle and _off_plane(_around(depth, a, b)) <= EDGE_M:
            return a, b
    return None


def _point_words(camera: Camera, window: Window | None, u: float, v: float) -> tuple[str, bool]:
    """What one pixel of a picture shows, and whether that is a point at all."""
    here, (wide, high) = f"[{u:g}, {v:g}]", _size(camera, window)
    if not (0 <= u < wide and 0 <= v < high):
        return f"{here}: outside the picture, which is {wide} by {high}.", False
    a, b = window.source(u, v) if window is not None else (u, v)
    height, width = camera.depth.shape
    column, row = min(max(round(a), 0), width - 1), min(max(round(b), 0), height - 1)
    deep = float(camera.depth[row, column])
    if not math.isfinite(deep) or deep <= 0:
        return f"{here}: nothing within the camera's range.", False
    said = f"{here}: {_numbers(point_at(camera, a, b, deep))}, depth {deep:.2f}"
    patch = _around(camera.depth, column, row)
    if _off_plane(patch) <= EDGE_M:
        return f"{said}.", True
    far = float(np.max(patch))
    beyond = f"{far:.2f}" if math.isfinite(far) else "nothing"
    said += f", but on an edge: around it depths go from {float(np.min(patch)):.2f} to {beyond}"
    clear = _clear_of_edge(camera.depth, column, row)
    if clear is None:
        return f"{said}, and no pixel near it is clear.", True
    point = point_at(camera, *clear, float(camera.depth[clear[1], clear[0]]))
    at = into(window, *clear) if window is not None else clear
    return (
        f"{said}. The nearer side is clear at [{at[0]:.0f}, {at[1]:.0f}]: {_numbers(point)}.",
        True,
    )


def _no_camera(name: str, seen: Any) -> VerbResult:
    return VerbResult.fail(
        f"There is no camera {name!r}: the last look has {', '.join(seen.cameras)}."
    )


NO_PICTURE = "There is no picture yet: observe first."


async def locate(ctx: VerbContext, p: LocateParams) -> VerbResult:
    transport: Any = ctx.transport
    seen = transport.last_look
    if seen is None:
        return VerbResult.fail(NO_PICTURE)
    name, window = p.camera, None
    if name == CLOSE_UP:
        window = transport.window
        if window is None:
            return VerbResult.fail(f"There is no {CLOSE_UP}: zoom sets one, and observe brings it.")
        if not isinstance(window, ShownWindow):
            return VerbResult.fail(f"You have not seen this {CLOSE_UP} yet: observe first.")
        name = window.camera
    camera = seen.cameras.get(name)
    if camera is None:
        return _no_camera(p.camera, seen)
    found = [_point_words(camera, window, u, v) for u, v in p.points]
    state = await transport.get_state()
    said = [words for words, _ in found]
    if (age := state.t - seen.state.t) > _step_s(ctx) / 2:
        said.insert(0, f"The picture is {age:.1f} s old: what moved since is no longer there.")
    said.append(f"{_capital(_left(state))}.")
    return VerbResult(ok=any(ok for _, ok in found), summary="\n".join(said))


async def zoom(ctx: VerbContext, p: ZoomParams) -> VerbResult:
    transport: Any = ctx.transport
    if p.camera is None or p.u is None or p.v is None:
        transport.set_window(None)
        return VerbResult.success(f"No {CLOSE_UP} from here on.")
    seen, name, u, v = transport.last_look, p.camera, p.u, p.v
    if seen is None:
        return VerbResult.fail(NO_PICTURE)
    if name == CLOSE_UP and isinstance(transport.window, ShownWindow):
        name = transport.window.camera
        u, v = transport.window.source(u, v)
    camera = seen.cameras.get(name)
    if camera is None:
        return _no_camera(p.camera, seen)
    width, height = _size(camera, None)
    if not (0 <= u < width and 0 <= v < height):
        return VerbResult.fail(
            f"[{p.u:g}, {p.v:g}] is outside the picture, which is {width} by {height}."
        )
    wide, high = width // p.factor, height // p.factor
    left = min(max(round(u - wide / 2), 0), width - wide)
    top = min(max(round(v - high / 2), 0), height - high)
    window = Window(name, left, top, wide, high, p.factor)
    transport.set_window(window)
    return VerbResult.success(f"{CLOSE_UP} is {_window_words(window)}: observe to see it.")


# ── the cards ────────────────────────────────────────────────────────────────────────────────

OBSERVE = (
    "Take a picture with every camera. Takes no simulated time. Call it as robot_observe: run as a "
    "verb it returns the words without the pictures. For each picture it says at which pixel the "
    "tool point falls and which way +x and +y run in it. Right after zoom, with nothing moved "
    f"since your last look, only {CLOSE_UP} comes: the others have not changed."
)
LOCATE = (
    "Turn pixels of your last look into points (x, y, z) in metres, by the camera's own depth. "
    f"Takes no simulated time. camera is a picture's name, {CLOSE_UP} included; points is up to "
    f"{MAX_POINTS} pixels [u, v], u to the right and v down from the top left corner. A point is "
    "on the surface seen at that pixel. It says nothing of the thing's middle, its far side or "
    "what is hidden. A pixel on an edge may belong to either side: the answer says so and gives "
    "the nearest clear pixel on the nearer side. After a move the picture is old, and the answer "
    "says by how much."
)
ZOOM = (
    f"Enlarge part of a picture: the next observe brings it as {CLOSE_UP}. Takes no simulated "
    "time. Give camera, the pixel u, v to centre on, and factor, 2 to 8. It stays on that part of "
    "that camera's picture until you zoom elsewhere. With no parameters it ends."
)
REPORT_STATE = (
    "The state line that ends every answer, and the instruction again. Takes no simulated time."
)
MOVE_TOOL = (
    "Move the tool point in a straight line and wait until it arrives. The tool point is midway "
    f"between the finger pads; the fingertips reach {TIPS_PAST} past it, and the pads are 2 cm "
    f"wide. Open, the hand is {TIPS_ACROSS_CM} cm wide at the tips and {HAND_ACROSS_CM} cm wide "
    f"from {HAND_BEHIND_CM} cm behind the tool point on.\n"
    "x, y, z: metres, x forward from the robot's base, y to its left, z up.\n"
    "pitch, yaw, roll: degrees, which way the fingers point. pitch 90 is straight down, 0 is "
    "level, 45 halfway, over 90 leans back toward the base. yaw is where they face, seen from "
    "above: 0 forward, 90 left, -90 right. The pads close along a level line across the way yaw "
    "faces, also when the fingers point straight down: at yaw 0 they close from left and right, at "
    "yaw 90 from front and back. So to grip something long across its narrow side, set yaw to the "
    "direction its length runs, atan2(dy, dx) of two points along it. Straight down, yaw + 180 is "
    "the same grip: take the one nearer to the present yaw. roll twists the hand about its "
    "fingers: at 90 the pads close from above and below, and roll + 180 is the same grip at any "
    "pitch.\n"
    'Whatever you leave out stays as it is: {"z": 0.3} goes straight up.\n'
    f"speed: the most it goes, metres a second, {SPEED_M_S:g} if left out, {SPEED_MIN_M_S:g} to "
    f"{SPEED_MAX_M_S:g}. Use 0.1 to 0.2 where the fingers, or what they hold, may touch something. "
    "A turn of 90 degrees takes about a second, so turn on the way and not on the spot.\n"
    "Nothing avoids obstacles for you: hand, arm and what it holds sweep straight there. "
    f"Reached means measured, within {1000 * ARRIVED_M:.0f} mm and "
    f"{math.degrees(ARRIVED_RAD):.0f} degrees. NOT reached says where it stands against the point "
    "you asked for; it tries nothing further, and presses on until you send it elsewhere. A pose "
    "the arm cannot hold, or not get to in a straight line, is refused before anything moves."
)
MOVE_TOOL_PATH = (
    f"Up to {MAX_WAYPOINTS} moves in one call: waypoints, each with move_tool's parameters, and "
    "grip, open or close, done on arrival. What a waypoint leaves out stays as in the one before. "
    "The arm stops at the last one and wherever it grips; any other it only passes, within "
    f"{100 * PASSED_M:.0f} cm. It ends at the first waypoint not reached and says which. It does "
    "not end when a grip closes on nothing: the answer gives the gap at each. Faster than single "
    "moves, and blind: for a stretch you can already see clearly."
)
GRIPPER = (
    "action open or close, and wait until the fingers stop. The answer gives the gap between the "
    "pads: 85 mm open, 2 mm closed on nothing. A gap that stays after closing proves that "
    "something that thick is between them. It does not prove what it is, nor that it will hold. "
    "Closing carries pads and tips up to 14 mm further the way the fingers point: with the tool "
    f"point less than {CLOSE_ABOVE_CM} cm above a table, the tips run into it."
)
WAIT = (
    f"Hold still while the scene goes on, up to {MAX_WAIT_S:g} seconds, for something to stop "
    "moving. Costs what you ask for."
)


def robolab_verbs() -> dict[str, Verb]:
    running: list[Precondition] = [_episode_running]
    looks: tuple[tuple[str, str, Any, type[BaseModel], float], ...] = (
        ("observe", OBSERVE, observe, NoParams, LOOK_TIMEOUT_S),
        ("locate", LOCATE, locate, LocateParams, READ_TIMEOUT_S),
        ("zoom", ZOOM, zoom, ZoomParams, READ_TIMEOUT_S),
        ("report_state", REPORT_STATE, report_state, NoParams, READ_TIMEOUT_S),
    )
    moves: tuple[tuple[str, str, Any, type[BaseModel], float], ...] = (
        ("move_tool", MOVE_TOOL, move_tool, MoveToolParams, MOVE_TIMEOUT_S),
        ("move_tool_path", MOVE_TOOL_PATH, move_tool_path, MoveToolPathParams, MOVE_TIMEOUT_S),
        ("gripper", GRIPPER, gripper, GripperParams, MOVE_TIMEOUT_S),
        ("wait", WAIT, wait, WaitParams, MOVE_TIMEOUT_S),
    )
    return {
        name: Verb(
            name,
            card,
            execute,
            params,
            timeout_s=timeout,
            preconditions=list(running),
            read_only=name in {look[0] for look in looks},
            core=name in ("observe", "report_state"),
        )
        for name, card, execute, params, timeout in (*looks, *moves)
    }


def cards() -> str:
    """Every tool as the pilot reads it in its prompt: the call, then the card. They are the words
    `robot_list_verbs` returns, without the JSON around them, which is as long again."""
    return "\n\n".join(
        f"{_call(verb.name, verb.params)}\n{verb.description}" for verb in robolab_verbs().values()
    )


def _call(name: str, params: type[BaseModel]) -> str:
    fields = list(params.model_fields)
    if params is MoveToolPathParams:
        fields = [f"waypoints: [{{{', '.join(Waypoint.model_fields)}}}, ...]"]
    return f"{name} {{{', '.join(fields)}}}"
