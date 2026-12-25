"""Gate 0: what the simulator says about every number this package took from reading.

The arm's chain, the lag of its drives, the pads' geometry, the cameras' poses and what depth means
were all read in RoboLab's source or a datasheet. Before any LLM flies the simulator, this program
moves the arm through one episode by itself, measures each of them and says where the reading was
wrong:

    python -m roboglot_robolab.gate0 --address 127.0.0.1:8795 --out gate0

With `--engine COMMAND --task T --out D` it starts the simulator too, as the benchmark's runner
does, for one practice episode, and ends it. Then it also says how long a start and the way out
take. That is the first thing to do on a new machine, before an LLM flies there. The last line it
prints is one word: GOOD, or LOOK under the lines that made it say so.

With `--closes 8` it does something else instead, in an episode of its own that has 2 minutes: it
closes the hand on things that stand there, with the arm at rest, and sees whether the reading that
looked finished still stands once the arm has moved.

It is a calibration and no pilot. Its motions are its own, drawn from a seed inside a box above the
table, it never reads the instruction, and it runs on a randomized layout, never in an episode that
counts. Nothing the pilot is given knows of it.

It goes through the same transport as the pilot's tools, so what it measures is what they will get,
delays and all.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from roboglot.transport.base import Intent, TransportError
from roboglot_robolab.farend import geometry as geo
from roboglot_robolab.farend.play import WRIST_POSE
from roboglot_robolab.farend.wirecodec import Camera, State
from roboglot_robolab.verbs import (
    GRIP_BEGIN_S,
    GRIP_STILL,
    GRIP_STILL_STEPS,
    NOTHING_MM,
    OPEN_MM,
    SLIPPED_MM,
)

SPEED_M_S = 0.4
TURN_RAD_S = math.radians(90)
"""How fast the arm is sent between two poses: about what the pilot's tools ask of it."""
BOX_M = ((0.35, 0.62), (-0.25, 0.25), (0.22, 0.45))
"""Where the tool's base is sent, x and y in the robot's frame and z above the table: in front of
the arm, and high enough to clear what stands there."""
TILT_RAD = math.radians(30)
"""The furthest from straight down a pose here points the fingers."""
SETTLE_S = 1.0
"""How long the arm is held at each pose before it is read."""
STILL_MM = 2.0
"""How far an arm that is told to stay may move."""
SEEN_SHARE = 0.1
"""A picture has distances where at least so much of it has. Where nothing is hit there is none."""
PATCH_PX, PATCH_M = 8, 0.010
"""What moved between two pictures is counted in patches so many pixels wide and high, most of which
are that much nearer or further than they were. An edge that flickers is too thin for one."""
RING_RAD = 0.06
"""Within this of 0 at joint 2, joints 1 and 3 turn about one line, and the simulator's arm has next
to no hold to the side: it runs on while its target stands still. RoboLab's makers know of it
(NVlabs/RoboLab, issue 60), and `sideways.py` makes up for it. With the fingers straight down that
is a ring about the arm's base some 4 cm wide, further out the higher the hand is."""
RING_HIGH_M = (0.20, 0.25, 0.30)
"""How high over the table the pads are in the moves that end in it: as clear of what stands there
as in `BOX_M`."""
SIDEWAYS_M, INSIDE_M, BEYOND_M = 0.20, -0.02, 0.05
"""How long such a move is, and how much further out than the middle of the ring it ends: in the
ring, 2 cm nearer to the base, so that it crosses the middle on its way, and beside the ring, where
the arm has its hold. None ends in the middle itself: over some 8 mm there the drives have no pull
at all, and nothing that they are sent holds the arm."""
STAND_S = 1.5
"""How long the arm is held at the end of one."""
RAN_ON_MM = 10.0
"""How far past its end the hand may run. In the ring it is 1 mm at the most on our practice arm,
which is held there as badly as RoboLab's is in public recordings, and 28 to 30 without
`sideways.py`. The worst of three is 14 mm on one held half as well, and 22 where it is not known
from the start that it is weak."""
CLEAR_M = 0.06
FLAT_M = 0.004
"""A spot of the table is flat enough to touch when everything seen within `CLEAR_M` of it is
within `FLAT_M` of one height."""
ARM_HIGH_M = 0.18
"""What is seen higher than this over the table may be the arm itself, and counts for nothing. What
stands so high is seen lower down as well."""
OVER_M, INNER_M = 0.25, 0.42
"""The closed fingertips come down on that spot from so high above it, and the arm turns to its side
so far from its base, which is short of where it has no hold (`RING_RAD`)."""
TOUCH_SPEED_M_S = 0.03
TOUCH_GAP_M = 0.010
"""The table has been touched once the arm is this far short of where it was sent, which is more
than twice its lag at the speed of the touch."""
SEGMENT_STEPS = 15
LAG_READS_S = 0.15
"""What drives that trail by `kinematics.LAG_S`, 0.2 s, read as here. It is less, since a reading is
of the end of the step its row was sent for. A lag of 0.15 s reads as 0.11, and 0.25 as 0.19."""
LAG_GOOD_S = (0.13, 0.19)
"""Where it may read for the pilot's moves to end well, since the tools send every joint ahead by
what `kinematics.LAG_S` says. Reckoned for a way of 41 cm at 0.5 m/s, with 0 to 3.5 kg m2 for each
joint to turn: in here the hand runs at most 7 mm past its point, and ends at most 0.3 s later than
with drives that trail as they should. Where 0.127 is read it runs up to 14 mm past, and where 0.21
is read it ends 0.4 to 0.5 s later."""
CLOSED_REACH_M = 0.1628
"""From `base_link` to the closed fingertips, by Robotiq's drawing of the 2F-85."""
PADS_AT = ((0.0, (0.625, 0.721)), (1.0, (0.614, 0.676)))
"""Where the middle of the pads falls in the wrist picture, the fingers open and closed, as shares
of its width and height. RoboLab tells its own LLM policies so, in
`policies/ai_native/common/prompts.py`."""
PADS_OFF = 0.008
"""How far from there the camera's pose and focal length may put it, of the picture's width: 10
pixels of 1280."""
MOUNT_OFF_MM, MOUNT_OFF_DEG = 2.0, 1.0
"""How far the mount may be from the one in RoboLab's `robolab/robots/droid.py`. A pose that is 3 cm
to the side of its camera, or turned by 10 degrees, puts what `locate` is asked for in the wrist
picture 30 or 14 mm beside where it is."""
WIDE_M, HIGH_M = (0.012, 0.062), (0.035, 0.20)
"""How wide and how high a thing may be to be closed on here: with room left between the open pads,
and reaching up between them where the fingertips are still clear of the table."""
ABOVE_M, DEEP_M = 0.030, 0.030
"""The pads' midpoint goes no lower than this over the table, and this far below a thing's top."""
ROOM_M = (0.085, 0.030)
"""Nothing else may stand so near a thing's middle: the way the pads part, and across it."""
REST_S, HOLD_S = 2.0, 0.5
"""How long the pads close with the arm at rest, and how long it is held after each motion."""
NOISE_M = 0.1
"""How far the things are moved in the episode that this program starts the simulator for, as in all
practice. The layouts that count are never flown here."""
STEP_MOST_MS = 500.0
"""How long a control step may take by the wall's clock. RoboLab's docs speak of 1 to 2 of them a
second and others' published runs had 2.9. At more than this the benchmark's 1,200 episodes take
days more."""
ROW_S = 600.0
"""How long the simulator may take to write an episode down once it is over."""
LIFT_M, LIFTS_M_S = 0.02, (0.1, 0.3)
"""How far up the first motion after a close goes, and how fast, in turn. A control step at 0.3 m/s
is 2 cm long, so one centimetre would not be 0.3."""
CARRY_M, CARRIES_M_S = 0.20, (0.3, 0.5, 0.5)
"""How far the hand is carried to the side then, and how fast: there, back, and there again."""


@dataclass
class Check:
    """One number, what was expected of it and where that came from."""

    name: str
    measured: float
    unit: str
    expected: str
    ok: bool | None
    """None where there is nothing to hold it to: it is measured to be used."""
    note: str = ""


@dataclass
class Report:
    engine: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def add(
        self, name: str, measured: float, unit: str, expected: str, ok: bool | None, note: str = ""
    ) -> None:
        self.checks.append(Check(name, float(measured), unit, expected, ok, note))

    def lines(self) -> list[str]:
        """The table a person reads."""
        rows = [("check", "measured", "expected", "")]
        for c in self.checks:
            verdict = "" if c.ok is None else "ok" if c.ok else "LOOK"
            rows.append((c.name, f"{round(c.measured, 6):.4g} {c.unit}", c.expected, verdict))
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        out = [
            "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)) for row in rows
        ]
        return [line.rstrip() for line in out] + [
            f"  {c.name}: {c.note}" for c in self.checks if c.note
        ]

    def verdict(self) -> list[str]:
        """What is not as expected, in words, and then one word for all of it."""
        said = []
        for c in self.checks:
            if c.ok is False:
                was = f"{c.measured:.4g} {c.unit}".strip() if math.isfinite(c.measured) else ""
                hoped = f"{c.expected} was expected" if c.expected else c.note
                said.append(f"  {c.name}: {', and '.join(filter(None, [was, hoped]))}")
        return ["", "Not as expected:", *said, "LOOK"] if said else ["", "GOOD"]


class Over(Exception):
    """The episode ended before the program was through."""


class Arm:
    """The transport, driven in straight lines, with everything it read on the way kept."""

    def __init__(self, robot: Any) -> None:
        self.robot = robot
        self.commanded_rows: list[np.ndarray] = []
        self.measured_rows: list[np.ndarray] = []
        self.steps, self.wall_s = 0, 0.0

    @property
    def step_s(self) -> float:
        return float(self.robot.step_s)

    async def extras(self) -> dict[str, Any]:
        state = await self.robot.get_state()
        if state.extras.get("over"):
            raise Over
        return dict(state.extras)

    async def commanded(self) -> np.ndarray:
        return np.asarray((await self.extras())["commanded"], dtype=np.float64)

    async def tool(self) -> np.ndarray:
        got = (await self.extras())["tool"]
        if got is None:
            raise RuntimeError("the arm cannot be read: its pose is not a number")
        return np.asarray(got, dtype=np.float64)

    async def go(self, target: np.ndarray, *, closed: bool, steps: int) -> np.ndarray:
        """`steps` control steps in a straight line to `target`. Returns the reading after each,
        as rows of the wire's `State`."""
        start = await self.commanded()
        path = geo.segment(start, target, steps)
        rows: list[np.ndarray] = []
        for at in range(0, steps, SEGMENT_STEPS):
            piece = path[at : at + SEGMENT_STEPS]
            intent = Intent(
                kind="pose",
                params={"tool": piece[-1].tolist(), "closed": closed, "steps": len(piece)},
            )
            began = time.monotonic()
            ack = await self.robot.send_intent(intent)
            self.wall_s += time.monotonic() - began
            if not ack.accepted:
                if (await self.robot.get_state()).extras.get("over"):
                    raise Over
                raise RuntimeError(f"a move was refused: {ack.reason}")
            rows.append(np.asarray(self.robot.last_trace, dtype=np.float64))
        got = np.concatenate(rows)
        self.steps += len(got)
        self.commanded_rows.append(path)
        self.measured_rows.append(got)
        return got

    async def grip(self, *, opened: bool, steps: int) -> np.ndarray:
        began = time.monotonic()
        ack = await self.robot.send_intent(
            Intent(kind="gripper", params={"open": opened, "steps": steps})
        )
        self.wall_s += time.monotonic() - began
        if not ack.accepted:
            raise Over
        self.steps += steps
        return np.asarray(self.robot.last_trace, dtype=np.float64)

    def steps_for(self, start: np.ndarray, end: np.ndarray, speed: float = SPEED_M_S) -> int:
        far = float(np.linalg.norm(end[:3] - start[:3])) / speed
        turn = geo.angle_between(end[3:], start[3:]) / TURN_RAD_S
        return max(1, math.ceil(max(far, turn) / self.step_s))


# ── what the pictures say about the table ────────────────────────────────────────────────────


def cloud(camera: Camera, every: int = 4) -> np.ndarray:
    """The points a camera's depth picture shows, `(n, 3)` in the robot's frame."""
    height, width = camera.depth.shape
    v, u = np.mgrid[0:height:every, 0:width:every]
    depth = np.asarray(camera.depth, dtype=np.float64)[v, u]
    seen = np.isfinite(depth) & (depth > 0)
    u, v, depth = u[seen], v[seen], depth[seen]
    k = camera.k
    rays = np.stack(
        ((u - k[0, 2] + 0.5) / k[0, 0], (v - k[1, 2] + 0.5) / k[1, 1], np.ones(len(u))), axis=1
    )
    return (rays * depth[:, None]) @ camera.pose[:3, :3].T + camera.pose[:3, 3]


def table_height(points: np.ndarray) -> float:
    """The height most points in front of the arm share, to the millimetre."""
    near = points[
        (points[:, 0] > 0.25)
        & (points[:, 0] < 0.8)
        & (np.abs(points[:, 1]) < 0.4)
        & (np.abs(points[:, 2]) < 0.6)
    ]
    if len(near) < 200:
        raise RuntimeError(f"only {len(near)} points are seen in front of the arm")
    counts, edges = np.histogram(near[:, 2], np.arange(-0.6, 0.6, 0.005))
    at = int(np.argmax(counts))
    level = near[(near[:, 2] >= edges[at] - 0.005) & (near[:, 2] <= edges[at + 1] + 0.005)]
    return float(np.median(level[:, 2]))


def stirred(before: Camera, after: Camera) -> int:
    """In how many patches of a camera's picture something moved from one look to another."""
    was, now = (np.where(np.isfinite(c.depth), c.depth, 0.0) for c in (before, after))
    other = np.abs(now - was) > PATCH_M
    high, wide = (n // PATCH_PX for n in other.shape)
    patches = other[: high * PATCH_PX, : wide * PATCH_PX].reshape(high, PATCH_PX, wide, PATCH_PX)
    return int((patches.mean(axis=(1, 3)) > 0.5).sum())


def flat_spot(points: np.ndarray, table: float) -> np.ndarray | None:
    """The middle of the clearest flat piece of the table the arm can touch, as x, y and height.
    Nothing stands nearer to it than that is high, so there is room for the hand."""
    best: tuple[float, np.ndarray] | None = None
    high = points[:, 2] - table
    off = points[(np.abs(high) > FLAT_M) & (high < ARM_HIGH_M)]
    tall = np.maximum(off[:, 2] - table, 0)
    for x in np.arange(0.38, 0.62, 0.02):
        for y in np.arange(-0.24, 0.26, 0.02):
            here = points[np.hypot(points[:, 0] - x, points[:, 1] - y) < CLEAR_M]
            if len(here) < 40:
                continue
            low, high = np.percentile(here[:, 2], [2, 98])
            if high - low > FLAT_M or abs(float(np.median(here[:, 2])) - table) > 0.02:
                continue
            room = np.hypot(off[:, 0] - x, off[:, 1] - y) - tall
            clear = float(room.min()) if len(off) else 1.0
            if clear > (best[0] if best else 0):
                best = clear, np.array([x, y, float(np.median(here[:, 2]))])
    return None if best is None else best[1]


@dataclass
class Thing:
    """Something that stands by itself on the table, as a picture from above shows it."""

    at: np.ndarray
    """The middle of its top, in the robot's frame."""
    wide: float
    """Across the side the pads would close on."""
    yaw: float
    """How far the hand turns about the vertical, from pointing straight down, to close on that."""
    room: float
    """To whatever else stands nearest."""


def things(points: np.ndarray, table: float, cell: float = 0.004) -> list[Thing]:
    """What the pads could close on in reach of the arm, the one with the most room first."""
    corner = np.array([0.30, -0.35])
    high = points[:, 2] - table
    here = points[
        (high > 0.012)
        & (high < HIGH_M[1] + 0.05)
        & (points[:, 0] > corner[0])
        & (points[:, 0] < 0.72)
        & (np.abs(points[:, 1]) < -corner[1])
    ]
    cells, at = np.unique(
        np.floor((here[:, :2] - corner) / cell).astype(int), axis=0, return_inverse=True
    )
    tops = np.full(len(cells), -np.inf)
    np.maximum.at(tops, at.ravel(), here[:, 2])
    middles = (cells + 0.5) * cell + corner
    left = {(int(x), int(y)): i for i, (x, y) in enumerate(cells)}
    found = []
    while left:
        spot, first = left.popitem()
        queue, group = [spot], [first]
        for x, y in queue:  # which grows as it is gone through
            for near in ((x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if near in left:
                    queue.append(near)
                    group.append(left.pop(near))
        spots, others = middles[group], np.delete(middles, group, axis=0)
        top = float(np.percentile(tops[group], 90))
        best: tuple[float, int, np.ndarray] | None = None
        for turn in range(-90, 90, 5):
            across = np.array([-math.sin(math.radians(turn)), math.cos(math.radians(turn))])
            axes = np.stack((across, [across[1], -across[0]]))
            reach = spots @ axes.T
            wide = float(np.ptp(reach[:, 0])) + cell
            middle = (reach.max(axis=0) + reach.min(axis=0)) / 2 @ axes
            free = (np.abs((others - middle) @ axes.T) >= ROOM_M).any(axis=1).all()
            if free and WIDE_M[0] <= wide <= WIDE_M[1] and (best is None or wide < best[0]):
                best = wide, turn, middle
        if best is not None and HIGH_M[0] <= top - table <= HIGH_M[1]:
            wide, turn, middle = best
            room = float(np.min(np.linalg.norm(others - middle, axis=1))) if len(others) else 1.0
            found.append(Thing(np.append(middle, top), wide, math.radians(turn), room))
    return sorted(found, key=lambda thing: -thing.room)


# ── what the rows say about the drives ───────────────────────────────────────────────────────


def lag(commanded: np.ndarray, measured: np.ndarray, step_s: float) -> float:
    """How many seconds the arm runs behind where it is sent: the shift that lays the measured
    path over the commanded one best."""
    n = len(commanded)
    if n < 8:
        return math.nan
    best, found = math.inf, math.nan
    at = np.arange(n, dtype=np.float64)
    for shift in np.arange(0.0, min(12.0, n / 2), 0.1):
        moved = np.stack([np.interp(at - shift, at, commanded[:, i]) for i in range(3)], axis=1)
        error = float(np.sum((moved - measured) ** 2))
        if error < best:
            best, found = error, float(shift)
    return found * step_s


def settled_after(errors: np.ndarray, within: float, step_s: float) -> float:
    """Seconds until the error comes within `within` and stays there, or NaN."""
    outside = np.flatnonzero(errors > within)
    if len(outside) == 0:
        return 0.0
    if outside[-1] == len(errors) - 1:
        return math.nan
    return float((outside[-1] + 1) * step_s)


@dataclass
class Grip:
    """One close and what became of it, by the closure's own reading. Gaps are in millimetres."""

    finished_s: float
    """When the pilot's own tool would have said that the close is finished."""
    finished_mm: float
    rest_mm: float
    """After `REST_S`, the arm still at rest."""
    moved_mm: list[float]
    """At the end of each motion after that."""
    word: str
    """`held`; `went on` or `shut` where the fingers closed further once the close had looked
    finished, the second down to nothing; `gave` where they were pushed apart; and `on nothing`
    where they had shut before the arm moved."""


def gripped(closing: np.ndarray, moved: Sequence[np.ndarray], step_s: float) -> Grip:
    """What a close was worth, from the closure before it and at each step of it, and at each step
    of every motion after it."""
    still = np.abs(np.diff(closing)) < GRIP_STILL
    begun = np.abs(closing - closing[0]) >= GRIP_STILL
    late = (np.arange(len(closing)) + 0.5) * step_s >= GRIP_BEGIN_S
    after = next(
        (
            i
            for i in range(GRIP_STILL_STEPS, len(closing))
            if still[i - GRIP_STILL_STEPS : i].all() and (begun[i] or late[i])
        ),
        len(closing) - 1,
    )
    ends = [closing[after], closing[-1], *(m[-1] for m in moved)]
    finished, rest, *gaps = (1000 * geo.pad_gap(float(end)) for end in ends)
    off = [gap - finished for gap in (rest, *gaps)]
    if rest <= NOTHING_MM:
        word = "on nothing"
    elif min(gaps, default=rest) <= NOTHING_MM:
        word = "shut"
    elif min(off) <= -SLIPPED_MM:
        word = "went on"
    else:
        word = "gave" if max(off) >= SLIPPED_MM else "held"
    return Grip(after * step_s, finished, rest, [round(gap, 2) for gap in gaps], word)


# ── the program ──────────────────────────────────────────────────────────────────────────────


def joint_2(pose: np.ndarray, near: np.ndarray) -> float | None:
    """Where joint 2 is with the hand at this pose, or None where the arm cannot get there."""
    from roboglot_robolab.farend import kinematics

    held = kinematics.inverse(pose, near)
    if isinstance(held, kinematics.Unreachable) or kinematics.reach_refusal(pose, near):
        return None
    return float(held.q[1])


def ring_at(height: float, near: np.ndarray) -> float:
    """How far in front of the arm's base joint 2 is 0, with the fingers straight down and
    `base_link` at this height."""
    low, high = 0.30, 0.70
    for _ in range(12):
        middle = (low + high) / 2
        at = joint_2(np.array([middle, 0.0, height, *geo.DOWN]), near)
        # too near the base for the arm to fold itself there is before the ring, and too far beyond
        if at is None:
            at = -1.0 if middle < 0.5 else 1.0
        low, high = (middle, high) if at < 0 else (low, middle)
    return (low + high) / 2


def draw_poses(count: int, seed: int, table: float, near: np.ndarray) -> list[np.ndarray]:
    """`count` poses of `base_link` in the box above the table that the arm can reach, and where it
    has its hold to the side."""
    rng = np.random.default_rng(seed)
    found: list[np.ndarray] = []
    for _ in range(count * 40):
        if len(found) == count:
            break
        spot = np.array([rng.uniform(*span) for span in BOX_M])
        spot[2] += table + geo.pad_forward(0)
        yaw = geo.turned([0, 0, 1], rng.uniform(-math.pi / 3, math.pi / 3))
        about = rng.uniform(0, 2 * math.pi)
        tilt = geo.turned([math.cos(about), math.sin(about), 0], rng.uniform(0, TILT_RAD))
        pose = np.concatenate((spot, geo.multiply(tilt, geo.multiply(yaw, geo.DOWN))))
        if abs(joint_2(pose, near) or 0.0) > 2 * RING_RAD:
            found.append(pose)
    if len(found) < count:
        raise RuntimeError(f"only {len(found)} of {count} poses in the box can be reached")
    return found


async def measure(
    robot: Any,
    *,
    poses: int = 10,
    seed: int = 0,
    touch: bool = True,
    say: Callable[[str], None] = lambda _: None,
) -> Report:
    """Everything Gate 0 asks, in one episode of a connected robot. `say` hears what it is doing."""
    from roboglot_robolab.farend import kinematics

    report = Report()
    arm = Arm(robot)
    first = await arm.extras()
    report.engine = {
        "engine": getattr(robot, "engine", ""),
        "versions": dict(getattr(robot, "versions", {}) or {}),
        "action_space": first.get("action_space"),
        "step_s": arm.step_s,
        "time_limit_s": first.get("time_limit_s"),
    }
    chain_mm: list[float] = []
    chain_deg: list[float] = []

    async def hold_chain() -> None:
        now = await arm.extras()
        reckoned = np.asarray(kinematics.forward(np.asarray(now["q"], dtype=np.float64)))
        tool = np.asarray(now["tool"], dtype=np.float64)
        chain_mm.append(1000 * float(np.linalg.norm(reckoned[:3] - tool[:3])))
        chain_deg.append(math.degrees(geo.angle_between(reckoned[3:], tool[3:])))

    try:
        await hold_chain()
        say("the first look")
        table = table_height(cloud(await _first_second(robot, arm, report)))
        report.raw["table_m"] = table
        say(f"{poses} poses")
        await _poses(
            arm, report, draw_poses(poses, seed, table, np.asarray(first["q"])), hold_chain
        )
        say("the gripper")
        await _gripper(arm, report)
        say("the wrist camera")
        await _wrist(robot, arm, report, table)
        if touch:
            say("the touch")
            await _touch(robot, arm, report)
        # last, since nobody knows where an arm without its hold is after them
        say("sideways, to where the arm has little hold and beside it")
        await _sideways(arm, report, table, np.asarray(first["q"]))
    except Over:
        report.add("time", 0, "", "", False, "the episode ended first: give it a longer one")
    except (RuntimeError, TransportError) as e:
        report.add("the rest", math.nan, "", "", False, f"it broke off here: {e}")
    if chain_mm:
        report.add("the chain, position", max(chain_mm), "mm", "under 1", max(chain_mm) < 1)
        report.add("the chain, rotation", max(chain_deg), "deg", "under 0.2", max(chain_deg) < 0.2)
    if arm.steps:
        step_ms, most = 1000 * arm.wall_s / arm.steps, f"under {STEP_MOST_MS:g}"
        report.add("a control step, wall clock", step_ms, "ms", most, step_ms < STEP_MOST_MS)
    return report


async def _first_second(robot: Any, arm: Arm, report: Report) -> Camera:
    """What an episode begins with: a picture with distances from each camera, an arm that stays
    where it is, and things that no longer move. Returns the shoulder's picture at the end of it."""
    before = await robot.look()
    stood = await arm.tool()
    rows = await arm.go(await arm.commanded(), closed=False, steps=round(SETTLE_S / arm.step_s))
    began = time.monotonic()
    after = await robot.look()
    look_s = time.monotonic() - began
    shares = {
        name: float(np.mean(np.isfinite(camera.depth) & (camera.depth > 0)))
        for name, camera in after.cameras.items()
    }
    seen, want = sum(share > SEEN_SHARE for share in shares.values()), max(2, len(shares))
    told = ", ".join(f"{share:.0%} of {name}" for name, share in shares.items())
    report.add("pictures with distances", seen, "", f"{want}", seen == want, told)
    moved = 1000 * float(np.max(np.linalg.norm(rows[:, 2:5] - stood[:3], axis=1)))
    report.add("the arm, told to stay, moved", moved, "mm", f"under {STILL_MM:g}", moved < STILL_MM)
    was, now = (next(iter(seen_then.cameras.values())) for seen_then in (before, after))
    count = stirred(was, now)
    why = "something still falls or rolls after the pilot's first look" if count else ""
    report.add("what else moved in that second", count, "patches", "0", count == 0, why)
    report.add("a look, wall clock", look_s, "s", "", None)
    return now


async def _poses(arm: Arm, report: Report, targets: list[np.ndarray], hold_chain: Any) -> None:
    lags: list[float] = []
    after_5: list[float] = []
    after_2: list[float] = []
    ends: list[np.ndarray] = []
    turns: list[float] = []
    for target in targets:
        start = await arm.commanded()
        path = geo.segment(start, target, arm.steps_for(start, target))
        going = await arm.go(target, closed=False, steps=len(path))
        lags.append(lag(path[:, :3], going[:, 2:5], arm.step_s))
        rest = await arm.go(target, closed=False, steps=round(SETTLE_S / arm.step_s))
        errors = np.linalg.norm(rest[:, 2:5] - target[:3], axis=1)
        after_5.append(settled_after(errors, 0.005, arm.step_s))
        after_2.append(settled_after(errors, 0.002, arm.step_s))
        ends.append(rest[-1, 2:5] - target[:3])
        turns.append(math.degrees(geo.angle_between(rest[-1, 5:9], target[3:])))
        await hold_chain()
    off = 1000 * np.array(ends)
    far = np.linalg.norm(off, axis=1)
    report.raw["arrival_mm"] = off.round(3).tolist()
    report.add("arrival after a second, worst", far.max(), "mm", "under 5", bool(far.max() < 5))
    report.add("arrival after a second, median", float(np.median(far)), "mm", "", None)
    report.add(
        "arrival, height", float(off[:, 2].mean()), "mm", "near 0", None, "a mean below 0 sags"
    )
    report.add("arrival, rotation, worst", max(turns), "deg", "under 2", max(turns) < 2)
    behind, (low, high) = float(np.nanmedian(lags)), LAG_GOOD_S
    report.add(
        "lag on the way",
        behind,
        "s",
        f"{low:g} to {high:g}",
        low <= behind <= high,
        f"drives that trail by kinematics.LAG_S read {LAG_READS_S:g}; with less the hand runs past "
        "its points, and with more it comes late",
    )
    for name, values in (("5 mm", after_5), ("2 mm", after_2)):
        worst = math.nan if any(math.isnan(v) for v in values) else max(values)
        late = f"not in the {SETTLE_S:g} s it was held"
        told = late if math.isnan(worst) else f"{worst / arm.step_s:.0f} control steps"
        report.add(f"within {name} after, worst", worst, "s", "", None, told)


async def _gripper(arm: Arm, report: Report) -> None:
    """Whether a hand with nothing in it reads as the tools take an empty hand to read. One that
    stops wider on nothing would be told as a grip each time it missed."""
    steps = round(1.5 / arm.step_s)
    for opened, name in ((False, "closes"), (True, "opens")):
        rows = await arm.grip(opened=opened, steps=steps)
        closure = rows[:, 16]
        end = float(closure[-1])
        took = settled_after(np.abs(closure - end), 0.02, arm.step_s)
        report.raw[f"gripper_{name}"] = closure.round(4).tolist()
        gap = 1000 * geo.pad_gap(end)
        good = gap >= OPEN_MM if opened else gap <= NOTHING_MM
        bound = f"at least {OPEN_MM:g}" if opened else f"at most {NOTHING_MM:g}"
        report.add(f"the gripper {name} on nothing, gap", gap, "mm", bound, good)
        report.add(f"the gripper {name}, time", took, "s", "", None)


async def _sideways(arm: Arm, report: Report, table: float, near: np.ndarray) -> None:
    """The arm's hold to the side. Three moves of the hand end where RoboLab's arm has little of it
    and `sideways.py` has to make up for that, and three like them further out, where nothing of the
    kind is known. And whether the package takes the arm for one that is weak there, as it does
    until it has seen that it is not."""
    flown: dict[float, list[dict[str, Any]]] = {INSIDE_M: [], BEYOND_M: []}
    joint = (await arm.extras()).get("action_space") == "joint"  # in the other nobody can help it
    side = SIDEWAYS_M
    for high in RING_HIGH_M:
        height = table + high + geo.pad_forward(0)
        ring = ring_at(height, near)
        for out, done in flown.items():
            end = np.array([ring + out, 0.0, height, *geo.DOWN])
            start = end.copy()
            start[1] += side
            done.append({"pads_up_m": high, "out_m": round(ring + out, 3)})
            done[-1] |= await _one_way(arm, start, end)
            side = -side
    report.raw["sideways"] = [one for done in flown.values() for one in done]
    for out, done in flown.items():
        inside = out == INSIDE_M
        where = "in the ring" if inside else f"{100 * out:.0f} cm further out"
        for what, name, most in (
            ("ran_on_mm", "ran on", RAN_ON_MM),
            ("off_mm", f"off after {STAND_S:g} s", 5.0),
        ):
            each = [one[what] for one in done]
            told = "each of the three: " + ", ".join(f"{mm:.0f}" for mm in each)
            good = max(each) < most if joint or not inside else None
            bound = "" if good is None else f"under {most:g}"
            report.add(f"sideways, {where}, {name}", max(each), "mm", bound, good, told)
    if joint:
        weak = [one["weak"] for one in flown[INSIDE_M]]
        why = "" if all(weak) else "this arm is another one than the package was made for"
        told, much = f"of {len(weak)}", f"{len(weak)}"
        report.add("sideways, in the ring, taken for weak", sum(weak), told, much, all(weak), why)


async def _one_way(arm: Arm, start: np.ndarray, end: np.ndarray) -> dict[str, Any]:
    """One straight move, held at its end: how far the hand ran on past that, how far off it is at
    last, where joints 1 and 2 are then, and whether the arm is taken for a weak one there."""
    await arm.go(start, closed=False, steps=arm.steps_for(await arm.commanded(), start))
    await arm.go(start, closed=False, steps=round(SETTLE_S / arm.step_s))
    going = await arm.go(end, closed=False, steps=arm.steps_for(start, end))
    held = await arm.go(end, closed=False, steps=round(STAND_S / arm.step_s))
    off = np.concatenate((going, held))[:, 2:5] - end[:3]
    way = (end[:3] - start[:3]) / np.linalg.norm(end[:3] - start[:3])
    now = await arm.extras()
    sent = now.get("q_sent")
    return {
        "weak": bool(now.get("loose")),
        "ran_on_mm": round(1000 * max(0.0, float(np.max(off @ way))), 2),
        "off_mm": round(1000 * float(np.linalg.norm(off[-1])), 2),
        "joint_1_off_rad": None if sent is None else round(float(held[-1, 9]) - sent[0], 4),
        "joint_2_rad": round(float(held[-1, 10]), 4),
    }


async def _wrist(robot: Any, arm: Arm, report: Report, table: float) -> None:
    """Whether the wrist camera is where its pose says at the moment of the picture, on the mount
    and with the pads in its picture where RoboLab has them, and agrees with the shoulder's about
    the same piece of table. The table is as flat a little to the side, so the last alone does not
    find a camera that stands beside its pose, nor the first where it always does so."""
    seen = await robot.look()
    cameras = list(seen.cameras.values())
    if len(cameras) < 2:
        return
    mounts: list[np.ndarray] = []
    gaps: list[float] = []
    beside: list[float] = []
    start = await arm.commanded()
    for push in ((0.0, 0.0, 0.0), (0.05, 0.06, 0.04), (-0.05, -0.06, 0.0)):
        target = start.copy()
        target[:3] += push
        await arm.go(target, closed=False, steps=arm.steps_for(await arm.commanded(), target, 0.2))
        # read while it still moves as well as at rest: a pose from another instant shows here
        seen = await robot.look()
        every = list(seen.cameras.values())
        shoulder, wrist = every[0], every[-1]  # the wrist's is the last, whether of two or three
        base = geo.pose_matrix(seen.state.tool)
        mounts.append(np.linalg.inv(base) @ wrist.pose)
        beside.append(_pads_beside(wrist, seen.state.tool))
        gaps += _disagreement(shoulder, wrist, table)
    spread = max(1000 * float(np.linalg.norm(m[:3, 3] - mounts[0][:3, 3])) for m in mounts)
    report.raw["wrist_mount"] = np.asarray(mounts[0]).round(5).tolist()
    report.add("the wrist camera moves on its mount", spread, "mm", "under 1", spread < 1)
    aside = 1000 * float(np.linalg.norm(mounts[0][:3, 3] - WRIST_POSE[:3, 3]))
    along = float(np.trace(mounts[0][:3, :3].T @ WRIST_POSE[:3, :3]))
    askew = math.degrees(math.acos(min(1.0, max(-1.0, (along - 1) / 2))))
    for what, off, unit, most in (
        ("the wrist camera's place on the hand", aside, "mm", MOUNT_OFF_MM),
        ("the wrist camera's turn on the hand", askew, "deg", MOUNT_OFF_DEG),
        ("the pads in the wrist picture", 1280 * max(beside), "px of 1280", 1280 * PADS_OFF),
    ):
        report.add(f"{what}, off RoboLab's", off, unit, f"under {most:.0f}", off < most)
    if gaps:
        middle = 1000 * float(np.median(gaps))
        report.add("the two cameras' points of one table", middle, "mm", "under 5", middle < 5)


def _pads_beside(wrist: Camera, tool: np.ndarray) -> float:
    """How far from `PADS_AT` the camera's pose puts the middle of the pads, at most, as a share of
    the picture's width."""
    height, width = wrist.depth.shape
    off = []
    for closure, (across, down) in PADS_AT:
        u, v, _ = geo.pixel_of(wrist, geo.point_ahead(tool, geo.pad_forward(closure)))
        off.append(math.hypot(u - across * width, v - down * height) / width)
    return max(off)


def _disagreement(shoulder: Camera, wrist: Camera, table: float) -> list[float]:
    """Points of the bare table that both cameras see, and how far apart they put them."""
    points = cloud(shoulder, every=16)
    level = points[np.abs(points[:, 2] - table) < FLAT_M]
    height, width = wrist.depth.shape
    out: list[float] = []
    for point in level:
        u, v, depth = geo.pixel_of(wrist, point)
        if not (depth > 0 and 0 <= u < width - 0.5 and 0 <= v < height - 0.5):
            continue
        measured = float(wrist.depth[round(v), round(u)])
        # something nearer hides the table there, and says nothing about the calibration
        if math.isfinite(measured) and measured > depth - 0.02:
            out.append(float(np.linalg.norm(geo.point_at(wrist, u, v, measured) - point)))
    return out


async def _touch(robot: Any, arm: Arm, report: Report) -> None:
    """The closed fingertips lowered onto a bare piece of table: their reach, the depth picture's
    height and the arm's own reading have to add up."""
    seen = await robot.look()
    shoulder = next(iter(seen.cameras.values()))
    points = cloud(shoulder, every=2)
    spot = flat_spot(points, table_height(points))
    if spot is None:
        why = "no bare piece of table with room for the hand is seen: another --seed has another"
        report.add("touch", math.nan, "", "", False, why)
        return
    report.raw["touch_at_m"] = spot.round(4).tolist()
    steps = round(1.0 / arm.step_s)
    await arm.grip(opened=False, steps=steps)
    above = np.concatenate((spot + np.array([0, 0, CLOSED_REACH_M + 0.05]), geo.DOWN))
    over, beside = above.copy(), above.copy()
    over[2] = beside[2] = spot[2] + CLOSED_REACH_M + OVER_M
    beside[:2] *= INNER_M / math.hypot(spot[0], spot[1])
    # high over what stands there, then straight out and straight down, with no more turn of the arm
    for place, held in ((beside, steps), (over, 0), (above, steps)):
        await arm.go(place, closed=True, steps=arm.steps_for(await arm.commanded(), place))
        if held:
            await arm.go(place, closed=True, steps=held)
    down, touched = above.copy(), False
    while down[2] > spot[2] + CLOSED_REACH_M - 0.04:
        down[2] -= TOUCH_SPEED_M_S * arm.step_s * 2
        await arm.go(down, closed=True, steps=2)
        if (await arm.tool())[2] - down[2] > TOUCH_GAP_M:
            touched = True
            break
    reach = float((await arm.tool())[2] - spot[2])
    await arm.go(above, closed=True, steps=arm.steps_for(await arm.commanded(), above, 0.2))
    if not touched:
        report.add("touch", reach, "m", "", False, "sent 4 cm below the table and never stopped")
        return
    near = abs(reach - CLOSED_REACH_M) < 0.006
    report.add("closed fingertips reach", 1000 * reach, "mm", f"{1000 * CLOSED_REACH_M:.1f}", near)


async def grips(robot: Any, *, closes: int, say: Callable[[str], None] = lambda _: None) -> Report:
    """Whether what a close says of a thing between the pads still stands once the arm has moved.

    The pads close on something that stands by itself, with the arm at rest. Then the hand goes up,
    slowly and quickly in turn, and is carried to and fro. The closure is read at every control step
    of it, and at the end the shoulder's camera says whether the thing's place is bare. A close on
    nothing says nothing here: it is not counted, and that place is not tried again."""
    report, arm = Report(), Arm(robot)
    done: list[dict[str, Any]] = []
    passed: list[np.ndarray] = []
    hold = round(HOLD_S / arm.step_s)
    try:
        joints = np.asarray((await arm.extras())["q"], dtype=np.float64)
        table = table_height(cloud(next(iter((await robot.look()).cameras.values()))))
        over = np.array([0.46, 0.0, table + 0.42 + geo.pad_forward(0), *geo.DOWN])
        while sum(one["word"] != "on nothing" for one in done) < closes:
            await arm.go(over, closed=False, steps=arm.steps_for(await arm.commanded(), over))
            await arm.go(over, closed=False, steps=hold)
            before = list((await robot.look()).cameras.values())
            found = things(cloud(before[-1], every=2), table)
            if (chosen := _reachable(found, table, joints, passed)) is None:
                why = "nothing more that stands by itself, in reach and narrow enough, is seen"
                report.add("things to close on", len(done), "", f"{closes}", False, why)
                break
            thing, above, grasp = chosen
            speed = LIFTS_M_S[len(done) % len(LIFTS_M_S)]
            closing, moved, side = await _close_and_carry(arm, above, grasp, speed)
            grip = gripped(closing, moved, arm.step_s)
            after = next(iter((await robot.look()).cameras.values()))
            bare = _bare(before[0], after, thing.at)
            done.append(
                {
                    **asdict(grip),
                    "bare": bare,
                    "lift_m_s": speed,
                    "thing_mm": round(1000 * thing.wide, 1),
                    "closing": closing.round(4).tolist(),
                    "moving": [m.round(4).tolist() for m in moved],
                }
            )
            place = {None: "not seen", True: "bare", False: "NOT BARE"}[bare]
            say(
                f"close {len(done)}: {grip.word}. Finished after {grip.finished_s:.2f} s on "
                f"{grip.finished_mm:.1f} mm, at {REST_S:g} s {grip.rest_mm:.1f}, and after "
                f"{speed:g} m/s up, on up, there, back and there {grip.moved_mm}. Where it "
                f"stood is {place}"
            )
            if grip.word == "on nothing":
                passed.append(thing.at)
            await arm.go(above, closed=True, steps=arm.steps_for(side, above))
            if _in_hand(grip, bare):  # or shut fingers would come down on what stands there
                await arm.go(grasp, closed=True, steps=arm.steps_for(above, grasp, 0.15))
            await arm.grip(opened=True, steps=2 * hold)
            await arm.go(above, closed=False, steps=arm.steps_for(grasp, above))
    except Over:
        report.add("time", 0, "", "", False, "the episode ended first: give it a longer one")
    report.raw["grips"] = done
    real = [one for one in done if one["word"] != "on nothing"]
    count = len(real)
    report.add("closes that looked finished on a thing", count, "", f"{closes}", None)
    if count:
        for words, name in (
            (("shut",), "of them shut on nothing once it moved"),
            (("shut", "went on"), "of them closed further than they had"),
        ):
            stuck = sum(one["word"] in words for one in real)
            report.add(name, stuck, "", "0", stuck == 0)
        firm = sum(one["word"] == "held" and one["bare"] is not False for one in real)
        report.add("of them held through every motion", firm, "", f"{count}", firm == count)
        worst = max(abs(gap - one["finished_mm"]) for one in real for gap in one["moved_mm"])
        report.add("the gap after, off what it was, worst", worst, "mm", "under 2", worst < 2)
        late = max(one["finished_s"] for one in real)
        report.add("such a close looks finished after, worst", late, "s", "", None)
    return report


def _in_hand(grip: Grip, bare: bool | None) -> bool:
    """Whether there is something between the pads, as far as the reading and the picture go."""
    return grip.moved_mm[-1] > NOTHING_MM and bare is not False


def _reachable(
    found: Sequence[Thing], table: float, joints: np.ndarray, passed: Sequence[np.ndarray]
) -> tuple[Thing, np.ndarray, np.ndarray] | None:
    """The first of them the hand can get to, and where it is above that and around it."""
    from roboglot_robolab.farend import kinematics

    for thing in found:
        if any(np.linalg.norm(thing.at[:2] - place[:2]) < 0.03 for place in passed):
            continue
        low = max(table + ABOVE_M, thing.at[2] - DEEP_M)
        turn = geo.multiply(geo.turned([0, 0, 1], thing.yaw), geo.DOWN)
        grasp = geo.base_for_point(np.append(thing.at[:2], low), turn, geo.pad_forward(0.5))
        above = grasp + np.array([0, 0, thing.at[2] - low + 0.10, 0, 0, 0, 0])
        if not any(kinematics.reach_refusal(pose, joints) for pose in (above, grasp)):
            return thing, above, grasp
    return None


async def _close_and_carry(
    arm: Arm, above: np.ndarray, grasp: np.ndarray, lift_m_s: float
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Down, a close with the arm at rest, up, and to and fro. Returns the closure before the close
    and at each control step of it, at each step of every motion, and where the last one ended."""
    hold = round(HOLD_S / arm.step_s)
    start = await arm.commanded()
    await arm.go(above, closed=False, steps=arm.steps_for(start, above))
    await arm.go(grasp, closed=False, steps=arm.steps_for(above, grasp, 0.15))
    before = await arm.go(grasp, closed=False, steps=2 * hold)
    rows = await arm.grip(opened=False, steps=round(REST_S / arm.step_s))
    closing = np.append(before[-1, 16], rows[:, 16])
    up, side = grasp.copy(), above.copy()
    up[2] += LIFT_M
    side[1] -= math.copysign(CARRY_M, side[1])
    moved, start = [], grasp
    ways = zip((up, above, side, above, side), (lift_m_s, 0.3, *CARRIES_M_S), strict=True)
    for to, speed in ways:
        going = await arm.go(to, closed=True, steps=arm.steps_for(start, to, speed))
        moved.append(np.concatenate((going, await arm.go(to, closed=True, steps=hold)))[:, 16])
        start = to
    return closing, moved, side


def _bare(before: Camera, after: Camera, at: np.ndarray) -> bool | None:
    """Whether what `before` shows at this point is gone in `after`, or None where the point was
    not to be seen."""
    u, v, depth = geo.pixel_of(before, at)
    height, width = before.depth.shape
    if not (depth > 0 and 0 <= u < width - 0.5 and 0 <= v < height - 0.5):
        return None
    was, now = (float(camera.depth[round(v), round(u)]) for camera in (before, after))
    if not abs(was - depth) < 0.02 or now < was - 0.01:  # something stands in front of it
        return None
    return now > was + 0.02


async def until_over(robot: Any, report: Report) -> None:
    """Hold still until the episode times out, and say when it did."""
    state = await robot.get_state()
    limit = float(state.extras["time_limit_s"])
    tool = list(state.extras["commanded"])
    while not state.extras.get("over"):
        hold = {"tool": tool, "closed": bool(state.extras.get("closed")), "steps": 30}
        ack = await robot.send_intent(Intent(kind="pose", params=hold))
        state = await robot.get_state()
        if not ack.accepted and not state.extras.get("over"):
            raise RuntimeError(ack.reason)
    ended = float(state.t)
    report.add("the time-out", ended, "s", f"{limit:g}", abs(ended - limit) < 0.5)


def _say(what: str) -> None:
    sys.stderr.write(f"gate0: {what}\n")
    sys.stderr.flush()


async def run(
    address: str | None, *, poses: int, seed: int, touch: bool, time_out: bool, closes: int = 0
) -> Report:
    import roboglot_robolab

    robot = roboglot_robolab.make("sim" if address else "mock", address=address)
    began = time.monotonic()
    await robot.connect()
    connect_s = time.monotonic() - began
    try:
        if closes:
            report = await grips(robot, closes=closes, say=_say)
        else:
            report = await measure(robot, poses=poses, seed=seed, touch=touch, say=_say)
        report.raw["connect_s"] = round(connect_s, 1)
        if time_out:
            try:
                left = (await robot.get_state()).extras["seconds_left"]
                _say(f"holding still for the last {left:.0f} s of the episode")
                await until_over(robot, report)
            except (RuntimeError, TransportError) as e:
                report.add("the time-out", math.nan, "s", "", False, str(e))
        return report
    finally:
        await robot.close()


def with_engine(
    command: str, *, task: str, out: Path, poses: int, seed: int, touch: bool, closes: int = 0
) -> Report:
    """`run` in an episode of a simulator that this starts as the benchmark's runner does, on a
    layout that does not count, and what the start and the way out took."""
    from roboglot_robolab.evalrun.cli import engine_of
    from roboglot_robolab.evalrun.engine import LEAVE_S, Engine, EngineFailed, engine_environment
    from roboglot_robolab.evalrun.rows import row_of

    words, needs = engine_of(command)
    engine = Engine(
        words,
        env=engine_environment(os.environ, needs),
        cwd=None,
        folder=out.resolve(),
        start=1,
        task=task,
        runs=1,
        action_space="joint",
        noise=[NOISE_M],
        seed=seed,
    )
    report = Report()
    began = said = time.monotonic()

    def waiting() -> bool:
        nonlocal said
        if time.monotonic() - said > 30:
            said = time.monotonic()
            _say(f"the simulator is starting, for {said - began:.0f} s so far")
        return False

    try:
        _say(f"starting the simulator. What it says goes to {engine.log}")
        engine.start()
        engine.wait_ready(waiting, 0.2).close()
        ready_s = time.monotonic() - began
        _say(f"it listens after {ready_s:.0f} s")
        report = asyncio.run(
            run(
                f"127.0.0.1:{engine.port}/1",
                poses=poses,
                seed=seed,
                touch=touch,
                time_out=True,
                closes=closes,
            )
        )
        started_s = ready_s + report.raw["connect_s"]
        report.add("a start, until the arm can be moved", started_s, "s", "", None)
        _say("the episode is over: its row, and the way out")
        over = time.monotonic()
        while engine.runs and row_of(engine.output, 0) is None:
            if time.monotonic() - over > ROW_S:
                raise EngineFailed(f"it wrote no row in {ROW_S / 60:g} minutes after the episode")
            time.sleep(0.2)
        wrote = time.monotonic()
        while engine.runs and time.monotonic() - wrote < LEAVE_S:
            time.sleep(0.2)
        left, gone_s = not engine.runs, time.monotonic() - wrote
        row = row_of(engine.output, 0)
        if row is None:
            engine.check()  # which says how it ended
            raise EngineFailed("it ended without a row for the episode")
        report.add("its row, after the last step", wrote - over, "s", "", None)
        judged = row.decided and isinstance(row.said.get("score"), int | float)
        why = "" if judged else "the row has no verdict or no score"
        report.add("the steps that its row counts", row.steps, "", "", judged, why)
        late = "" if left else "it did not end by itself, and the runner would end it then"
        report.add("its way out, after the row", gone_s, "s", f"under {LEAVE_S:g}", left, late)
    except (EngineFailed, TransportError) as e:
        report.add("the simulator", math.nan, "", "", False, str(e))
    finally:
        engine.stop()
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m roboglot_robolab.gate0", description=__doc__)
    parser.add_argument("--address", help="the far end, 127.0.0.1:PORT; the fake world without it")
    parser.add_argument(
        "--engine",
        metavar="COMMAND",
        help="start the simulator with it for one practice episode, as `roboglot-robolab run` does",
    )
    parser.add_argument("--task", help="with --engine: which task's scene, by RoboLab's name")
    parser.add_argument("--poses", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-touch", action="store_true", help="leave the table untouched")
    parser.add_argument(
        "--closes",
        type=int,
        default=0,
        metavar="N",
        help="instead of all that, close on things N times and see whether they stay held",
    )
    parser.add_argument("--time-out", action="store_true", help="then hold until the episode ends")
    parser.add_argument("--out", type=Path, help="a folder for gate0.json")
    args = parser.parse_args(argv)
    asked: dict[str, Any] = {
        "poses": args.poses,
        "seed": args.seed,
        "touch": not args.no_touch,
        "closes": args.closes,
    }
    if args.engine:
        if args.address or not (args.task and args.out):
            parser.error("--engine goes with --task and --out, and not with --address")
        if args.out.exists() and any(args.out.iterdir()):
            parser.error(f"{args.out} has something in it: name a new folder for each start")
    try:
        if args.engine:
            report = with_engine(args.engine, task=args.task, out=args.out, **asked)
        else:
            report = asyncio.run(run(args.address, time_out=args.time_out, **asked))
    except KeyboardInterrupt:
        _say("stopped before its end, so it says nothing")
        return 130
    sys.stdout.write("\n".join([*report.lines(), *report.verdict()]) + "\n")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(report), indent=1)
        with open(args.out / "gate0.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    return 1 if any(c.ok is False for c in report.checks) else 0


__all__ = [
    "Check",
    "Report",
    "State",
    "cloud",
    "flat_spot",
    "lag",
    "main",
    "measure",
    "run",
    "with_engine",
]

if __name__ == "__main__":
    raise SystemExit(main())
