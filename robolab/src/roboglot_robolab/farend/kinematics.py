"""The simulated DROID arm as a table of numbers: where its gripper is, and what puts it there.

RoboLab moves this arm in one of two ways. In `abs_ik` it takes poses and solves them itself; in
`joint` it takes seven joint angles at every control step, and then a straight move of the gripper
has to be solved on this side. Either way a pose the arm cannot hold is better refused in words
before anything moves than found out by an arm that stops short. And the fake world beside this
file has no physics engine: this chain is its arm.

**The chain** is Franka's own table for the Panda, seven joints, and one fixed mount, the gripper's
`base_link`, which is the body RoboLab reads and controls. A pose is `[x, y, z, qw, qx, qy, qz]` of
that body, metres, in the robot-root frame (`geometry.py` says which way both point).

Where the numbers are from, all of it reading:

- `CHAIN`, `LIMITS_RAD`, `SPEED_RAD_S` and `FLANGE_M`: `robots/fer/kinematics.yaml` and
  `joint_limits.yaml` in github.com/frankarobotics/franka_description at 7aeeddc4 (Apache-2.0; FER
  is Franka's own name for the Panda). RoboLab writes the same limits in
  `policies/ai_native/direct_api/client.py` and the same speeds in `robolab/robots/droid.py`, both
  at 364f1b88.
- `MOUNT_M`, and which way `base_link`'s axes point: github.com/tabtabtabai/silos-0 at e0f332ae
  (Apache-2.0), `robolab/src/unibot/robolab/droid_kinematics.json`, lines 292 to 319. Its authors
  read them out of RoboLab's own robot file and give that file's sha256, f5556954..., which is the
  one RoboLab at 364f1b88 points at. The rest of their table is Franka's.
- `START_RAD`: `robolab/robots/droid.py` at 364f1b88.

**Held against the simulator's own word.** RoboLab publishes one recorded episode as an example
(the only `data.hdf5` under its `examples/`, sha256 edf09c3f...), made with Isaac Sim 5.0.0.0 and
Isaac Lab 2.2.0. It holds the joints and `base_link`'s pose at 648 steps, and `forward` gives that
pose to within 0.001 mm and 0.000001 rad at every one; tests/test_robolab_kinematics.py keeps a few
of them. That was somebody else's machine, so Gate 0 asks the same of ours before it is relied on.

**Seven joints for six numbers.** A pose leaves the arm one freedom: its elbow can swing while the
gripper stands still. Of the postures that hold a pose the cheapest is taken: a spring pulls each
joint towards the start pose, hardest the two that swing the elbow out of the arm's own plane, and
within `EASE_RAD` of a limit a much stiffer one pushes back. So the arm keeps away from its limits
and near the posture it started in, and many small moves do not wind it into a corner.

**Two solvers, for two questions.** "From here" is damped least squares, which walks from the
joints it is given and so stays on their side of any gap between postures. "At all" is a closed
form: with joint 7 fixed the other six follow from the pose by trigonometry, in at most eight ways,
so a sweep over joint 7 sees every posture there is. A pose is called out of reach only when that
sweep finds none, so a refusal is about the arm and not about a solver that gave up.

Nothing here knows of a table, an object or the arm's own body, so nothing here is a collision
check. Standard library and numpy, Python 3.11 on, since the far end runs it too.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import angle_between, as_pose, matrix, multiply, pad_forward, segment, turned

Floats = NDArray[np.float64]
Joints = list[float]
Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


class Link(NamedTuple):
    """One joint's place on the link before it, as Franka's table gives it: `along` the last
    joint's x axis, then `quarter` turns about that axis, then `out` along the joint's own."""

    along: float
    out: float
    quarter: int


def _fixed(values: ArrayLike) -> Floats:
    """An array nobody can write to, since every caller is handed the same one."""
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


JOINTS: tuple[str, ...] = tuple(f"panda_joint{n}" for n in range(1, 8))

SHOULDER_M = 0.333
UPPER_M = 0.316
ELBOW_M = 0.0825
FOREARM_M = 0.384
WRIST_M = 0.088
"""The Panda's five lengths: the shoulder's height, the upper arm, how far joint 4 stands off the
line of both arm bones, the forearm, and how far joint 7's axis stands off joint 6's."""

CHAIN: tuple[Link, ...] = (
    Link(0.0, SHOULDER_M, 0),
    Link(0.0, 0.0, -1),
    Link(0.0, UPPER_M, 1),
    Link(ELBOW_M, 0.0, 1),
    Link(-ELBOW_M, FOREARM_M, -1),
    Link(0.0, 0.0, 1),
    Link(WRIST_M, 0.0, 1),
)

FLANGE_M = 0.107
"""From joint 7's origin to the arm's flange, along joint 7's axis."""
MOUNT_M = 0.018174022436141968
"""From the flange on to `base_link`'s origin, along the same axis. `base_link`'s x is that axis,
its y runs against joint 7's y, and its z along joint 7's x: the 45 degrees Franka turns its own
hand by and the 45 degrees this gripper is mounted at cancel out."""
TOOL_M = FLANGE_M + MOUNT_M

LIMITS_RAD = _fixed(
    [
        (-2.8973, 2.8973),
        (-1.7628, 1.7628),
        (-2.8973, 2.8973),
        (-3.0718, -0.0698),
        (-2.8973, 2.8973),
        (-0.0175, 3.7525),
        (-2.8973, 2.8973),
    ]
)
"""(7, 2): each joint's lower and upper limit."""
SPEED_RAD_S = _fixed([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
"""(7,): the fastest each joint turns."""
START_RAD = _fixed(
    [0.0, -math.pi / 5, 0.0, -4 * math.pi / 5, 0.0, 3 * math.pi / 5, 0.0],
)
"""(7,): where RoboLab starts the arm, the gripper's base 0.36 m in front of the arm's and 0.47 m
up, the fingers straight down."""
STEP_S = 1.0 / 15.0
"""One control step: eight steps of RoboLab's 120 Hz physics."""
STIFFNESS_NM = 400.0
"""How hard each drive pulls, newton metres for every radian its joint is off its target, by
`robolab/robots/droid.py`. RoboLab takes the weight off the arm itself, so what these springs hold
up is what hangs from the hand, and they give way to it."""
LOAD_MAX_N = 30.0
"""The most they are told to hold up: the 3 kg that Franka lets its arm carry."""
LAG_S = 80.0 / STIFFNESS_NM
"""How many seconds a simulated joint runs behind its target: the damping over the stiffness that
`robolab/robots/droid.py` gives all seven. By that a joint makes up `1 - exp(-STEP_S / LAG_S)` of
what is left at each step, 28.3 percent. In the recorded episode joints 2 to 7 make up 28.3 to 28.6
and joint 1 makes up 25.0, each its median."""
LEAD_S = STEP_S / math.expm1(STEP_S / LAG_S)
"""How many seconds of its speed a joint is sent ahead of its row, to be on that row when the step
ends: 0.1685. All of `LAG_S` would be half a step too much, since a target is held for a whole one:
a hand at 0.8 m/s would run 25 mm ahead of its line. It is reckoned from the lag. In recordings of
RoboLab that others have published the arm trails its targets by 0.155."""


# ── forward ──────────────────────────────────────────────────────────────────────────────────


class _Arm(NamedTuple):
    """The arm at some joint angles: each joint's origin and axis, then `base_link`'s origin and
    its three axes, all in the robot-root frame."""

    origins: list[Vec3]
    axes: list[Vec3]
    at: Vec3
    x: Vec3
    y: Vec3
    z: Vec3


def _walk(q: Sequence[float]) -> _Arm:
    """The chain from the base out. In plain Python, because the solver calls it in its inner loop
    and with 3 by 3 arrays most of numpy's time goes on the calls and not on the sums."""
    ox = oy = oz = 0.0
    xx, xy, xz = 1.0, 0.0, 0.0
    yx, yy, yz = 0.0, 1.0, 0.0
    zx, zy, zz = 0.0, 0.0, 1.0
    origins: list[Vec3] = []
    axes: list[Vec3] = []
    for angle, (along, out, quarter) in zip(q, CHAIN, strict=True):
        if quarter > 0:
            yx, yy, yz, zx, zy, zz = zx, zy, zz, -yx, -yy, -yz
        elif quarter < 0:
            yx, yy, yz, zx, zy, zz = -zx, -zy, -zz, yx, yy, yz
        ox += along * xx + out * zx
        oy += along * xy + out * zy
        oz += along * xz + out * zz
        c, s = math.cos(angle), math.sin(angle)
        xx, xy, xz, yx, yy, yz = (
            c * xx + s * yx,
            c * xy + s * yy,
            c * xz + s * yz,
            c * yx - s * xx,
            c * yy - s * xy,
            c * yz - s * xz,
        )
        origins.append((ox, oy, oz))
        axes.append((zx, zy, zz))
    at = (ox + TOOL_M * zx, oy + TOOL_M * zy, oz + TOOL_M * zz)
    return _Arm(origins, axes, at, (zx, zy, zz), (-yx, -yy, -yz), (xx, xy, xz))


def _quaternion(x: Vec3, y: Vec3, z: Vec3) -> Quat:
    """The quaternion of the rotation whose columns are `x`, `y` and `z`, w not negative.
    `geometry.from_matrix` in plain Python, for the solver's inner loop."""
    trace = x[0] + y[1] + z[2]
    if trace > 0:
        s = 2.0 * math.sqrt(1.0 + trace)
        q = (0.25 * s, (y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s)
    elif x[0] >= y[1] and x[0] >= z[2]:
        s = 2.0 * math.sqrt(1.0 + x[0] - y[1] - z[2])
        q = ((y[2] - z[1]) / s, 0.25 * s, (y[0] + x[1]) / s, (z[0] + x[2]) / s)
    elif y[1] >= z[2]:
        s = 2.0 * math.sqrt(1.0 + y[1] - x[0] - z[2])
        q = ((z[0] - x[2]) / s, (y[0] + x[1]) / s, 0.25 * s, (z[1] + y[2]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + z[2] - x[0] - y[1])
        q = ((x[1] - y[0]) / s, (z[0] + x[2]) / s, (z[1] + y[2]) / s, 0.25 * s)
    return q if q[0] >= 0 else (-q[0], -q[1], -q[2], -q[3])


def _seven(q: ArrayLike) -> Joints:
    values = np.asarray(q, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError(f"the arm has seven joints at finite angles, and not {values.tolist()}")
    return [float(v) for v in values]


def forward(q: ArrayLike) -> Floats:
    """Where `base_link` is at these joint angles: `[x, y, z, qw, qx, qy, qz]` in the robot-root
    frame, qw not negative. The angles may be past a limit, since a simulator can read a little
    past one."""
    arm = _walk(_seven(q))
    return np.array((*arm.at, *_quaternion(arm.x, arm.y, arm.z)), dtype=np.float64)


def _columns(arm: _Arm, turn_m: float) -> Floats:
    """(6, 7): how `base_link` moves with each joint, its origin's velocity and then its angular
    velocity times `turn_m`. A joint turns everything beyond it about its own axis, so its column
    is that axis crossed with the lever from the joint to the origin, and the axis itself."""
    px, py, pz = arm.at
    columns = []
    for (ox, oy, oz), (ax, ay, az) in zip(arm.origins, arm.axes, strict=True):
        rx, ry, rz = px - ox, py - oy, pz - oz
        columns.append(
            (
                ay * rz - az * ry,
                az * rx - ax * rz,
                ax * ry - ay * rx,
                turn_m * ax,
                turn_m * ay,
                turn_m * az,
            )
        )
    return np.array(columns, dtype=np.float64).T


def jacobian(q: ArrayLike) -> Floats:
    """(6, 7): the velocity of `base_link`'s origin, then its angular velocity, both along the
    robot-root axes, for each joint turning at one radian a second."""
    return _columns(_walk(_seven(q)), 1.0)


def levers(q: ArrayLike, ahead_m: float) -> Floats:
    """(3, 7): how the point `ahead_m` in front of `base_link`, the way the fingers point, moves
    with each joint. Its last row times a weight there is what that turns each joint down by."""
    arm = _walk(_seven(q))
    columns = _columns(arm, ahead_m)
    return np.asarray(columns[:3] + np.cross(columns[3:], np.array(arm.x)[:, None], axis=0))


def link_points(q: ArrayLike) -> Floats:
    """(8, 3): the points the arm runs through, straight from each to the next: the base, the
    shoulder, the upper arm's end, joint 4 at the elbow, the forearm's start, the wrist, joint 7,
    and `base_link`. For drawing the arm, and for asking whether any of it is below a table: they
    are the middle of the links and not their skin, and the gripper goes on past the last."""
    arm = _walk(_seven(q))
    wrist, fore = arm.origins[4], arm.axes[4]
    start = tuple(w - FOREARM_M * f for w, f in zip(wrist, fore, strict=True))
    points = [(0.0, 0.0, 0.0), arm.origins[0], arm.origins[2], arm.origins[3], start, wrist]
    return np.array([*points, arm.origins[6], arm.at], dtype=np.float64)


# ── the posture ──────────────────────────────────────────────────────────────────────────────

SPRINGS = (0.2, 0.2, 1.0, 0.2, 1.0, 0.2, 0.2)
"""How hard each joint is pulled back to `START_RAD`. Joints 3 and 5 swing the elbow out of the
arm's own plane, where nothing asked for it to be."""
EASE_RAD = 0.35
WALL = 20.0
"""Within `EASE_RAD` of a limit, 20 degrees, a second spring this stiff pushes the joint back."""
INSIDE_RAD = 0.001
"""How far inside each limit every answer stays, so that one rounded to 32 bits is inside too."""

_LOW: Joints = [float(low) + INSIDE_RAD for low, _ in LIMITS_RAD]
_HIGH: Joints = [float(high) - INSIDE_RAD for _, high in LIMITS_RAD]
_STRIDE: Joints = [float(speed) * STEP_S for speed in SPEED_RAD_S]
"""The most each joint turns in one control step."""
_PULLS = tuple(zip((float(v) for v in START_RAD), SPRINGS, _LOW, _HIGH, strict=True))


def _pull(q: Joints) -> tuple[Joints, Joints]:
    """How far the springs would take each joint from `q` if nothing else held it, and how easily
    each gives way to what the pose asks: the inverse of its springs' stiffness."""
    lead, give = [], []
    for angle, (rest, stiff, low, high) in zip(q, _PULLS, strict=True):
        force = stiff * (rest - angle)
        if angle - low < EASE_RAD:
            force += WALL * (EASE_RAD - (angle - low))
            stiff += WALL
        elif high - angle < EASE_RAD:
            force -= WALL * (EASE_RAD - (high - angle))
            stiff += WALL
        lead.append(force / stiff)
        give.append(1.0 / stiff)
    return lead, give


def _posture_cost(q: Floats) -> Floats:
    """What the springs hold at `q`, for any number of postures `(..., 7)` at once."""
    near = np.maximum(0.0, EASE_RAD - np.minimum(q - np.array(_LOW), np.array(_HIGH) - q))
    cost: Floats = 0.5 * (np.array(SPRINGS) * (q - START_RAD) ** 2 + WALL * near**2).sum(axis=-1)
    return cost


# ── from here: damped least squares ──────────────────────────────────────────────────────────

TURN_M = 0.15
"""What a radian of the gripper's turn counts for beside a metre of its travel."""
DAMP = 1e-2
LEAST_DAMP = 1e-7
"""The damping: a share of the square of what is still missing, so a far goal is walked to in
steps that do not overshoot and the last one is exact, and a floor for a singular arm."""
ROUND_RAD = 0.6
"""The most a joint turns in one round."""
ROUNDS = 25
"""The rounds a pose gets. Of 500 poses made from random joints the arm walks to 484 from where it
starts, half of those in 8 rounds, 95 in 100 in 14 and 99 in 100 in 23. The closed form has the
rest."""
_EYE = np.eye(6)


class _Goal(NamedTuple):
    pose: Floats
    at: Vec3
    turn: Quat


def _goal(pose: ArrayLike) -> _Goal:
    values = as_pose(np.asarray(pose, dtype=np.float64))
    x, y, z, qw, qx, qy, qz = (float(v) for v in values)
    return _Goal(values, (x, y, z), (qw, qx, qy, qz))


class _Near(NamedTuple):
    """Joints, and how far from the goal they leave the gripper."""

    q: Joints
    metres: float
    radians: float

    def within(self, tol_m: float, tol_rad: float) -> bool:
        return self.metres <= tol_m and self.radians <= tol_rad


def _missing(goal: _Goal, arm: _Arm) -> tuple[Joints, float, float]:
    """What is still missing: the way to go and the turn to make, six numbers along the robot-root
    axes, and the size of each in metres and radians."""
    dx, dy, dz = goal.at[0] - arm.at[0], goal.at[1] - arm.at[1], goal.at[2] - arm.at[2]
    w, x, y, z = goal.turn
    a, b, c, d = _quaternion(arm.x, arm.y, arm.z)
    # the goal's rotation once the arm's is undone
    ew = w * a + x * b + y * c + z * d
    ex = x * a - w * b + z * c - y * d
    ey = y * a - w * c + x * d - z * b
    ez = z * a - w * d + y * b - x * c
    if ew < 0:
        ew, ex, ey, ez = -ew, -ex, -ey, -ez
    half = math.sqrt(ex * ex + ey * ey + ez * ez)
    angle = 2.0 * math.atan2(half, ew)
    k = angle / half if half > 1e-12 else 2.0
    return [dx, dy, dz, k * ex, k * ey, k * ez], math.sqrt(dx * dx + dy * dy + dz * dz), angle


def _settle(
    goal: _Goal,
    start: Joints,
    low: Joints,
    high: Joints,
    *,
    toward: Joints | None = None,
    rounds: int,
    fine_m: float,
    fine_rad: float,
    still_rad: float = math.inf,
) -> _Near:
    """The nearest to `goal` the arm gets walking from `start`, each joint kept between its `low`
    and `high`. Every round makes up what is missing, and of the ways to do that takes the one the
    posture's springs like best, or with `toward` the one that ends nearest those joints. A joint
    that would go past its bound is put on it and the others make up for it."""
    q = [min(max(v, a), b) for v, a, b in zip(start, low, high, strict=True)]
    best, least, moved = _Near(q, math.inf, math.inf), math.inf, math.inf
    for _ in range(rounds):
        arm = _walk(q)
        way, metres, radians = _missing(goal, arm)
        size = math.hypot(metres, TURN_M * radians)
        if size < least:
            best, least = _Near(q, metres, radians), size
        if metres <= fine_m and radians <= fine_rad and moved <= still_rad:
            return _Near(q, metres, radians)
        columns = _columns(arm, TURN_M)
        wanted = np.array([*way[:3], *(TURN_M * v for v in way[3:])])
        if toward is None:
            lead, give = (np.array(v) for v in _pull(q))
        else:
            lead, give = np.array(toward) - q, np.ones(7)
        damping = (LEAST_DAMP + DAMP * size * size) * _EYE
        for _ in range(8):  # each pass but the last puts at least one more of the seven on a bound
            weighed = columns * give
            push = np.linalg.solve(weighed @ columns.T + damping, wanted - columns @ lead)
            step = (lead + push @ weighed).tolist()
            past = [i for i in range(7) if give[i] and not low[i] <= q[i] + step[i] <= high[i]]
            if not past:
                break
            for i in past:
                lead[i] = (low[i] if q[i] + step[i] < low[i] else high[i]) - q[i]
                give[i] = 0.0
        moved = max(map(abs, step))
        if moved < 1e-9:
            break
        share = min(1.0, ROUND_RAD / moved)
        q = [min(max(v + share * d, a), b) for v, d, a, b in zip(q, step, low, high, strict=True)]
    return best


# ── at all: the closed form ──────────────────────────────────────────────────────────────────

_UPPER = math.hypot(UPPER_M, ELBOW_M)
_FORE = math.hypot(FOREARM_M, ELBOW_M)
_BEND = math.atan2(UPPER_M, ELBOW_M) + math.atan2(FOREARM_M, ELBOW_M)
"""From the shoulder to joint 4, from joint 4 to the wrist, and the angle between those two lines
with joint 4 at 0."""
_MIDDLE: Floats = LIMITS_RAD.mean(axis=1)
SWEEP = 121
"""How many places of joint 7 a sweep looks at, less than 3 degrees apart."""
HOPELESS = 0.5
"""How far past being allowed a place may be and still get a closer look. Of 1800 poses made from
joints at their limits and from a straight elbow, looking closer at every place found no more than
this did."""
_SEVENTH: Floats = _fixed(np.linspace(_LOW[6], _HIGH[6], SWEEP))


def _postures(turn: Floats, at: Floats, q7: Floats) -> tuple[Floats, Floats]:
    """Every posture with joint 7 at each of the `n` angles `q7` that puts `base_link` at `at`,
    turned by `turn`: (8, n, 7). Both may be one for all, `(3,)` and `(3, 3)`, or one for each. And
    beside it (8, n), how far each posture is from being allowed: 0 or less inside every limit, else
    the radians it is past one, or ten times what the cosines are past 1 by where shoulder, elbow
    and wrist close no triangle.

    With joint 7 fixed the wrist's centre is known. Its distance from the shoulder gives joint 4,
    which can bend either side of straight; the shoulder as seen from the wrist gives joints 5 and
    6, two ways; and the rotation that is left is joints 1, 2 and 3, two ways."""
    x7, y7, z7 = turn[..., 2], -turn[..., 1], turn[..., 0]
    back = np.array([0.0, 0.0, SHOULDER_M]) - at + TOOL_M * z7
    bx, by, bz = ((back * axis).sum(axis=-1) for axis in (x7, y7, z7))
    c7, s7 = np.cos(q7), np.sin(q7)
    # the shoulder from the wrist's centre, along the axes joint 6 leaves
    sx, sy, sz = c7 * bx - s7 * by + WRIST_M, -bz, s7 * bx + c7 * by
    inside = (_UPPER**2 + _FORE**2 - sx * sx - sy * sy - sz * sz) / (2 * _UPPER * _FORE)
    open_by = np.maximum(np.abs(inside) - 1.0, 0.0)
    corner = np.arccos(np.clip(inside, -1.0, 1.0))
    q4 = np.stack([corner + _BEND - 2 * math.pi, _BEND - corner])
    c4, s4 = np.cos(q4), np.sin(q4)
    # the same shoulder along the forearm, before joints 5 and 6 turn it
    out = ELBOW_M * (1.0 - c4) - UPPER_M * s4
    down = ELBOW_M * s4 - UPPER_M * c4 - FOREARM_M
    sine = sz / np.where(np.abs(out) < 1e-12, 1e-12, out)
    open_by = open_by + np.maximum(np.abs(sine) - 1.0, 0.0)
    swing = np.arcsin(np.clip(sine, -1.0, 1.0))
    q5 = np.stack([swing, math.pi - swing])
    c5, s5 = np.cos(q5), np.sin(q5)
    q6 = np.arctan2(down, out * c5) - np.arctan2(sy, sx)
    c6, s6 = np.cos(q6), np.sin(q6)
    # joint 3's axes in the robot-root frame, back from joint 7's, one coordinate at a time
    upper = []
    for k in range(3):
        x6, z6 = c7 * x7[..., k] - s7 * y7[..., k], s7 * x7[..., k] + c7 * y7[..., k]
        x5, z5 = c6 * x6 + s6 * z7[..., k], s6 * x6 - c6 * z7[..., k]
        x4, z4 = c5 * x5 + s5 * z6, c5 * z6 - s5 * x5
        upper.append((c4 * x4 - s4 * z5, -z4, s4 * x4 + c4 * z5))
    q2 = np.arctan2(np.hypot(upper[0][2], upper[1][2]), upper[2][2])
    q1, q3 = np.arctan2(upper[1][2], upper[0][2]), np.arctan2(upper[2][1], -upper[2][0])
    found: Floats = np.empty((2, 2, 2, len(q7), 7))
    for flip, first in enumerate(((q1, q2, q3), (q1 + math.pi, -q2, q3 + math.pi))):
        for joint, angles in enumerate((*first, q4, q5, q6, q7)):
            found[flip, ..., joint] = angles
    # each angle as the turn of it nearest the middle of its range, which is never a whole turn wide
    found = _MIDDLE + (found - _MIDDLE + math.pi) % (2 * math.pi) - math.pi
    over = np.maximum(found - np.array(_HIGH), np.array(_LOW) - found).max(axis=-1) - 1e-9
    over = np.maximum(over, 10.0 * open_by - 1e-9)
    return found.reshape(8, len(q7), 7), over.reshape(8, len(q7))


def _any_posture(goal: _Goal) -> Floats | None:
    """The cheapest posture that holds the goal, or None where there is none: a sweep, and where
    that sees nothing allowed, a closer look round the places that came nearest to it, down to a
    ten thousandth of a radian."""
    turn, at = matrix(goal.pose[3:]), goal.pose[:3]
    found, over = _postures(turn, at, _SEVENTH)
    held = found[over <= 0.0]
    if len(held):
        return np.array(held[int(np.argmin(_posture_cost(held)))])
    for place in np.argsort(over, axis=None)[:6]:
        if over.reshape(-1)[place] > HOPELESS:
            break
        middle, half = float(_SEVENTH[int(place) % SWEEP]), float(_SEVENTH[1] - _SEVENTH[0])
        for _ in range(3):
            near = np.clip(np.linspace(middle - half, middle + half, 33), _LOW[6], _HIGH[6])
            found, past = _postures(turn, at, near)
            nearest = int(np.argmin(past))
            if past.reshape(-1)[nearest] <= 0.0:
                return np.array(found.reshape(-1, 7)[nearest])
            middle, half = float(near[nearest % 33]), half / 12
    return None


# ── refusals ─────────────────────────────────────────────────────────────────────────────────

_SAME_GRASP = np.diag([1.0, -1.0, -1.0])
"""Half a turn about the fingers, `base_link`'s x: the two pads change places."""
TWIN = "turn the grasp by 180 degrees, which is the same grasp for two fingers"
WRIST = "the wrist cannot turn that far here"
FARTHEST_M = 1.0
"""How far along each way a refusal looks for a point the arm can hold."""
LONGEST_M = _UPPER + _FORE + math.hypot(WRIST_M, TOOL_M)
"""The arm stretched out, from its shoulder to `base_link`: no pose is farther than this."""


def _which_hold(turns: Floats, ats: Floats) -> NDArray[np.bool_]:
    """(k,): which of `k` poses, `(k, 3, 3)` and `(k, 3)`, some posture holds, as a sweep with a
    quarter of `_any_posture`'s places sees them: a pose it finds is one with some room about it."""
    q7 = np.linspace(_LOW[6], _HIGH[6], SWEEP // 4)
    n, k = len(q7), len(ats)
    _, over = _postures(np.repeat(turns, n, axis=0), np.repeat(ats, n, axis=0), np.tile(q7, k))
    return np.asarray((over <= 0.0).reshape(8, k, n).any(axis=(0, 2)))


def _how_far(turn: Floats, at: Floats, way: Floats) -> tuple[float, Floats] | None:
    """The fewest whole centimetres along `way` at which the arm holds the gripper turned as it is,
    and the same as a shift along each axis, rounded as the refusal prints it: what is tried is
    what is said."""
    strides, found = np.arange(5, 5 + round(100 * FARTHEST_M), 5) / 100, None
    for _ in range(2):  # every fifth centimetre, then the last five of them one by one
        shifts = np.round(strides[:, None] * way, 2) + 0.0  # which makes a -0.0 plain
        held = _which_hold(np.repeat(turn[None], len(strides), axis=0), at + shifts)
        if not held.any():
            break
        first = int(np.argmax(held))
        found = float(strides[first]), shifts[first]
        strides = strides[first] - np.arange(4, -1, -1) / 100
    return found


def _tilted(turn: Floats, at: Floats, square: Floats, degrees: Sequence[float]) -> list[Floats]:
    """The gripper turned by each of `degrees` about `square` and about the point between its open
    pads, which stays where it is, since that is the point a pilot names: turns and places."""
    ahead = pad_forward(0.0)
    turns = np.array([matrix(turned(square, math.radians(d))) @ turn for d in degrees])
    return [turns, at + ahead * turn[:, 0] - ahead * turns[:, :, 0]]


def _advice(goal: _Goal) -> tuple[str, str]:
    """What is wrong with a pose that no posture holds, and what would put it right: the two halves
    of a sentence. What it names has been tried and holds: half a turn of the grasp, else fingers
    nearer to straight down, else the shortest way back into reach. No other turn of the grasp is
    worth trying: it is joint 7's alone, whose range is wider than half a turn."""
    turn, at = matrix(goal.pose[3:]), goal.pose[:3]
    fingers, twin = turn[:, 0], turn @ _SAME_GRASP
    if _which_hold(twin[None], at[None])[0]:
        return WRIST, TWIN
    tilt = math.degrees(math.acos(min(1.0, max(-1.0, -float(fingers[2])))))
    upright, under = turn, at
    if tilt > 1.0:
        level = np.array([-fingers[1], fingers[0], 0.0])
        if float(np.linalg.norm(level)) < 1e-9:  # straight up, so any way down is as near
            level = np.array([0.0, 1.0, 0.0])
        steps = [*range(10, math.ceil(tilt), 10), tilt]
        turns, places = _tilted(turn, at, level, steps)
        held = _which_hold(turns, places)
        if held.any():
            by = math.ceil(steps[int(np.argmax(held))])
            return (
                "the arm cannot tilt the fingers that far at this point",
                f"bring them {by} degrees nearer to straight down",
            )
        upright, under = turns[-1], places[-1]
    away = np.array([at[0], at[1], 0.0])
    reach = float(np.linalg.norm(away))
    away = away / reach if reach > 0.01 else np.array([1.0, 0.0, 0.0])
    for tried, place, also in (
        (turn, at, ""),
        (twin, at, f", and {TWIN}"),
        (upright, under, ", with the fingers straight down"),
    ):
        ways = []
        for way, wrong, right in (
            (-away, "{} m past the arm's reach", "bring it {} m back towards the base"),
            (away, "{} m too close to the arm's base", "take it {} m farther out"),
            (np.array([0.0, 0.0, -1.0]), "{} m too high for the arm", "lower it by {} m"),
            (np.array([0.0, 0.0, 1.0]), "{} m too low for the arm", "raise it by {} m"),
        ):
            found = _how_far(tried, place, way)
            if found is not None:
                far, shift = found
                metres = f"{far:.2f}"
                along = "" if way[2] else f" (x {shift[0]:+.2f}, y {shift[1]:+.2f})"
                ways.append((far, wrong.format(metres), right.format(metres) + along))
        if ways:
            _, wrong, right = min(ways)
            if "past" in wrong and not also:
                outward = [10, 20, 30, 40, 50, 60]
                level = np.array([away[1], -away[0], 0.0])
                held = _which_hold(*_tilted(turn, at, level, outward))
                if held.any():
                    lean = outward[int(np.argmax(held))]
                    also = f", or tilt the fingers {lean} degrees outward, away from the base"
            return f"the point is {wrong}", right + also
    far = math.dist(goal.at, (0.0, 0.0, SHOULDER_M))
    wrong = (
        "the arm cannot hold the gripper there at that angle, nor closer in, farther out, lower or "
        "higher"
    )
    if (far := math.dist(goal.at, (0.0, 0.0, SHOULDER_M))) > LONGEST_M:
        wrong = (
            f"the gripper would be {far:.2f} m from the arm's shoulder, and the whole arm is "
            f"{LONGEST_M:.2f} m long"
        )
    return wrong, "choose a point 0.3 to 0.6 m in front of the base with the fingers straight down"


# ── what the others call ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Solved:
    """Joints that hold the pose, and by how much they miss it."""

    q: np.ndarray
    position_error_m: float
    rotation_error_rad: float


@dataclass(frozen=True)
class Unreachable:
    """The arm cannot do it."""

    why: str
    """One sentence for the pilot: what is wrong and what to do next. It suggests: nothing here
    ever moves a target for anybody."""
    slower: float | None = None
    """How many times as long the move would have to take, where that is all that is wrong."""


def _held(goal: _Goal, start: Joints, tol_m: float, tol_rad: float) -> tuple[_Near, bool] | None:
    """Joints that hold the goal, and whether the arm walked to them from `start`; None where no
    joints hold it."""
    near = _settle(
        goal,
        start,
        _LOW,
        _HIGH,
        rounds=ROUNDS,
        fine_m=tol_m / 50,
        fine_rad=tol_rad / 50,
        still_rad=0.01,
    )
    if near.within(tol_m, tol_rad):
        return near, True
    posture = _any_posture(goal)
    if posture is None:
        return None
    q = posture.tolist()
    _, metres, radians = _missing(goal, _walk(q))
    return _Near(q, metres, radians), False


def inverse(
    pose: ArrayLike, seed: ArrayLike, *, tol_m: float = 0.001, tol_rad: float = 0.01
) -> Solved | Unreachable:
    """Joints that put `base_link` at `pose`, walked to from the joints `seed`. Where that walk
    ends short, any posture that holds the pose is the answer, and only where there is none is the
    pose unreachable. So the joints may be ones the arm cannot go straight to: to move, ask
    `follow`."""
    goal = _goal(pose)
    held = _held(goal, _seven(seed), tol_m, tol_rad)
    if held is None:
        return Unreachable(": ".join(_advice(goal)))
    near, _ = held
    return Solved(np.array(near.q), near.metres, near.radians)


LINE_M = 0.001
LINE_RAD = 0.01
"""How near its pose on the line the gripper is held at every step."""
DRIFT = 2.0
DRAG = 3.0
"""How the elbow finds its best place while the gripper moves: no joint drifts by more than this
many radians for each metre the gripper travels (a radian it turns counts `TURN_M`), and against a
drag, so it slows as it gets there. A short move never throws the elbow, and a held pose holds
the whole arm still."""
AIMS = 8
"""How many postures of the line's end are tried where drifting does not get there."""
HASTE = 2.0
"""How the elbow makes for one of them: at each step by so many times the even share of what is
left, so most of it is behind the arm half way. Of 65 lines between random poses that drifting did
not follow, eight aims got to the end of 24 like this and of 19 in even shares."""
LESS = (1.0, 0.5, 0.0)
"""By so much less in a step in which the gripper would leave its line for that, where it goes
gently."""


def _along(
    goals: Sequence[_Goal],
    start: Joints,
    *,
    aim: Joints | None = None,
    pace: float = 1.0,
    drift: float = DRIFT,
    gently: bool = False,
) -> list[Joints]:
    """Joints for one goal after another, for as many as the arm gets to in turn, no joint faster
    than `pace` times its limit between two of them. Without an `aim` the elbow drifts to its best
    place, by so much; with one the arm makes for that posture, and `gently` no faster than its
    joints can, and slower where the gripper would leave its line for that."""
    q, path = start, []
    for done, goal in enumerate(goals):
        if aim is None:
            _, metres, radians = _missing(goal, _walk(q))
            most = drift * math.hypot(metres, TURN_M * radians)
            toward = [
                v + min(max(lead / (1.0 + DRAG * give), -most), most)
                for v, lead, give in zip(q, *_pull(q), strict=True)
            ]
        else:
            share = min(1.0, HASTE / (len(goals) - done))
            if gently:  # with two joints at their limit the pose is lost
                far = max(abs(a - v) / (pace * d) for v, a, d in zip(q, aim, _STRIDE, strict=True))
                share = min(share, 1.0 / max(far, 1e-9))
            toward = [v + share * (a - v) for v, a in zip(q, aim, strict=True)]
        for less in LESS if gently else LESS[:1]:
            near = _settle(
                goal,
                q,
                [max(a, v - pace * d) for a, v, d in zip(_LOW, q, _STRIDE, strict=True)],
                [min(b, v + pace * d) for b, v, d in zip(_HIGH, q, _STRIDE, strict=True)],
                toward=[v + less * (to - v) for v, to in zip(q, toward, strict=True)],
                rounds=8,
                fine_m=LINE_M / 50,
                fine_rad=LINE_RAD / 50,
            )
            if near.within(LINE_M, LINE_RAD):
                break
        else:
            break
        q = near.q
        path.append(q)
    return path


def _aims(goal: _Goal, start: Joints, steps: float) -> list[Joints]:
    """Postures of the goal to make for, unlike one another, best first: those the arm has time to
    get to in so many steps, by what their springs hold and how far away they are."""
    found, over = _postures(matrix(goal.pose[3:]), goal.pose[:3], _SEVENTH)
    held = found[over <= 0.0]
    if not len(held) and (near := _held(goal, start, LINE_M, LINE_RAD)):
        held = np.array([near[0].q])
    held = held[(np.abs(held - start) <= steps * np.array(_STRIDE)).all(axis=1)]
    order = np.argsort(_posture_cost(held) + 0.5 * ((held - start) ** 2).sum(axis=1))
    aims: list[Joints] = []
    for posture in held[order]:
        if all(np.abs(posture - other).max() > 0.5 for other in aims):
            aims.append(posture.tolist())
            if len(aims) == AIMS:
                break
    return aims


def _find(
    goals: Sequence[_Goal], start: Joints, *, pace: float = 1.0, aims: int = AIMS
) -> list[Joints]:
    """The longest way along `goals` found: drifting first, then making for the end's postures."""
    longest = _along(goals, start, pace=pace)
    if len(longest) == len(goals):
        return longest
    for aim in _aims(goals[-1], start, pace * len(goals))[:aims]:
        path = _along(goals, start, aim=aim, pace=pace)
        if len(path) == len(goals):
            return path
        longest = max(longest, path, key=len)
    return longest


def follow(poses: ArrayLike, seed: ArrayLike) -> Floats | Unreachable:
    """`(n, 7)` joint targets for the `(n, 7)` poses of a straight move, one for each control step.
    Each holds its pose to `LINE_M` and `LINE_RAD`, inside every limit, and none asks a joint to
    turn faster than `SPEED_RAD_S` since the one before it, so no step jumps to another way of
    folding the arm.

    `seed` is the joints last sent, one step before the first pose, and not the ones measured, which
    trail them by `LAG_S`. By that lag, which is reckoned and not measured, the gripper runs 5 cm
    behind these targets at 0.25 m/s and comes within a millimetre of the last one 0.8 s after it
    was sent."""
    rows = np.asarray(poses, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 7 or not len(rows):
        raise ValueError(f"a move is at least one pose of seven numbers, not {rows.shape}")
    goals = [_goal(row) for row in rows]
    start = [min(max(v, a), b) for v, a, b in zip(_seven(seed), _LOW, _HIGH, strict=True)]
    path = _find(goals, start)
    if len(path) < len(goals):
        return _why_not(goals, start, len(path))
    return np.array(path)


def along(
    poses: ArrayLike,
    seed: ArrayLike,
    aim: ArrayLike | None = None,
    *,
    pace: float = 1.0,
    drift: float | None = None,
) -> Floats:
    """`follow` as far as it goes: the joints for so many of the first of these poses. With an `aim`
    the arm makes for that posture of the last of them, and with a `drift` its elbow drifts by no
    more than so many radians a metre: with 0 it stays where it is."""
    goals = [_goal(row) for row in np.asarray(poses, dtype=np.float64)]
    start = [min(max(v, a), b) for v, a, b in zip(_seven(seed), _LOW, _HIGH, strict=True)]
    if aim is None and drift is None:
        path = _find(goals, start, pace=pace)
    else:
        to = None if aim is None else _seven(aim)
        most = DRIFT if drift is None else drift
        path = _along(goals, start, aim=to, pace=pace, drift=most, gently=to is not None)
    return np.array(path).reshape(-1, 7)


def postures(pose: ArrayLike) -> Floats:
    """`(n, 7)`: the ways to fold the arm that hold this pose, less than 3 degrees of joint 7 apart.
    None where no arm of this kind does."""
    goal = _goal(pose)
    found, over = _postures(matrix(goal.pose[3:]), goal.pose[:3], _SEVENTH)
    return found[over <= 0.0]


def _straight(here: Floats, there: Floats, steps: int | None = None) -> list[_Goal]:
    """The goals of a straight move, in so many steps, or at 0.25 m and one radian a second."""
    if steps is None:
        metres, radians = math.dist(here[:3], there[:3]), angle_between(here[3:], there[3:])
        steps = max(1, math.ceil(max(metres / 0.25, radians) / STEP_S))
    return [_goal(pose) for pose in segment(here, there, steps)]


_ONLY_ASKED: ContextVar[bool] = ContextVar("only_asked", default=False)


@contextmanager
def only_asked() -> Iterator[None]:
    """In here a move that nothing follows is refused without a word of what would go instead.
    To look for that takes half of all the time where many ways are only asked after, and no
    one is told."""
    was = _ONLY_ASKED.set(True)
    try:
        yield
    finally:
        _ONLY_ASKED.reset(was)


def _why_not(goals: Sequence[_Goal], start: Joints, stuck: int) -> Unreachable:
    """Why nothing followed a move past its goal number `stuck`, for the pilot, and a way that has
    been tried and gets there, where one of these does."""
    end = goals[-1]
    if _held(end, start, LINE_M, LINE_RAD) is None:
        return Unreachable(": ".join(_advice(end)))
    here = forward(start)
    if math.dist(here[:3], end.at) >= 0.02:
        where = f"{math.dist(here[:3], goals[stuck].at):.2f} m along the straight line"
    else:
        turn = math.degrees(angle_between(here[3:], goals[stuck].pose[3:]))
        where = f"{turn:.0f} degrees into the turn"
    wrong = "the arm runs into a joint's limit from the way it is folded now"
    if _held(goals[stuck], start, LINE_M, LINE_RAD) is None:
        wrong = _advice(goals[stuck])[0]
    else:
        if found := _in_more_time(goals, start):
            slower, joint, speed = found
            return Unreachable(
                f"{where} joint {joint + 1} would have to turn at {speed:.1f} rad/s and its limit "
                f"is {SPEED_RAD_S[joint]:.1f}: take {slower:g} times as long for the move",
                slower,
            )
        twin = np.array([*end.at, *multiply(end.pose[3:], np.array([0.0, 1.0, 0.0, 0.0]))])
        if not _ONLY_ASKED.get() and _by_way_of([here, twin], start):
            return Unreachable(f"{where} the wrist runs out of turn: {TWIN}")
    if _ONLY_ASKED.get():
        return Unreachable(f"{where} {wrong}")
    for between, how in (
        (np.array([*end.at, *here[3:]]), "go there first with the fingers as they are, then turn"),
        (
            forward(START_RAD),
            "go first to where the arm started, 0.36 m in front of its base with the fingers "
            "straight down, and on from there",
        ),
    ):
        if _by_way_of([here, between, end.pose], start):
            return Unreachable(f"{where} {wrong}: {how}")
    return Unreachable(
        f"{where} {wrong}, and no way round it was found: ask for another angle of the grasp, or "
        "for a place nearer by"
    )


def _in_more_time(goals: Sequence[_Goal], start: Joints) -> tuple[float, int, float] | None:
    """How many times as long a move would have to take for the arm to follow it, the joint that
    is too slow and the speed asked of it; None where time is not what it lacks."""
    hurried = _find(goals, start, pace=4.0)
    if len(hurried) < len(goals):
        return None
    speeds = np.abs(np.diff([start, *hurried], axis=0)).max(axis=0) / STEP_S
    joint = int(np.argmax(speeds / SPEED_RAD_S))
    for slower in (1.25, 1.5, 2.0, 3.0, 4.0):
        steps = math.ceil(slower * len(goals))
        longer = _straight(forward(start), goals[-1].pose, steps)
        if len(_find(longer, start, aims=2)) == steps:
            return slower, joint, float(speeds[joint])
    return None


def _by_way_of(poses: Sequence[Floats], start: Joints) -> bool:
    """Whether the arm follows straight moves from each of these poses to the next."""
    for here, there in pairwise(poses):
        goals = _straight(here, there)
        path = _find(goals, start)
        if len(path) < len(goals):
            return False
        start = path[-1]
    return True


def reach_refusal(pose: ArrayLike, seed: ArrayLike) -> str | None:
    """Why the arm, now at the joints `seed`, cannot take `base_link` to `pose`, for the pilot, or
    None where it can. It is about the place and not the way: where the arm can bend from here into
    holding the pose, a straight line there may still meet a limit, which `follow` says. Only where
    the pose is held with the arm folded another way than it stands is the straight line asked, and
    a line that lacks nothing but time is no refusal: how long a move takes is the pilot's to say,
    and nothing here is told it."""
    goal, start = _goal(pose), _seven(seed)
    held = _held(goal, start, LINE_M, LINE_RAD)
    if held is None:
        return ": ".join(_advice(goal))
    _, walked = held
    if walked:
        return None
    way = follow([step.pose for step in _straight(forward(start), goal.pose)], start)
    return way.why if isinstance(way, Unreachable) and way.slower is None else None
