"""One episode of the small world: the hand and what it meets, the pictures and the verdict.

`World` knows of no socket and no clock. `world.py` is the program around it.

**What it does like the simulator.** The arm follows its targets late and no faster than it can: the
joints in `joint`, which is the default, and the hand in `abs_ik`. In both the joints and the hand
are one arm, the chain of `kinematics.py`, which goes on from how it is folded and never jumps.
What the fingers, the palm or a held thing meet stops them or is pushed: nothing goes through the
table or through another thing, so a move that ends inside something is read short of it. The
gripper closes in time, stops at the width of what it caught and reads that width. The cameras are
the two the tools use, where RoboLab has them, with its names and lenses.

**What it does by rule and not by physics.** Nothing here has a mass, a friction or an inertia.

- A thing is caught where the pads can stand flat on two of its faces: faces that look along the
  way the pads close within `ALIGNED_RAD`, with enough of each between them. It then turns into line
  with the pads and is held without slipping until they open. Anything else between them is pushed
  out sideways, and they close on nothing.
- What a finger or a held thing meets from the side slides, turning about its own middle, and takes
  along what stands on it. Pushed high above a narrow foot it tips over.
- What is let go falls straight down, lands flat on the side nearest to down and does not bounce.
  With nothing under its middle it tips off the edge, once for each edge.
- Only the hand touches: the arm's links pass through everything.
- Sent out of its reach, the hand stops where its way there leaves it. RoboLab's own `abs_ik` would
  stretch on, and lean the hand to do it. Sent to a turn its wrist has not got, it stays short of
  the turn and goes on to the place, where the rest of the arm can.

Its numbers for speed, lag and the gripper are from reading and wait for the simulator (Gate 0).
Standard library and numpy, Python 3.11 on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from . import kinematics
from .geometry import (
    PAD_CLOSURE,
    PAD_GAP_M,
    angle_between,
    as_pose,
    camera_from_opengl,
    conjugate,
    matrix,
    multiply,
    pad_forward,
    pad_gap,
    pose_matrix,
    slerp,
)
from .kinematics import LAG_S, LIMITS_RAD, SPEED_RAD_S, START_RAD, STEP_S
from .render import Shape, picture
from .solids import (
    TOUCH_M,
    Contact,
    Placed,
    Planes,
    beyond,
    box,
    outline_of,
    overlap,
    shared,
    side,
)
from .solids import area as area_of
from .tabletop import (
    FLOOR_M,
    STONE,
    TABLE,
    TABLE_THICK_M,
    TASKS,
    WOOD,
    Body,
    Colour,
    Task,
    about,
    lay,
)
from .wirecodec import TARGET_WIDTH, Camera, CameraSpec, State

# ── the arm, by reading ──────────────────────────────────────────────────────────────────────

SUBSTEPS = 4
"""What a control step is cut into here, so that nothing jumps over what it should meet."""
TOOL_SPEED_M_S = 1.0
TOOL_TURN_RAD_S = 2.6
"""The most the hand does in `abs_ik`: about what the joints' own limits leave it in mid reach."""
ROUNDS = 6
DAMP = 1e-5
TURN_M = 0.15
"""How the joints for a pose are found: at most so many rounds of least squares, damped by this
much, in which a radian of the hand's turn counts for so many metres of its way."""
REST_PER_M = 3.0
"""What share of its way back to where it started the elbow makes for each metre the hand goes, as
far as the hand leaves it free. A hand that stands still has an arm that does."""
MISSED = 1e-6
"""Metres, or `TURN_M` radians: joints that leave the hand further off a pose do not hold it."""
LEAST_SHARE = 1 / 32
"""The least part of a substep's way that is tried where the joints cannot follow all of it."""
GRIPPER_S = 0.6
"""From open to closed: 85 mm at the 2F-85's 150 mm/s (its datasheet)."""
GRAVITY_M_S2 = 9.81
THERE = 1e-7
"""Metres or radians. Nearer than this to its target the arm is at it, and a step in which nothing
went further left things as they were."""

# ── the hand, in `base_link`'s axes: x ahead, y the way the pads part ────────────────────────

HOUSING = (((0.058, 0.075, 0.066), (0.029, 0.0, 0.0)), ((0.034, 0.066, 0.034), (0.075, 0.0, 0.0)))
"""The gripper's body, the whole lengths and the middle of two boxes one ahead of the other: 75 mm
wide and ending 92 mm ahead, about as the 2F-85's drawing has it. The palm is the slim one, which
the wrist camera sees the pads over."""
PALMS = tuple(box(size, at) for size, at in HOUSING)
PAD_BACK_M, PAD_TIP_M = 0.024, 0.020
"""How far a pad reaches behind the pads' midpoint and, with the fingertip, ahead of it."""
PAD_WIDE_M = 0.022
FINGER_M = 0.013
"""How thick a finger is behind its pad."""
FINGER = box((PAD_BACK_M + PAD_TIP_M, FINGER_M, PAD_WIDE_M))
PAD_THICK_M = 0.0045
KNUCKLE = (0.062, 0.030)
ELBOW = (0.052, 0.022)
"""Where a finger's two links are drawn: from `KNUCKLE`, ahead and to the side on the palm, to an
elbow this far behind the pads' midpoint and outside the pad, and on to the finger."""

ALIGNED_RAD = math.radians(15.0)
"""How far from square to the pads a face may be and still be caught flat."""
ENOUGH_M = 0.008
"""How much of a face has to lie against a pad, along it and across it, or half the face where
that is less."""

# ── contact ──────────────────────────────────────────────────────────────────────────────────

TRIES = 24
"""How often one move is put right before it is given up and the hand stays where it was."""
LEVEL = 0.7
"""How level the way out of a contact has to be for a thing to slide that way: the cosine of 45
degrees. Met from above or from below, it does not move and the hand stops."""
GRIP_ON_TABLE = 0.5
"""A thing pushed higher above its foot than half its width over this tips instead of sliding."""
EDGE_M = 1e-3
"""How far past an edge what tips over it comes down."""
MOST_TIPS = 8
"""After this many it lies as it is: two edges could otherwise pass it back and forth."""

# ── the cameras (robolab/variations/camera.py and robolab/robots/droid.py) ───────────────────

WIDTH, HEIGHT = 1280, 720
SHOULDER, WRIST = "over_shoulder_left_camera", "wrist_cam"
"""RoboLab's names for the two observation terms."""
APERTURE = (5.376, 3.024)
FOCAL = {SHOULDER: 2.1, WRIST: 2.8}
SHOULDER_POSE = camera_from_opengl(
    np.array([0.05, 0.57, 0.66]), np.array([-0.393, -0.195, 0.399, 0.805])
)
"""In the robot's frame, on the left and looking right and down over the table."""
WRIST_POSE = camera_from_opengl(
    np.array([0.011, -0.031, -0.074]), np.array([-0.420, 0.570, 0.576, -0.409])
)
"""In `base_link`'s axes, so it moves with the hand."""
CAMERAS = (CameraSpec(SHOULDER, WIDTH, HEIGHT), CameraSpec(WRIST, WIDTH, HEIGHT))

BODY_GREY, LINK_GREY, FINGER_GREY = (0.25, 0.26, 0.29), (0.44, 0.45, 0.49), (0.34, 0.35, 0.38)
PAD_GREY = (0.86, 0.87, 0.89)
"""The pads are the lightest of the hand, so that the gap between them shows at every closure."""
ARM, JOINT = (0.90, 0.91, 0.93), (0.62, 0.65, 0.70)
LINK_M = (0.062, 0.060, 0.058, 0.046, 0.046, 0.038)
"""How thick the arm's links are drawn: the three up to the elbow, the forearm with its bends, the
wrist, and what the hand is mounted on."""
BENDS = (
    (3, (0.020, 0.051, 0.047)),
    (4, (-0.297, 0.0, 0.0)),
    (4, (-0.221, -0.007, 0.0)),
    (4, (-0.152, -0.070, 0.0)),
    (4, (-0.067, -0.088, 0.0)),
    (4, (0.003, -0.065, 0.0)),
)
"""What the forearm goes through from the elbow to the wrist, which is not the axis it turns on:
each in the frame at one joint that its axis, the next one's and the line square to both make. These
run in the middle of the robot's own links, so that what is drawn lies within its skin, by which the
movements tell the arm in a picture from what stands beside it (`movements/space.py`)."""
CORNERS_M = 0.003
"""So much smaller all round the wide box of the gripper's body is drawn than it touches, since the
robot's own has no corners there."""
FAR_M = 100.0
"""Half the floor's length: past where either camera looks from over the table."""


def intrinsics(name: str) -> np.ndarray:
    """The camera's matrix, in pixels, as Isaac Lab derives it from the lens and the film."""
    fx, fy = FOCAL[name] / APERTURE[0] * WIDTH, FOCAL[name] / APERTURE[1] * HEIGHT
    return np.array([[fx, 0.0, WIDTH / 2], [0.0, fy, HEIGHT / 2], [0.0, 0.0, 1.0]])


def joints_near(
    pose: np.ndarray, q: np.ndarray, low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Joints between `low` and `high` that have the hand at `pose`, or as near to it as they get,
    by turning each a little at a time from `q` on, and whether they do have it there."""
    free: np.ndarray = np.ones(7)
    for left in range(ROUNDS, -1, -1):
        missing = _missing(pose, q)
        size = math.sqrt(float(missing @ missing))
        if size < THERE / 10 or not left:
            break
        columns = kinematics.jacobian(q) * free
        columns[3:] *= TURN_M
        rest = min(1.0, REST_PER_M * size) * free * (START_RAD - q)
        push = np.linalg.solve(columns @ columns.T + DAMP * np.eye(6), missing - columns @ rest)
        step = q + rest + columns.T @ push
        q = np.clip(step, low, high)
        free = np.where(q == step, 1.0, 0.0)  # what one on its limit cannot do is for the others
    return q, size < MISSED


def _missing(pose: np.ndarray, q: np.ndarray) -> np.ndarray:
    """What the hand is short of `pose` at these joints: three numbers of way and three of turn."""
    here = kinematics.forward(q)
    turn = multiply(pose[3:], conjugate(here[3:]))
    return np.concatenate((pose[:3] - here[:3], math.copysign(2 * TURN_M, turn[0]) * turn[1:]))


@dataclass
class _Caught:
    """What of one thing lies between the pads."""

    parts: list[int] = field(default_factory=list)
    """Which of its prisms."""
    faces: list[list[np.ndarray]] = field(default_factory=list)
    """For each of those, what of each of its faces is there, in the hand's axes."""

    @property
    def corners(self) -> np.ndarray:
        return np.vstack([face for faces in self.faces for face in faces])


Kept = Mapping[str, tuple[np.ndarray, np.ndarray, frozenset[str]]]


class World:
    """One episode: a task's things on the table, the hand, the pictures and the verdict.

    `step` is one control step, and whoever calls it decides when. The verdict (`success`) and the
    things themselves (`things`) are for whoever runs the episode and for tests, and go on no
    wire."""

    def __init__(
        self,
        task: Task | str,
        *,
        seed: int = 0,
        run: int = 0,
        action_space: str = "joint",
        noise: Sequence[float] | None = None,
        time_limit_s: float | None = None,
        step_s: float = STEP_S,
    ) -> None:
        self.task = TASKS[task] if isinstance(task, str) else task
        self.action_space = action_space
        self.step_s = step_s
        self.time_limit_s = self.task.time_limit_s if time_limit_s is None else time_limit_s
        self.limit_steps = max(1, math.ceil(self.time_limit_s / step_s - 1e-9))
        self.things: dict[str, Body] = lay(self.task, seed=seed, run=run, noise=noise)
        self.q = START_RAD.copy()
        self.tool = kinematics.forward(self.q)
        self.closure = 0.0
        self.steps = 0
        self.success = False
        self._held: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        """What the pads hold and what stands on it: each one's place and turn in the hand."""
        self._restless = True
        self._still: np.ndarray | None = None
        """The row that left everything as it was, and so will again."""
        self._solids: tuple[tuple[bytes, float], list[Placed]] | None = None
        """The hand's solids, with the pose and the closure they are of."""

    # ── what whoever runs it asks ────────────────────────────────────────────────────────────

    @property
    def over(self) -> bool:
        """Whether the episode has ended: done, or out of time."""
        return self.success or self.steps >= self.limit_steps

    @property
    def held(self) -> tuple[str, ...]:
        """What is in the hand, with what stands on it."""
        return tuple(self._held)

    def hand(self) -> list[Placed]:
        """The solids of the gripper and of what it holds, where they are now."""
        of = self.tool.tobytes(), self.closure
        if self._solids is None or self._solids[0] != of:
            self._solids = of, self._hand(self.tool, self.closure)
        return self._solids[1]

    def state(self) -> State:
        return State(
            t=self.steps * self.step_s,
            steps=self.steps,
            tool=self.tool.copy(),
            q=self.q.copy(),
            gripper=self.closure,
        )

    def step(self, target: Sequence[float] | np.ndarray) -> State:
        """One control step towards `target`, a row as the wire has it."""
        row = np.asarray(target, dtype=np.float64)
        if row.shape != (TARGET_WIDTH,) or not np.isfinite(row).all():
            raise ValueError(f"a target is {TARGET_WIDTH} finite numbers, not {row.tolist()}")
        if self.over:
            return self.state()
        self.steps += 1
        if self._still is not None and np.array_equal(self._still, row):
            return self.state()
        closing, dt = bool(row[7] > 0.5), self.step_s / SUBSTEPS
        tool, q, closure = self.tool, self.q, self.closure
        for _ in range(SUBSTEPS):
            self._move(row[:7], closing, dt)
            self._settle(dt)
        if self._restless:
            return self.state()
        self.success = not self._held and self.task.done(self.things)
        far = max(np.abs(self.tool - tool).max(), np.abs(self.q - q).max())
        self._still = row.copy() if far < THERE and self.closure == closure else None
        return self.state()

    def look(self, names: Sequence[str] | None = None) -> list[Camera]:
        """The pictures of now, of these cameras or of both."""
        wanted = [c for c in CAMERAS if names is None or c.name in names]
        shapes = self.shapes() if wanted else []
        out = []
        for spec in wanted:
            pose = SHOULDER_POSE.copy()
            if spec.name == WRIST:
                pose = pose_matrix(self.tool) @ WRIST_POSE
            k = intrinsics(spec.name)
            rgb, depth = picture(shapes, pose, k, spec.width, spec.height)
            out.append(Camera(name=spec.name, rgb=rgb, depth=depth, k=k, pose=pose))
        return out

    def shapes(self) -> list[Shape]:
        """Everything there is to see, where it is now."""
        x0, x1, y0, y1 = TABLE
        half = ((x1 - x0) / 2, (y1 - y0) / 2, TABLE_THICK_M / 2)
        middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2, -TABLE_THICK_M / 2])
        floor = np.array([0.0, 0.0, FLOOR_M - 0.05])
        out = [
            Shape("box", (FAR_M, FAR_M, 0.05), np.eye(3), floor, STONE, role="floor"),
            Shape("box", half, np.eye(3), middle, WOOD, role="table"),
        ]
        for thing in self.things.values():
            out += thing.shapes()
        return out + self._hand_shapes() + self._arm_shapes()

    def _hand_shapes(self) -> list[Shape]:
        """The gripper: its body, and on each side two links, a finger and the pad on it."""
        turn, at = matrix(self.tool[3:]), self.tool[:3]
        ahead, half_gap = pad_forward(self.closure), pad_gap(self.closure) / 2

        def part(
            size: Sequence[float], middle: Sequence[float], colour: Colour, lean: float = 0.0
        ) -> Shape:
            own = turn @ about(np.array([0.0, 0.0, 1.0]), lean) if lean else turn
            half = (size[0] / 2, size[1] / 2, size[2] / 2)
            return Shape("box", half, own, turn @ np.array(middle) + at, colour, role="hand")

        (size, middle), slim = HOUSING
        within = [one - 2 * CORNERS_M for one in size]
        out = [part(within, middle, BODY_GREY), part(*slim, BODY_GREY)]
        finger = ahead + (PAD_TIP_M - PAD_BACK_M) / 2
        behind = FINGER_M - PAD_THICK_M
        for s in (-1.0, 1.0):
            elbow = (ahead - ELBOW[0], half_gap + ELBOW[1])
            back = (ahead - PAD_BACK_M, half_gap + PAD_THICK_M + behind / 2)
            for a, b, wide in ((KNUCKLE, elbow, 0.022), (elbow, back, 0.015)):
                run = (b[0] - a[0], s * (b[1] - a[1]))
                size = (math.hypot(*run) + 0.008, 0.009, wide)
                middle = ((a[0] + b[0]) / 2, s * (a[1] + b[1]) / 2, 0.0)
                out.append(part(size, middle, LINK_GREY, math.atan2(run[1], run[0])))
            size = (PAD_BACK_M + PAD_TIP_M, behind, PAD_WIDE_M - 0.002)
            out.append(part(size, (finger, s * back[1], 0.0), FINGER_GREY))
            size = (2 * PAD_TIP_M, PAD_THICK_M, PAD_WIDE_M)
            out.append(part(size, (ahead, s * (half_gap + PAD_THICK_M / 2), 0.0), PAD_GREY))
        return out

    def _arm_shapes(self) -> list[Shape]:
        out: list[Shape] = []
        joints, bends = kinematics.link_points(self.q), _bends(self.q)
        points = [*joints[:4], *bends, *joints[5:]]
        thick = [*LINK_M[:3], *LINK_M[3:4] * (len(bends) + 1), *LINK_M[4:]]
        for i, (a, b) in enumerate(pairwise(points)):
            long = math.dist(a, b)
            turn = _along((b - a) / long)
            out.append(Shape("cylinder", (thick[i], long / 2), turn, (a + b) / 2, ARM, "hand"))
            if 4 <= i < 4 + len(bends):
                out.append(Shape("ball", (thick[i],), np.eye(3), a, ARM, "hand"))
            elif i > 0:
                out.append(Shape("ball", (thick[i] * 1.12,), np.eye(3), a, JOINT, "hand"))
        return out

    # ── the arm ──────────────────────────────────────────────────────────────────────────────

    def _move(self, goal: np.ndarray, closing: bool, dt: float) -> None:
        """Work the gripper and turn the joints towards `goal` for this long, as far as what the
        hand meets lets them."""
        tool, q, closure = self.tool, self.q, self.closure
        low = np.maximum(LIMITS_RAD[:, 0], q - SPEED_RAD_S * dt)
        high = np.minimum(LIMITS_RAD[:, 1], q + SPEED_RAD_S * dt)
        self._work_gripper(closing, dt)
        if self.action_space == "joint":
            joints = np.clip(_later(q, goal, dt), low, high)
        else:
            joints = self._on_the_way(_towards(self.tool, as_pose(goal), dt), low, high)
        wanted = kinematics.forward(joints)
        self._advance(wanted, self.closure)
        if np.array_equal(self.tool, wanted):
            self.q = joints
            return
        joints, held = joints_near(self.tool, joints, low, high)
        if held:
            self.q = joints
        else:  # the fingers reach further ahead as they close, so they go back as well
            self._arrive(tool, self.closure if self._held else closure)

    def _on_the_way(self, pose: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """Joints that take the hand towards `pose`, as much of the way as they can follow, or
        where that is nothing, as much of the way there without its turn."""
        for goal in (pose, np.concatenate((pose[:3], self.tool[3:]))):
            share = 1.0
            while share >= LEAST_SHARE:
                joints, held = joints_near(_part_way(self.tool, goal, share), self.q, low, high)
                if held:
                    return joints
                share /= 2
        return self.q

    def _arrive(self, pose: np.ndarray, closure: float) -> None:
        """The hand is at `pose`, and what it holds with it."""
        self.tool, self.closure = pose, closure
        if self._held:
            turn = matrix(pose[3:])
            for name, (at, own) in self._held.items():
                self.things[name].put(turn @ at + pose[:3], turn @ own)

    # ── what the hand meets ──────────────────────────────────────────────────────────────────

    def _hand(self, pose: np.ndarray, closure: float) -> list[Placed]:
        """The solids of the hand and of what it holds, at a pose."""
        turn, at = matrix(pose[3:]), pose[:3]
        out = [Placed.of(palm, turn, at) for palm in PALMS]
        ahead = pad_forward(closure) + (PAD_TIP_M - PAD_BACK_M) / 2
        off = pad_gap(closure) / 2 + FINGER_M / 2
        out += [Placed.of(FINGER, turn, at + turn @ (ahead, s * off, 0.0)) for s in (-1.0, 1.0)]
        for name, (place, own) in self._held.items():
            held_turn, held_at = turn @ own, turn @ place + at
            out += [Placed.of(p, held_turn, held_at) for p in self.things[name].prisms]
        return out

    def _advance(self, wanted: np.ndarray, closure: float) -> bool:
        """Bring the hand to `wanted`, or as near as what it meets lets it. False where it stayed.

        What it meets from the side moves out of its way, and out of the rest it moves back."""
        before = self.hand()
        kept = self._kept()
        pose = wanted.copy()
        for _ in range(TRIES):
            parts = self._hand(pose, closure)
            sunk = _sunk(parts)
            if sunk > TOUCH_M:
                pose[2] += sunk
                continue
            met = self._met(parts, before)
            if met is None:
                self._arrive(pose, closure)
                self._solids = (pose.tobytes(), closure), parts
                return True
            body, part, contact = met
            if not self._push(body, part, contact):
                pose[:3] -= contact.normal * contact.depth
        self._restore(kept)
        return False

    def _kept(self) -> Kept:
        return {name: (b.at, b.turn, b.on) for name, b in self.things.items()}

    def _restore(self, kept: Kept) -> None:
        for name, (at, turn, on) in kept.items():
            self.things[name].put(at, turn)
            self.things[name].on = on

    def _met(
        self, parts: Sequence[Placed], before: Sequence[Placed]
    ) -> tuple[Body, Placed, Contact] | None:
        """The deepest of what the hand is in, but for what it was in as deep before: a thing put
        flat as it is let go can turn a little into the pads, and they have to get off it."""
        worst: tuple[Body, Placed, Contact] | None = None
        for body in self.things.values():
            if body.name in self._held:
                continue
            for part, was in zip(parts, before, strict=True):
                if math.dist(part.middle, body.at) > part.reach + body.reach:
                    continue
                for prism in body.placed:
                    contact = overlap(part, prism, was.corners)
                    if contact is None or (worst and contact.depth <= worst[2].depth):
                        continue
                    already = overlap(was, prism)
                    if already is None or contact.depth > already.depth + THERE:
                        worst = (body, part, contact)
        return worst

    def _push(
        self, body: Body, part: Placed, contact: Contact, chain: frozenset[str] = frozenset()
    ) -> bool:
        """Slide a thing out of `part`, with what stands on it and whatever it runs into. False
        where it cannot, and then nothing has moved."""
        flat = math.hypot(contact.normal[0], contact.normal[1])
        if flat < LEVEL or len(chain) > 6:
            return False
        level = contact.normal[:2] / flat
        depth = contact.depth / flat + TOUCH_M / 2
        middle = float(body.at @ side(contact.normal))
        low, high = contact.span
        lever = min(0.0, high - middle) + max(0.0, low - middle)
        foot = float((body.outline() @ level).max() - body.at[:2] @ level)
        if max(part.low, body.low) - body.low > foot / GRIP_ON_TABLE and not chain:
            self._tip(body, level, body.at[:2] + level * foot, body.low)
            return True
        spin = body.spin()
        travel = depth / (1.0 + lever * lever / spin)
        yaw = max(-0.5, min(0.5, -travel * lever / spin))
        kept = self._kept()
        moved = self._with_riders(body, chain)
        was = {name: [p.corners for p in self.things[name].placed] for name in moved}
        turn = about(np.array([0.0, 0.0, 1.0]), yaw)
        pivot, shift = body.at.copy(), np.array([level[0] * travel, level[1] * travel, 0.0])
        for name in moved:
            thing = self.things[name]
            thing.put(turn @ (thing.at - pivot) + pivot + shift, turn @ thing.turn)
        self._restless = True
        if self._clear(moved, was, chain | moved):
            return True
        self._restore(kept)
        return False

    def _with_riders(self, body: Body, chain: frozenset[str]) -> frozenset[str]:
        """A thing and everything that stands on it."""
        moved = {body.name}
        grew = True
        while grew:
            grew = False
            for other in self.things.values():
                if other.name not in moved and other.name not in chain and other.on & moved:
                    moved.add(other.name)
                    grew = True
        return frozenset(moved)

    def _clear(
        self, moved: frozenset[str], was: Mapping[str, list[np.ndarray]], chain: frozenset[str]
    ) -> bool:
        """Push on whatever the things that just moved ran into."""
        for name in sorted(moved):
            thing = self.things[name]
            for other in self.things.values():
                if other.name in chain or other.name in self._held:
                    continue
                if math.dist(other.at, thing.at) > thing.reach + other.reach:
                    continue
                for part, corners in zip(thing.placed, was[name], strict=True):
                    for i in range(len(other.prisms)):
                        contact = overlap(part, other.placed[i], corners)
                        if contact and not self._push(other, part, contact, chain):
                            return False
        return True

    # ── the pads ─────────────────────────────────────────────────────────────────────────────

    def _work_gripper(self, closing: bool, dt: float) -> None:
        """Close or open for this long, catch what is between the pads, or let it go."""
        if not closing and self._held:
            self._let_go()
        if self._held or self.closure == float(closing):
            return
        stride = dt / GRIPPER_S
        closure = min(1.0, self.closure + stride) if closing else max(0.0, self.closure - stride)
        if closing:
            closure = self._squeeze(closure)
        self._advance(self.tool, closure)

    def _window(self, closure: float) -> Planes:
        """The room the pads sweep as they close, but for where they are along it."""
        turn, at = matrix(self.tool[3:]), self.tool[:3]
        ahead = pad_forward(closure)
        planes = [
            (turn[:, 0], ahead + PAD_TIP_M),
            (-turn[:, 0], PAD_BACK_M - ahead),
            (turn[:, 2], PAD_WIDE_M / 2),
            (-turn[:, 2], PAD_WIDE_M / 2),
        ]
        return [(n, d + float(n @ at)) for n, d in planes]

    def _between(self, closure: float) -> dict[str, _Caught]:
        """What of each thing lies between the pads."""
        turn, at = matrix(self.tool[3:]), self.tool[:3]
        half = pad_gap(self.closure) / 2
        middle = at + turn[:, 0] * pad_forward(closure)
        window = self._window(closure)
        found: dict[str, _Caught] = {}
        for body in self.things.values():
            if math.dist(body.at, middle) > body.reach + half + 2 * PAD_BACK_M:
                continue
            caught = _Caught()
            for i, prism in enumerate(body.placed):
                faces = [(face - at) @ turn for face in prism.within(window)]
                corners = np.vstack(faces)
                if len(corners) and corners[:, 1].min() < half and corners[:, 1].max() > -half:
                    caught.parts.append(i)
                    caught.faces.append(faces)
            if caught.parts:
                found[body.name] = caught
        return found

    def _squeeze(self, closure: float) -> float:
        """Bring the pads to `closure`, or to where they stop on what is between them."""
        for _ in range(len(self.things) + 1):
            gap = pad_gap(closure)
            caught = self._between(closure)
            if not caught:
                return closure
            low = min(float(c.corners[:, 1].min()) for c in caught.values())
            high = max(float(c.corners[:, 1].max()) for c in caught.values())
            if high - low < gap:
                shift = min(0.0, gap / 2 - high) + max(0.0, -gap / 2 - low)
                if abs(shift) <= TOUCH_M:
                    return closure
                moved = all(self._slide(self.things[name], (0.0, shift)) for name in caught)
                return closure if moved else self.closure
            faces = {name: self._stands_flat(name, what) for name, what in caught.items()}
            held = {name: face for name, face in faces.items() if face is not None}
            if len(held) == len(caught) and closure < 1.0:
                return self._catch(held, closure)
            for name in caught.keys() - held.keys():
                if not self._slide(self.things[name], (_aside(caught[name].corners), 0.0)):
                    return self.closure
            if closure >= 1.0:
                return closure
        return self.closure

    def _slide(self, body: Body, by: tuple[float, float]) -> bool:
        """Move a thing by this much along the hand's z and y, on the level it stands on."""
        turn = matrix(self.tool[3:])
        way = turn[:, 2] * by[0] + turn[:, 1] * by[1]
        far = float(np.linalg.norm(way))
        if far < 1e-9:
            return True
        normal = way / far
        middle = float(body.at @ side(normal))
        pads = Placed.of(FINGER, turn, self.tool[:3] + turn[:, 0] * pad_forward(self.closure))
        return self._push(body, pads, Contact(depth=far, normal=normal, span=(middle, middle)))

    def _stands_flat(self, name: str, caught: _Caught) -> np.ndarray | None:
        """The way the face looks that the pad on the hand's left would stand on, where both pads
        would stand flat and on enough of a face, or None."""
        body, turn = self.things[name], matrix(self.tool[3:])
        found: list[np.ndarray] = []
        for sign in (1.0, -1.0):
            furthest, flat = -math.inf, None
            for i, faces in zip(caught.parts, caught.faces, strict=True):
                placed = body.placed[i]
                for loop, out, face in zip(
                    placed.prism.loops, placed.prism.outward, faces, strict=True
                ):
                    looks = body.turn @ out
                    if not len(face) or sign * float(looks @ turn[:, 1]) < math.cos(ALIGNED_RAD):
                        continue
                    far = float((sign * face[:, 1]).max())
                    if far > furthest:
                        whole = np.ptp(placed.corners[loop] @ turn, axis=0)
                        enough = np.minimum(ENOUGH_M, whole / 2) - 1e-9
                        spans = np.ptp(face, axis=0)
                        good = spans[0] >= enough[0] and spans[2] >= enough[2]
                        furthest, flat = far, looks if good else None
            if flat is None:
                return None
            found.append(flat)
        return found[0]

    def _catch(self, faces: Mapping[str, np.ndarray], closure: float) -> float:
        """Turn what is between the pads into line, put it in their middle, and hold it."""
        turn, at = matrix(self.tool[3:]), self.tool[:3]
        pivot = at + turn[:, 0] * pad_forward(closure)
        for name, face in faces.items():
            body = self.things[name]
            axis = np.cross(face, turn[:, 1])
            size = float(np.linalg.norm(axis))
            if size > 1e-9:
                lined = about(axis / size, math.atan2(size, float(face @ turn[:, 1])))
                body.put(lined @ (body.at - pivot) + pivot, lined @ body.turn)
        ys = np.concatenate([c.corners[:, 1] for c in self._between(closure).values()])
        width = float(ys.max() - ys.min())
        off = turn[:, 1] * (-(float(ys.max()) + float(ys.min())) / 2)
        taken: set[str] = set()
        for name in faces:
            taken |= self._with_riders(self.things[name], frozenset())
        for name in sorted(taken):
            body = self.things[name]
            body.put(body.at + off)
            body.on, body.speed = frozenset(), 0.0
            self._held[name] = (turn.T @ (body.at - at), turn.T @ body.turn)
        self._restless, self._solids = True, None
        return float(np.interp(width, PAD_GAP_M[::-1], PAD_CLOSURE[::-1]))

    def _let_go(self) -> None:
        names = list(self._held)
        self._held.clear()
        self._solids = None
        for name in names:
            body = self.things[name]
            body.put(body.at, body.flat())
            body.speed, body.tips = 0.0, 0
        for name in names:
            self._lift_out(self.things[name])
        self._restless = True

    # ── what nothing holds ───────────────────────────────────────────────────────────────────

    def _settle(self, dt: float) -> None:
        """Let everything that stands on nothing fall, land, or tip, for this long."""
        if not self._restless:
            return
        moving = False
        for body in sorted(self.things.values(), key=lambda b: b.low):
            if body.name in self._held:
                continue
            under = self._under(body)
            drop = min(u[0] for u in under)
            if drop > TOUCH_M:
                body.on = frozenset()
                body.speed += GRAVITY_M_S2 * dt
                fall = min(drop, body.speed * dt)
                body.rise(-fall)
                moving = True
                if fall < drop:
                    continue
            elif abs(drop) > 1e-9:
                body.rise(-drop)
            body.speed = 0.0
            holds = [u for u in under if u[0] <= drop + 1e-3]
            foot = outline_of(np.vstack([u[2] for u in holds]))
            out, edge = beyond(foot, body.at[:2])
            if out > 0 and body.tips < MOST_TIPS:
                way = body.at[:2] - edge
                far = float(np.linalg.norm(way))
                level = way / far if far > 1e-9 else np.array([1.0, 0.0])
                self._tip(body, level, edge, body.low)
                moving = True
                continue
            body.on, body.tips = frozenset(u[1] for u in holds), 0
        self._restless = moving

    def _under(self, body: Body) -> list[tuple[float, str, np.ndarray]]:
        """What lies below a thing: how far below, whose it is, and the patch they share."""
        found: list[tuple[float, str, np.ndarray]] = []
        x0, x1, y0, y1 = TABLE
        top = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        for part, outline in zip(body.placed, body.outlines, strict=True):
            low = part.low
            if low > -3e-3:
                patch = shared(outline, top)
                if area_of(patch) > 1e-7:
                    found.append((low, "table", patch))
            found.append((low - FLOOR_M, "floor", outline))
            for other in self.things.values():
                if other is body or other.name in self._held:
                    continue
                for step, there in zip(other.placed, other.outlines, strict=True):
                    drop = low - step.high
                    if drop < -3e-3:
                        continue
                    patch = shared(outline, there)
                    if area_of(patch) > 1e-7:
                        found.append((drop, other.name, patch))
        return found

    def _tip(self, body: Body, level: np.ndarray, edge: np.ndarray, height: float) -> None:
        """Send a thing over an edge at `edge`, towards `level`: onto its side where there is
        room to turn below it, and as it stands where the step is low."""
        body.tips += 1
        deep = height - self._floor_at(np.append(edge + level * 2 * EDGE_M, height), body)
        outline = body.outline()
        wide = float((outline @ level).max() - body.at[:2] @ level)
        if deep > 0.8 * wide or deep <= TOUCH_M:
            body.put(body.at, about(np.array([-level[1], level[0], 0.0]), math.pi / 2) @ body.turn)
            body.put(body.at, body.flat())
            outline = body.outline()
        behind = float(body.at[:2] @ level - (outline @ level).min())
        spot = edge + level * (behind + EDGE_M)
        body.put(np.array([spot[0], spot[1], body.at[2] + height - body.low]))
        body.on, body.speed = frozenset(), 0.0
        self._lift_out(body)
        self._restless = True

    def _floor_at(self, point: np.ndarray, but: Body) -> float:
        """How high the highest thing under a point is."""
        x0, x1, y0, y1 = TABLE
        best = 0.0 if x0 <= point[0] <= x1 and y0 <= point[1] <= y1 else FLOOR_M
        for other in self.things.values():
            if other is but or other.name in self._held:
                continue
            for part, outline in zip(other.placed, other.outlines, strict=True):
                if best < part.high <= point[2] + TOUCH_M and beyond(outline, point)[0] < 0:
                    best = part.high
        return best

    def _lift_out(self, body: Body) -> None:
        """Raise a thing until it is in nothing, from where it falls again."""
        for _ in range(TRIES):
            up = max(0.0, _sunk(body.placed))
            for other in self.things.values():
                if other is body or other.name in self._held:
                    continue
                if math.dist(other.at, body.at) > body.reach + other.reach:
                    continue
                for part in body.placed:
                    for step in other.placed:
                        if overlap(part, step):
                            up = max(up, step.high - part.low)
            if up <= TOUCH_M:
                return
            body.rise(up)


# ── the arithmetic of a move ─────────────────────────────────────────────────────────────────


def _towards(tool: np.ndarray, goal: np.ndarray, dt: float) -> np.ndarray:
    """Where the hand is after `dt` on its way to `goal`: late, and no faster than it can."""
    share, far = _share(dt), math.dist(tool[:3], goal[:3])
    angle = angle_between(tool[3:], goal[3:])
    if far < THERE and angle < THERE:
        return goal
    way = min(share, TOOL_SPEED_M_S * dt / max(far, THERE))
    turn = min(share, TOOL_TURN_RAD_S * dt / max(angle, THERE))
    return _part_way(tool, goal, way, turn)


def _part_way(a: np.ndarray, b: np.ndarray, way: float, turn: float | None = None) -> np.ndarray:
    """The pose this share of the way, and that share of the turn, from `a` to `b`."""
    turned = slerp(a[3:], b[3:], way if turn is None else turn)
    return np.concatenate((a[:3] + way * (b[:3] - a[:3]), turned))


def _later(q: np.ndarray, goal: np.ndarray, dt: float) -> np.ndarray:
    """The joints after `dt` on their way to `goal`."""
    return goal if np.abs(goal - q).max() < THERE else q + _share(dt) * (goal - q)


def _share(dt: float) -> float:
    """How much of what is left an arm that late makes up in `dt`."""
    return 1.0 - math.exp(-dt / LAG_S)


def _sunk(parts: Sequence[Placed]) -> float:
    """How deep the deepest corner of these is in the table, or under the floor beside it."""
    corners = np.vstack([p.corners for p in parts])
    x0, x1, y0, y1 = TABLE
    x, y, z = corners.T
    over = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return float((np.where(over, 0.0, FLOOR_M) - z).max())


def _aside(corners: np.ndarray) -> float:
    """The shorter way along the hand's z out from between the pads."""
    low, high = float(corners[:, 2].min()), float(corners[:, 2].max())
    half = PAD_WIDE_M / 2 + EDGE_M
    up, down = half - low, -half - high
    return up if up <= -down else down


def _bends(q: np.ndarray) -> list[np.ndarray]:
    """What the forearm goes through at these joints (`BENDS`)."""
    arm, out = kinematics._walk([float(a) for a in q]), []
    for joint, at in BENDS:
        axis, next_ = np.array(arm.axes[joint]), np.array(arm.axes[joint + 1])
        frame = np.column_stack((axis, next_, np.cross(axis, next_)))
        out.append(np.array(arm.origins[joint]) + frame @ np.array(at))
    return out


def _along(way: np.ndarray) -> np.ndarray:
    """A rotation whose z axis points `way`."""
    other = np.array([1.0, 0.0, 0.0]) if abs(way[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(other, way)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(way, x), way))


__all__ = [
    "CAMERAS",
    "SHOULDER",
    "STEP_S",
    "WRIST",
    "World",
    "intrinsics",
    "joints_near",
]
