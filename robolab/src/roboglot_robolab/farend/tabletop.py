"""The small world's things and tasks: plain shapes in plain colours on a table.

These are this world's own and stand for nothing in any benchmark: no task, thing, name or layout
here is taken from one, so that nobody can practise on the mock what is scored elsewhere. They are
here to make the tools and the pilot meet what every table has: something to grip from any side,
something too long to grip but one way, something to let go of inside something else, and something
to set down with care.

Where things stand is drawn from the seed, the task and the run, so run 3 of a task is the same
layout every time and another one than run 4. Whether a run succeeded is judged here from where
things are, and `world.py` asks only once they are at rest and out of the gripper.

Standard library and numpy, Python 3.11 on.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .render import Shape
from .solids import Placed, Prism, beyond, box, cylinder, outline_of, ring

Colour = tuple[float, float, float]
TEAL: Colour = (0.05, 0.62, 0.60)
VIOLET: Colour = (0.52, 0.27, 0.78)
ORANGE: Colour = (0.98, 0.52, 0.10)
WHITE: Colour = (0.95, 0.95, 0.93)
SLATE: Colour = (0.33, 0.40, 0.52)
WOOD: Colour = (0.80, 0.68, 0.52)
STONE: Colour = (0.44, 0.45, 0.47)

TABLE = (-0.30, 1.00, -0.62, 0.62)
"""The table top: from and to in x, from and to in y, metres. Its height is 0."""
TABLE_THICK_M = 0.05
FLOOR_M = -0.697
"""The floor under a table that is height 0 (RoboLab docs/frames.md, by reading)."""
WITHIN = (0.34, 0.64, -0.28, 0.28)
"""Where a layout may put a thing's middle: in reach of the arm, and in both cameras' view."""
APART_M = 0.055
"""The least room between two things in a layout, more than a finger of the gripper is wide."""


@dataclass
class Body:
    """A thing on the table: what is drawn of it, what is touched of it, and where it is."""

    name: str
    colour: Colour
    drawn: tuple[tuple[str, tuple[float, ...], tuple[float, float, float]], ...]
    """Its shapes: the kind, the half lengths and the middle of each, in its own axes."""
    prisms: tuple[Prism, ...]
    feet: np.ndarray
    """The ways down it can come to rest on, in its own axes."""
    at: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Its middle, which stands for its centre of mass."""
    turn: np.ndarray = field(default_factory=lambda: np.eye(3))
    speed: float = 0.0
    """How fast it is falling, metres a second."""
    on: frozenset[str] = frozenset()
    """What it rests on: names of others, `table`, `floor`, or nothing while it falls."""
    tips: int = 0
    """How often it has tipped over since it last came to rest."""
    reach: float = field(init=False)
    """From its middle to its furthest corner."""
    _placed: list[Placed] | None = None
    _outlines: list[np.ndarray] | None = None

    def __post_init__(self) -> None:
        self.reach = max(float(np.linalg.norm(p.corners, axis=1).max()) for p in self.prisms)

    def put(self, at: np.ndarray, turn: np.ndarray | None = None) -> None:
        self.at = np.asarray(at, dtype=np.float64).copy()
        if turn is not None:
            self.turn = np.asarray(turn, dtype=np.float64).copy()
        self._placed = self._outlines = None

    def rise(self, by: float) -> None:
        self.put(self.at + np.array([0.0, 0.0, by]))

    @property
    def placed(self) -> list[Placed]:
        if self._placed is None:
            self._placed = [Placed.of(p, self.turn, self.at) for p in self.prisms]
        return self._placed

    @property
    def outlines(self) -> list[np.ndarray]:
        """Each of its prisms seen from above."""
        if self._outlines is None:
            self._outlines = [p.footprint() for p in self.placed]
        return self._outlines

    @property
    def low(self) -> float:
        return min(p.low for p in self.placed)

    @property
    def high(self) -> float:
        return max(p.high for p in self.placed)

    def outline(self) -> np.ndarray:
        """The whole of it seen from above."""
        return outline_of(np.vstack([p.corners[:, :2] for p in self.placed]))

    def spin(self) -> float:
        """How hard it is to turn about the vertical against how hard it is to move: the square of
        its radius of gyration, as if its outline were one flat plate."""
        rim = self.outline() - self.at[:2]
        return max(1e-5, float((rim**2).sum(axis=1).mean()) / 3.0)

    def flat(self) -> np.ndarray:
        """The rotation nearest to its own that puts one of its feet flat down."""
        down = self.feet @ self.turn.T
        best = down[int(np.argmin(down[:, 2]))]
        axis = np.cross(best, (0.0, 0.0, -1.0))
        size = float(np.linalg.norm(axis))
        if size < 1e-12:
            return self.turn
        return about(axis / size, math.atan2(size, -float(best[2]))) @ self.turn

    @property
    def upright(self) -> bool:
        """Whether its own z axis stands."""
        return bool(abs(self.turn[2, 2]) > 0.999)

    def shapes(self) -> list[Shape]:
        return [
            Shape(kind, size, self.turn, self.turn @ np.array(at) + self.at, self.colour)
            for kind, size, at in self.drawn
        ]


def about(axis: np.ndarray, radians: float) -> np.ndarray:
    """The 3 by 3 turn about a unit axis."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(radians) * k + (1 - math.cos(radians)) * (k @ k)


_BOX_FEET = np.vstack((np.eye(3), -np.eye(3)))


def _round_feet(prism: Prism) -> np.ndarray:
    level = prism.normals[np.abs(prism.normals[:, 2]) < 0.5]
    return np.vstack((level, -level, ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))))


def a_bar(name: str, colour: Colour, size: tuple[float, float, float]) -> Body:
    """A solid with six flat faces, of these whole lengths."""
    x, y, z = (0.5 * s for s in size)
    return Body(name, colour, (("box", (x, y, z), (0.0, 0.0, 0.0)),), (box(size),), _BOX_FEET)


def a_cylinder(name: str, colour: Colour, radius: float, height: float) -> Body:
    prism = cylinder(radius, height)
    drawn = (("cylinder", (radius, height / 2), (0.0, 0.0, 0.0)),)
    return Body(name, colour, drawn, (prism,), _round_feet(prism))


def a_ring(name: str, colour: Colour, inner: float, outer: float, height: float) -> Body:
    """A short upright tube, open above and below."""
    drawn = (("ring", (inner, outer, height / 2), (0.0, 0.0, 0.0)),)
    feet = _round_feet(cylinder(outer, height))
    return Body(name, colour, drawn, tuple(ring(inner, outer, height)), feet)


def a_tray(
    name: str, colour: Colour, size: tuple[float, float, float], wall: float, base: float
) -> Body:
    """A shallow tray, open above: `size` over all, its walls and its base this thick."""
    x, y, z = size
    parts = [
        ((x - 2 * wall, y - 2 * wall, base), (0.0, 0.0, (base - z) / 2)),
        ((x, wall, z), (0.0, (y - wall) / 2, 0.0)),
        ((x, wall, z), (0.0, (wall - y) / 2, 0.0)),
        ((wall, y - 2 * wall, z), ((x - wall) / 2, 0.0, 0.0)),
        ((wall, y - 2 * wall, z), ((wall - x) / 2, 0.0, 0.0)),
    ]
    drawn = tuple(("box", tuple(0.5 * s for s in whole), at) for whole, at in parts)
    return Body(name, colour, drawn, tuple(box(whole, at) for whole, at in parts), _BOX_FEET)


# ── the tasks ────────────────────────────────────────────────────────────────────────────────

Judge = Callable[[Mapping[str, Body]], bool]


@dataclass(frozen=True)
class Task:
    """One thing to do: what is on the table, the sentence, how long there is, and when it is
    done."""

    name: str
    instruction: str
    time_limit_s: float
    """Simulated seconds. As tight as RoboLab's own limits are: 60 for most of its tasks, 90 to 180
    for its longer ones, 30 for some."""
    things: tuple[Callable[[], Body], ...]
    done: Judge


def _tray() -> Body:
    return a_tray("tray", SLATE, (0.24, 0.18, 0.036), wall=0.008, base=0.006)


def _teal() -> Body:
    return a_cylinder("teal cylinder", TEAL, radius=0.021, height=0.056)


def _violet() -> Body:
    return a_cylinder("violet cylinder", VIOLET, radius=0.024, height=0.048)


def _bar() -> Body:
    """Too long for the gripper but one way: it opens 85 mm."""
    return a_bar("orange bar", ORANGE, (0.118, 0.034, 0.036))


def _slab() -> Body:
    return a_bar("orange slab", ORANGE, (0.104, 0.064, 0.026))


def _ring() -> Body:
    return a_ring("white ring", WHITE, inner=0.036, outer=0.042, height=0.030)


def lies_in(thing: Body, tray: Body) -> bool:
    """Whether a thing at rest lies on the tray's base with its middle over it."""
    if tray.name not in thing.on or not tray.upright:
        return False
    return beyond(tray.outlines[0], thing.at[:2])[0] < 0 and thing.low < tray.high


def stands_on(thing: Body, under: Body) -> bool:
    """Whether a thing at rest stands upright on another and on nothing else."""
    return thing.on == {under.name} and thing.upright


def stands_in(thing: Body, around: Body) -> bool:
    """Whether a thing at rest stands upright on the table inside a ring."""
    inner = around.drawn[0][1][0]
    off = float(np.linalg.norm(thing.at[:2] - around.at[:2]))
    return thing.on == {"table"} and thing.upright and around.upright and off < inner


TASKS: dict[str, Task] = {
    task.name: task
    for task in (
        Task(
            "one-in-the-tray",
            "Put the teal cylinder into the open tray.",
            60.0,
            (_tray, _teal, _bar),
            lambda b: lies_in(b["teal cylinder"], b["tray"]),
        ),
        Task(
            "one-on-the-slab",
            "Stand the violet cylinder on top of the orange slab.",
            60.0,
            (_slab, _violet, _ring),
            lambda b: stands_on(b["violet cylinder"], b["orange slab"]),
        ),
        Task(
            "one-in-the-ring",
            "Stand the teal cylinder on the table inside the white ring.",
            90.0,
            (_ring, _teal, _slab),
            lambda b: stands_in(b["teal cylinder"], b["white ring"]),
        ),
        Task(
            "two-in-the-tray",
            "Put the orange bar and the violet cylinder into the open tray.",
            120.0,
            (_tray, _bar, _violet, _teal),
            lambda b: all(lies_in(b[n], b["tray"]) for n in ("orange bar", "violet cylinder")),
        ),
    )
}
"""This world's tasks, the easiest first."""


def lay(
    task: Task, *, seed: int = 0, run: int = 0, noise: Sequence[float] | None = None
) -> dict[str, Body]:
    """The task's things where this run has them. `noise` is `--init-pose-noise`: metres in x and
    y, and degrees of turn, which default as RoboLab's do to 180 at 0.3 m and in proportion below,
    added to what the seed drew."""
    draw = np.random.default_rng([seed, zlib.crc32(task.name.encode()), run])
    away = float(noise[0]) if noise else 0.0
    turned = 0.0
    if noise:
        turned = float(noise[1]) if len(noise) > 1 else 180.0 * min(1.0, away / 0.3)
    things = [make() for make in task.things]
    for _ in range(200):
        placed: list[Body] = []
        for thing in things:
            if not _put_down(thing, placed, draw, away, math.radians(turned)):
                break
            placed.append(thing)
        if len(placed) == len(things):
            return {thing.name: thing for thing in things}
    raise RuntimeError(f"{task.name} found no room for its things in run {run}")


def _put_down(
    thing: Body, others: Sequence[Body], draw: np.random.Generator, away: float, turned: float
) -> bool:
    x0, x1, y0, y1 = WITHIN
    for _ in range(60):
        at = np.array([draw.uniform(x0, x1), draw.uniform(y0, y1)])
        yaw = draw.uniform(-math.pi, math.pi)
        at = np.clip(at + draw.uniform(-away, away, 2), (x0, y0), (x1, y1))
        yaw += draw.uniform(-turned, turned)
        thing.put(np.array([at[0], at[1], 0.0]), about(np.array([0.0, 0.0, 1.0]), yaw))
        thing.put(np.array([at[0], at[1], -thing.low]))
        if all(_room(thing, other) > APART_M for other in others):
            thing.on = frozenset({"table"})
            return True
    return False


def _room(a: Body, b: Body) -> float:
    """How far apart two things stand, by their outlines: at most the true distance."""
    line = b.at[:2] - a.at[:2]
    if float(np.linalg.norm(line)) < 1e-9:
        return -1.0
    ra, rb = a.outline(), b.outline()
    best = -math.inf
    for outline in (ra, rb):
        edges = np.roll(outline, -1, axis=0) - outline
        normals = np.column_stack((edges[:, 1], -edges[:, 0]))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        pa, pb = ra @ normals.T, rb @ normals.T
        gaps = np.maximum(pb.min(axis=0) - pa.max(axis=0), pa.min(axis=0) - pb.max(axis=0))
        best = max(best, float(gaps.max()))
    return best


__all__ = [
    "FLOOR_M",
    "STONE",
    "TABLE",
    "TABLE_THICK_M",
    "TASKS",
    "WOOD",
    "Body",
    "Colour",
    "Task",
    "a_bar",
    "a_cylinder",
    "a_ring",
    "a_tray",
    "about",
    "lay",
    "lies_in",
    "stands_in",
    "stands_on",
]
