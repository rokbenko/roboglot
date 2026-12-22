"""The shapes of the small world, as contact meets them: upright prisms, posed anywhere.

A box, a cylinder, a ring and a tray are all built of prisms, a flat outline drawn out along an
axis, because everything `world.py` asks of a shape has a short answer for a convex prism: whether
two overlap, by how much and along which direction they part (`overlap`), what of one lies between
two pads (`Placed.within`), and what stands on what (`Placed.footprint`, `shared`). A cylinder is a
sixteen-sided one here and a round one in the pictures (`render.py`), so contact comes at most half
a millimetre early on a shape the gripper can hold.

Nothing in this file knows of a task, a gripper or a simulator. Standard library and numpy, Python
3.11 on.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

SIDES = 16
"""The sides a cylinder has where contact is concerned: even, so that opposite ones are parallel."""
TOUCH_M = 2e-4
"""Two solids that overlap by less than this only touch: what rests on something is not in it."""

Planes = Sequence[tuple[np.ndarray, float]]
"""Half spaces, each as `n` and `d` of `n . p <= d`."""


class Prism:
    """A convex outline in the x and y of its body, counterclockwise, drawn out along its z."""

    __slots__ = ("corners", "edges", "loops", "middle", "normals", "outward", "reach")

    def __init__(self, outline: Sequence[Sequence[float]] | np.ndarray, low: float, high: float):
        flat = np.asarray(outline, dtype=np.float64)
        n = len(flat)
        self.corners = np.vstack(
            (np.column_stack((flat, np.full(n, low))), np.column_stack((flat, np.full(n, high))))
        )
        around = [(i, (i + 1) % n) for i in range(n)]
        self.loops = [np.array([i, j, j + n, i + n]) for i, j in around]
        self.loops += [np.arange(n)[::-1].copy(), np.arange(n, 2 * n)]
        """Its faces, each side and then the two ends, counterclockwise from outside."""
        faces = [self.corners[loop[:3]] for loop in self.loops]
        out = np.array([np.cross(b - a, c - b) for a, b, c in faces])
        self.outward = out / np.linalg.norm(out, axis=1)[:, None]
        """The way each of them looks."""
        along = np.array([flat[j] - flat[i] for i, j in around])
        along = _distinct(along / np.linalg.norm(along, axis=1)[:, None])
        zeros = np.zeros((len(along), 1))
        up = np.array([[0.0, 0.0, 1.0]])
        self.edges = np.vstack((np.hstack((along, zeros)), up))
        """Every direction an edge runs in, once."""
        across = np.column_stack((along[:, 1], -along[:, 0]))
        self.normals = np.vstack((np.hstack((across, zeros)), up))
        """Every direction a face looks in, once for a pair of parallel ones."""
        self.middle = self.corners.mean(axis=0)
        self.reach = float(np.linalg.norm(self.corners - self.middle, axis=1).max())


def _distinct(directions: np.ndarray) -> np.ndarray:
    kept: list[np.ndarray] = []
    for d in directions:
        if not any(abs(float(d @ k)) > 1 - 1e-9 for k in kept):
            kept.append(d)
    return np.array(kept)


def box(size: Sequence[float], at: Sequence[float] = (0.0, 0.0, 0.0)) -> Prism:
    """A box of these whole lengths around `at`."""
    x, y, z = (0.5 * float(s) for s in size)
    outline = np.array([[-x, -y], [x, -y], [x, y], [-x, y]]) + np.asarray(at[:2], dtype=np.float64)
    return Prism(outline, at[2] - z, at[2] + z)


def cylinder(radius: float, height: float) -> Prism:
    """An upright cylinder around the origin. Its sides touch the round one from outside."""
    angles = (np.arange(SIDES) + 0.5) * (2 * math.pi / SIDES)
    reach = radius / math.cos(math.pi / SIDES)
    return Prism(reach * np.column_stack((np.cos(angles), np.sin(angles))), -height / 2, height / 2)


def ring(inner: float, outer: float, height: float) -> list[Prism]:
    """An upright ring around the origin, as `SIDES` blocks set side by side."""
    angles = (np.arange(SIDES + 1) - 0.5) * (2 * math.pi / SIDES)
    out = []
    scale = 1.0 / math.cos(math.pi / SIDES)
    for a, b in pairwise(angles):
        ends = np.array([[math.cos(a), math.sin(a)], [math.cos(b), math.sin(b)]])
        outline = np.vstack((ends * outer * scale, ends[::-1] * inner * scale))
        out.append(Prism(outline, -height / 2, height / 2))
    return out


@dataclass(frozen=True)
class Placed:
    """A prism where it stands: every number of it in the robot's frame."""

    corners: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    middle: np.ndarray
    reach: float
    prism: Prism

    @classmethod
    def of(cls, prism: Prism, turn: np.ndarray, at: np.ndarray) -> Placed:
        return cls(
            corners=prism.corners @ turn.T + at,
            normals=prism.normals @ turn.T,
            edges=prism.edges @ turn.T,
            middle=turn @ prism.middle + at,
            reach=prism.reach,
            prism=prism,
        )

    @property
    def low(self) -> float:
        return float(self.corners[:, 2].min())

    @property
    def high(self) -> float:
        return float(self.corners[:, 2].max())

    def footprint(self) -> np.ndarray:
        """Its outline seen from above, counterclockwise."""
        return outline_of(self.corners[:, :2])

    def within(self, planes: Planes) -> list[np.ndarray]:
        """What is left of each of its faces inside every half space `n . p <= d`, in the order of
        `Prism.loops`: no rows for a face that is all outside."""
        kept: list[np.ndarray] = []
        for loop in self.prism.loops:
            face: list[np.ndarray] = list(self.corners[loop])
            for n, d in planes:
                face = _clipped(face, n, d)
            kept.append(np.array(face).reshape(-1, 3))
        return kept


def _clipped(loop: list[np.ndarray], n: np.ndarray, d: float) -> list[np.ndarray]:
    """What of a flat loop of points lies in the half space `n . p <= d`."""
    if not loop:
        return []
    sides = [float(n @ p) - d for p in loop]
    out: list[np.ndarray] = []
    for i, p in enumerate(loop):
        j = (i + 1) % len(loop)
        if sides[i] <= 0:
            out.append(p)
        if (sides[i] < 0 < sides[j]) or (sides[j] < 0 < sides[i]):
            share = sides[i] / (sides[i] - sides[j])
            out.append(p + share * (loop[j] - p))
    return out


# ── two solids ───────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Contact:
    """Two solids that overlap: how to part them."""

    depth: float
    normal: np.ndarray
    """The way the second has to go to be free of the first, which is also the way the first may
    not go further."""
    span: tuple[float, float] = field(default=(0.0, 0.0))
    """Where along `side(normal)` the two meet, in metres from the origin."""


def side(normal: np.ndarray) -> np.ndarray:
    """The level direction at right angles to `normal`, to its left."""
    out = np.array([-normal[1], normal[0], 0.0])
    length = float(np.linalg.norm(out))
    return out / length if length > 1e-9 else np.array([1.0, 0.0, 0.0])


def overlap(a: Placed, b: Placed, came_from: np.ndarray | None = None) -> Contact | None:
    """How `a` and `b` overlap, or None where they are apart or only touch.

    `came_from` is where `a`'s corners were a moment ago. The two then part along the direction
    that still parted them there, which is the face they really met at, rather than along the
    shortest way out of what one step drove them into."""
    if math.dist(a.middle, b.middle) >= a.reach + b.reach:
        return None
    p, q = np.repeat(a.edges, len(b.edges), axis=0).T, np.tile(b.edges, (len(a.edges), 1)).T
    crossed = np.array(
        [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
    ).T
    lengths = np.sqrt((crossed * crossed).sum(axis=1))
    crossed = crossed[lengths > 1e-6] / lengths[lengths > 1e-6][:, None]
    axes = np.vstack((a.normals, b.normals, crossed))
    on_a, on_b = a.corners @ axes.T, b.corners @ axes.T
    a_low, a_high = on_a.min(axis=0), on_a.max(axis=0)
    b_low, b_high = on_b.min(axis=0), on_b.max(axis=0)
    forward = a_high - b_low
    """How far `b` has to go along each axis, and `backward` against it."""
    backward = b_high - a_low
    depths = np.minimum(forward, backward)
    if float(depths.min()) <= TOUCH_M:
        return None
    at = int(np.argmin(depths))
    ahead = bool(forward[at] <= backward[at])
    if came_from is not None:
        was = came_from @ axes.T
        apart_ahead = b_low - was.max(axis=0)
        apart_behind = was.min(axis=0) - b_high
        apart = np.maximum(apart_ahead, apart_behind)
        first = int(np.argmax(apart))
        if apart[first] > -TOUCH_M:
            at = first
            ahead = bool(apart_ahead[first] >= apart_behind[first])
    normal = axes[at] if ahead else -axes[at]
    depth = float(forward[at] if ahead else backward[at])
    level = side(normal)
    sa, sb = a.corners @ level, b.corners @ level
    span = (float(max(sa.min(), sb.min())), float(min(sa.max(), sb.max())))
    return Contact(depth=depth, normal=normal, span=span)


# ── outlines on the table ────────────────────────────────────────────────────────────────────


def outline_of(points: np.ndarray) -> np.ndarray:
    """The convex outline of points in a plane, counterclockwise."""
    order = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in points})
    if len(order) < 3:
        return np.array(order, dtype=np.float64).reshape(-1, 2)

    def half(run: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for p in run:
            while len(out) >= 2 and _turn(out[-2], out[-1], p) <= 1e-12:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(order) + half(reversed(order)), dtype=np.float64)


def _turn(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    c: Sequence[float] | np.ndarray,
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """What two convex counterclockwise outlines share, as an outline, or no rows."""
    if (
        len(a) < 3
        or len(b) < 3
        or float(a[:, 0].max()) <= float(b[:, 0].min())
        or float(b[:, 0].max()) <= float(a[:, 0].min())
        or float(a[:, 1].max()) <= float(b[:, 1].min())
        or float(b[:, 1].max()) <= float(a[:, 1].min())
    ):
        return np.empty((0, 2))
    out: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in a]
    for i in range(len(b)):
        p, q = b[i], b[(i + 1) % len(b)]
        inside = [_turn(p, q, r) for r in out]
        kept: list[tuple[float, float]] = []
        for j, r in enumerate(out):
            k = (j + 1) % len(out)
            if inside[j] >= 0:
                kept.append(r)
            if (inside[j] > 0 > inside[k]) or (inside[k] > 0 > inside[j]):
                share = inside[j] / (inside[j] - inside[k])
                s = out[k]
                kept.append((r[0] + share * (s[0] - r[0]), r[1] + share * (s[1] - r[1])))
        out = kept
        if len(out) < 3:
            return np.empty((0, 2))
    return np.array(out)


def area(outline: np.ndarray) -> float:
    if len(outline) < 3:
        return 0.0
    x, y = outline[:, 0], outline[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def beyond(outline: np.ndarray, point: Sequence[float] | np.ndarray) -> tuple[float, np.ndarray]:
    """How far `point` lies outside a convex counterclockwise outline, negative inside it, and
    the point of its rim nearest to it."""
    p = np.asarray(point, dtype=np.float64)[:2]
    best, nearest = math.inf, p
    outside = len(outline) < 3
    for i in range(len(outline)):
        a, b = outline[i], outline[(i + 1) % len(outline)]
        run = b - a
        length2 = float(run @ run)
        share = 0.0 if length2 < 1e-18 else min(1.0, max(0.0, float((p - a) @ run) / length2))
        on = a + share * run
        gap = float(np.linalg.norm(p - on))
        if gap < best:
            best, nearest = gap, on
        if _turn(a, b, p) < 0:
            outside = True
    return (best if outside else -best), nearest


__all__ = [
    "SIDES",
    "TOUCH_M",
    "Contact",
    "Placed",
    "Planes",
    "Prism",
    "area",
    "beyond",
    "box",
    "cylinder",
    "outline_of",
    "overlap",
    "ring",
    "shared",
    "side",
]
