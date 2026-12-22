"""The small world's pictures: colour and depth, one ray for each pixel, numpy alone.

A pixel's ray goes through its middle, the convention of `geometry.point_at`, and meets every shape
by the shape's own formula: the plane of a flat face, the quadratic of a round one. So the depth is
exact and not a mesh's. Each face is tried only where its outline falls in the picture, which is
what makes a 1280 by 720 picture a matter of tenths of a second with no graphics card.

The colours are plain and the light is simple, and what goes beyond that is there because a pilot
has to judge height and motion from the picture alone: every shape throws a shadow from one light
high above the far side of the table, what comes close to a surface darkens it, and the table has a
grain. It looks like a drawing of a table and not like a photograph of one. A simulator's pictures
are harder to read than these.

Standard library and numpy, Python 3.11 on.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .solids import outline_of

F = np.float32
NEAR_M = 0.01
"""Nothing nearer to the lens than this is seen."""


def _way(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z]) / math.sqrt(x * x + y * y + z * z)


LIGHT = _way(0.34, -0.26, 1.0)
"""Towards the light that throws the shadows. It stands beyond the table and to the right, so a
shadow falls towards the camera at the left shoulder, and in the wrist camera's picture clear of
the fingers that throw it."""
FILL = _way(-0.72, 0.30, 0.62)
"""Towards a second light, which throws none. It stands behind the arm and lights the two sides of a
thing that both cameras see, one more than the other, so that its edges show."""
AMBIENT, KEY, FILLED = 0.46, 0.42, 0.30
"""The light from everywhere, and what each of those two adds to a face square to it."""
CLOSE_M, CLOSE_DARK = 0.014, 0.5
"""How far from a surface another one begins to darken it, and by how much where they touch."""
LINE = 0.66
"""How bright a pixel on the edge between two faces is, against its face."""
SELF_M = 1.5e-3
"""How far a shadow's ray starts from the surface, so that a surface does not shade itself."""
ROUND = 28
"""The points on a circle where its outline is all that is asked: for a shadow and for a window."""


@dataclass(frozen=True)
class Shape:
    """One thing to draw. `size` holds half lengths: of a `box` its three, of a `cylinder` along
    its own z the radius and half the height, of a `ring` the inner and the outer radius and half
    the height, of a `ball` its radius."""

    kind: str
    size: tuple[float, ...]
    turn: np.ndarray
    at: np.ndarray
    colour: tuple[float, float, float]
    role: str = "thing"
    """`thing`, or `table`, the one level top at height 0 that has a grain and takes the shadows, or
    `floor`, which takes none, or `hand`, which throws shadows and takes none: it would stand in
    the arm's, and be dark in the picture of the camera that rides on it."""

    @property
    def wide(self) -> float:
        """The outer radius of a round one."""
        return self.size[1] if self.kind == "ring" else self.size[0]

    @property
    def bore(self) -> float:
        """The radius of the hole through it, 0 where there is none."""
        return self.size[0] if self.kind == "ring" else 0.0

    def half(self) -> np.ndarray:
        """Half the lengths of the box around it, along its own axes."""
        if self.kind == "box":
            return np.array(self.size)
        if self.kind == "ball":
            return np.array([self.size[0]] * 3)
        return np.array([self.wide, self.wide, self.size[-1]])

    def around(self, more: float = 0.0) -> np.ndarray:
        """The corners of the box around it, `more` metres further out."""
        return self.at + (_SIGNS * (self.half() + more)) @ self.turn.T

    def ends(self, radius: float) -> list[np.ndarray]:
        """The two circles of this radius where a round one ends, as points."""
        flat = np.column_stack((_CIRCLE * radius, np.full(ROUND, self.size[-1])))
        return [self.at + (flat * (1.0, 1.0, s)) @ self.turn.T for s in (1.0, -1.0)]

    def rim(self) -> np.ndarray:
        """Points that have its outline as the light sees it."""
        if self.kind == "box":
            return self.around()
        if self.kind == "ball":
            x = np.cross(LIGHT, (0.0, 1.0, 0.0))
            x /= np.linalg.norm(x)
            return self.at + self.size[0] * _CIRCLE @ np.vstack((x, np.cross(LIGHT, x)))
        return np.vstack(self.ends(self.wide))


_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
_ANGLES = np.arange(ROUND) * (2 * math.pi / ROUND)
_CIRCLE = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES))) / math.cos(math.pi / ROUND)
"""A polygon around a circle of radius 1, which it touches from outside."""

Window = tuple[slice, slice]
"""The rows and columns of a picture something can appear in."""


class _Lens:
    """One camera at one moment, and where in its picture things fall."""

    def __init__(self, pose: np.ndarray, k: np.ndarray, width: int, height: int) -> None:
        self.turn = np.asarray(pose[:3, :3], dtype=np.float64)
        self.at = np.asarray(pose[:3, 3], dtype=np.float64)
        self.width, self.height = width, height
        self.f = float(k[0, 0]), float(k[1, 1])
        self.c = float(k[0, 2]), float(k[1, 2])
        self.x = (np.arange(width) + 0.5 - self.c[0]) / self.f[0]
        self.y = (np.arange(height) + 0.5 - self.c[1]) / self.f[1]

    def seen(self, points: np.ndarray) -> np.ndarray:
        """Points in the camera's own axes."""
        return (points - self.at) @ self.turn

    def misses(self, seen: np.ndarray) -> bool:
        """Whether all of these lie past one edge of the picture, or behind the lens."""
        x, y, z = seen.T
        return bool(
            (z <= NEAR_M).all()
            or (x < self.x[0] * z).all()
            or (x > self.x[-1] * z).all()
            or (y < self.y[0] * z).all()
            or (y > self.y[-1] * z).all()
        )

    def window(self, points: np.ndarray) -> Window | None:
        """The rectangle of the picture the convex hull of `points` falls in, or None."""
        p = self.seen(points)
        if self.misses(p):
            return None
        ahead = p[:, 2] > NEAR_M
        front = p[ahead]
        if not ahead.all():
            front = np.vstack((front, _cut(front, p[~ahead], NEAR_M)))
        u = self.f[0] * front[:, 0] / front[:, 2] + self.c[0]
        v = self.f[1] * front[:, 1] / front[:, 2] + self.c[1]
        return self._cut(float(v.min()), float(v.max()), float(u.min()), float(u.max()))

    def _cut(self, top: float, bottom: float, left: float, right: float) -> Window | None:
        """The pixels whose middles lie between these."""
        rows = slice(max(0, math.ceil(top - 0.5)), min(self.height, math.floor(bottom - 0.5) + 1))
        cols = slice(max(0, math.ceil(left - 0.5)), min(self.width, math.floor(right - 0.5) + 1))
        return (rows, cols) if rows.start < rows.stop and cols.start < cols.stop else None

    def filled(self, loop: np.ndarray) -> tuple[Window, np.ndarray] | None:
        """The pixels whose middles lie inside a flat convex outline, `loop` its corners in the
        camera's own axes: a window, and which of its pixels."""
        if self.misses(loop):
            return None
        p = _ahead(loop)
        u = self.f[0] * p[:, 0] / p[:, 2] + self.c[0]
        v = self.f[1] * p[:, 1] / p[:, 2] + self.c[1]
        window = self._cut(float(v.min()), float(v.max()), float(u.min()), float(u.max()))
        if window is None:
            return None
        rows, cols = window
        middles = np.arange(rows.start, rows.stop)[:, None] + 0.5
        u1, v1 = np.roll(u, -1), np.roll(v, -1)
        crossed = (middles >= np.minimum(v, v1)) & (middles <= np.maximum(v, v1)) & (v != v1)
        at = u + (middles - v) / np.where(v != v1, v1 - v, 1.0) * (u1 - u)
        left = np.where(crossed, at, np.inf).min(axis=1)[:, None]
        right = np.where(crossed, at, -np.inf).max(axis=1)[:, None]
        across = np.arange(cols.start, cols.stop) + 0.5
        return window, (across >= left) & (across <= right)

    def plane(self, window: Window, normal: np.ndarray, far: float) -> np.ndarray:
        """How deep each ray of a window meets the plane `normal . p = far`, all of it in the
        camera's own axes."""
        rows, cols = window
        across = (normal[0] * self.x[cols]).astype(F)[None, :]
        down = (normal[1] * self.y[rows] + normal[2]).astype(F)[:, None]
        return F(far) / (across + down)

    def rays(self, window: Window, turn: np.ndarray) -> list[np.ndarray]:
        """The rays of a window in a shape's own axes, one array for each of the three."""
        rows, cols = window
        m = turn.T @ self.turn
        return [
            (m[i, 0] * self.x[cols]).astype(F)[None, :]
            + (m[i, 1] * self.y[rows] + m[i, 2]).astype(F)[:, None]
            for i in range(3)
        ]

    def points(self, rows: np.ndarray, cols: np.ndarray, depth: np.ndarray) -> list[np.ndarray]:
        """The surface under some pixels, in the robot's frame, one array for each axis."""
        x, y = self.x[cols].astype(F) * depth, self.y[rows].astype(F) * depth
        m, at = self.turn.astype(F), self.at.astype(F)
        return [m[i, 0] * x + m[i, 1] * y + m[i, 2] * depth + at[i] for i in range(3)]


def _ahead(loop: np.ndarray) -> np.ndarray:
    """What of a flat outline lies in front of the lens."""
    z = loop[:, 2] - NEAR_M
    if (z > 0).all():
        return loop
    out = []
    for i, p in enumerate(loop):
        j = (i + 1) % len(loop)
        if z[i] > 0:
            out.append(p)
        if (z[i] > 0) != (z[j] > 0):
            out.append(p + (loop[j] - p) * (z[i] / (z[i] - z[j])))
    return np.array(out)


# ── what a ray meets first ───────────────────────────────────────────────────────────────────

SIDE, INSIDE, END = 0, 1, 2
"""The faces of a round shape. A box has one for each axis, which is its number, since of two that
look away from each other a camera sees one."""


class _Canvas:
    """A picture being made: for each pixel how deep it is, and which face of which shape it is."""

    def __init__(self, lens: _Lens) -> None:
        self.lens = lens
        self.depth = np.full((lens.height, lens.width), np.inf, F)
        self.whose = np.zeros((lens.height, lens.width), np.uint8)
        """4 for each shape before it and the face's number, 0 where nothing is."""

    def _keep(self, window: Window, t: np.ndarray, where: np.ndarray, face: int) -> None:
        nearer = where & (t < self.depth[window])
        np.copyto(self.depth[window], t, where=nearer)
        np.copyto(self.whose[window], np.uint8(face), where=nearer)

    def draw(self, number: int, shape: Shape) -> None:
        o = shape.turn.T @ (self.lens.at - shape.at)
        if shape.kind == "box":
            self._box(number * 4, shape, o)
        elif shape.kind == "ball":
            self._ball(number * 4, shape, o)
        else:
            self._round(number * 4, shape, o)

    def _box(self, face: int, shape: Shape, o: np.ndarray) -> None:
        half = shape.half()
        for i in range(3):
            if abs(o[i]) <= half[i]:
                continue
            j, k = (i + 1) % 3, (i + 2) % 3
            corners = np.empty((4, 3))
            corners[:, i] = math.copysign(half[i], o[i])
            corners[:, [j, k]] = _FACE * (half[j], half[k])
            loop = self.lens.seen(shape.at + corners @ shape.turn.T)
            spot = self.lens.filled(loop)
            if spot is not None:
                normal = self.lens.turn.T @ shape.turn[:, i]
                t = self.lens.plane(spot[0], normal, float(normal @ loop[0]))
                self._keep(spot[0], t, spot[1], face + i)

    def _ball(self, face: int, shape: Shape, o: np.ndarray) -> None:
        window = self.lens.window(shape.around())
        if window is None:
            return
        radius = shape.size[0]
        d = self.lens.rays(window, shape.turn)
        a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        b = F(o[0]) * d[0] + F(o[1]) * d[1] + F(o[2]) * d[2]
        under = b * b - a * F(o @ o - radius * radius)
        t = (-b - np.sqrt(np.maximum(under, 0))) / a
        self._keep(window, t, (under > 0) & (t > NEAR_M), face)

    def _round(self, face: int, shape: Shape, o: np.ndarray) -> None:
        """A cylinder, or a ring, which is one with a round hole through it."""
        lens, half = self.lens, shape.size[-1]
        away = float(o[0] ** 2 + o[1] ** 2)
        window = lens.window(np.vstack(shape.ends(shape.wide)))
        if window is None:
            return
        d = lens.rays(window, shape.turn)
        a = d[0] * d[0] + d[1] * d[1]
        b = F(o[0]) * d[0] + F(o[1]) * d[1]
        for radius, sign, number in ((shape.wide, 1.0, SIDE), (shape.bore, -1.0, INSIDE)):
            if radius == 0 or (sign > 0 and away <= radius * radius and abs(o[2]) <= half):
                continue
            under = b * b - a * F(away - radius * radius)
            t = (-b - F(sign) * np.sqrt(np.maximum(under, 0))) / a
            z = F(o[2]) + t * d[2]
            self._keep(window, t, (under > 0) & (np.abs(z) <= half) & (t > NEAR_M), face + number)
        if abs(o[2]) > half:
            t = F(math.copysign(half, o[2]) - o[2]) / d[2]
            x, y = F(o[0]) + t * d[0], F(o[1]) + t * d[1]
            out = x * x + y * y
            on = (out <= shape.wide**2) & (out >= shape.bore**2) & (t > NEAR_M)
            self._keep(window, t, on, face + END)


_FACE = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


# ── shadows, and what is close ───────────────────────────────────────────────────────────────


def _own(shape: Shape, points: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Points in the shape's own axes."""
    m, at = shape.turn.T.astype(F), shape.at.astype(F)
    x, y, z = points[0] - at[0], points[1] - at[1], points[2] - at[2]
    return [m[i, 0] * x + m[i, 1] * y + m[i, 2] * z for i in range(3)]


def _through(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """How much of a stretch of a shadow's ray lies ahead of where it starts."""
    return np.maximum(high - np.maximum(low, F(SELF_M)), 0)


def _slab(p: np.ndarray, d: float, half: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(d) < 1e-6:
        inside = np.abs(p) <= half
        return np.where(inside, F(-1e6), F(1e6)), np.where(inside, F(1e6), F(-1e6))
    a, b = (F(-half) - p) / F(d), (F(half) - p) / F(d)
    return np.minimum(a, b), np.maximum(a, b)


def _shaded(shape: Shape, own: list[np.ndarray]) -> np.ndarray:
    """Whether the shape stands between each point and the light."""
    d = shape.turn.T @ LIGHT
    if shape.kind == "ball":
        b = own[0] * F(d[0]) + own[1] * F(d[1]) + own[2] * F(d[2])
        c = own[0] * own[0] + own[1] * own[1] + own[2] * own[2] - F(shape.size[0] ** 2)
        root = np.sqrt(np.maximum(b * b - c, 0))
        return (b * b > c) & (_through(-b - root, -b + root) > 0)
    half = shape.half()
    low, high = _slab(own[2], d[2], half[2])
    if shape.kind == "box":
        for i in range(2):
            a, b = _slab(own[i], d[i], half[i])
            low, high = np.maximum(low, a), np.minimum(high, b)
        return _through(low, high) > 0

    def bored(radius: float) -> np.ndarray:
        a = float(d[0] ** 2 + d[1] ** 2)
        c = own[0] * own[0] + own[1] * own[1] - F(radius * radius)
        if a < 1e-10:
            return np.where(c <= 0, _through(low, high), F(0))
        b = own[0] * F(d[0]) + own[1] * F(d[1])
        under = b * b - F(a) * c
        root = np.sqrt(np.maximum(under, 0))
        inside = _through(np.maximum(low, (-b - root) / F(a)), np.minimum(high, (root - b) / F(a)))
        return np.where(under > 0, inside, F(0))

    if shape.kind == "cylinder":
        return bored(shape.wide) > 0
    return bored(shape.wide) - bored(shape.bore) > SELF_M


def _nearness(shape: Shape, own: list[np.ndarray]) -> np.ndarray:
    """What is left of the light from everywhere at each point, for the shape being close to it."""
    if shape.kind == "ball":
        r = np.sqrt(own[0] ** 2 + own[1] ** 2 + own[2] ** 2)
        gap = np.maximum(r - F(shape.size[0]), 0)
    elif shape.kind == "box":
        half = shape.half()
        x, y, z = (np.maximum(np.abs(own[i]) - F(half[i]), 0) for i in range(3))
        gap = np.sqrt(x * x + y * y + z * z)
    else:
        r = np.sqrt(own[0] ** 2 + own[1] ** 2)
        x = np.maximum(np.maximum(r - F(shape.wide), F(shape.bore) - r), 0)
        z = np.maximum(np.abs(own[2]) - F(shape.size[-1]), 0)
        gap = np.sqrt(x * x + z * z)
    return 1 - F(CLOSE_DARK) * np.exp(gap * F(-1 / CLOSE_M))


@dataclass(frozen=True)
class _Face:
    """A flat face the light falls on: its number in the canvas, a point of it, and as columns two
    directions along it and the way it looks."""

    number: int
    on: np.ndarray
    turn: np.ndarray


def _dropped(points: np.ndarray, face: _Face, gap: float = -math.inf) -> np.ndarray | None:
    """Where the shadow of a convex shape falls on the plane of a face, as an outline: `points` are
    the shape's own, and only what of it stands more than `gap` before the plane throws one."""
    own, light = (points - face.on) @ face.turn, LIGHT @ face.turn
    before = own[:, 2] > gap
    front = own[before]
    if not len(front):
        return None
    if len(front) < len(own):
        front = np.vstack((front, _cut(front, own[~before], gap)))
    flat = outline_of(front[:, :2] - light[:2] * (front[:, 2:] / light[2]))
    return face.on + flat @ face.turn[:, :2].T


def _cut(front: np.ndarray, back: np.ndarray, at: float) -> np.ndarray:
    """Where the lines from every point of `front` to every one of `back` cross the plane between
    them, whose third coordinate is `at`."""
    share = (front[:, None, 2] - at) / (front[:, None, 2] - back[None, :, 2])
    met = front[:, None, :] + share[..., None] * (back[None, :, :] - front[:, None, :])
    return met.reshape(-1, 3)


# ── a picture ────────────────────────────────────────────────────────────────────────────────


def _grain(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The table's boards and their grain, as a brightness around 1."""
    across = y * F(1 / 0.137)
    board = np.floor(across)
    lane = across - board
    wave = np.sin(x * F(6.1) + board * F(2.3)) * F(0.9) + np.sin(x * F(17.0) - board) * F(0.35)
    fine = np.sin(lane * F(46.0) + wave) * F(0.028) + np.sin(lane * F(131.0) + wave * 2) * F(0.018)
    seam = np.where(np.abs(lane - F(0.5)) > F(0.486), F(0.84), F(1))
    return seam + fine + np.sin(board * F(12.9898)) * F(0.045)


def picture(
    shapes: Sequence[Shape], pose: np.ndarray, k: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """The picture a camera at `pose` takes of `shapes`, 62 at most: colour, `(height, width, 3)`
    uint8, and depth along the camera's axis, `(height, width)` float32, inf where nothing is."""
    lens = _Lens(pose, k, width, height)
    canvas = _Canvas(lens)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for number, shape in enumerate(shapes, 1):
            canvas.draw(number, shape)
        bright = _lit(shapes, canvas)
    _outline(bright, canvas.whose)
    colours = np.zeros((4 * len(shapes) + 4, 3), F)
    colours[:4] = SKY
    for number, shape in enumerate(shapes, 1):
        colours[4 * number : 4 * number + 4] = shape.colour
    rgb = np.empty((height, width, 3), np.uint8)
    for c in range(3):
        value = (colours[:, c] * F(255))[canvas.whose]
        np.multiply(value, bright, out=value)
        rgb[..., c] = np.minimum(value, F(255)).astype(np.uint8)
    return rgb, canvas.depth


SKY = (0.84, 0.87, 0.90)
"""What is seen where nothing is."""


def _lit(shapes: Sequence[Shape], canvas: _Canvas) -> np.ndarray:
    """How bright each pixel's surface is."""
    lens, whose = canvas.lens, canvas.whose
    soft_of, direct_of = np.ones(4 * len(shapes) + 4, F), np.zeros(4 * len(shapes) + 4, F)
    """What of a face's light stays in a shadow, and what of it a shadow takes."""
    for number, shape in enumerate(shapes, 1):
        seen_from = np.sign(shape.turn.T @ (lens.at - shape.at))
        for axis in range(3):
            face = shape.turn[:, axis] * seen_from[axis]
            soft_of[4 * number + axis] = AMBIENT + FILLED * max(0.0, float(face @ FILL))
            direct_of[4 * number + axis] = KEY * max(0.0, float(face @ LIGHT))
    soft, direct = soft_of[whose], direct_of[whose]
    for number, shape in enumerate(shapes, 1):
        if shape.role == "table":
            _light_table(shapes, number, canvas, soft, direct)
        elif shape.role == "thing" or shape.kind != "box":
            _light_thing(shapes, number, canvas, soft, direct)
    return soft + direct


def _light_table(
    shapes: Sequence[Shape], number: int, canvas: _Canvas, soft: np.ndarray, direct: np.ndarray
) -> None:
    """The table's top: the shadows on it, what is close to it, and its grain."""
    lens, top = canvas.lens, 4 * number + 2
    level = _Face(top, np.zeros(3), np.eye(3))
    for shape in shapes:
        if shape.role in ("table", "floor") or float(shape.around()[:, 2].max()) <= 0:
            continue
        _shade(shape, level, canvas, direct, -SELF_M)
        near = shape.around(3 * CLOSE_M)
        if float(near[:, 2].min()) < 0:
            under = lens.window(near * (1.0, 1.0, 0.0))
            if under is None:
                continue
            rows, cols = np.nonzero(canvas.whose[under] == top)
            rows, cols = rows + under[0].start, cols + under[1].start
            own = _own(shape, lens.points(rows, cols, canvas.depth[rows, cols]))
            soft[rows, cols] *= _nearness(shape, own)
    whole = lens.window(shapes[number - 1].around())
    if whole is None:
        return
    x, y, z = lens.rays(whole, np.eye(3))
    t = F(-lens.at[2]) / z
    grain = _grain(x * t + F(lens.at[0]), y * t + F(lens.at[1]))
    on = canvas.whose[whole] == top
    np.multiply(soft[whole], grain, out=soft[whole], where=on)
    np.multiply(direct[whole], grain, out=direct[whole], where=on)


def _shade(shape: Shape, face: _Face, canvas: _Canvas, direct: np.ndarray, gap: float) -> None:
    """Take the light from where a shape's shadow falls on a face (`gap` as in `_dropped`)."""
    lens, outline = canvas.lens, _dropped(shape.rim(), face, gap)
    spot = None if outline is None else lens.filled(lens.seen(outline))
    if spot is None:
        return
    window, dark = spot
    if shape.bore:
        dark &= ~_through_the_hole(shape, lens, window, face)
    np.copyto(direct[window], F(0), where=dark & (canvas.whose[window] == face.number))


def _through_the_hole(ring: Shape, lens: _Lens, window: Window, face: _Face) -> np.ndarray:
    """Where on a face, in a window, the light comes in at one end of a hole and out at the
    other."""
    lit = np.ones((window[0].stop - window[0].start, window[1].stop - window[1].start), bool)
    for end in ring.ends(ring.bore):
        outline = _dropped(end, face)
        spot = None if outline is None else lens.filled(lens.seen(outline))
        if spot is None:
            return np.zeros_like(lit)
        (rows, cols), inside = spot
        here = np.zeros((lens.height, lens.width), bool)
        here[rows, cols] = inside
        lit &= here[window]
    return lit


def _light_thing(
    shapes: Sequence[Shape], number: int, canvas: _Canvas, soft: np.ndarray, direct: np.ndarray
) -> None:
    """A thing's own faces: the light on its round ones, the shadows of the others, and the other
    things close to it. The hand takes no shadow, and darkens what it holds by its shadow alone."""
    lens, shape = canvas.lens, shapes[number - 1]
    window = lens.window(shape.around())
    if window is None:
        return
    whose = canvas.whose[window]
    rows, cols = np.nonzero((whose >= 4 * number) & (whose < 4 * number + 4))
    if not len(rows):
        return
    rows, cols = rows + window[0].start, cols + window[1].start
    points = lens.points(rows, cols, canvas.depth[rows, cols])
    base, key = soft[rows, cols], direct[rows, cols]
    if shape.kind != "box":
        own, faces = _own(shape, points), canvas.whose[rows, cols] - 4 * number
        level = own[:2] if shape.kind != "ball" else own
        out = np.where(faces == INSIDE, F(-1), F(1)) / np.sqrt(sum(p * p for p in level))
        walls = faces != END
        for light, of, at_least, share in ((FILL, base, AMBIENT, FILLED), (LIGHT, key, 0.0, KEY)):
            way = shape.turn.T @ light
            shine = sum(p * F(way[i]) for i, p in enumerate(level)) * out
            np.copyto(of, F(at_least) + F(share) * np.maximum(shine, 0), where=walls)
    if shape.role == "thing":
        flat = _lit_faces(shape, number, lens.at) if shape.kind == "box" else []
        reach = float(np.linalg.norm(shape.half()))
        for other in shapes:
            if other is shape or other.role in ("table", "floor"):
                continue
            away = other.at - shape.at
            both = reach + float(np.linalg.norm(other.half()))
            along = float(away @ LIGHT)
            theirs = None
            if along > -both and float(away @ away) - along * along < both * both:
                for face in flat:
                    _shade(other, face, canvas, direct, SELF_M * float(LIGHT @ face.turn[:, 2]))
                if shape.kind != "box":
                    theirs = _own(other, points)
                    np.copyto(key, F(0), where=_shaded(other, theirs))
            if other.role == "thing" and float(np.linalg.norm(away)) < both + 3 * CLOSE_M:
                base *= _nearness(other, theirs or _own(other, points))
    soft[rows, cols] = base
    if shape.kind != "box":
        direct[rows, cols] = key


def _lit_faces(box: Shape, number: int, eye: np.ndarray) -> list[_Face]:
    """The faces of a box that a camera at `eye` sees and the light falls on."""
    out = []
    for i, side in enumerate(np.sign((eye - box.at) @ box.turn)):
        way = side * box.turn[:, i]
        if way @ LIGHT > 1e-6:
            turn = np.column_stack((box.turn[:, (i + 1) % 3], box.turn[:, (i + 2) % 3], way))
            out.append(_Face(4 * number + i, box.at + way * box.size[i], turn))
    return out


def _outline(bright: np.ndarray, whose: np.ndarray) -> None:
    """Darken the last pixel before another face, so that an edge between two faces of one colour
    is seen."""
    line = np.zeros(bright.shape, bool)
    line[:, :-1] = whose[:, 1:] != whose[:, :-1]
    line[:-1, :] |= whose[1:, :] != whose[:-1, :]
    np.multiply(bright, F(LINE), out=bright, where=line)


__all__ = ["LIGHT", "Shape", "picture"]
