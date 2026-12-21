"""The small world's pictures: colour and depth from one ray caster, numpy alone.

A picture is one ray for each pixel through its middle, the convention of `geometry.point_at`, met
with every shape by the shape's own formula, so the depth is exact and not a mesh's. Each shape is
tried only inside the rectangle of the picture it can appear in, which is what makes a 1280 by 720
picture a matter of tenths of a second with no graphics card.

The colours are plain and the light is simple, and three things are there because a pilot has to
judge height and motion from the picture alone: every shape casts a shadow from one light high above
the far side of the table, what comes close to a surface darkens it, and the table has a grain. It
looks like a drawing of a table and not like a photograph of one. A simulator's pictures are
harder to read than these.

Standard library and numpy, Python 3.11 on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

F = np.float32
NEAR_M = 0.01
"""Nothing nearer to the lens than this is seen."""
LIGHT = np.array([0.34, -0.26, 1.0]) / np.linalg.norm([0.34, -0.26, 1.0])
"""Towards the light. It stands beyond the table and to the right, so a shadow falls towards the
camera at the left shoulder, where it can be seen beside what casts it."""
AMBIENT, KEY = 0.52, 0.56
"""The light that comes from everywhere, and what the one light adds to a face square to it."""
CLOSE_M, CLOSE_DARK = 0.014, 0.5
"""How far from a surface another one begins to darken it, and by how much where they touch."""
LINE = 0.66
"""How bright a pixel on the edge between two faces is, against its face."""
SELF_M = 1.5e-3
"""How far a shadow's ray starts from the surface, so that a surface does not shade itself."""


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
    grain: bool = False
    """Whether it is the table, which has a grain."""

    def half(self) -> np.ndarray:
        """Half the lengths of the box around it, along its own axes."""
        if self.kind == "box":
            return np.array(self.size)
        if self.kind == "cylinder":
            return np.array([self.size[0], self.size[0], self.size[1]])
        if self.kind == "ring":
            return np.array([self.size[1], self.size[1], self.size[2]])
        return np.array([self.size[0]] * 3)

    def around(self, more: float = 0.0) -> np.ndarray:
        """The corners of the box around it, `more` metres further out."""
        return self.at + (_SIGNS * (self.half() + more)) @ self.turn.T


_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)

Window = tuple[slice, slice]
"""The rows and columns of a picture something can appear in."""


class _Lens:
    """One camera at one moment: its rays, and where in its picture a solid can be."""

    def __init__(self, pose: np.ndarray, k: np.ndarray, width: int, height: int) -> None:
        self.turn = np.asarray(pose[:3, :3], dtype=np.float64)
        self.at = np.asarray(pose[:3, 3], dtype=np.float64)
        self.k = np.asarray(k, dtype=np.float64)
        self.width, self.height = width, height
        self.x = ((np.arange(width) + 0.5 - self.k[0, 2]) / self.k[0, 0]).astype(F)
        self.y = ((np.arange(height) + 0.5 - self.k[1, 2]) / self.k[1, 1]).astype(F)

    def window(self, points: np.ndarray) -> Window | None:
        """The rectangle of the picture the convex hull of `points` falls in, or None."""
        p = (points - self.at) @ self.turn
        ahead = p[:, 2] > NEAR_M
        if not ahead.any():
            return None
        front = p[ahead]
        if not ahead.all():
            back = p[~ahead]
            share = (front[:, None, 2] - NEAR_M) / (front[:, None, 2] - back[None, :, 2])
            cut = front[:, None, :] + share[..., None] * (back[None, :, :] - front[:, None, :])
            front = np.vstack((front, cut.reshape(-1, 3)))
        u = self.k[0, 0] * front[:, 0] / front[:, 2] + self.k[0, 2]
        v = self.k[1, 1] * front[:, 1] / front[:, 2] + self.k[1, 2]
        left, right = max(0.0, u.min() - 1), min(float(self.width), u.max() + 2)
        top, bottom = max(0.0, v.min() - 1), min(float(self.height), v.max() + 2)
        if left >= right or top >= bottom:
            return None
        return slice(int(top), int(np.ceil(bottom))), slice(int(left), int(np.ceil(right)))

    def rays(self, window: Window, turn: np.ndarray) -> list[np.ndarray]:
        """The rays of a window in a shape's own axes, one array for each of the three."""
        rows, cols = window
        m = (turn.T @ self.turn).astype(F)
        x, y = self.x[cols][None, :], self.y[rows][:, None]
        return [m[i, 0] * x + (m[i, 1] * y + m[i, 2]) for i in range(3)]

    def points(self, depth: np.ndarray) -> list[np.ndarray]:
        """The surface under every pixel, in the robot's frame, one array for each axis."""
        m = self.turn.astype(F)
        x, y = self.x[None, :], self.y[:, None]
        at = self.at.astype(F)
        return [(m[i, 0] * x + (m[i, 1] * y + m[i, 2])) * depth + at[i] for i in range(3)]


# ── what a ray meets first ───────────────────────────────────────────────────────────────────


def _met(shape: Shape, lens: _Lens, window: Window) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each ray of a window: its depth where it meets the shape (inf where it does not), how
    squarely the light falls there, and which face it is."""
    o = shape.turn.T @ (lens.at - shape.at)
    d = lens.rays(window, shape.turn)
    light = shape.turn.T @ LIGHT
    if shape.kind == "box":
        return _met_box(o, d, shape.half(), light)
    if shape.kind == "ball":
        return _met_ball(o, d, shape.size[0], light)
    return _met_round(o, d, shape, light)


def _met_box(
    o: np.ndarray, d: list[np.ndarray], half: np.ndarray, light: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    enter = leave = lit = face = None
    for i in range(3):
        inverse = 1.0 / d[i]
        a = F(-half[i] - o[i]) * inverse
        b = F(half[i] - o[i]) * inverse
        low, high = np.minimum(a, b), np.maximum(a, b)
        shine = F(max(0.0, light[i] if o[i] > 0 else -light[i]))
        if enter is None:
            enter, leave = low, high
            lit, face = np.full(low.shape, shine, F), np.zeros(low.shape, np.uint8)
            continue
        later = low > enter
        np.copyto(enter, low, where=later)
        np.copyto(lit, shine, where=later)
        np.copyto(face, np.uint8(i), where=later)
        np.minimum(leave, high, out=leave)
    assert enter is not None and lit is not None and face is not None
    hit = (enter <= leave) & (enter > NEAR_M)
    return np.where(hit, enter, F(np.inf)), lit, face


def _met_ball(
    o: np.ndarray, d: list[np.ndarray], radius: float, light: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    b = F(o[0]) * d[0] + F(o[1]) * d[1] + F(o[2]) * d[2]
    under = b * b - a * F(o @ o - radius * radius)
    t = (-b - np.sqrt(np.maximum(under, 0))) / a
    hit = (under > 0) & (t > NEAR_M)
    lit = sum(F(light[i] / radius) * (F(o[i]) + t * d[i]) for i in range(3))
    return np.where(hit, t, F(np.inf)), np.maximum(lit, 0), np.zeros(t.shape, np.uint8)


def _met_round(
    o: np.ndarray, d: list[np.ndarray], shape: Shape, light: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A cylinder, or a ring, which is one with a round hole through it."""
    outer = shape.size[0] if shape.kind == "cylinder" else shape.size[1]
    inner = 0.0 if shape.kind == "cylinder" else shape.size[0]
    half = shape.size[-1]
    a = d[0] * d[0] + d[1] * d[1]
    b = F(o[0]) * d[0] + F(o[1]) * d[1]
    away = o[0] ** 2 + o[1] ** 2
    nearest = np.full(a.shape, F(np.inf), F)
    lit, face = np.zeros(a.shape, F), np.zeros(a.shape, np.uint8)

    def wall(radius: float, sign: float, number: int) -> None:
        under = b * b - a * F(away - radius * radius)
        t = (-b - F(sign) * np.sqrt(np.maximum(under, 0))) / a
        z = F(o[2]) + t * d[2]
        ok = (under > 0) & (np.abs(z) <= half) & (t > NEAR_M) & (t < nearest)
        x, y = F(o[0]) + t * d[0], F(o[1]) + t * d[1]
        shine = np.maximum(F(sign * light[0] / radius) * x + F(sign * light[1] / radius) * y, 0)
        np.copyto(nearest, t, where=ok)
        np.copyto(lit, shine, where=ok)
        np.copyto(face, np.uint8(number), where=ok)

    if away > outer * outer or abs(o[2]) > half:
        wall(outer, 1.0, 0)
    if inner > 0:
        wall(inner, -1.0, 1)
    if abs(o[2]) > half:
        up = 1.0 if o[2] > 0 else -1.0
        t = F(up * half - o[2]) / d[2]
        x, y = F(o[0]) + t * d[0], F(o[1]) + t * d[1]
        out2 = x * x + y * y
        ok = (out2 <= outer * outer) & (out2 >= inner * inner) & (t > NEAR_M) & (t < nearest)
        np.copyto(nearest, t, where=ok)
        np.copyto(lit, F(max(0.0, up * light[2])), where=ok)
        np.copyto(face, np.uint8(2), where=ok)
    return nearest, lit, face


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
        b = sum(own[i] * F(d[i]) for i in range(3))
        c = sum(own[i] * own[i] for i in range(3)) - F(shape.size[0] ** 2)
        root = np.sqrt(np.maximum(b * b - c, 0))
        return (b * b > c) & (_through(-b - root, -b + root) > 0)
    low, high = _slab(own[2], d[2], shape.half()[2])
    if shape.kind == "box":
        for i in range(2):
            a, b = _slab(own[i], d[i], shape.half()[i])
            np.maximum(low, a, out=low)
            np.minimum(high, b, out=high)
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
        return bored(shape.size[0]) > 0
    return bored(shape.size[1]) - bored(shape.size[0]) > SELF_M


def _nearness(shape: Shape, own: list[np.ndarray]) -> np.ndarray:
    """How much the shape darkens each point by being close to it, 0 to `CLOSE_DARK`."""
    if shape.kind == "ball":
        r = np.sqrt(own[0] ** 2 + own[1] ** 2 + own[2] ** 2)
        gap = np.maximum(r - F(shape.size[0]), 0)
    elif shape.kind == "box":
        half = shape.half()
        x, y, z = (np.maximum(np.abs(own[i]) - F(half[i]), 0) for i in range(3))
        gap = np.sqrt(x * x + y * y + z * z)
    else:
        r = np.sqrt(own[0] ** 2 + own[1] ** 2)
        outer = shape.size[0] if shape.kind == "cylinder" else shape.size[1]
        inner = 0.0 if shape.kind == "cylinder" else shape.size[0]
        x = np.maximum(np.maximum(r - F(outer), F(inner) - r), 0)
        z = np.maximum(np.abs(own[2]) - F(shape.size[-1]), 0)
        gap = np.sqrt(x * x + z * z)
    return F(CLOSE_DARK) * np.exp(-gap / F(CLOSE_M))


# ── a picture ────────────────────────────────────────────────────────────────────────────────


def _grain(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The table's boards and their grain, as a brightness around 1."""
    across = y / F(0.137)
    board = np.floor(across)
    lane = across - board
    shade = np.sin(board * F(12.9898)) * F(0.045)
    wave = np.sin(x * F(6.1) + board * F(2.3)) * F(0.9) + np.sin(x * F(17.0) - board) * F(0.35)
    fine = np.sin(lane * F(46.0) + wave) * F(0.028) + np.sin(lane * F(131.0) + wave * 2) * F(0.018)
    seam = np.where((lane < 0.014) | (lane > 0.986), F(-0.16), F(0))
    return F(1) + shade + fine + seam


def picture(
    shapes: Sequence[Shape], pose: np.ndarray, k: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """The picture a camera at `pose` takes of `shapes`: colour, `(height, width, 3)` uint8, and
    depth along the camera's axis, `(height, width)` float32, inf where nothing is."""
    lens = _Lens(pose, k, width, height)
    depth = np.full((height, width), np.inf, F)
    lit = np.zeros((height, width), F)
    owner = np.zeros((height, width), np.uint8)
    faces = np.zeros((height, width), np.uint8)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for number, shape in enumerate(shapes, 1):
            window = lens.window(shape.around())
            if window is None:
                continue
            t, shine, face = _met(shape, lens, window)
            nearer = t < depth[window]
            np.copyto(depth[window], t, where=nearer)
            np.copyto(lit[window], shine, where=nearer)
            np.copyto(owner[window], np.uint8(number), where=nearer)
            np.copyto(faces[window], face, where=nearer)
        seen = owner > 0
        points = lens.points(np.where(seen, depth, F(0)))
        bright = _lighting(shapes, lens, points, lit, owner)
        for number, shape in enumerate(shapes, 1):
            if shape.grain:
                np.copyto(
                    bright,
                    bright * _grain(points[0], points[1]),
                    where=(owner == number) & (faces == 2),
                )
    _outline(bright, owner, faces)
    colours = np.array([(0.0, 0.0, 0.0), *(s.colour for s in shapes)], F)
    rgb = np.empty((height, width, 3), np.uint8)
    sky = np.linspace(0.93, 0.74, height, dtype=F)[:, None]
    for c in range(3):
        value = np.where(seen, colours[:, c][owner] * bright, sky * F((0.96, 0.98, 1.0)[c]))
        rgb[..., c] = (np.clip(value, 0, 1) * F(255) + F(0.5)).astype(np.uint8)
    return rgb, depth


def _lighting(
    shapes: Sequence[Shape],
    lens: _Lens,
    points: list[np.ndarray],
    lit: np.ndarray,
    owner: np.ndarray,
) -> np.ndarray:
    """How bright each pixel's surface is: the light from everywhere, dimmed by what is close,
    and the one light where nothing stands in its way."""
    everywhere = np.full(lit.shape, F(AMBIENT), F)
    direct = lit * F(KEY)
    for number, shape in enumerate(shapes, 1):
        if shape.grain:
            continue
        hull = shape.around()
        lowest = float(hull[:, 2].min())
        if lowest > 0:
            fall = hull - np.outer(hull[:, 2] / LIGHT[2], LIGHT)
            window = lens.window(np.vstack((hull, fall)))
        else:
            window = lens.window(hull)
        if window is not None:
            own = _own(shape, [p[window] for p in points])
            others = owner[window] != number if shape.kind != "ring" else owner[window] > 0
            np.copyto(direct[window], F(0), where=others & _shaded(shape, own))
        window = lens.window(shape.around(3 * CLOSE_M))
        if window is not None:
            own = _own(shape, [p[window] for p in points])
            others = owner[window] != number
            np.multiply(
                everywhere[window],
                1 - _nearness(shape, own),
                out=everywhere[window],
                where=others,
            )
    return everywhere + direct


def _outline(bright: np.ndarray, owner: np.ndarray, faces: np.ndarray) -> None:
    """Darken the last pixel before another face, so that an edge between two faces of one colour
    is seen."""
    whose = owner.astype(np.uint16) * np.uint16(4) + faces
    line = np.zeros(bright.shape, bool)
    line[:, :-1] |= whose[:, 1:] != whose[:, :-1]
    line[:-1, :] |= whose[1:, :] != whose[:-1, :]
    np.multiply(bright, F(LINE), out=bright, where=line)


__all__ = ["LIGHT", "Shape", "picture"]
