"""The open end of something hollow that lies on its side, out of depth alone.

A hand from above would close on a round there, and its pads slide off. What it holds such a thing
by is the upper wall at its open end, with one finger in the opening. That wall ends in the air:
what is seen next to its edge lies far behind it. And the end is open if a camera looks in there,
past the edge and under it, at what is further in."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from roboglot_robolab.movements.measure import Part

AWAY_M, UNDER_M = 0.015, 0.025
"""An edge is where what is next to it is so much farther from the camera, or not seen, and no
farther under the top of the thing than this."""
UP, FACES = 0.5, 0.35
"""The wall there looks up, and towards the camera: the outline of a round is not where it ends."""
RIM_M, LIP_M, HANDLE_M = 0.007, 0.003, 0.045
"""But a rim may be rolled, and a handle may be the top of it. So where no camera sees a plain one
open, so much is let pass as that stands beyond the fold where the wall ends by the looks, and as
falls away before it ends, and the edge may be so far under the top. Of 30 hollow things that lay
on our practice engine the open end was found in 18 before that and in 25 with it: of the 10 among
them with a rolled rim in 1 and in 6."""
STRAIGHT_M, LEAST_M, GAP_M = 0.0015, 0.022, 0.006
"""From above that edge is so straight, over the width of a finger or more, with no wider gap."""
LEAN = 0.36
"""A closed end may lean in under its edge by up to 20 degrees. A camera that is farther in front of
it than that sees its face, or, where it sees the wall end in the air instead, that it is open. If
it sees no wall end so, what it sees in there has to be farther in than such a face."""
IN_M, DEEP_M, PAST_M, SOME = 0.02, 0.015, 0.005, 8
"""What a camera sees in there is so far in from the edge and so far under it, as is where it looks
in, at so many pixels. One closed end was hollow for 1 cm."""
FACE_M, FACE_DEEP_M = 0.015, (0.035, 0.07)
"""A closed end shows its face: so near to where the thing ends, and so far under its top."""
ROUND_M = (0.02, 0.15)
"""The edge of a round is an arc of a circle of such a radius, and its middle is under the top of
that, no farther than so beside what is seen of it."""
BENDS = 2.0
"""And it bends: a straight line goes past its points at so many times the distance that the circle
does, or farther. At four that lay it was 6 to 20 times, at the edges of a box that stood 0.2 to
1.3 times."""
HOLD_M, HIGH_M, STEP_M = 0.022, 0.012, 0.006
"""So far in from the edge the pads take the wall, no more than so far under or over that. It goes
on where it is no higher or lower than this from one quarter of a finger's width to the next."""
FEW, LINES, MID = 32, 4, 0.6
"""A line is looked for between so many of the points, and so many lines. What a camera sees in
there it sees past this share of the edge, round its middle: beside that lie the outer sides."""


@dataclass
class End:
    """An open end of something that lies."""

    out: np.ndarray
    """The level way out of it."""
    wall: np.ndarray
    """Where the pads take its upper wall: on the outer side of that."""
    foot: np.ndarray
    """The middle of the thing's other end, from above."""
    near: np.ndarray
    """The points of the wall round there."""
    seen: bool = True
    """Whether a camera looks in there. Else it is the one end of a round of which nobody sees
    whether it is open."""
    across: float = 0.0
    """How wide the circle is that goes through its edge, metres, and 0 where none does."""


def open_end(
    parts: Mapping[str, Part], masks: Mapping[str, np.ndarray], points: np.ndarray
) -> End | None:
    """The open end of a thing by its points, and by the pictures that show it: by the edge of a
    plain wall, and where no camera sees one open, by that of a rim with a lip."""
    plain = _open_end(parts, masks, points, 0.0)
    if plain is not None and plain.seen:
        return plain
    rim = _open_end(parts, masks, points, LIP_M)
    return rim if plain is None or (rim is not None and rim.seen) else plain


def _open_end(
    parts: Mapping[str, Part], masks: Mapping[str, np.ndarray], points: np.ndarray, lip: float
) -> End | None:
    every = np.concatenate([part.at[part.seen] for part in parts.values()]).astype(float)
    shown = [(part, masks[name]) for name, part in parts.items() if masks[name].any()]
    least = float(points[:, 2].max()) - (HANDLE_M if lip else UNDER_M)
    some = [_edge(part, mask, least, lip) for part, mask in shown]
    edge, whose = np.concatenate(some), np.repeat(range(len(some)), [len(one) for one in some])
    off = STRAIGHT_M + max(part.pitch for part, _ in shown) / 2
    best, most = None, SOME - 1
    maybe: list[End] = []
    for _ in range(LINES):
        if (on := _line(edge[:, :2], off)) is None:
            break
        line, edge, its, whose = edge[on], edge[~on], whose[on], whose[~on]
        middle = line[:, :2].mean(axis=0)
        way = np.linalg.svd(line[:, :2] - middle, full_matrices=False)[2][1]
        near = np.linalg.norm(points[:, :2] - middle, axis=1) < 2 * LEAST_M
        if float((points[near, :2].mean(axis=0) - middle) @ way) > 0:
            way = -way
        side = np.array([-way[1], way[0]])
        across = line[:, :2] @ side
        top, high, radius = _top(across, line[:, 2])
        at = np.array([*(way * (middle @ way) + side * top), high])
        half = float(np.ptp(across)) / 2
        # at the corners of a closed end the wall ends in the air too, where its sides fall away
        its = its[np.abs(across - top) < MID * half]
        ends = np.bincount(its, minlength=len(shown)).tolist()
        looks = [(part, n) for (part, _), n in zip(shown, ends, strict=True) if n >= SOME / 2]
        if lip:  # another camera may see in there and too little of the rim, and of it none a wall
            looks = [(part, 0) for part, _ in shown]
        pixels = sum(_looks_in(part, at, way, half, n) for part, n in looks)
        if pixels < SOME and not radius:
            continue
        end = _taken_by(every, points, at, way, half)
        if pixels > most:
            best, most = end, pixels
        elif pixels < SOME and end is not None and _faced(points, end.foot, at[2], way):
            maybe.append(replace(end, seen=False, across=2 * radius))
    if most < SOME and maybe and all(float(end.out @ maybe[0].out) > 0 for end in maybe):
        return maybe[0]  # none is seen to be open, and the end across from this one is closed
    return best


def _edge(part: Part, mask: np.ndarray, least: float, lip: float = 0.0) -> np.ndarray:
    """The points of a thing where its upper side ends in the air, or a `lip` of its rim beyond
    that."""
    looks, faces = _normals(part)
    its = _grown(part, mask, RIM_M) if lip else mask
    with np.errstate(invalid="ignore"):
        good = its & (looks > UP) & (faces > FACES) & (part.at[..., 2] > least)
    good, out = _grown(part, good, lip), []
    for axis, joined in ((1, part.on), (0, part.below)):
        ends, goes, far, at = (np.moveaxis(x, axis, 0) for x in (good, joined, part.far, part.at))
        for one, other in ((np.s_[:-1], np.s_[1:]), (np.s_[1:], np.s_[:-1])):
            with np.errstate(invalid="ignore"):
                last = ends[one] & ~goes[:-1] & (far[other] > far[one] + AWAY_M)
            out.append(at[one][last])
    return np.concatenate(out).astype(float)


def _grown(part: Part, some: np.ndarray, by: float) -> np.ndarray:
    """These pixels, with what goes on from them for so many metres without a step."""
    out = some.copy()
    for _ in range(math.ceil(by / part.pitch)):
        for axis, joined in ((1, part.on), (0, part.below)):
            its, goes = np.moveaxis(out, axis, 0), np.moveaxis(joined, axis, 0)
            more = its[:-1] & goes[:-1], its[1:] & goes[:-1]
            its[1:] |= more[0]
            its[:-1] |= more[1]
    return out


def _normals(part: Part, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """How far up the surface looks at each pixel, and how far towards the camera, each as a cosine,
    by the pixels beside it on the sides to which it goes on."""
    ways = []
    for axis, joined in ((1, part.on), (0, part.below)):
        at, goes = np.moveaxis(part.at, axis, 0), np.moveaxis(joined, axis, 0)
        step, on = at[n:] - at[:-n], np.logical_and.reduce([goes[k : k - n] for k in range(n)])
        way = np.full(at.shape, np.nan, dtype=np.float32)
        way[n:][on] = step[on]
        way[:-n][on] = step[on]
        ways.append(np.moveaxis(way, 0, axis))
    normal, to = np.cross(ways[0], ways[1]), part.camera.pose[:3, 3] - part.at
    with np.errstate(invalid="ignore", divide="ignore"):
        faces = (normal * to).sum(axis=-1) / np.linalg.norm(to, axis=-1)
        size = np.linalg.norm(normal, axis=-1)
        return normal[..., 2] * np.sign(faces) / size, np.abs(faces) / size


def _line(at: np.ndarray, off: float) -> np.ndarray | None:
    """Which of these places, from above, lie on the longest straight line that they make."""
    few, best, most = at[:: len(at) // FEW + 1], None, LEAST_M
    for i, a in enumerate(few):
        for b in few[i + 1 :]:
            if (long := float(np.linalg.norm(b - a))) < LEAST_M / 2:
                continue
            way = (b - a) / long
            on = np.flatnonzero(np.abs((at - a) @ [-way[1], way[0]]) <= off)
            along = (at[on] - a) @ way
            if len(on) < SOME or np.ptp(along) <= most:
                continue
            order = np.argsort(along)
            gaps = np.flatnonzero(np.diff(along[order]) > GAP_M + 2 * off) + 1
            run = max(np.split(order, gaps), key=lambda one: float(np.ptp(along[one])))
            if len(run) >= SOME and (size := float(np.ptp(along[run]))) > most:
                best, most = on[run], size
    if best is None:
        return None
    out = np.zeros(len(at), dtype=bool)
    out[best] = True
    return out


def _looks_in(part: Part, at: np.ndarray, out: np.ndarray, half: float, ends: int) -> int:
    """At how many pixels a camera looks past an edge and under it at what is further in, if it sees
    a plain wall end in the air at so many."""
    side, eye = np.array([-out[1], out[0]]), part.camera.pose[:3, 3] - at
    ahead = float(eye[:2] @ out)
    before = ahead > LEAN * float(eye[2]) > 0
    if ahead <= 0 or (ends and before):
        return ends if ahead > 0 else 0
    off = part.at[part.seen] - at
    face = -LEAN * off[:, 2] if before else 0.0
    off = off[(-off[:, :2] @ out > np.maximum(IN_M, face)) & (off[:, 2] < -DEEP_M)]
    deep = -off[:, :2] @ out
    through = off + (deep / (deep + ahead))[:, None] * (eye - off)
    return int(((through[:, 2] < -PAST_M) & (np.abs(through[:, :2] @ side) < MID * half)).sum())


def _top(across: np.ndarray, high: np.ndarray) -> tuple[float, float, float]:
    """Where along an edge its top is and how high, by the circle that goes through it, and the
    radius of that: else its middle, and 0."""
    lie = np.column_stack((2 * across, 2 * high, np.ones(len(high))))
    (at, up, more), *_ = np.linalg.lstsq(lie, across**2 + high**2, rcond=None)
    radius = math.sqrt(max(float(more + at**2 + up**2), 0.0))
    least, most = float(across.min()) - LEAST_M / 2, float(across.max()) + LEAST_M / 2
    if ROUND_M[0] <= radius <= ROUND_M[1] and least <= at <= most and high.max() > up:
        off = np.hypot(across - at, high - up) - radius
        straight = high - np.polyval(np.polyfit(across, high, 1), across)
        if straight.std() > BENDS * off.std():
            return float(at), float(up) + radius, radius
    return float(across.min() + across.max()) / 2, float(high.max()), 0.0


def _faced(points: np.ndarray, foot: np.ndarray, top: float, out: np.ndarray) -> bool:
    """Whether the face of the end is seen that is the other one from an edge."""
    off = points[:, :2] - foot
    face = np.abs(off @ out) < FACE_M
    face &= np.abs(off @ [-out[1], out[0]]) < LEAST_M / 2
    under = top - points[:, 2]
    return int((face & (under > FACE_DEEP_M[0]) & (under < FACE_DEEP_M[1])).sum()) >= SOME


def _taken_by(
    every: np.ndarray, points: np.ndarray, at: np.ndarray, out: np.ndarray, half: float
) -> End | None:
    """The end with this edge, if there is a wall where the pads would take it: it may be cut off
    from the points of the thing where the pixel is inside of that."""

    def inward(some: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        off = (some - at)[:, :2]
        return -off @ out, np.abs(off @ [-out[1], out[0]])

    deep, aside = inward(every)
    lane, step = aside < LEAST_M / 4, LEAST_M / 4
    along, high = deep[lane], every[lane, 2]
    goes, far, level = 0, 0.0, float(at[2])
    while True:  # from the edge on, as far as the wall goes
        its = (along >= goes * step) & (along < (goes + 1) * step) & (np.abs(high - level) < STEP_M)
        if its.sum() < 2:
            break
        goes, far, level = goes + 1, float(along[its].max()), float(np.median(high[its]))
    if goes * step < HOLD_M + step:
        return None  # not as far as the pads: it is a handle
    pads = (np.abs(along - HOLD_M) < step) & (np.abs(high - at[2]) < HIGH_M)
    if not pads.any():
        return None  # it falls or rises too far on the way there
    place = np.array([*(at[:2] - HOLD_M * out), float(np.median(high[pads]))])
    its, by = inward(points)
    far = max(far, float(its[by < max(half, LEAST_M)].max(initial=0.0)))
    near = (aside < LEAST_M) & (deep < far) & (np.abs(every[:, 2] - at[2]) < 2 * HIGH_M)
    return End(out, place, at[:2] - far * out, every[near])
