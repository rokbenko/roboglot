"""Say how large the thing under one pixel is, where it is and which way it lies, out of the depth
of the last look. It moves nothing.

Geometry alone: depth and calibration, no colours, no names and no guess at what a thing is. From
the pixel the thing is grown to where the depth steps, to where two surfaces meet in a hollow
crease, and to the level surface that it stands on. A second camera adds the faces of the same
thing that it sees. What no camera sees is said to be unseen, with the most that it can be. Two
things that touch without a step or a crease are one here: the pilot has the picture's colours, and
this has not.

The numbers below are for depth without noise, as a simulator gives it."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import point_at
from roboglot_robolab.farend.wirecodec import Camera

SPANS_M, FINE = (0.1, 0.2, 0.4), 100
"""How far from the pixel's point, each way, a thing is looked for, farther when it goes on there;
and into how many pixels, at the most, each of these is cut."""
STEP_M = 0.0025
"""A thing ends at a jump in depth of more than this that the slopes on neither side explain."""
CREASES_M, CREASE_DEG = (0.006, 0.003), 35.0
"""And at a hollow crease: over so far to both sides the surface turns towards the camera by more.
The shorter one is for a thing so thin that the longer finds creases all over it."""
LEVEL_M, LEVEL_M2 = 0.0008, 0.0015
"""A level surface: this much of it, and no more than so far off one height."""
BESIDE_M = 0.03
"""How near a thing, seen from above, the level surface has to be that it stands on."""
PAD_M, OVER_M, ROOM_M = 0.011, 0.01, 0.1
"""A finger beside a thing: half its width, how much higher than the ground something has to be to
stand in its way, and how far beside the thing that is looked for."""
NEXT_M = 0.01
"""What is no farther off than this may touch it, or be a part of it."""
SEEN_M = 0.005
"""What is hidden beyond an edge for less than this is not worth a word."""
GROUND = -2


class Part:
    """One camera's picture round a point, thinned out, as points in the robot's frame, and cut into
    patches: surfaces that hang together without a step or a crease."""

    def __init__(self, camera: Camera, u: float, w: float, deep: float, span: float) -> None:
        k, (height, width) = camera.k, camera.depth.shape
        focal = float(k[0, 0])
        half, self.every = span * focal / deep, max(1, int(span / FINE * focal / deep))
        self.camera, self.pitch = camera, self.every * deep / focal
        self.rows = _grid(round(w), half, self.every, height)
        self.columns = _grid(round(u), half, self.every, width)
        self.empty = min(len(self.rows), len(self.columns)) < 3
        if self.empty:
            return
        depth = np.asarray(camera.depth[np.ix_(self.rows, self.columns)], dtype=np.float32)
        self.seen = np.isfinite(depth) & (depth > 0)
        depth = np.where(self.seen, depth, np.float32(1.0))
        self.near = np.where(self.seen, 1.0 / depth, np.float32(0.0))  # linear over a plane
        x = ((self.columns - k[0, 2] + 0.5) / k[0, 0]).astype(np.float32)
        y = ((self.rows - k[1, 2] + 0.5) / k[1, 1]).astype(np.float32)[:, None]
        rays = [row[0] * x + row[1] * y + row[2] for row in camera.pose[:3, :3].astype(np.float32)]
        origin = camera.pose[:3, 3].astype(np.float32)
        self.at = np.stack(
            [ray * depth + at for ray, at in zip(rays, origin, strict=True)], axis=-1
        )
        self.at[~self.seen] = np.nan
        ground = depth**2 * np.float32(self.every**2 / k[0, 0] / k[1, 1])
        self.area = np.where(self.seen, ground / np.maximum(np.abs(rays[2]), 0.05), 0.0)
        """How much of a level surface each pixel shows, m2."""
        self.on, self.below = self._goes_on(1), self._goes_on(0)

    def _goes_on(self, axis: int) -> np.ndarray:
        """Whether each pixel and the next along an axis are of one surface: from one side or the
        other the depth goes on as it went before."""
        near, seen = np.moveaxis(self.near, axis, 0), np.moveaxis(self.seen, axis, 0)
        slope = np.diff(near, axis=0)
        turn = np.abs(np.diff(slope, axis=0))
        none = np.full((1, *turn.shape[1:]), np.inf, dtype=np.float32)
        jump = np.minimum(np.vstack((none, turn)), np.vstack((turn, none)))
        jump = np.minimum(jump, np.abs(slope))
        both = seen[1:] & seen[:-1]
        out = np.zeros(near.shape, dtype=bool)
        size = jump / np.where(both, near[1:] * near[:-1], 1.0)
        out[:-1] = both & (size <= max(STEP_M, 1.5 * self.pitch))
        return np.moveaxis(out, 0, axis)

    def _creased(self, over: float) -> np.ndarray:
        """Where the surface turns towards the camera, like the corner of a room."""
        out, least = np.zeros(self.seen.shape, dtype=bool), math.cos(math.radians(CREASE_DEG))
        far = max(1, round(over / self.pitch))
        less = max(1, round(far / math.sqrt(2)))
        height, width = out.shape
        for down, right in ((0, far), (far, 0), (less, less), (less, -less)):
            c = abs(right)
            if height <= 2 * down or width <= 2 * c:
                continue
            middle = (slice(down, height - down), slice(c, width - c))
            one = (slice(0, height - 2 * down), slice(c - right, width - c - right))
            other = (slice(2 * down, height), slice(c + right, width - c + right))
            to, on = self.at[middle] - self.at[one], self.at[other] - self.at[middle]
            size = np.sqrt((to * to).sum(axis=-1) * (on * on).sum(axis=-1))
            hollow = self.near[one] + self.near[other] > 2 * self.near[middle]
            with np.errstate(invalid="ignore"):
                bent = (to * on).sum(axis=-1) < least * size
            out[middle] |= bent & hollow & self.seen[one] & self.seen[other]
        return out & self.seen

    def level(self) -> np.ndarray:
        """Where the surface is level."""
        out, n = self.seen.copy(), max(1, round(0.01 / self.pitch))
        for axis in (0, 1):
            z = np.moveaxis(self.at[..., 2], axis, 0)
            rise = np.abs(z[n:] - z[:-n])
            none = np.full((n, *rise.shape[1:]), np.inf, dtype=np.float32)
            least = np.fmin(np.vstack((none, rise)), np.vstack((rise, none)))[: len(z)]
            out &= np.moveaxis(least < 0.0001, 0, axis)
        return out

    def split(self, lower: Iterable[float], over: float) -> None:
        """Number the patches, in `label`: -1 is nothing, `GROUND` the level surfaces at `lower`."""
        ground = np.zeros(self.seen.shape, dtype=bool)
        for height in lower:
            with np.errstate(invalid="ignore"):
                ground |= np.abs(self.at[..., 2] - height) <= LEVEL_M
        self.creased = creased = self._creased(over) & ~ground
        label = _patches(self.seen & ~ground & ~creased, self.on, self.below).ravel()
        on, below, wide = self.on.ravel(), self.below.ravel(), self.seen.shape[1]
        # to each neighbour: how far on it is, and at which of the two the way between them is noted
        ways = ((1, on, 0), (-1, on, -1), (wide, below, 0), (-wide, below, -wide))
        left: np.ndarray = np.flatnonzero(creased)
        while len(left):  # the crease itself goes to whichever side is nearer
            new: np.ndarray = np.full(len(left), -1)
            for step, joined, noted in ways:
                beside = np.where(joined[left + noted], label[(left + step) % len(label)], -1)
                new = np.where(new < 0, beside, new)
            if (new < 0).all():
                break
            label[left] = new
            left = left[new < 0]
        label[ground.ravel()] = GROUND
        self.label = label.reshape(self.seen.shape)
        meets, ours, at = [], np.flatnonzero(label >= 0), self.at.reshape(-1, 3)
        for step, joined, noted in ways:
            there = (ours + step) % len(label)
            some = (label[there] != label[ours]) & (label[there] != -1)
            here, there, one = ours[some], there[some], joined[(ours + noted)[some]]
            near = one | (((at[here] - at[there]) ** 2).sum(axis=1) < NEXT_M**2)
            meets.append(np.stack((label[here], label[there], here, one))[:, near])
        self.meets = np.concatenate(meets, axis=1)
        """Where patches meet: a number, the other's, the pixel of the first, and whether without a
        step."""

    def holds(self, some: set[int], height: float) -> bool:
        """Whether a level surface lies inside a patch, as a lid does in its rim: no ground."""
        with np.errstate(invalid="ignore"):
            level = self.at[np.abs(self.at[..., 2] - height) <= LEVEL_M]
        return len(level) > 5 and _outside(level, self.at[self.mask(some)]) < 0.3

    def mask(self, some: Iterable[int]) -> np.ndarray:
        return np.isin(self.label, list(some))

    def around(self, some: set[int], steps: bool = False) -> dict[int, np.ndarray]:
        """The patches, and the ground, that meet these, and where: without a step, or with a small
        one too."""
        one, other, pixel, flush = self.meets
        ours = np.isin(one, list(some)) & ~np.isin(other, list(some)) & (steps | (flush > 0))
        at = self.at.reshape(-1, 3)
        return {int(n): at[pixel[ours & (other == n)]] for n in np.unique(other[ours])}

    def ends(self, mask: np.ndarray) -> tuple[bool, bool]:
        """Whether a patch goes to the end of what is looked at, and to the picture's own."""
        height, width = self.camera.depth.shape
        sides = (
            (mask[0], self.rows[0] < self.every),
            (mask[-1], self.rows[-1] >= height - self.every),
            (mask[:, 0], self.columns[0] < self.every),
            (mask[:, -1], self.columns[-1] >= width - self.every),
        )
        met = [bool(own) for some, own in sides if some.any()]
        return not all(met), any(met)

    def edged(self, mask: np.ndarray) -> np.ndarray:
        """The points of a patch, and nearly half a pixel more to the side where it ends, since a
        pixel shows its middle: so much makes sizes neither too large nor too small, over many."""
        out = [self.at[mask]]
        for axis in (0, 1):
            for way in (1, -1):
                m = np.moveaxis(mask, axis, 0)[::way]
                p = np.moveaxis(self.at, axis, 0)[::way]
                last = m[1:-1] & m[:-2] & ~m[2:]
                more = 0.4 * (p[1:-1] - p[:-2])[last] * np.array((1, 1, 0), dtype=np.float32)
                size = np.linalg.norm(more, axis=-1, keepdims=True)
                out.append(p[1:-1][last] + more * np.minimum(1.0, self.pitch / (size + 1e-9)))
        return np.concatenate(out)

    def shows(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each point the pixel here that it falls on, and whether that pixel shows it."""
        u, w, z = _pixels(self.camera, points)
        with np.errstate(invalid="ignore"):
            r = np.rint((w - self.rows[0]) / self.every)
            c = np.rint((u - self.columns[0]) / self.every)
            inside = (r >= 0) & (c >= 0) & (r < len(self.rows)) & (c < len(self.columns))
        pixel = np.where(inside, r * len(self.columns) + c, 0).astype(int)
        z = np.where(inside, z, 1.0)
        off = np.abs(self.near.ravel()[pixel] * z - 1.0) * z
        return pixel, inside & (off <= 0.004 + self.pitch)


def _grid(at: int, half: float, every: int, size: int) -> np.ndarray:
    """Every so many pixels, `at` one of them, up to `half` from it, as far as the picture goes."""
    some = at + every * np.arange(-int(half // every), int(half // every) + 1)
    return some[(some >= 0) & (some < size)]


def _pixels(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`pixel_of` for many points: nan for what is behind the camera."""
    p, k = (points - camera.pose[:3, 3]) @ camera.pose[:3, :3], camera.k
    z = np.where(p[..., 2] > 1e-6, p[..., 2], np.nan)
    u = k[0, 0] * p[..., 0] / z + k[0, 2] - 0.5
    return u, k[1, 1] * p[..., 1] / z + k[1, 2] - 0.5, z


def _in_view(cameras: Mapping[str, Camera], points: np.ndarray) -> np.ndarray:
    """Which places a camera sees with nothing in front of them."""
    out = np.zeros(points.shape[:-1], dtype=bool)
    for camera in cameras.values():
        u, w, z = _pixels(camera, points)
        height, width = camera.depth.shape
        with np.errstate(invalid="ignore"):
            inside = (u >= 0) & (w >= 0) & (u <= width - 1) & (w <= height - 1)
        r, c = (np.rint(np.where(inside, x, 0)).astype(int) for x in (w, u))
        out |= inside & (camera.depth[r, c] >= np.where(inside, z, np.inf) - 0.003)
    return out


def _patches(free: np.ndarray, on: np.ndarray, below: np.ndarray) -> np.ndarray:
    """A number for each set of free pixels that hang together, -1 for the others."""
    starts = free.copy()
    starts[:, 1:] &= ~(free[:, :-1] & on[:, :-1])
    run = np.maximum(np.cumsum(starts).reshape(free.shape) - 1, 0)
    both = free[:-1] & free[1:] & below[:-1]
    one, two = run[:-1][both], run[1:][both]
    new = np.ones(len(one), dtype=bool)
    new[1:] = (one[1:] != one[:-1]) | (two[1:] != two[:-1])
    one, two = one[new], two[new]
    root = np.arange(int(run[-1, -1]) + 1)
    while ((a := root[one]) != (b := root[two])).any():
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while (root != root[root]).any():
            root = root[root]
    return np.where(free, root[run], -1)


def _levels(parts: Iterable[Part]) -> list[float]:
    """The heights of the level surfaces that the pictures show, from the lowest."""
    flat = [(p, p.level()) for p in parts]
    z = np.concatenate([p.at[..., 2][level] for p, level in flat])
    area = np.concatenate([p.area[level] for p, level in flat]) / len(flat)
    if not len(z):
        return []
    low, thick = float(z.min()), 0.0005
    much = np.bincount(((z - low) / thick).astype(int) + 1, weights=area, minlength=3)
    three = np.convolve(much, np.ones(3), mode="same")
    out: list[float] = []
    for i in np.argsort(-three):
        if three[i] < LEVEL_M2:
            break
        near = np.abs(z - (low + (i - 0.5) * thick)) < 1.6 * thick
        height = float(np.median(z[near]))
        if all(abs(height - other) > 2 * thick for other in out):
            out.append(height)
    return sorted(out)


def _outside(points: np.ndarray, of: np.ndarray) -> float:
    """What share of some points lies beside others, seen from above."""
    a = np.radians(np.arange(0.0, 360.0, 15.0))
    ways = np.stack((np.cos(a), np.sin(a))).astype(np.float32)
    far = (of[:, :2] @ ways).max(axis=0) + 0.001
    return float((points[:, :2] @ ways > far).any(axis=1).mean())


def _whole(part: Part, number: int) -> set[int]:
    """A patch with the walls that rise all round it, if it is the floor of a hollow, and with what
    is held up by it alone and sticks out from its side, as a handle does."""
    out, floor = {number}, part.at[part.label == number]
    middle, walls, round_it = np.median(floor, axis=0), set(), []
    for other, where in part.around(out).items():
        if other < 0 or where[:, 2].mean() < middle[2] - 0.001:
            continue
        wall = part.at[part.label == other]
        if wall[:, 2].max() > where[:, 2].max() + 0.004 and _outside(wall, floor) > 0.5:
            walls.add(other)
            round_it.append(np.arctan2(*(where[:, :2] - middle[:2]).T))
    if walls and len(np.unique(np.concatenate(round_it) // (math.pi / 6))) >= 7:
        out |= walls
    out |= _scraps(part, out)
    met = part.around(out)
    if GROUND not in met:  # something else may hold it up itself
        out |= next(({other} for other in met if _hangs(part, out, {other})), set())
    out |= {n for n in part.around(out) if n >= 0 and _hangs(part, {n}, out)}
    return out | _scraps(part, out)


def _scraps(part: Part, some: set[int]) -> set[int]:
    """What is too small to be a thing of its own beside a patch: where a round one turns out of
    sight its depth goes so fast that its last pixels hang together no more."""
    most = max(12, 0.03 * part.mask(some).sum())
    beside = part.around(some, steps=True)
    return {n for n in beside if n >= 0 and (part.label == n).sum() <= most}


def _hangs(part: Part, small: set[int], big: set[int]) -> bool:
    if GROUND in part.around(small):
        return False
    a, b = part.at[part.mask(small)], part.at[part.mask(big)]
    size = [float(np.ptp(x[:, :2], axis=0).max()) for x in (a, b)]
    return len(a) <= 0.35 * len(b) and size[0] <= 0.6 * size[1] and _outside(a, b) >= 0.5


def _same(one: Part, mask: np.ndarray, two: Part) -> np.ndarray:
    """What a second camera shows of the thing that `mask` is in the first: the patches that both
    see and that are mostly that thing, less what the first camera shows to be another."""
    out = np.zeros(two.label.shape, dtype=bool)
    pixel, ok = two.shows(one.at[mask])
    met = two.label.ravel()[pixel[ok]]
    for number in np.unique(met[met >= 0]):
        here = two.label == number
        pixel, ok = one.shows(two.at[here])
        ours = mask.ravel()[pixel] & ok
        if ok.sum() >= 6 and ours.sum() >= 0.6 * ok.sum():
            out[here] = ours | ~ok | (one.label.ravel()[pixel] < 0)
    return out


@dataclass
class Side:
    """One side of the box round a thing."""

    yaw: float
    hidden: float
    """How far beyond the edge that is seen the thing can go on where no camera looks, metres."""
    added: float = 0.0
    """How much of that it is taken to go on, as round as what is seen of it."""


@dataclass
class Thing:
    points: np.ndarray
    cameras: list[str]
    yaw: float = 0.0
    """Which way its length runs, radians."""
    middle: np.ndarray = field(default_factory=lambda: np.zeros(2))
    length: float = 0.0
    width: float = 0.0
    top: float = 0.0
    low: float = 0.0
    """The lowest of it that is seen."""
    stands: float | None = None
    """The height of the level surface that it stands on."""
    round_: bool = False
    across: float = 0.0
    grip: np.ndarray = field(default_factory=lambda: np.zeros(2))
    """How wide it is at its middle, where fingers would close on it, and the middle of that."""
    sides: list[Side] = field(default_factory=list)
    """Those at its two ends, then those to its left and right."""
    room: list[tuple[float, float | None]] = field(default_factory=list)
    """To its left and right: how far it is free, and up to which height what ends that goes, or
    None where nothing is seen from there on."""
    cut: bool = False
    """Whether it goes on outside a picture."""
    crease: bool = False
    """Whether the pixel was in a crease, and this is what is on the nearer side of it."""
    meets: np.ndarray | None = None
    both: tuple[float, float, float, float] | None = None
    """Where something else begins right beside it, and both's length, width, top and lowest."""


def grow(cameras: Mapping[str, Camera], name: str, column: int, row: int) -> Thing | str:
    """The thing that a pixel of a camera shows, or what is there instead."""
    camera = cameras[name]
    deep = float(camera.depth[row, column])
    point = point_at(camera, column, row, deep)
    for span in SPANS_M:
        parts = {name: Part(camera, column, row, deep, span)}
        for other, eye in cameras.items():
            u, w, z = (float(x) for x in _pixels(eye, point))
            if other != name and z > 0.05 and not (part := Part(eye, u, w, z, span)).empty:
                parts[other] = part
        heights, first = _levels(parts.values()), parts[name]
        r, c = np.searchsorted(first.rows, row), np.searchsorted(first.columns, column)
        lower = [h for h in heights if h < point[2] - LEVEL_M]
        if (taken := _taken(parts, first, (int(r), int(c)), lower)) is None:
            return "in a crease between surfaces too small to tell apart"
        ours, crease = taken
        masks = {name: first.mask(ours)}
        for other in parts:
            if other != name:
                masks[other] = _same(first, masks[name], parts[other])
                masks[name] = masks[name] | _same(parts[other], masks[other], first)
        if not any(p.ends(masks[n])[0] for n, p in parts.items()):
            break
    else:
        if any(abs(h - point[2]) <= LEVEL_M for h in heights):
            height = f"{round(float(point[2]), 3) + 0.0:.3f}"
            return f"a level surface at z {height} that goes on for {100 * span:.0f} cm and more"
    out = _measured(cameras, parts, masks, heights)
    out.crease = crease
    return out


def _taken(
    parts: dict[str, Part], first: Part, at: tuple[int, int], lower: list[float]
) -> tuple[set[int], bool] | None:
    """Cut the pictures into patches, and take those that are the thing at a pixel of the first. And
    whether that pixel is in a crease, where the thing is the one on its nearer side."""
    for over in CREASES_M:
        out = None
        for _ in range(3):
            for part in parts.values():
                part.split(lower, over)
            if (number := int(first.label[at])) < 0:
                break
            ours = _whole(first, number)
            ground = [h for h in lower if not first.holds(ours, h)]
            if len(ground) == len(lower):
                out = ours, bool(first.creased[at])
                break
            lower = ground
        if out is not None and not out[1]:
            break
    return out


def _measured(
    cameras: Mapping[str, Camera],
    parts: dict[str, Part],
    masks: dict[str, np.ndarray],
    heights: list[float],
) -> Thing:
    points = np.concatenate([p.edged(masks[n]) for n, p in parts.items()])
    out = Thing(points, [n for n in parts if masks[n].any()])
    out.cut = any(p.ends(masks[n])[1] for n, p in parts.items())
    out.top, out.low = float(points[:, 2].max()), float(points[:, 2].min())
    out.yaw, uneven = _box(points)
    out.round_ = uneven < 0.08
    ahead = np.array([math.cos(out.yaw), math.sin(out.yaw)])
    left = np.array([-ahead[1], ahead[0]])
    (a0, a1), (b0, b1) = _along(points, ahead), _along(points, left)

    # it stands on the level surface that it meets, or else on the highest one beside it that is not
    # over the lowest of it
    others = np.concatenate([p.at[p.seen & ~masks[n]] for n, p in parts.items()])
    s, t = others[:, :2] @ ahead, others[:, :2] @ left
    off = np.hypot(np.clip(s, a0, a1) - s, np.clip(t, b0, b1) - t)
    beside = others[(off > 0) & (off < BESIDE_M), 2]
    feet = [
        p.around(set(np.unique(p.label[masks[n]]).tolist())).get(GROUND) for n, p in parts.items()
    ]
    foot = min((float(np.percentile(at[:, 2], 10)) for at in feet if at is not None), default=None)
    for height in heights:
        if foot is not None and height > foot + LEVEL_M:
            break
        if height <= out.low + 0.003 and (np.abs(beside - height) <= LEVEL_M).sum() >= 20:
            out.stands = height
    ground = out.low if out.stands is None else out.stands

    for way in (ahead, -ahead, left, -left):
        side = Side(math.atan2(way[1], way[0]), _hidden(cameras, points, way, ground))
        if side.hidden > SEEN_M:
            side.added = min(_rounding(points, way, _down(parts, masks, way)), side.hidden)
        out.sides.append(side)
    more = [side.added for side in out.sides]
    a0, a1, b0, b1 = a0 - more[1], a1 + more[0], b0 - more[3], b1 + more[2]
    out.length, out.width = a1 - a0, b1 - b0
    out.middle = ahead * (a0 + a1) / 2 + left * (b0 + b1) / 2
    strip = points[np.abs(points[:, :2] @ ahead - (a0 + a1) / 2) <= PAD_M]
    c0, c1 = _along(strip, left) if len(strip) else (b0, b1)
    c0, c1 = max(b0, c0 - more[3]), min(b1, c1 + more[2])
    out.across, out.grip = c1 - c0, ahead * (a0 + a1) / 2 + left * (c0 + c1) / 2
    for way, edge in ((left, c1), (-left, -c0)):
        at = ahead * (a0 + a1) / 2 + way * edge
        out.room.append(_room(cameras, at, way, ground + OVER_M, out.top + 0.05))

    name = out.cameras[0]
    part, ours = parts[name], set(np.unique(parts[name].label[masks[name]]).tolist())
    met = [where for n, where in part.around(ours, steps=True).items() if n >= 0]
    if sum(map(len, met)) >= 4:
        out.meets = np.median(np.concatenate(met), axis=0)
        ours |= {n for n in part.around(ours, steps=True) if n >= 0}
        some = np.concatenate((points, part.edged(part.mask(ours))))
        yaw, _ = _box(some)
        way = np.array([math.cos(yaw), math.sin(yaw)])
        long, wide = _along(some, way), _along(some, np.array([-way[1], way[0]]))
        top, low = float(some[:, 2].max()), float(some[:, 2].min())
        out.both = (long[1] - long[0], wide[1] - wide[0], top, low)
    return out


def _along(points: np.ndarray, way: np.ndarray) -> tuple[float, float]:
    t = points[:, :2] @ way
    return float(t.min()), float(t.max())


def _box(points: np.ndarray) -> tuple[float, float]:
    """The yaw of the length of the smallest upright box round some points, and by what share of
    itself their width changes all round, which is next to nothing for what is round."""
    flat = points[:, :2] - points[:, :2].mean(axis=0)
    a = np.radians(np.arange(0.0, 360.0, 5.0))
    ways = np.stack((np.cos(a), np.sin(a)), axis=1).astype(np.float32)
    flat = flat[np.unique(np.argmax(ways @ flat.T.astype(np.float32), axis=1))]

    def spans(yaws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, s = np.cos(yaws), np.sin(yaws)
        return np.ptp(flat @ np.stack((c, s)), axis=0), np.ptp(flat @ np.stack((-s, c)), axis=0)

    whole = np.radians(np.arange(0.0, 90.0, 1.0))
    long, wide = spans(whole)
    every = np.concatenate((long, wide))
    fine = whole[int(np.argmin(long * wide))] + np.radians(np.arange(-1.0, 1.01, 0.1))
    long, wide = spans(fine)
    i = int(np.argmin(long * wide))
    yaw = float(fine[i]) + (0.0 if long[i] >= wide[i] else math.pi / 2)
    return yaw, float(np.ptp(every) / every.mean())


def _hidden(
    cameras: Mapping[str, Camera], points: np.ndarray, way: np.ndarray, ground: float
) -> float:
    """How far past the last of a thing that is seen, along a way, it can go on unseen: up to where
    the ground is seen again behind it, wherever along that side this is farthest."""
    t, s = points[:, :2] @ way, points[:, :2] @ np.array([-way[1], way[0]])
    edge = []
    for share in (0.1, 0.3, 0.5, 0.7, 0.9):
        lane = np.abs(s - (s.min() + share * np.ptp(s))) <= 0.003
        if lane.any():
            edge.append(points[lane][int(np.argmax(t[lane]))])
    far, last = np.arange(0.003, 0.25, 0.003), np.array(edge)
    at = np.empty((len(edge), len(far), 3))
    at[..., :2], at[..., 2] = last[:, None, :2] + far[:, None] * way, ground + 0.002
    seen = _in_view(cameras, at)
    first = np.where(seen.any(axis=1), far[np.argmax(seen, axis=1)], far[-1]) - 0.003
    return max(0.0, float((last[:, :2] @ way + first).max() - t.max()))


def _down(parts: dict[str, Part], masks: dict[str, np.ndarray], way: np.ndarray) -> float:
    """How steeply the camera that sees most of a thing along a way looks down on the last of it."""
    ends = []
    for name, part in parts.items():
        if masks[name].any():
            some = part.at[masks[name]]
            i = int(np.argmax(some[:, :2] @ way))
            look = some[i] - part.camera.pose[:3, 3]
            along = float(look[:2] @ way)
            down = math.atan2(-float(look[2]), along) if along > 0 else 0.0
            ends.append((float(some[i, :2] @ way), down))
    return max(ends)[1]


def _rounding(points: np.ndarray, way: np.ndarray, down: float) -> float:
    """How far a thing goes on behind the last of it that is seen, if it is round there: where a
    circle fits it from its crown to that end, and as far to this side. What is round is seen up to
    where it falls off about as steeply as the camera looks down; what ends before that has an edge.
    It is taken to go no farther from its crown there than it does on this side."""
    t, side = points[:, :2] @ way, points[:, :2] @ np.array([-way[1], way[0]])
    lane = np.abs(side - side[int(np.argmax(t))]) <= 0.004
    t, z, end = t[lane], points[lane, 2], float(t.max())
    crown = float(t[z >= z.max() - 0.0007].mean())
    some = t >= 2 * crown - end
    if end - crown < 0.003 or some.sum() < 8:
        return 0.0
    x, y = t[some] - crown, z[some] - z.max()
    fit, *_ = np.linalg.lstsq(np.column_stack((2 * x, 2 * y, np.ones(len(x)))), x * x + y * y)
    radius = math.sqrt(max(0.0, float(fit[2] + fit[0] ** 2 + fit[1] ** 2)))
    off = np.hypot(x - fit[0], y - fit[1]) - radius
    rest = float(crown + fit[0] + radius - end)
    if np.abs(off).mean() > max(0.0007, 0.03 * radius) or radius > 2.6 * (end - crown):
        return 0.0
    if radius - rest < 0.6 * math.sin(down) * radius:
        return 0.0
    return max(0.0, min(rest, 2 * crown - float(t.min()) - end))


def _room(
    cameras: Mapping[str, Camera], edge: np.ndarray, way: np.ndarray, low: float, high: float
) -> tuple[float, float | None]:
    """How far a finger's place beside an edge is free, and what ends that (`Thing.room`)."""
    side, found = np.array([-way[1], way[0]]), [np.empty((0, 3))]
    ends = [(t, s, z) for t in (0.0, ROOM_M) for s in (-PAD_M, PAD_M) for z in (low, high)]
    box = np.array([[*(edge + way * t + side * s), z] for t, s, z in ends])
    for camera in cameras.values():
        u, w, z = _pixels(camera, box)
        if np.isnan(z).any():
            continue
        k, (height, width) = camera.k, camera.depth.shape
        every = max(1, int(0.0015 * float(k[0, 0]) / float(z.mean())))
        columns = np.arange(max(0, int(u.min())), min(width, int(u.max()) + 1), every)
        rows = np.arange(max(0, int(w.min())), min(height, int(w.max()) + 1), every)
        c, r = (x.ravel() for x in np.meshgrid(columns, rows))
        deep = camera.depth[r, c].astype(np.float64)
        ok = np.isfinite(deep) & (deep > 0)
        c, r, deep = c[ok], r[ok], deep[ok]
        x, y = (c - k[0, 2] + 0.5) / k[0, 0] * deep, (r - k[1, 2] + 0.5) / k[1, 1] * deep
        found.append(np.stack((x, y, deep), axis=1) @ camera.pose[:3, :3].T + camera.pose[:3, 3])
    at = np.concatenate(found)
    s, t = (at[:, :2] - edge) @ side, (at[:, :2] - edge) @ way
    there = (np.abs(s) <= PAD_M) & (t > 0.001) & (t < ROOM_M) & (at[:, 2] > low)
    first = float(t[there].min()) if there.any() else ROOM_M
    far = np.arange(0.003, ROOM_M, 0.003)
    lane = np.column_stack((edge + far[:, None] * way, np.full(len(far), low)))
    unseen = far[~_in_view(cameras, lane)]
    seen = float(unseen[0]) - 0.003 if len(unseen) else first
    if seen < first and not (there.any() and first - seen < 0.02):  # in a low thing's shade
        return seen, None
    top = float(at[there & (t < first + 0.02), 2].max()) if there.any() else -math.inf
    return min(seen, first), top


# ── the verb ─────────────────────────────────────────────────────────────────────────────────


class Params(v._Params):
    camera: str
    u: float
    v: float


CARD = (
    "How large the thing under one pixel of the last look is, from depth alone: length and width "
    "seen from above, which way its length runs, its middle, top and what it stands on, how wide "
    "it is across its middle and what room a finger has beside that. Takes no time. Any pixel on "
    "it does. A thing ends at a step or a crease, so two that touch flush are one here and one "
    "with a deep crease may be two. It says what is hidden. camera as in locate."
)


async def measure(ctx: VerbContext, p: Params) -> VerbResult:
    transport: Any = ctx.transport
    pictured = v._pictured(ctx, p.camera)
    if isinstance(pictured, VerbResult):
        return pictured
    seen, camera, window = pictured
    here, (wide, high) = f"[{p.u:g}, {p.v:g}]", v._size(camera, window)
    if not (0 <= p.u < wide and 0 <= p.v < high):
        return VerbResult.fail(f"{here} is outside the picture, which is {wide} by {high}.")
    a, b = window.source(p.u, p.v) if window is not None else (p.u, p.v)
    height, width = camera.depth.shape
    column, row = min(max(round(a), 0), width - 1), min(max(round(b), 0), height - 1)
    if not (np.isfinite(camera.depth[row, column]) and camera.depth[row, column] > 0):
        return VerbResult.fail(f"{here}: nothing within the camera's range.")
    cameras = {name: one for name, one in seen.cameras.items() if v._placed(one)}
    thing = await asyncio.to_thread(grow, cameras, camera.name, column, row)
    state = await transport.get_state()
    left = f"{v._capital(v._left(state))}."
    if isinstance(thing, str):
        return VerbResult.fail(f"{here}: {thing}. {left}")
    said = [f"{here}: {words(thing)}", left]
    if (age := state.t - seen.state.t) > v._step_s(ctx) / 2:
        said.insert(0, f"The picture is {age:.1f} s old: what moved since is no longer there.")
    return VerbResult.success("\n".join(said))


def words(thing: Thing) -> str:
    """A thing in a few lines: sizes in millimetres, places in metres, yaws in degrees."""

    def mm(size: float) -> str:
        return f"{1000 * size:.0f}"

    def m(place: float) -> str:
        return f"{round(place, 3) + 0.0:.3f}"

    def spot(at: np.ndarray) -> str:
        return f"({m(float(at[0]))}, {m(float(at[1]))})"

    def turned(by: float) -> int:
        return round(v._wrapped(math.radians(yaw + by)))

    yaw = round(90 - (90 - math.degrees(thing.yaw)) % 180)  # over -90 and up to 90
    back = abs(math.degrees(thing.yaw) - yaw) % 360 > 90
    way = f"its length along yaw {yaw}"
    if thing.round_:
        way = "round"
    elif thing.length < 1.1 * thing.width:
        way = f"its sides along yaw {yaw} and {turned(90)}"
    under = f"on nothing level that is seen, lowest seen at z {m(thing.low)}"
    if thing.stands is not None:
        under = f"stands on z {m(thing.stands)}"
    lines = [
        f"{mm(thing.length)} by {mm(thing.width)} mm from above, {way}; middle "
        f"{spot(thing.middle)}, top z {m(thing.top)}, {under}."
    ]
    rooms, room = [], thing.room[::-1] if back else thing.room
    for name, (free, top) in zip(("left", "right"), room, strict=True):
        if top is None:
            rooms.append(
                f"{name} {mm(free)} mm, not seen beyond" if free > 0 else f"{name} not seen"
            )
        elif free >= ROOM_M:
            rooms.append(f"{name} {mm(free)} mm and more")
        else:
            rooms.append(f"{name} {mm(free)} mm, then something up to z {m(top)}")
    lines.append(
        f"Across its middle {mm(thing.across)} mm, centred at {spot(thing.grip)}. Free beside that "
        f"for a finger, looking along yaw {yaw}: {'; '.join(rooms)}."
    )
    ends = (f"end towards yaw {yaw}", f"end towards yaw {turned(180)}")
    names = (*(ends[::-1] if back else ends), *(("right", "left") if back else ("left", "right")))
    unseen = [
        f"up to {mm(side.hidden)} mm beyond its {name}{' side' * (name in ('left', 'right'))}"
        + (f" ({mm(side.added)} of them counted in, as if it were round)" if side.added else "")
        for name, side in zip(names, thing.sides, strict=True)
        if side.hidden > SEEN_M
    ]
    if unseen:
        lines.append(f"Hidden, so it may go on there: {'; '.join(unseen)}.")
    if thing.crease:
        lines.append("The pixel is in a crease between two surfaces: this is the nearer one.")
    if thing.cut:
        lines.append("It goes on outside a picture: these sizes are the least.")
    if thing.meets is not None and thing.both is not None:
        long, wide, top, low = thing.both
        lines.append(
            f"At {v._numbers(thing.meets)} something begins right beside it, another thing or more "
            f"of it: with that {mm(long)} by {mm(wide)} mm, z {m(low)} to {m(top)}."
        )
    return "\n".join(lines)
