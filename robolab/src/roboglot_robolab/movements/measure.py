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
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import numpy as np

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import base_for_point, from_matrix, pad_forward, point_at
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import edges, lies, placed, relief
from roboglot_robolab.movements.earlier import Earlier, before, same
from roboglot_robolab.movements.grips import CORNER_M, Cloud, Study, _filled, _map
from roboglot_robolab.movements.named import FAIR
from roboglot_robolab.movements.named import name as numbered
from roboglot_robolab.movements.named import words as told
from roboglot_robolab.movements.opening import HOLD_M, End, open_end
from roboglot_robolab.movements.over import NO_ROOM, whole_hand
from roboglot_robolab.movements.own import Own
from roboglot_robolab.movements.space import WORK_M, nearest
from roboglot_robolab.movements.top import Top, top_of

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
GRIP_M, UPPER_M, THIN_M, OPEN_M = 0.02, 0.03, 0.003, 0.085
"""From above the pads close about so far under the top of a thing, on the part of it that is no
deeper under it than this, and only on what is thicker than next to nothing and goes between them
when they are open."""
PAD_M, OVER_M, ABOVE_M, FINER_M = 0.011, 0.01, 0.1, 0.0015
"""Half the width of a finger, how much higher than its tip or the ground something has to be to be
in its way, how high over the thing that is looked for, and how close the points are."""
NARROWER_M, WIDER_M = 0.008, 0.005
"""By how much the upper part is narrower than the whole to be worth a word, and by how much it is
wider than what the pads close on, lower down."""
PAD_HALF_M, LEANS_M = 0.008, 0.0028
"""Half the height of a pad, and by how much more than this a thing gets wider over that height,
above the pads' middle and below it, where its sides lean in: 10 degrees off upright on average.
Pads that close on such sides are pushed off upwards."""
FARTHER_M, STRIDE_M, THICKER_M, HEAVY_M = 0.06, 0.005, 0.008, 0.02
"""How far along a long thing a place is looked for where both fingers have room, in what steps, by
how much the hand over its pads is thicker than they are on each side, and by how much nearer a
place on the side of its heavy end has to be to come before one towards its middle. Held 6 cm beside
where it balances, one thing turned by 53 degrees between the pads."""
ENOUGH_M, UPRIGHT_M, EVEN_M = 0.01, 0.004, 0.0007
"""How much of a thing's height the ends of the pads have to cover for the hand to be held higher
than elsewhere, its fingertips over what stands beside the thing; and over how much of that from
the tips up its sides have to be upright, to so much each."""
WIDE_M = v.HAND_BEHIND_CM / 100 + 0.003
"""From so far behind the point between the pads on the open hand is as wide as it gets."""
ASIDE_M, SPARE_M, WITHIN_M = 0.008, 0.002, 0.01
"""How much a finger may lack beside a thing for the open hand to be moved off the thing's middle,
away from what is there, by how much more it is moved, and how far a thing stays inside the open
pads. The first pad that touches draws the hand or the thing to the middle, which holds as well up
to about so far."""
LONG_M, LONG, BALANCE_M = 0.1, 1.7, 0.02
"""A thing this long, and by so much longer than wide, is gripped where it should balance, if that
is farther than this from the middle of its box. Up to there the middle was as near to the true
middle of mass or nearer at 7 of 8 places, and beyond it the point was nearer at 23 of 30."""
AT_END, BEYOND_M = 0.8, 0.01
"""Where something begins beside it from this part of the way from its middle to its end on, it may
go on there, and where it balances is not told: at 6 such places the point was 91 mm off, once
within 2 cm, and the middle of its box was nearer at 5. Nor is it if that goes so far beyond the
end that it would balance away from."""
FAR_M, ROUND_IT_M = 0.035, 0.02
"""A grip farther than this from the middle of a thing is told to be. Not at the rim of something
hollow, which so near round its middle is nowhere as high as the pads, but is beyond that. Of the
grips over 3 cm off that `measure` had named in practice 10 of 49 held, and 20 tipped the thing: of
those nearer to it 41 of 113 held, and 10 tipped it."""
SLICE_M, HEAVIER = 0.005, 1.5
"""Where it should balance goes by its width, slice by slice along its length: each is taken to
weigh as its width to this power, between something flat, as thick everywhere, and something round,
whose thickness grows with its width. How high its top is says less: a handle often lies raised."""
WALL_DEG, TOP_DEG, WALL_M = 12.0, 45.0, 0.02
"""From so far off upright on a wall or a rim leans, and the hand has to lean along it: from so far
on what is seen is no wall but a top, as that of a round thing that lies, or else the rim of what is
round from above. No thicker than this is a wall."""
FLUSH_DEG, OFF_DEG = 5.0, 15.0
"""The pads hold a wall that leans up to so far more than they do, and up to so far more they hold
it now and then: one thing of 0.5 kg and 16 cm was held by its rim in 19 of 19 tries by a hand that
leaned 5 degrees less than the rim or nearer to it, in 5 of 14 at 6 to 13 degrees less, and in none
of 8 by one that pointed straight down, 23 degrees off it."""
LAYER_M, BENT_M = 0.002, 0.001
"""In layers so thin it is looked at how far a wall leans: more than half of them have to lie on
one line, no farther off it than this. Else what is seen is a step or a lip."""
CLEAR_M, FINGER_M = 0.003, 0.008
"""How far the tips of a leaning hand stay off the ground and off what they reach beside, and how
thick they are."""
HIGH_M, NEAR_DEG, STEP_DEG = 0.014, 1.0, 0.5
"""How near to the top of a wall its pads go at the most to have room to lean along it, up to so
far less than it leans, which is looked for in such steps. That thing was held in 7 of 8 tries with
the pads no deeper than this."""
SLANT_M = 0.005
"""Over the width of the pads a side that they close on goes no farther this way or that, and both
no farther apart than twice this, from the first third of that width to the last. Out of flat pads
slides what gets wider there: of things of 0.5 kg that did by 4, 8 or 12 mm over all of the width
12 of 12 were held, by 16 mm 1 of 4, and by 20 mm none of 4."""
ROOT_M, OUT_M = 0.03, 0.015
"""How near to where a part hangs on something the surface is looked at that it hangs on, and how
far it has to stick out of that to go between the pads of a hand that points at it."""
SLIDES_DEG, ROUND_M, SURE_M = 30.0, 0.08, 0.075
"""Off sides that lean in by more than this the pads slid in 8 of 8 tries, where lower down they are
farther apart than this: too far for the open hand to go round them. Where they are nowhere farther
apart than the last of these a grip from above is as good as any. Two hollow rounds that lay, 82 and
92 mm thick, came up from above in 4 of 60 tries, and by the wall at their open end in 56 of 56."""
ROUND, NECK_M, NECK = 0.7, (0.03, 0.008), 0.5
"""What is round and lies is no lower than so much of the circle through its edge. One that lay, 98
mm high, had a circle of 96, and something closed with flat sides and blunt corners, 57 mm high, of
132 and 142. It has no neck either: nothing of it goes on so far beyond that edge, and so near to
its other end it is as wide as so much of its width."""
ALONG = 1.5, 0.7
"""What is so many times as long as wide is open along that, by this cosine at the least."""
OVER_IT_M = 0.01
"""What is no farther than this beside a place, seen from above, is right over it or under it."""
INTO_DEG = (55.0, 45.0, 30.0, 15.0)
"""How far down a hand points that takes the upper wall at an open end, the best first: at 28 to 55
others held such a thing in 19 of 20 tries, and any other way in 8 of 30. From 55 on `stand_up` set
those two on their foot in 24 of 24 tries, and from 45 on in 20 of 24. At 70 they came up in 9 of 12
tries and stood in 3."""
STICK, HEAD, HEAD_M, END_M, MEETS = 3.0, 1.6, 0.02, 0.015, 0.6
"""A head follows on at the end of a stick that is so much longer than wide, across a step, if it is
so much wider than that, no longer than it is, no more than so far over or under its top and beside
its end, and begins no farther beyond that than this, over so much of its width."""
REACH_M, CELL_M, OFF_M = 0.035, 0.005, 0.003
"""So far down the fingers reach beside its top, and what lies lower is none of it. How near one
place has to be to the next to hang together with it, and what is no higher than this over what is
seen beside a stick is that."""
ON_M = 0.015
"""What meets a thing no farther under its top than this and goes up from there stands on it."""
NEXT_M = 0.01
"""What is no farther off than this may touch it, or be a part of it."""
ADDS_M = 0.01
"""By how much larger a thing has to be with what begins right beside it for that to be told."""
SEEN_M = 0.005
"""What is hidden beyond an edge for less than this is not worth a word."""
GOES_M = 0.078
"""What is wider than this hardly goes between the pads, wide as they open, and sticks there."""
DIPS_M, DIPS, LEAST_HIGH_M = 0.006, 0.1, 0.005
"""What is closed has nowhere on top, but for so much of its outline, a place that lies so far under
what stands on both sides of it. And what is no higher than the last is a floor or a sheet."""
LEVEL_DEG, TILTS_DEG = 1.5, 3.0
"""Up to the first a top is told to be level, and from the second on to be off that. The plane is
right to within a degree. But some things that stand as they should, with nobody having touched
them, have a top that is up to 2.8 degrees off level by itself."""
COARSE, NEW, NEW_M = 4, 0.01, 0.01
"""Whether an earlier picture counts is seen at every so many pixels each way. It does if this share
of what it shows is not in any later one, where something is in front of it by more than so far."""
FULL = 0.4
"""And so much of the box round what is a board is full, seen square to it: half of that where it
lies aslant in there, and of a bow an eighth."""
GROUND = -2


class Part:
    """One camera's picture round a point, thinned out, as points in the robot's frame, and cut into
    patches: surfaces that hang together without a step or a crease."""

    def __init__(
        self,
        camera: Camera,
        u: float,
        w: float,
        deep: float,
        span: float,
        fine: int = FINE,
        earlier: Earlier | None = None,
    ) -> None:
        k, (height, width) = camera.k, camera.depth.shape
        focal = float(k[0, 0])
        half, self.every = span * focal / deep, max(1, int(span / fine * focal / deep))
        self.camera, self.pitch, self.earlier = camera, self.every * deep / focal, earlier
        self.rows = _grid(round(w), half, self.every, height)
        self.columns = _grid(round(u), half, self.every, width)
        self.empty = min(len(self.rows), len(self.columns)) < 3
        if self.empty:
            return
        depth = np.asarray(camera.depth[np.ix_(self.rows, self.columns)], dtype=np.float32)
        self.seen = np.isfinite(depth) & (depth > 0)
        self.far = np.where(self.seen, depth, np.float32(np.inf))
        """How far off each pixel is, the arm counted in where it stood in front."""
        depth = np.where(self.seen, depth, np.float32(1.0))
        x = ((self.columns - k[0, 2] + 0.5) / k[0, 0]).astype(np.float32)
        y = ((self.rows - k[1, 2] + 0.5) / k[1, 1]).astype(np.float32)[:, None]
        rays = [row[0] * x + row[1] * y + row[2] for row in camera.pose[:3, :3].astype(np.float32)]
        origin = camera.pose[:3, 3].astype(np.float32)
        self.at = np.stack(
            [ray * depth + at for ray, at in zip(rays, origin, strict=True)], axis=-1
        )
        if earlier is not None:  # the arm stands there no more, nor does what it held
            self.seen &= ~earlier.own.has(self.at)
        self.near = np.where(self.seen, 1.0 / depth, np.float32(0.0))  # linear over a plane
        self.at[~self.seen] = np.nan
        ground = depth**2 * np.float32(self.every**2 / k[0, 0] / k[1, 1])
        self.area = np.where(self.seen, ground / np.maximum(np.abs(rays[2]), 0.05), 0.0)
        """How much of a level surface each pixel shows, m2."""
        self.on, self.below = self.goes_on(self.near, self.seen)

    @property
    def look(self) -> int:
        """How many looks before the last it is of."""
        return 0 if self.earlier is None else self.earlier.look

    def goes_on(self, near: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whether each pixel and the next to its right, and the next under it, are of one surface:
        from one side or the other the depth goes on as it went before. `near`: one over that."""
        return self._goes_on(near, seen, 1), self._goes_on(near, seen, 0)

    def _goes_on(self, near: np.ndarray, seen: np.ndarray, axis: int) -> np.ndarray:
        near, seen = np.moveaxis(near, axis, 0), np.moveaxis(seen, axis, 0)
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

    def creases(self, over: float) -> np.ndarray:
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
        self.creased = creased = self.creases(over) & ~ground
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
        self.meet()

    def join(self, new: np.ndarray) -> None:
        """Make of these pixels, where they have no number, one patch more: they are no ground."""
        if (none := new & (self.label < 0)).any():
            self.label[none] = self.label.max() + 1
            self.meet()

    def meet(self) -> None:
        on, below, wide = self.on.ravel(), self.below.ravel(), self.seen.shape[1]
        ways = ((1, on, 0), (-1, on, -1), (wide, below, 0), (-wide, below, -wide))
        label = self.label.ravel()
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

    def border(self, whole: bool, wide: int = 1) -> np.ndarray:
        """The pixels along the sides where the whole picture ends, or along the others, where only
        what is looked at does."""
        height, width = self.camera.depth.shape
        out = np.zeros(self.seen.shape, dtype=bool)
        for side, ends in (
            (np.s_[:wide], self.rows[0] < self.every),
            (np.s_[-wide:], self.rows[-1] >= height - self.every),
            (np.s_[:, :wide], self.columns[0] < self.every),
            (np.s_[:, -wide:], self.columns[-1] >= width - self.every),
        ):
            if ends == whole:
                out[side] = True
        return out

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


def _in_view(cameras: Iterable[Camera], points: np.ndarray, off: float = 0.003) -> np.ndarray:
    """Which places a camera sees with nothing in front of them by more than `off`."""
    out = np.zeros(points.shape[:-1], dtype=bool)
    for camera in cameras:
        u, w, z = _pixels(camera, points)
        height, width = camera.depth.shape
        with np.errstate(invalid="ignore"):
            inside = (u >= 0) & (w >= 0) & (u <= width - 1) & (w <= height - 1)
        r, c = (np.rint(np.where(inside, x, 0)).astype(int) for x in (w, u))
        out |= inside & (camera.depth[r, c] >= np.where(inside, z, np.inf) - off)
    return out


def _shown(
    eyes: Iterable[tuple[Camera, Own | None]],
    box: np.ndarray,
    fine: float,
    some: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """The points that the pictures show in a box, given by its corners, about so far apart, less
    the arm as it stood in each: `some` says which of them are asked for."""
    found = [np.empty((0, 3))]
    for camera, own in eyes:
        u, w, z = _pixels(camera, box)
        if np.isnan(z).any():
            continue
        k, (height, width) = camera.k, camera.depth.shape
        every = max(1, int(fine * float(k[0, 0]) / float(z.mean())))
        columns = np.arange(max(0, int(u.min())), min(width, int(u.max()) + 1), every)
        rows = np.arange(max(0, int(w.min())), min(height, int(w.max()) + 1), every)
        c, r = (x.ravel() for x in np.meshgrid(columns, rows))
        deep = camera.depth[r, c].astype(np.float64)
        ok = np.isfinite(deep) & (deep > 0)
        c, r, deep = c[ok], r[ok], deep[ok]
        x, y = (c - k[0, 2] + 0.5) / k[0, 0] * deep, (r - k[1, 2] + 0.5) / k[1, 1] * deep
        at = np.stack((x, y, deep), axis=1) @ camera.pose[:3, :3].T + camera.pose[:3, 3]
        at = at[some(at)]
        found.append(at if own is None or not len(at) else at[~own.has(at)])
    return np.concatenate(found)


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


def _levels(parts: Collection[Part]) -> list[float]:
    """The heights of the level surfaces that the pictures show, from the lowest."""
    flat = [(p, p.level()) for p in parts]
    z = np.concatenate([p.at[..., 2][level] for p, level in flat])
    if not len(z):
        return []
    low, thick, looks = float(z.min()), 0.0005, [p.look for p in parts]
    much = np.zeros((max(looks) + 1, int((float(z.max()) - low) / thick) + 3))
    for look, (part, level) in zip(looks, flat, strict=True):
        cell = ((part.at[..., 2][level] - low) / thick).astype(int) + 1
        much[look] += np.bincount(cell, weights=part.area[level], minlength=much.shape[1])
    # over the cameras of a look, and the most that one look shows
    three = np.convolve(much.max(axis=0) / looks.count(0), np.ones(3), mode="same")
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


def _whole(part: Part, number: int) -> tuple[set[int], set[int]]:
    """A patch with the walls that rise all round it, if it is the floor of a hollow, and with what
    is held up by it alone and sticks out from its side, as a handle does. If it is such a part
    itself, with what holds it up, and which of these patches are the part."""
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
    met, small = part.around(out), set[int]()
    if GROUND not in met:  # something else may hold it up itself
        for other in met:
            if _hangs(part, out, {other}):
                small, out = out, out | {other}
                break
    out |= {n for n in part.around(out) if n >= 0 and _hangs(part, {n}, out)}
    return out | _scraps(part, out), small


def _leaves(parts: Mapping[str, Part], masks: Mapping[str, np.ndarray]) -> bool:
    """Whether a thing goes on outside what is looked at."""
    return any((mask & parts[n].border(whole=False)).any() for n, mask in masks.items())


def _with_head(
    parts: Mapping[str, Part], masks: dict[str, np.ndarray], own: Own | None, every: int = 2
) -> tuple[tuple[np.ndarray, float, float] | None, bool]:
    """Add to a stick the head that follows on at its end, and to a head its stick: one is thicker
    than the other, so a step parts them in every picture. Where it begins, how long it is and how
    wide. Or, with nothing added, whether they may go on outside what is looked at."""
    if every * max(p.pitch for p in parts.values()) > CELL_M / 2:
        every = 1  # else some of the pixels do, for it is seldom that there is one
    names, few = [n for n, p in parts.items() if p.seen.any()], np.s_[::every, ::every]
    seen = {n: parts[n].seen[few] for n in names}
    at = np.concatenate([parts[n].at[few][seen[n]] for n in names])
    ours = np.concatenate([masks[n][few][seen[n]] for n in names])
    if ours.sum() < 12:
        return None, False
    itself = False
    if (new := _follows(at, ours, own)) is None:  # or does it follow on at the end of one itself?
        edge = np.concatenate([parts[n].border(False, every)[few][seen[n]] for n in names])
        for stick in _beside_it(at, ours):
            if edge[stick].any():
                if _narrower(at[stick], at[ours]):
                    return None, True
            elif (new := _follows(at, stick, own)) is not None:
                if new[0][ours].mean() > MEETS and ours[new[0]].mean() > MEETS:
                    new, itself = (new[0] | stick, *new[1:]), True
                    break
                new = None
    if new is None:
        return None, False
    if every > 1:
        return _with_head(parts, masks, own, 1)
    way, start = new[1], 0
    end = at[ours if itself else new[0] & (at[:, :2] @ way >= new[2])]
    (near, far), (one, two) = _along(end, way), _along(end, np.array([-way[1], way[0]]))
    first = end[end[:, :2] @ way < near + CELL_M]
    begins = np.array([*np.median(first[:, :2], axis=0), first[:, 2].max()])
    more = {n: np.zeros(masks[n].shape, dtype=bool) for n in names}
    for n in names:
        many = int(parts[n].seen.sum())
        more[n][parts[n].seen] = new[0][start : start + many]
        start += many
    if _leaves(parts, more):
        return None, True
    for n in names:
        parts[n].join(more[n])
        masks[n] = masks[n] | more[n]
    return (begins, far - near, two - one), False


def _narrower(stick: np.ndarray, head: np.ndarray) -> bool:
    """Whether a head is as much wider as one is than what may be the near part of its stick, which
    does not go past all of it."""
    if abs(float(stick[:, 2].max() - head[:, 2].max())) > HEAD_M:
        return False
    yaw, _ = _box(stick)
    a, side = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    (r, most), (one, two) = _along(stick, side), _along(head, side)
    (low, high), (near, far) = _along(stick, a), _along(head, a)
    if high - low < 1.5 * (most - r) or (low < near + HEAD_M and high > far - HEAD_M):
        return False
    return two - one > HEAD * (most - r) and one < r + STEP_M and two > most - STEP_M


def _beside_it(at: np.ndarray, ours: np.ndarray) -> Iterable[np.ndarray]:
    """What begins right beside something, over what is seen round it: the points of each that hang
    together, seen from above."""
    low, high = at[ours].min(axis=0), at[ours].max(axis=0)
    x, y, z = at.T
    near = (x > low[0] - BESIDE_M) & (x < high[0] + BESIDE_M) & ~ours
    near &= (y > low[1] - BESIDE_M) & (y < high[1] + BESIDE_M)
    if near.sum() < 12:
        return
    floor, far = float(np.median(z[near])) + OFF_M, SPANS_M[-1]
    some = ~ours & (z > max(floor, high[2] - REACH_M))
    some &= (np.abs(at[:, :2] - (low + high)[:2] / 2) < far).all(axis=1)
    where, cells = np.flatnonzero(some), np.zeros((len(at), 2), dtype=int)
    if not len(where):
        return
    cells[some | ours] = _cells(at[some | ours])
    its, other = (np.zeros(cells.max(axis=0) + 1, dtype=bool) for _ in range(2))
    its[tuple(cells[ours].T)] = True
    other[tuple(cells[where].T)] = True
    other &= ~_wider(its, 1)  # its own walls, that another camera sees
    label = _together(other)
    begin = np.unique(label[other & _wider(its, round(END_M / CELL_M))])
    of = np.where(other, label, -1)[tuple(cells[where].T)]
    for number in begin.tolist():
        if len(one := where[of == number]) >= 12:
            out = np.zeros(len(at), dtype=bool)
            out[one] = True
            yield out


def _cells(at: np.ndarray) -> np.ndarray:
    """Which cell each point is in, seen from above."""
    out: np.ndarray = ((at[:, :2] - at[:, :2].min(axis=0)) / CELL_M).astype(int)
    return out


def _wider(some: np.ndarray, by: int) -> np.ndarray:
    """Some cells and those up to so many beside them."""
    out = some.copy()
    for axis in (0, 1):
        for _ in range(by):
            here = np.moveaxis(out, axis, 0)
            more = here.copy()
            more[1:] |= here[:-1]
            more[:-1] |= here[1:]
            out = np.moveaxis(more, 0, axis)
    return out


def _together(some: np.ndarray) -> np.ndarray:
    """A number for each set of cells that hang together, at their corners too."""
    full = some.copy()
    full[1:, :-1] |= some[:-1, :-1] & some[1:, 1:]
    full[:-1, :-1] |= some[1:, :-1] & some[:-1, 1:]
    free = np.ones(some.shape, dtype=bool)
    return _patches(full, free, free)


def _follows(
    at: np.ndarray, stick: np.ndarray, own: Own | None
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Which of these points are a head at one end of a stick, if that has one: all that hang
    together from its end on, seen from above, and are nothing larger than it and nothing that lies
    along it. And which way from the stick it is, and how far that way it gets wider."""
    its = at[stick]
    if len(its) < 12 or np.hypot(*np.ptp(its[:, :2], axis=0)) < LONG_M:
        return None
    if len(its) > 2000:  # by some of them first, for most things are no stick
        yaw, _ = _box(some := its[:: len(its) // 1000])
        long, wide = (
            np.ptp(some[:, :2] @ [math.cos(by), math.sin(by)]) for by in (yaw, yaw + math.pi / 2)
        )
        if long < 0.8 * STICK * wide:
            return None
    yaw, _ = _box(its)
    a = np.array([math.cos(yaw), math.sin(yaw)])
    side = np.array([-a[1], a[0]])
    (low, high), (right, left) = _along(its, a), _along(its, side)
    long, wide = high - low, left - right
    if long < max(LONG_M, STICK * wide):
        return None
    s, t, z = at[:, :2] @ a, at[:, :2] @ side, at[:, 2]
    beside = ~stick & ((t < right - CELL_M) | (t > left + CELL_M))
    flank = beside & (t > right - BESIDE_M) & (t < left + BESIDE_M)
    flank &= (s > low + 2 * HEAD_M) & (s < high - 2 * HEAD_M)
    if flank.sum() < 12:
        return None
    floor = float(np.median(z[flank])) + OFF_M
    if float(z[stick].max()) > floor + 2 * REACH_M:
        return None  # it does not lie: it is the wall of something
    rest = ~stick & (t > right - long) & (t < left + long)
    for way, end in ((1.0, high), (-1.0, -low)):
        on = way * s - end
        last = stick & (on > -END_M)
        (r, most), top = _along(at[last], side), float(z[last].max())
        some = rest & (on > -3 * HEAD_M) & (on < long) & (z > max(floor, top - REACH_M))
        some &= beside | (on > -END_M)
        starts = some & (on < END_M) & (t > r) & (t < most)
        if not starts.any() or np.ptp(t[starts]) < MEETS * (most - r):
            continue
        near = float(on[starts].min())
        gap = rest & ~some & (on > STEP_M) & (on < near) & (t > r + STEP_M) & (t < most - STEP_M)
        if gap.sum() > 2:
            continue  # what is under them is seen between the two
        where = np.flatnonzero(some)
        cells = tuple(_cells(at[where]).T)
        full = np.zeros([int(one.max()) + 1 for one in cells], dtype=bool)
        full[cells] = True
        of, head = _together(full)[cells], np.zeros(len(at), dtype=bool)
        head[where[np.isin(of, np.unique(of[starts[where]]))]] = True
        back, far = float(on[head].min()), float(on[head].max())
        one, two = _along(at[head], side)
        if (
            back > -HEAD_M
            and max(far, two - one) < long
            and two - one > max(HEAD * (most - r), wide + 2 * CELL_M)
            and one < r + STEP_M
            and two > most - STEP_M
            and abs(float(z[head].max()) - top) < HEAD_M
            and (own is None or own.has(at[head]).mean() < 1 - MEETS)
        ):
            return head, way * a, end + float(on[head & beside].min())
    return None


def _scraps(part: Part, some: set[int]) -> set[int]:
    """What is too small to be a thing of its own beside a patch: where a round one turns out of
    sight its depth goes so fast that its last pixels hang together no more."""
    most = max(12, 0.03 * part.mask(some).sum())
    beside = part.around(some, steps=True)
    return {n for n in beside if n >= 0 and (part.label == n).sum() <= most}


def _hangs(part: Part, small: set[int], big: set[int]) -> bool:
    """Whether some patches are held up by others alone and stick out from their side, as a handle
    does. What no hand could close round leans there, and is a thing of its own."""
    if GROUND in part.around(small):
        return False
    a, b = part.at[part.mask(small)], part.at[part.mask(big)]
    size = [float(np.ptp(x[:, :2], axis=0).max()) for x in (a, b)]
    if len(a) > 0.35 * len(b) or size[0] > 0.6 * size[1] or _outside(a, b) < 0.5:
        return False
    return not _broad(a, part.pitch)


def _broad(points: np.ndarray, pitch: float) -> bool:
    """Whether something is wider than a hand opens both ways, and full, as a board is. A handle
    that is bent like a bow may be as wide, but has little in its middle. `pitch`: how close its
    points are."""
    off = points.astype(float) - points.mean(axis=0)
    flat = off @ np.linalg.eigh(off.T @ off)[1][:, 1:]
    size, cell = np.ptp(flat, axis=0), max(2 * CELL_M, 3 * pitch)
    full = len(np.unique(np.floor(flat / cell), axis=0)) * cell**2
    return bool(size.min() > OPEN_M and full > FULL * size.prod())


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
class Beside:
    """What stands beside a thing in the way of a finger."""

    off: float
    """How far beside it that begins."""
    top: float | None
    """How high it goes, or None where no camera sees whether something stands there."""
    between: bool = False
    """Whether it stands between the pads of the open hand, and not under a finger."""
    ends: float = 0.0
    """How far beside it what is there goes on without a gap."""


@dataclass
class Lean:
    """Sides that lean in where the pads close on them."""

    by: float
    """How far off upright each is, on average, radians."""
    upright: float | None
    """The height from which on down they stand upright, if they do."""
    size: float
    """How far apart they are there."""


@dataclass
class Grip:
    """The open hand over a thing, straight down, and what it closes on."""

    yaw: float
    """The hand's, radians: the pads close across it."""
    size: float
    middle: np.ndarray
    """How wide the upper part of the thing is between the pads, and the middle of that."""
    at: np.ndarray
    """Where the hand's own middle goes: there too, or as far off as a finger needs for its room."""
    top: float
    """How high it goes there."""
    z: float
    """How high the point between the pads is when they close."""
    left: Beside | None = None
    right: Beside | None = None
    leans: Lean | None = None
    aside: float = 0.0
    since: str = ""
    """How far it is along a long thing from where that balances, and why, for the pilot."""
    widens: bool = False
    """Whether the sides of a long thing draw apart between the pads by more than holds."""
    also: tuple[Beside | None, Beside | None] = (None, None)
    """What stands beside the thing to its left and right and goes between the pads with it: it is
    in `size` then, and `left` and `right` are what is beside that."""
    stuck: str = ""
    """Why all of the hand, or the arm behind it, cannot be there, once `whole_hand` found that."""

    @property
    def place(self) -> tuple[float, np.ndarray, float]:
        return self.size, self.middle, self.yaw

    @property
    def under(self) -> list[bool]:
        """Whether what stands to the left, and to the right, ends under the fingertips."""
        tips = self.z - v.TIP_M
        return [
            one is not None and one.top is not None and one.top < tips
            for one in (self.left, self.right)
        ]

    @property
    def free(self) -> int:
        """0 where both fingers have room, 1 where nobody sees it, 2 where one has not."""
        sides = zip((self.left, self.right), self.under, strict=True)
        met = [one for one, under in sides if one is not None and not under]
        return 2 if any(one.top is not None for one in met) else min(1, len(met))

    @property
    def goes(self) -> bool:
        """Whether nothing is seen in the way of the hand there."""
        return self.free < 2 and not self.stuck


@dataclass
class Hold:
    """How a hand takes a part by itself."""

    grip: Grip
    at: np.ndarray
    """The point between the pads."""
    angles: v.Angles
    """The hand's yaw, pitch and roll."""
    sides: tuple[str, str]
    """What the grip's left and right are for the pilot."""
    begins: np.ndarray | None = None
    """From where the point between the pads goes straight in, once `whole_hand` found that all of
    the hand has room from there on."""


@dataclass
class Piece:
    """The part that the pixel is on, where that hangs on something."""

    length: float
    width: float
    yaw: float
    """How long and wide it is from above, and which way its length runs, radians."""
    top: float
    low: float
    off: float
    """How far it sticks out of what holds it."""
    holds: list[Hold]
    """From above, and from in front of what holds it where that is upright."""
    alone: bool = False
    """Whether it is all of the thing, and what holds it is not counted in."""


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
    grips: list[Grip] = field(default_factory=list)
    """Those from above that go, the better one first (`_worse`)."""
    upper: tuple[float, float, float | None] | None = None
    """How long and wide the upper part is where that is less than the whole, and the height from
    which down it is wider than what the pads close on first, if it is."""
    on: float | None = None
    """How high something goes that stands on it."""
    of_that: bool = False
    """Whether the grips, and the upper part, are that one's: it itself is too wide for the hand."""
    here: bool = False
    """Whether the grip is across what the pixel is on alone: a rim, a wall or a handle."""
    along: list[Hold] = field(default_factory=list)
    """How a hand takes a rim or a wall that leans: from above too, but leaned along it. One
    at the most."""
    slope: float | None = 0.0
    """And how far off upright that leans, radians, or None where it is not seen."""
    slides: float | None = None
    """How far the sides lean in, radians, that the pads would only slide off from above."""
    end: End | None = None
    """The open end of what lies on its side, if one is seen and `along` is the hand in there."""
    opens: End | None = None
    """And that of one on which something stands, as its handle does: no hand in there is named."""
    balance: float = 0.0
    """How far along its length from the middle of its box it should balance, if the grip across it
    is there."""
    sides: list[Side] = field(default_factory=list)
    """Those at its two ends, then those to its left and right."""
    cut: bool = False
    """Whether it goes on outside a picture."""
    whole: bool = True
    """And whether one picture at the least has it whole."""
    crease: bool = False
    """Whether the pixel was in a crease, and this is what is on the nearer side of it."""
    looks: int = 1
    """How many looks show it."""
    rest: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    """What else is seen round it, less the arm as it stood in each picture."""
    fine: float = STEP_M
    """How far apart its points are."""
    moved: bool = False
    """Whether earlier looks show something else here, and so count for nothing."""
    part: Piece | None = None
    head: tuple[np.ndarray, float, float] | None = None
    """Where, at one end of it, a wider part of it begins across a step, and that one's length and
    width."""
    meets: np.ndarray | None = None
    both: tuple[float, float, np.ndarray, float, float] | None = None
    """Where something else begins right beside it, and both's length, width, middle, top and
    lowest."""
    beyond: tuple[float, float] = 0.0, 0.0
    """How much farther than it by itself both go at the end ahead, and at the other."""
    unsure: bool = False
    """Whether it goes on, if both are one, beyond the end that it would balance away from."""
    handed: bool = False
    """Whether the robot's own hand is right at it in the last look, and may be counted in."""
    shifted: Callable[[Grip, float, bool], Grip | None] | None = None
    """One of its grips from above so far ahead along it (`_shifted`)."""
    leant: Hold | None = None
    """The hand leaned over such a grip, if all of it has room there and at none of the others, or
    over what lies flat and thin."""
    level: Top | None = None
    """How far off level its top is, if that is seen."""

    @property
    def told(self) -> list[Grip | Hold]:
        """The grips that the pilot is told: those from above on a part by itself only where it is
        not among the others anyway."""
        out: list[Grip | Hold] = [*self.along, *self.grips]
        if self.part is not None:
            down = not out or not (self.here or self.part.alone)
            out += [one for one in self.part.holds if down or round(one.angles[1]) != 90]
        return out


def grow(
    cameras: Mapping[str, Camera],
    name: str,
    column: int,
    row: int,
    own: Own | None = None,
    looks: Sequence[Earlier] = (),
) -> Thing | str:
    """The thing that a pixel of a camera of the last look shows, or what is there instead. `own` is
    the arm in that look, and `looks` are the pictures of the looks before it."""
    camera, moved, whole = cameras[name], False, None
    deep = float(camera.depth[row, column])
    if (ribbed := _relief(camera, column, row, deep)) is not None:
        cameras = {n: ribbed.filled(eye) for n, eye in cameras.items()}
        looks = [replace(one, camera=ribbed.filled(one.camera)) for one in looks]
        camera = cameras[name]
        deep = float(camera.depth[row, column])
    point = point_at(camera, column, row, deep)
    for span in SPANS_M:
        parts = {name: Part(camera, column, row, deep, span)}
        parts |= {
            n: p for n, eye in cameras.items() if n != name and (p := _part(eye, point, span))
        }
        more, gone = _still(list(parts.values()), own, looks, point, span)
        if gone:
            looks, moved = [one for one in looks if one.look < gone], True
        for one in more:
            if part := _part(one.camera, point, span, earlier=one):
                parts[f"{one.camera.name}, {one.look} before"] = part
        heights, first = _levels(parts.values()), parts[name]
        if ribbed is not None:
            heights = [h for h in heights if not ribbed.bottoms(h)]
        r, c = np.searchsorted(first.rows, row), np.searchsorted(first.columns, column)
        lower = [h for h in heights if h < point[2] - LEVEL_M]
        if (taken := _taken(parts, first, (int(r), int(c)), lower)) is None:
            if whole is not None:
                break
            return "in a crease between surfaces too small to tell apart"
        ours, small, crease = taken
        masks = {name: first.mask(ours)}
        for other in parts:
            if other != name:
                masks[other] = _same(first, masks[name], parts[other])
                masks[name] = masks[name] | _same(parts[other], masks[other], first)
        head, goes_on, leaves = None, False, _leaves(parts, masks)
        if not (small or leaves):
            head, goes_on = _with_head(parts, masks, own)
        now = parts, heights, first, masks, more, taken, moved, head
        if not leaves and (whole is None or head is not None):
            whole = now  # else the narrower look, for in a wider one small steps are none
        if whole is not None and not goes_on:
            break
    if whole is None:
        whole = now
        if any(abs(h - point[2]) <= LEVEL_M for h in heights):
            height = f"{round(float(point[2]), 3) + 0.0:.3f}"
            return f"a level surface at z {height} that goes on for {100 * span:.0f} cm and more"
    parts, heights, first, masks, more, (ours, small, crease), moved, head = whole
    eyes = [*((eye, own) for eye in cameras.values()), *((one.camera, one.own) for one in more)]
    out = _measured(eyes, parts, masks, heights, point)
    out.level = _level(parts, masks)
    out.crease, out.moved, out.head = crease, moved, head
    out.grips = [_named(grip, own) for grip in out.grips if not _slides(grip, out)]
    low = out.low if out.stands is None else out.stands
    sure = [g for g in out.grips if g.free < 2 and _widest(g, out.points) <= SURE_M]
    if not (sure or out.here or out.of_that):  # is it hollow, and does it lie?
        end = _opens(parts, masks, out)
        if end and (hold := _into(end, eyes, own, low, first.pitch)):
            out.end, out.along = end, [hold]
            if end.seen:
                out.grips = []
    if out.of_that:
        out.opens = _opens(parts, masks, out)
    if out.grips and not out.of_that and out.end is None:
        round_ = out.middle if out.here and out.round_ else None
        slope, along = _leaned(out.grips[0], eyes, own, out.points, round_, low, first.pitch)
        out.along = [] if along is None else [along]
        if out.here or out.along:
            out.slope = slope
        if out.along or (out.here and math.degrees(slope or 0.0) > OFF_DEG):
            del out.grips[0]
    if small or out.stands is None:
        mask = first.mask(small or ours)
        its = {n: mask if n == name else _same(first, mask, p) for n, p in parts.items()}
        seen = [p.edged(its[n] & ~p.creased) for n, p in parts.items()]  # less where it hangs on
        ground = out.stands
        if ground is None:  # it hangs in the air: over the level surface that is seen under it
            ground = max((h for h in heights if h < out.low), default=-math.inf)
        out.part = _piece(eyes, own, first, small or ours, np.concatenate(seen), ground)
        if out.part is not None:
            out.part.alone = not small
            if len(out.part.holds) > 1 and (out.here or out.part.alone):  # among these is that grip
                out.grips, out.here, out.along, out.end = [], False, [], None
    return out


def _relief(camera: Camera, column: int, row: int, deep: float) -> relief.Relief | None:
    """The surface with grooves in it that a pixel is on, if it is on one."""
    part = Part(camera, column, row, deep, SPANS_M[0])
    if part.empty:
        return None
    r, c = np.searchsorted(part.rows, row), np.searchsorted(part.columns, column)
    return relief.at(part, (int(r), int(c)))


def _part(
    camera: Camera,
    point: np.ndarray,
    span: float,
    fine: int = FINE,
    earlier: Earlier | None = None,
) -> Part | None:
    """The picture of a camera round a point, if that is in front of it and in its picture."""
    u, w, z = (float(x) for x in _pixels(camera, point))
    if not z > 0.05 or (part := Part(camera, u, w, z, span, fine, earlier)).empty:
        return None
    return part


def _still(
    now: Collection[Part],
    own: Own | None,
    looks: Sequence[Earlier],
    point: np.ndarray,
    span: float,
) -> tuple[list[Earlier], int]:
    """The earlier pictures that show something round a point which none after them does. And the
    first look, if any, that does not go with the last: it and all before it are of another time."""
    seen, eyes, out = [], [part.camera for part in now], list[Earlier]()
    for part in now if looks else ():
        at = part.at[::COARSE, ::COARSE][part.seen[::COARSE, ::COARSE]]
        seen.append((part.camera, at if own is None else at[~own.has(at)]))
    for one in looks:
        if (rough := _part(one.camera, point, span, FINE // COARSE, one)) is None:
            continue
        at = rough.at[rough.seen]
        if not same(one.camera, at, seen):
            return [other for other in out if other.look < one.look], one.look
        if (~_in_view(eyes, at, NEW_M)).sum() > NEW * len(at):
            eyes.append(one.camera)
            out.append(one)
    return out, 0


def _taken(
    parts: dict[str, Part], first: Part, at: tuple[int, int], lower: list[float]
) -> tuple[set[int], set[int], bool] | None:
    """Cut the pictures into patches, and take those that are the thing at a pixel of the first, and
    of these the part that the pixel is on, where that hangs on the rest. And whether the pixel is
    in a crease, where the thing is the one on its nearer side."""
    for over in CREASES_M:
        out = None
        for _ in range(3):
            for part in parts.values():
                part.split(lower, over)
            if (number := int(first.label[at])) < 0:
                break
            ours, small = _whole(first, number)
            ground = [h for h in lower if not first.holds(ours, h)]
            if len(ground) == len(lower):
                out = ours, small, bool(first.creased[at])
                break
            lower = ground
        if out is not None and not out[2]:
            break
    return out


def _opens(parts: Mapping[str, Part], masks: Mapping[str, np.ndarray], out: Thing) -> End | None:
    """The open end of a thing that lies. Where no camera looks in there it is only guessed, for a
    round that lies. Such a one has no plane on top (`top.py`), so what has one stands, if only on
    its head: one that did was told as one that lies. And it is as high as the circle is across that
    goes through its edge (`ROUND`), and has no neck at either end. What is long is open at an end
    of its length, and not at its side, where a camera looks through a handle."""
    end = open_end(parts, masks, out.points)
    ahead = np.array([math.cos(out.yaw), math.sin(out.yaw)])
    if end is None or (out.length > ALONG[0] * out.width and abs(end.out @ ahead) < ALONG[1]):
        return None
    if end.seen:
        return end
    flat = out.stands is not None and end.wall[2] - out.stands < ROUND * end.across
    off = out.points[:, :2] - end.foot
    along, across = off @ end.out, off @ [-end.out[1], end.out[0]]
    beyond = float(along.max() - (end.wall[:2] - end.foot) @ end.out) - HOLD_M
    foot = float(np.ptp(across[along < along.min() + NECK_M[1]]))
    neck = beyond > NECK_M[0] or foot < NECK * out.width
    return None if flat or neck or out.level is not None else end


def _level(parts: Mapping[str, Part], masks: Mapping[str, np.ndarray]) -> Top | None:
    """The plane of a thing's top, by the last look alone if that shows it: what leans a little may
    lean more by now than it did in the looks before."""
    seen = [(part.look, part.at[masks[name]]) for name, part in parts.items()]
    now = np.concatenate([at for look, at in seen if not look])
    if (found := top_of(now)) is not None or not any(look and len(at) for look, at in seen):
        return found
    return top_of(np.concatenate([at for _, at in seen]))


def _measured(
    eyes: Sequence[tuple[Camera, Own | None]],
    parts: dict[str, Part],
    masks: dict[str, np.ndarray],
    heights: list[float],
    point: np.ndarray,
) -> Thing:
    points = np.concatenate([p.edged(masks[n]) for n, p in parts.items()])
    out = Thing(points, [n for n in parts if masks[n].any()])
    out.looks = len({parts[n].look for n in out.cameras})
    cut = [_cut(n, parts, masks) for n in parts if masks[n].any()]
    out.cut, out.whole = any(cut), not all(cut)
    out.top, out.low = float(points[:, 2].max()), float(points[:, 2].min())
    out.yaw, uneven = _box(points)
    out.round_ = uneven < 0.08
    ahead = np.array([math.cos(out.yaw), math.sin(out.yaw)])
    left = np.array([-ahead[1], ahead[0]])
    (a0, a1), (b0, b1) = _along(points, ahead), _along(points, left)

    # it stands on the level surface that it meets, or else on the highest one beside it that is not
    # over the lowest of it
    round_it = [p.at[p.seen & ~masks[n]] for n, p in parts.items()]
    others, now = np.concatenate(round_it), eyes[0][1]
    out.rest = np.concatenate(  # an earlier look shows nothing of its own hand (`Part`)
        [
            at if now is None or p.look else at[~now.has(at)]
            for at, p in zip(round_it, parts.values(), strict=True)
        ]
    )
    out.fine = max(p.pitch for n, p in parts.items() if masks[n].any())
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
        side = Side(
            math.atan2(way[1], way[0]), _hidden([eye for eye, _ in eyes], points, way, ground)
        )
        if side.hidden > SEEN_M:
            side.added = min(_rounding(points, way, _down(parts, masks, way)), side.hidden)
        out.sides.append(side)
    more = [side.added for side in out.sides]
    a0, a1, b0, b1 = a0 - more[1], a1 + more[0], b0 - more[3], b1 + more[2]
    out.length, out.width = a1 - a0, b1 - b0
    out.middle = ahead * (a0 + a1) / 2 + left * (b0 + b1) / 2

    name = out.cameras[0]
    part = parts[name]
    on = [p.at[p.mask(_on(p, masks[n], points, None if p.look else now))] for n, p in parts.items()]
    beside_ = partial(_beside, eyes, part.pitch)
    whole = points
    if len(over := np.concatenate(on)):
        out.on, whole = float(over[:, 2].max()), np.concatenate((points, over))
        out.of_that = min(out.length, out.width) > OPEN_M
    if out.on is None and (begins := _begins(part, masks[name], points)):
        out.meets, some = begins
        out.both = _both(some)
        (low, high), (one, two) = _along(some, ahead), _along(points, ahead)
        out.beyond = high - two, one - low
    _gripped(out, whole if out.of_that else points, whole, beside_, ground)
    if out.of_that and not out.grips:  # what stands on it is lower than the pads are deep
        _gripped(out, over, whole, beside_, ground)
    if not out.grips:
        most = min(OPEN_M, out.width - NARROWER_M)
        if here := _narrow(points, point, part.pitch, most, beside_, ground):
            out.grips, out.here, out.of_that, out.upper = [here], True, False, None
            out.shifted = None
    far = 0.0 if out.meets is None else abs(float((out.meets[:2] - out.middle) @ ahead))
    if out.unsure or far > AT_END * out.length / 2:
        out.balance = 0.0  # what begins there may be more of it
        for grip in out.grips:
            grip.aside = 0.0
    if out.meets is None and out.on is None:  # it may begin on a side that only others show
        axes = np.array([[*ahead, 0.0], [*left, 0.0], [0.0, 0.0, 1.0]]).T
        low, high = (points @ axes).min(axis=0), (points @ axes).max(axis=0)
        for n in out.cameras[1:]:
            if begins := _begins(parts[n], masks[n], points):
                its = begins[1] @ axes
                if max(*(its.max(axis=0) - high), *(low - its.min(axis=0))) > BEYOND_M:
                    out.meets, out.both = begins[0], _both(begins[1])
                    break
    return out


def _begins(
    part: Part, mask: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Where in a picture something begins right beside a thing, across a crease or a small step,
    and the points of both."""
    ours = set(np.unique(part.label[mask]).tolist())
    met = {n: where for n, where in part.around(ours, steps=True).items() if n >= 0}
    if sum(map(len, met.values())) < 4:
        return None
    some = np.concatenate((points, part.edged(part.mask(ours | set(met)))))
    return np.median(np.concatenate(list(met.values())), axis=0), some


def _both(some: np.ndarray) -> tuple[float, float, np.ndarray, float, float]:
    """How long and wide the box round these points is, its middle, its top and its foot."""
    yaw, _ = _box(some)
    way = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    long, wide = _along(some, way[0]), _along(some, way[1])
    middle = np.array([sum(long) / 2, sum(wide) / 2]) @ way
    top, low = float(some[:, 2].max()), float(some[:, 2].min())
    return long[1] - long[0], wide[1] - wide[0], middle, top, low


def _cut(name: str, parts: Mapping[str, Part], masks: Mapping[str, np.ndarray]) -> bool:
    """Whether the thing goes on outside a picture, and no other shows how: that place itself, or
    what of the thing is right over it."""
    at = parts[name].at[masks[name] & parts[name].border(whole=True)]
    shown, flat = np.zeros(len(at), dtype=bool), np.array([1.0, 1.0, 0.0])
    for other, part in parts.items():
        if other != name:
            pixel, ok = part.shows(at)
            inner = ~part.border(whole=True, wide=3)
            shown |= ok & inner.ravel()[pixel]
            its, left = part.at[masks[other] & inner], np.flatnonzero(~shown)
            shown[left] = nearest(flat * its, flat * at[left], 2 * OVER_IT_M)[0] < OVER_IT_M
    return not shown.all()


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


def _hidden(cameras: Iterable[Camera], points: np.ndarray, way: np.ndarray, ground: float) -> float:
    """How far past the last of a thing that is seen, along a way, it can go on unseen: up to where
    the ground is seen again behind it, wherever along that side this is farthest."""
    t, s = points[:, :2] @ way, points[:, :2] @ np.array([-way[1], way[0]])
    edge = []
    for share in (0.1, 0.3, 0.5, 0.7, 0.9):
        lane = np.abs(s - (s.min() + share * np.ptp(s))) <= 0.003
        if lane.any():
            edge.append(points[lane][int(np.argmax(t[lane]))])
    if not edge:  # two walls may be all that is seen of something open, with nothing between them
        edge.append(points[int(np.argmax(t))])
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


def _on(part: Part, mask: np.ndarray, points: np.ndarray, own: Own | None) -> set[int]:
    """What stands on a thing, a part of it beyond a crease, as a cap is, or another: it meets the
    thing near its top, goes up from there, and is not beside it. The hand over it does not, nor
    what that holds."""
    ours = set(np.unique(part.label[mask]).tolist())
    out: set[int] = set()
    top = float(points[:, 2].max())
    while ours:
        new = set()
        for n, where in part.around(ours | out, steps=True).items():
            at = part.at[part.label == n]
            if n < 0 or np.median(where[:, 2]) < top - ON_M or at[:, 2].max() < top + 0.002:
                continue
            if own is not None and own.has(at).mean() > 0.5:
                continue
            if _outside(at, points) < 0.3:
                new.add(n)
        if not new:
            break
        out |= new
        top = max(top, float(part.at[part.mask(new)][:, 2].max()))
    return out


def _gripped(
    out: Thing,
    points: np.ndarray,
    whole: np.ndarray,
    beside: Callable[..., Beside | None],
    ground: float,
) -> None:
    """How the hand closes from above on some points, which are of a whole: across a long thing
    about where it balances, else on the upper part."""
    out.shifted = partial(_shifted, out, points, whole, beside, ground)
    a, off = np.array([math.cos(out.yaw), math.sin(out.yaw)]), 0.0
    nearest: Grip | None = None
    if out.length >= max(LONG_M, LONG * out.width) and not out.of_that:
        off = _balance(points, a) - float(out.middle @ a)
        if abs(off) <= BALANCE_M:
            off = 0.0
        elif out.beyond[off > 0] > BEYOND_M:  # with that it would balance on the other side
            off, out.unsure = 0.0, True
        more = out.sides[3].added, out.sides[2].added
        s, t = ((points[:, :2] - out.middle) @ way for way in (a, np.array([-a[1], a[0]])))
        widens = partial(_widens, s, t, points[:, 2])

        def across(on: float, over: float | None = None) -> Grip | None:
            """The grip there, if down to its lowest it goes between the pads."""
            lane = np.abs(s - on) <= PAD_M
            if not lane.any() or np.ptp(t[lane]) > OPEN_M:
                return None
            there, middle = points[lane], out.middle + on * a
            grip = _grip(there, there, out.yaw, middle, beside, ground, more, over)
            if grip is not None:
                grip.aside, grip.widens = abs(on - off), widens(on) != 0
                grip.since = "since its sides widen there"
            return grip

        on = off
        if 0 < abs(by := widens(off)) < math.inf:  # the narrower side first, where two are as near
            far, most = np.arange(STRIDE_M, FARTHER_M, STRIDE_M), max(out.length / 4, abs(off))
            places = off + np.outer(far, np.array([-1.0, 1.0]) * math.copysign(1.0, by)).ravel()
            on = next((x for x in places.tolist() if abs(x) <= most and not widens(x)), off)
        last = out.length / 2 - PAD_M
        if grip := across(on) or across(off):
            higher = _higher(grip, partial(across, on))
            out.grips, out.balance = [higher or grip], off
            shut = grip.free > 1 or any(grip.also)
            if shut and (other := _farther(across, on, last)):
                other.since = "since they have none there"
                if grip.free < 2:
                    other.since = "since more than it goes between them there"
                out.grips.insert(1 if higher else 0, other)
            return
        at, wide_ = _slices(points, a)  # it balances in its wide end: right beside that
        goes = at[wide_ < OPEN_M] - float(out.middle @ a)
        if len(goes):
            nearest = _farther(across, float(goes[np.argmin(np.abs(goes - off))]), last)
    upper = points[points[:, 2] >= float(points[:, 2].max()) - UPPER_M]
    yaw, uneven = _box(upper)
    b = np.array([math.cos(yaw), math.sin(yaw)])
    c = np.array([-b[1], b[0]])
    ends = _along(upper, b), _along(upper, c)
    long, wide = (high - low for low, high in ends)
    if wide < THIN_M:  # one side of something, as a wall shows it whose other side is hidden
        return
    less = long < out.length - NARROWER_M or wide < out.width - NARROWER_M
    if less:
        middle, side, round_ = b * sum(ends[0]) / 2 + c * sum(ends[1]) / 2, [0.0] * 4, uneven < 0.08
    else:
        yaw, middle, round_ = out.yaw, out.middle, out.round_
        side = [one.added for one in out.sides]  # what is counted in beyond an edge that is seen
    for by in (0, 90, 45, 135) if round_ else (0, 90):
        more = {0: (side[3], side[2]), 90: (side[0], side[1])}.get(by, (0.0, 0.0))
        turned = partial(_grip, upper, whole, yaw + math.radians(by), middle, beside, ground, more)
        if grip := turned():
            out.grips.append(_higher(grip, turned) or grip)
    out.grips = sorted(out.grips, key=_worse)[:2]
    if nearest is not None and not any(
        grip.free < 2 and abs(float((grip.at - out.middle) @ a) - off) < nearest.aside
        for grip in out.grips
    ):
        nearest.since = "since it is too wide for the hand there"
        out.grips, out.balance = [nearest], off
    if less:  # and from which height down it is wider than what the pads close on
        size, at, turn = (wide, middle, yaw) if not out.grips else out.grips[0].place
        off_ = (whole[:, :2] - at) @ np.array([-math.sin(turn), math.cos(turn)])
        lower = whole[np.abs(off_) - size / 2 > WIDER_M, 2]
        out.upper = long, wide, float(lower.max()) if len(lower) else None


def _widens(s: np.ndarray, t: np.ndarray, z: np.ndarray, on: float) -> float:
    """By how much what the pads close on so far along a thing is wider at one edge of them than at
    the other, if that is too much for them to hold it: `s` is how far along it each of its points
    is, and `t` how far across."""
    lane = np.abs(s - on) <= PAD_M
    if not lane.any():
        return math.inf
    lane &= z >= z[lane].max() - UPPER_M
    wide = np.ptp(_ends(t[lane], s[lane] - on), axis=1)
    by = float(wide[-1] - wide[0])
    return by if abs(by) > 2 * SLANT_M else 0.0


def _shifted(
    out: Thing,
    points: np.ndarray,
    whole: np.ndarray,
    beside: Callable[..., Beside | None],
    ground: float,
    grip: Grip,
    by: float,
    look: bool,
) -> Grip | None:
    """One of a thing's own grips from above so far ahead along it, or behind, if the thing goes
    between the pads there and does not slide out of them. With `look` it is also looked whether
    something stands in the way of a finger there, which takes longer."""
    a = np.array([math.cos(grip.yaw), math.sin(grip.yaw)])
    s, t = ((points[:, :2] - grip.middle) @ way for way in (a, np.array([-a[1], a[0]])))
    lane = np.abs(s - by) <= PAD_M
    if not s.min() + PAD_M <= by <= s.max() - PAD_M or not lane.any():
        return None
    deep = points[:, 2] >= points[lane, 2].max() - GRIP_M - v.TIP_M
    if np.ptp(t[lane & deep]) > OPEN_M or _widens(s, t, points[:, 2], by):
        return None
    more = 0.0, 0.0
    if out.upper is None:  # else it closes on the upper part, and what is counted in is lower
        ahead, behind, left, right = (side.added for side in out.sides)
        turned = round((grip.yaw - out.yaw) / (math.pi / 2)) % 4
        more = ((right, left), (ahead, behind), (left, right), (behind, ahead))[turned]
    eyes = beside if look else lambda *_: None
    one = _grip(points, whole, grip.yaw, grip.middle + by * a, eyes, ground, more)
    if one is None or one.free > 1 or (any(one.also) and not any(grip.also)):
        return None
    if one.leans and (not grip.leans or math.degrees(one.leans.by) > SLIDES_DEG):
        return None
    if not grip.since and np.hypot(*(grip.at - out.middle)) > FAR_M:
        return one  # which was beside where the whole balances by itself
    one.aside, one.since = abs(by), "since all of the hand has none there"
    if out.balance or grip.aside:
        at = out.middle + out.balance * np.array([math.cos(out.yaw), math.sin(out.yaw)])
        one.aside = abs(float((one.at - at) @ a))
    return one


def _slices(points: np.ndarray, way: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How wide something is from place to place along its length."""
    along, across = points[:, :2] @ way, points[:, :2] @ np.array([-way[1], way[0]])
    n = ((along - along.min()) / SLICE_M).astype(int)
    low, high = np.full(n.max() + 1, np.inf), np.full(n.max() + 1, -np.inf)
    np.minimum.at(low, n, across)
    np.maximum.at(high, n, across)
    at, seen = along.min() + SLICE_M * (np.arange(len(low)) + 0.5), np.isfinite(low)
    return at, np.interp(at, at[seen], (high - low)[seen])


def _balance(points: np.ndarray, way: np.ndarray) -> float:
    """How far along its length a long thing should balance."""
    at, wide = _slices(points, way)
    weighs = wide**HEAVIER
    return float((at * weighs).sum() / weighs.sum())


def _higher(grip: Grip, again: Callable[[float], Grip | None]) -> Grip | None:
    """The same grip with the fingertips over what stands in their way, or would go between the pads
    too, if the ends of the pads still cover enough of the thing: `again` takes how high that is."""
    met = (*grip.also, grip.left, grip.right)
    if grip.free < 2 and not any(grip.also):
        return None
    over = max(one.top for one in met if one is not None and one.top is not None) + CLEAR_M
    if grip.top - over < ENOUGH_M or (out := again(over)) is None or out.free or any(out.also):
        return None
    left, right = (one if one is not None and one.top is not None else None for one in met[2:])
    return replace(out, left=grip.also[0] or left, right=grip.also[1] or right)


def _farther(across: Callable[[float], Grip | None], on: float, most: float) -> Grip | None:
    """The grip at the nearest place along a long thing where both fingers have room, so far on that
    the hand over them has some too: towards the thing's middle before the other way, where it gets
    heavier. One where its sides widen is taken if there is no other."""
    slides: Grip | None = None
    far = np.arange(STRIDE_M, FARTHER_M - THICKER_M, STRIDE_M)
    ways = [(float(by), way) for by in far for way in (1, -1)]
    ways.sort(key=lambda one: round(one[0] + HEAVY_M * (one[1] * on > 0), 4))
    for by, way in ways:
        near, there = (on + way * (by + more) for more in (0.0, THICKER_M))
        if max(abs(near), abs(there)) > most or (first := across(near)) is None or first.free:
            continue
        if (grip := across(there)) is not None and not (grip.free or any(grip.also)):
            if not grip.widens:
                return grip
            slides = slides or grip
    return slides


def _worse(grip: Grip) -> tuple[bool, bool, bool, bool, int, float]:
    """What puts one grip behind another: a finger that has no room, something else that the pads
    close on as well, sides that they slide off, that only their ends hold, a finger whose room
    nobody sees, and its width."""
    leans, size = grip.leans is not None, round(grip.size, 2)
    return grip.free > 1, any(grip.also), leans, any(grip.under), grip.free, size


def _grip(
    points: np.ndarray,
    whole: np.ndarray,
    yaw: float,
    middle: np.ndarray,
    beside: Callable[..., Beside | None],
    ground: float,
    more: tuple[float, float] = (0.0, 0.0),
    over: float | None = None,
    hangs: bool = False,
) -> Grip | None:
    """The hand with a yaw over a place, closed on what is between the pads there, if that fits:
    `more` is what is counted in to the right and to the left. Of what hangs in the air the pads
    take the middle where it is lower than they go. With `over` the fingertips are at that height,
    and not as low as they go, if the sides that they close on are upright there."""
    a, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    strip = points[np.abs((points[:, :2] - middle) @ a) <= PAD_M]
    if not len(strip):
        return None
    top = float(strip[:, 2].max())
    low, high = _along(strip[strip[:, 2] >= (top - UPPER_M if over is None else over)], left)
    if over is not None:
        upper = _along(strip[strip[:, 2] >= min(top, over + UPRIGHT_M)], left)
        if upper[0] - low + high - upper[1] > 2 * EVEN_M:
            return None
    under = whole[np.abs((whole[:, :2] - middle) @ a) <= PAD_M]
    deep = min(GRIP_M, (top - float(under[:, 2].min())) / 2) if hangs else GRIP_M
    ends = low - more[0], high + more[1]
    grip = _closed(yaw, a * float(middle @ a), ends, top, beside, ground, deep, over)
    if grip is not None and over is None:
        grip.leans = _leaning(under, left, top)
    return grip


def _widest(grip: Grip, points: np.ndarray) -> float:
    """How wide a thing is between the pads, all the way down."""
    a, off = np.array([math.cos(grip.yaw), math.sin(grip.yaw)]), points[:, :2] - grip.at
    across = off[np.abs(off @ a) <= PAD_M] @ [-a[1], a[0]]
    return float(np.ptp(across)) if len(across) else grip.size


def _slides(grip: Grip, thing: Thing) -> bool:
    """Whether the pads would only slide off what they meet there, which the thing then notes."""
    if (lean := grip.leans) is None or math.degrees(lean.by) <= SLIDES_DEG:
        return False
    if lean.upright is not None and max(lean.size, _widest(grip, thing.points)) <= ROUND_M:
        return False
    thing.slides = max(lean.by, thing.slides or 0.0)
    return True


def _leaning(strip: np.ndarray, left: np.ndarray, top: float) -> Lean | None:
    """Whether the sides of what is between the pads lean in where these close 2 cm under its top:
    whether it gets wider all the way down there, and not by one step."""
    t, deep = strip[:, :2] @ left, top - strip[:, 2]
    order = np.argsort(deep)
    t, deep = t[order], deep[order]
    wide = np.maximum.accumulate(t) - np.minimum.accumulate(t)

    def more(at: float) -> tuple[float, float, float]:
        """How wide it is down to there, and by how much more over half a pad to there and on."""
        up, here, down = (
            float(wide[max(0, int(np.searchsorted(deep, x, side="right")) - 1)])
            for x in (at - PAD_HALF_M, at, at + PAD_HALF_M)
        )
        return here, here - up, down - here

    _, above, below = more(GRIP_M)
    if min(above, below) <= LEANS_M:
        return None
    by = math.atan2((above + below) / 2, 2 * PAD_HALF_M)
    for at in np.arange(GRIP_M, float(deep[-1]) + PAD_HALF_M, 0.002):
        size, above, below = more(float(at))
        if below <= LEANS_M:
            return Lean(by, top - float(at), size + below)
    return Lean(by, None, 0.0)


def _closed(
    yaw: float,
    at: np.ndarray,
    ends: tuple[float, float],
    top: float,
    beside: Callable[..., Beside | None],
    ground: float,
    deep: float = GRIP_M,
    over: float | None = None,
) -> Grip | None:
    """The hand closed on what goes from one to the other end to the left of a place, so deep under
    its top or with its tips `over` a height, if it goes between the pads and is more than one side
    of something. What begins right beside it and goes between them too they close on as well."""
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    if not THIN_M <= ends[1] - ends[0] <= OPEN_M:
        return None
    z = max(top - deep, ground + v.TIP_M) if over is None else over + v.TIP_M
    level = z - v.TIP_M + OVER_M if over is None else over, z + WIDE_M

    def closed(ends: tuple[float, float], to: float = 0.0) -> Grip:
        """The hand so far to the left of the middle between two ends."""
        size, middle = ends[1] - ends[0], at + left * sum(ends) / 2
        one = beside(at + left * ends[1], left, size / 2 - to, level)
        other = beside(at + left * ends[0], -left, size / 2 + to, level)
        return Grip(yaw, size, middle, middle + left * to, top, z, one, other)

    def placed(ends: tuple[float, float]) -> Grip:
        """The hand over the middle, or as far beside it as a finger lacks for its room."""
        grip, size = closed(ends), ends[1] - ends[0]
        met = [one is not None and one.top is not None for one in (grip.left, grip.right)]
        if sum(met) == 1:  # one finger has no room: away from what is there, if that is enough
            there, way = (grip.left, -1) if met[0] else (grip.right, 1)
            assert there is not None and there.top is not None
            across = v.HAND_ACROSS_CM if there.top > level[1] else v.TIPS_ACROSS_CM
            lacks = across / 200 - size / 2 - there.off
            to = lacks + SPARE_M
            if lacks <= ASIDE_M and to <= OPEN_M / 2 - size / 2 - WITHIN_M:
                other = closed(ends, way * to)
                return other if other.free < grip.free else grip
        return grip

    grip = placed(ends)
    one, other = (
        some if some is not None and some.top is not None and some.off <= NEXT_M else None
        for some in (grip.left, grip.right)
    )
    both = ends[0] - (other.ends if other else 0.0), ends[1] + (one.ends if one else 0.0)
    if (one or other) and both[1] - both[0] <= OPEN_M and (wider := placed(both)).free < 2:
        return replace(wider, also=(one, other))
    return grip


def _turn(way: np.ndarray, shuts: np.ndarray) -> np.ndarray:
    """How a hand is turned that points one way and whose pads shut along another, 3 by 3."""
    return np.column_stack((way, shuts, np.cross(way, shuts)))


def _named(grip: Grip, own: Own | None) -> Grip:
    """The same grip from above by that one of its two equal yaws to which the hand has less to turn
    from how it is turned now. Where nobody knows that, by the one over -90 and up to 90 degrees."""
    yaw = math.radians(90 - (90 - math.degrees(grip.yaw)) % 180)
    down, left = np.array([0.0, 0.0, -1.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    if own is not None and not own.nearer(_turn(down, left), _turn(down, -left)):
        yaw = math.radians(v._wrapped(yaw + math.pi))
    if math.cos(yaw - grip.yaw) < 0:
        also = grip.also[::-1]
        return replace(grip, yaw=yaw, left=grip.right, right=grip.left, also=also)
    return replace(grip, yaw=yaw)


def _narrow(
    points: np.ndarray,
    spot: np.ndarray,
    pitch: float,
    most: float,
    beside: Callable[..., Beside | None],
    ground: float,
) -> Grip | None:
    """The grip across what a point of a thing is on, where that alone is no wider than `most` and
    has its sides about along the pads: a slanted cut across a corner is none."""

    def across(yaw: float, low: float) -> tuple[float, float, float, float]:
        """From where to where it goes to the left of a yaw above a height, with no gap, its top,
        and by how much one of these ends is farther at one edge of the pads than at the other."""
        a = np.array([math.cos(yaw), math.sin(yaw)])
        off = points[:, :2] - spot[:2]
        lane = (points[:, 2] >= low) & (np.abs(off @ a) <= PAD_M)
        t = off[lane] @ np.array([-a[1], a[0]])
        order = np.argsort(t)
        t, s, z = t[order], (off[lane] @ a)[order], points[lane, 2][order]
        runs = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > THIN_M + 1.5 * pitch) + 1)
        run = min(runs, key=lambda some: max(t[some[0]], -t[some[-1]], 0.0))
        slant = float(np.ptp(_ends(t[run], s[run]), axis=0).max())
        return float(t[run[0]]), float(t[run[-1]]), float(z[run].max()), slant

    low, turns = float(spot[2]) - 0.01, np.radians(np.arange(0.0, 180.0, 10.0))
    for _ in range(2):
        cuts = [(yaw, *across(yaw, low)) for yaw in turns]
        fit = [(b - a, yaw, top) for yaw, a, b, top, slant in cuts if slant <= SLANT_M + pitch]
        if not fit or min(fit)[0] > most:
            return None
        _, yaw, top = min(fit)
        turns = yaw + np.radians(np.arange(-8.0, 8.1, 2.0))
    return _closed(yaw, spot[:2], across(yaw, top - UPPER_M)[:2], top, beside, ground)


def _ends(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """From where to where some points go to the left, `t`, in each third of the pads' width: they
    are `s` along the hand's yaw from its middle."""
    thirds = np.rint(s / (PAD_M / 1.5))
    return np.array([(t[thirds == n].min(), t[thirds == n].max()) for n in np.unique(thirds)])


def _slope(points: np.ndarray, grip: Grip, round_: np.ndarray | None) -> tuple[float, float] | None:
    """How a wall leans that a hand from above would close on, if that is seen: by how much it goes
    to the left for each metre down, and how far to the left of the grip's middle it is at the
    pads' height. Of something round all of its wall counts, and else what is there."""
    left, off = np.array([-math.sin(grip.yaw), math.cos(grip.yaw)]), points[:, :2] - grip.middle
    t, deep, pads = off @ left, grip.top - points[:, 2], grip.top - grip.z
    lane = (np.abs(off @ [left[1], -left[0]]) <= PAD_M) & (np.abs(t) <= grip.size / 2 + 0.001)
    way = 1.0
    if round_ is not None:  # as if all of it were there: how much farther out than the grip it is
        out = grip.middle - round_
        way = math.copysign(1.0, float(out @ left))
        t = np.linalg.norm(points[:, :2] - round_, axis=1) - np.linalg.norm(out)
        lane = np.ones(len(t), dtype=bool)
    lane &= (deep >= 0) & (deep <= pads + PAD_HALF_M + LAYER_M)
    t, n, mids = t[lane], (deep[lane] / LAYER_M).astype(int), []
    for layer in np.unique(n):
        its = t[n == layer]
        if round_ is not None:  # and not what is inside it
            its = its[np.abs(its - np.percentile(its, 90)) <= WALL_M / 2]
        mids.append((LAYER_M * (layer + 0.5) - pads, float(its.min() + its.max()) / 2))
    # where the pads are, or what is seen of it over that
    near = [one for one in mids if abs(one[0]) <= PAD_HALF_M + LAYER_M]
    near = near if len(near) >= 4 else [one for one in mids if one[0] >= LAYER_M - pads]
    if len(near) < 4:
        return None
    down, mid = np.array(near).T
    on = np.zeros(len(near), dtype=bool)
    for one in range(len(near) - 1):
        for by in (mid[one + 1 :] - mid[one]) / (down[one + 1 :] - down[one]):
            its = np.abs(mid - mid[one] - by * (down - down[one])) <= BENT_M * math.hypot(1.0, by)
            on = its if its.sum() > on.sum() else on
    if on.sum() < 4 or 2 * on.sum() <= len(on):
        return None
    by, there = np.polyfit(down[on], mid[on], 1)
    return way * float(by), way * float(there)


def _leaned(
    grip: Grip,
    eyes: Sequence[tuple[Camera, Own | None]],
    now: Own | None,
    points: np.ndarray,
    round_: np.ndarray | None,
    ground: float,
    pitch: float,
) -> tuple[float | None, Hold | None]:
    """How far a wall that a hand from above would close on leans, radians, if that is seen, and how
    a hand takes it that leans along it, as far as both of its open fingers have room for that."""
    if (found := _slope(points, grip, round_)) is None:
        return None, None
    lean, left = math.atan(abs(found[0])), np.array([-math.sin(grip.yaw), math.cos(grip.yaw)])
    if lean < math.radians(WALL_DEG):
        return lean, None
    # a hand from above closes on no more of a wall than its thickness and how far it leans out;
    # the rim of what is round is one however far it leans, as that of something flat does
    wide = UPPER_M * abs(found[0]) + WALL_M + SPARE_M
    if round_ is None and (lean > math.radians(TOP_DEG) or grip.size > wide):
        return None, None
    down, along = math.copysign(1.0, found[0]) * left, np.array([left[1], -left[0]])
    far, level = (
        OPEN_M / 2 + FINGER_M,
        np.array([*(grip.middle + found[1] * left), grip.top - GRIP_M]),
    )
    box = np.array(
        [
            [*(level[:2] + down * t + along * s), z]
            for t in (-far, far)
            for s in (-PAD_M, PAD_M)
            for z in (ground, grip.top)
        ]
    )
    seen = _shown(
        eyes, box, FINER_M, lambda some: np.abs((some[:, :2] - level[:2]) @ along) <= PAD_M
    )
    seen = seen[seen[:, 2] > ground + 0.001]

    def room(at: np.ndarray) -> float | None:
        """How many degrees less than the wall a hand has to lean for both of its open fingers to be
        free to close."""
        t, z = (seen[:, :2] - at[:2]) @ down, seen[:, 2] - at[2]
        for less in np.arange(0.0, min(OFF_DEG, math.degrees(lean)) + 0.1, STEP_DEG):
            by = lean - math.radians(less)
            aside, on = t * math.cos(by) + z * math.sin(by), t * math.sin(by) - z * math.cos(by)
            beside = (np.abs(aside) > WALL_M / 2) & (np.abs(aside) < far)
            low = v.TIP_M * math.cos(by) + OPEN_M / 2 * math.sin(by) + CLEAR_M
            if low <= at[2] - ground and not (beside & (on < v.TIP_M + CLEAR_M)).any():
                return float(less)
        return None

    best = None
    for up in np.arange(0.0, GRIP_M - HIGH_M + 0.0001, 0.001):  # as deep as it can lean along it
        at = level + np.array([*(-up * found[0] * left), up])
        if (less := room(at)) is not None and (best is None or less < best[0]):
            best = less, at
            if less <= NEAR_DEG:
                break
    if best is None:
        return lean, None
    by, at = lean - math.radians(best[0]), best[1]
    way = np.array([*(math.sin(by) * down), -math.cos(by)])
    turn, eyes = _upended(way, eyes)
    off, spot = (points - at) @ turn.T, turn @ at
    off = off[(np.abs(off[:, 1]) <= PAD_M) & (np.abs(off[:, 0]) <= grip.size / 2 + 0.001)]

    def ends(some: np.ndarray) -> tuple[float, float]:
        """From where to where they go to the left of the point, for a hand of yaw 90."""
        a, b = (-float(some.max()), -float(some.min())) if len(some) else (0.0, 0.0)
        lacks = max(0.0, THIN_M + 1e-6 - (b - a)) / 2  # one side of it is seen
        return a - lacks, b + lacks

    # the fingers go past all of it, and the pads close on what is at their own height
    over, pads = off[:, 2] >= OVER_M - v.TIP_M, np.abs(off[:, 2]) <= PAD_HALF_M
    all_, its = ends(off[over, 0]), ends(off[pads, 0])
    if all_[1] - all_[0] > WALL_M:
        return None, None
    beside = partial(_beside, eyes, pitch)
    top = float(spot[2]) + GRIP_M
    one = _closed(math.pi / 2, spot[:2], all_, top, beside, -math.inf)
    if one is None or one.free > 1:
        return lean, None
    aside = one.at - one.middle  # as far as it goes beside the middle, for the room of a finger
    one = replace(one, size=its[1] - its[0], middle=spot[:2], at=spot[:2] + aside)
    ahead = math.degrees(math.atan2(way[1], way[0]))
    return lean, _posed(one, way, turn, now, -math.inf, (ahead, 90.0 - math.degrees(by), 90.0))


def _into(
    end: End,
    eyes: Sequence[tuple[Camera, Own | None]],
    now: Own | None,
    ground: float,
    pitch: float,
) -> Hold | None:
    """How a hand takes the upper wall at an open end, with one finger in the opening: the first way
    down in there that the arm reaches and where both fingers have room, or else the one with the
    most room."""
    at, holds = end.wall - np.array([0.0, 0.0, THIN_M / 2]), []
    for down in INTO_DEG:
        a = math.radians(down)
        way = np.array([*(-math.cos(a) * end.out), -math.sin(a)])
        if at[2] - v.TIP_M * math.sin(a) - OPEN_M / 2 * math.cos(a) < ground + CLEAR_M:
            continue
        turn, turned = _upended(way, eyes)
        off, spot = (end.near - at) @ turn.T, turn @ at
        # what the open fingers pass on both sides of the wall that runs aslant between them
        its = (np.abs(off[:, 1]) <= PAD_M) & (np.abs(off[:, 2]) <= v.TIP_M)
        wide = (-float(off[its, 0].max()), -float(off[its, 0].min())) if its.any() else (0.0, 0.0)
        wide = min(wide[0], -THIN_M), max(wide[1], THIN_M)
        beside, top = partial(_beside, turned, pitch), float(spot[2]) + GRIP_M
        one = _closed(math.pi / 2, spot[:2], wide, top, beside, -math.inf)
        if one is None or any(one.also):
            continue
        one = replace(one, middle=spot[:2], at=spot[:2] + one.at - one.middle)
        ahead = math.degrees(math.atan2(way[1], way[0]))
        holds.append(_posed(one, way, turn, now, -math.inf, (ahead, down, 90.0)))
        if one.free == 0 and _reached(holds[-1]):
            return holds[-1]
    return min(holds, key=lambda one: (one.grip.free, not _reached(one)), default=None)


def _reached(hold: Hold) -> bool:
    """Whether the arm holds its open hand there from where it begins, or with the pads changed."""
    yaw, pitch, roll = hold.angles
    for by in (0.0, 180.0):
        mount = base_for_point(hold.at, v.rotation_of(yaw, pitch, roll + by), pad_forward(0.0))
        if isinstance(kinematics.inverse(mount, kinematics.START_RAD), kinematics.Solved):
            return True
    return False


def _piece(
    eyes: Sequence[tuple[Camera, Own | None]],
    own: Own | None,
    seen: Part,
    small: set[int],
    points: np.ndarray,
    ground: float,
) -> Piece | None:
    """What hangs on something: its points, and the patches that it is in the picture `seen`."""
    size = 1.2 * float(np.ptp(points, axis=0).max())
    met = {
        n: where
        for n, where in seen.around(small).items()
        if n >= 0 and float(np.ptp(seen.at[seen.label == n], axis=0).max()) > size
    }
    if not met:
        return None
    where = np.concatenate(list(met.values()))
    into = where.mean(axis=0) - points.mean(axis=0)
    # the way into the surface that it hangs on, by what is seen of that round the place
    r, c = (x + 1 for x in np.nonzero(seen.mask(met)[1:-1, 1:-1]))
    off = seen.at[r, c][:, None] - where[:: len(where) // 40 + 1]
    near = (off * off).sum(axis=-1).min(axis=1) < ROOT_M**2
    r, c = r[near], c[near]
    ways = np.cross(
        seen.at[r, c + 1] - seen.at[r, c - 1], seen.at[r + 1, c] - seen.at[r - 1, c]
    ).astype(float)
    with np.errstate(invalid="ignore"):
        ways *= np.sign(ways @ into)[:, None] / np.linalg.norm(ways, axis=1, keepdims=True)
        facing = ways @ into > 0.7 * np.linalg.norm(into)
    if facing.sum() < 8:
        return None
    way = np.median(ways[facing], axis=0)
    way /= np.linalg.norm(way)
    face = float(np.median(seen.at[r, c][facing] @ -way))
    yaw, _ = _box(points)
    a = np.array([math.cos(yaw), math.sin(yaw)])
    (a0, a1), (b0, b1) = _along(points, a), _along(points, np.array([-a[1], a[0]]))
    high, low = float(points[:, 2].max()), float(points[:, 2].min())
    out = Piece(a1 - a0, b1 - b0, yaw, high, low, float((points @ -way).max()) - face, [])
    down = np.array([0.0, 0.0, -1.0])
    ways_in = [(down, max(ground, face) if way[2] < -0.8 else ground)]
    if abs(way[2]) <= 0.5 and out.off >= OUT_M:
        ways_in.append((way, face))
    for one, behind in ways_in:
        if hold := _held(one, eyes, own, points, behind, seen.pitch):
            out.holds.append(hold)
    out.holds.sort(key=lambda one: one.grip.free)
    return out


def _held(
    way: np.ndarray,
    eyes: Sequence[tuple[Camera, Own | None]],
    now: Own | None,
    points: np.ndarray,
    ground: float,
    pitch: float,
) -> Hold | None:
    """How a hand that points some way takes some points, in front of something that is so far back
    against that way. All of it is turned so that the hand comes from above."""
    turn, eyes = _upended(way, eyes)
    its = points @ turn.T
    upper = its[its[:, 2] >= float(its[:, 2].max()) - UPPER_M]
    yaw, _ = _box(upper)
    a = np.array([math.cos(yaw), math.sin(yaw)])
    b = np.array([-a[1], a[0]])
    middle = a * sum(_along(upper, a)) / 2 + b * sum(_along(upper, b)) / 2
    beside = partial(_beside, eyes, pitch)
    turns = [yaw + math.radians(by) for by in (0, 90)]
    found = [_grip(upper, its, one, middle, beside, ground, hangs=True) for one in turns]
    if not (goes := [one for one in found if one is not None]):
        return None
    grip = min(goes, key=lambda one: (one.free > 1, any(one.also), one.size))
    return _posed(grip, way, turn, now, ground)


def _upended(
    way: np.ndarray, eyes: Sequence[tuple[Camera, Own | None]]
) -> tuple[np.ndarray, list[tuple[Camera, Own | None]]]:
    """All of it turned so that a hand that points some way comes from above: 3 by 3, and what the
    cameras see then."""
    turn = np.eye(4)
    if abs(way[2]) < 0.999:
        left = np.array([-way[1], way[0], 0.0]) / math.hypot(way[0], way[1])
        turn[:3, :3] = np.stack((np.cross(left, -way), left, -way))
        eyes = [
            (replace(eye, pose=turn @ eye.pose), None if arm is None else arm.turned(turn))
            for eye, arm in eyes
        ]
    return turn[:3, :3], list(eyes)


def _posed(
    grip: Grip,
    way: np.ndarray,
    turn: np.ndarray,
    now: Own | None,
    ground: float,
    like: v.Angles = (0.0, 0.0, 0.0),
) -> Hold:
    """A grip from above in what was turned so, as the hand that points some way, its angles named
    as they are nearest to some."""
    at = turn.T @ [*grip.at, max(grip.z, ground + v.TIP_M + 0.002)]
    shuts = turn.T @ [-math.sin(grip.yaw), math.cos(grip.yaw), 0.0]
    one, other = _turn(way, shuts), _turn(way, -shuts)
    hands = [v.angles_of(from_matrix(hand), like) for hand in (one, other)]
    if now is None:
        hands.sort(key=lambda hand: abs(hand[0]) + abs(hand[2]))
    elif not now.nearer(one, other):  # the hand has less to turn to the other
        hands.reverse()
    angles = hands[0]
    facing = math.radians(angles[0])
    sideways = float(shuts @ [-math.sin(facing), math.cos(facing), 0.0])
    names, tilts = ("to the left of", "to the right of"), abs(shuts[2]) > abs(sideways)
    names = ("above", "below") if tilts else names
    swaps = (shuts[2] if tilts else sideways) < 0
    return Hold(grip, at, angles, names[::-1] if swaps else names)


def _beside(
    eyes: Sequence[tuple[Camera, Own | None]],
    pitch: float,
    edge: np.ndarray,
    way: np.ndarray,
    half: float,
    level: tuple[float, float],
) -> Beside | None:
    """What is in the way of an open finger beside an edge of a thing that is so wide from there to
    the hand's middle, less the arm as it stood in each picture: `level` is how high its tip is, and
    the thing's top, from which on the hand is wider."""
    side, (low, top) = np.array([-way[1], way[0]]), level
    pad, tip, hand = (
        x / 2 - half for x in (OPEN_M, v.TIPS_ACROSS_CM / 100, v.HAND_ACROSS_CM / 100)
    )
    ends = [(t, s, z) for t in (0.0, hand) for s in (-PAD_M, PAD_M) for z in (low, top + ABOVE_M)]
    box = np.array([[*(edge + way * t + side * s), z] for t, s, z in ends])

    def there(at: np.ndarray) -> np.ndarray:
        off, z = (at[:, :2] - edge) @ way, at[:, 2]
        near = (np.abs((at[:, :2] - edge) @ side) <= PAD_M) & (off > 0.001 + pitch) & (off < hand)
        return near & (z > low) & (z < top + ABOVE_M)

    at = _shown(eyes, box, FINER_M, there)
    off = (at[:, :2] - edge) @ way
    under = (off > pad - 0.003) & ((off < tip) | (at[:, 2] > top))
    for some in (under, off <= pad - 0.003):
        if some.any():
            first, its = float(off[some].min()), np.sort(off)
            high = float(at[some & (off < first + 0.02), 2].max())
            runs = np.split(its, np.flatnonzero(np.diff(its) > THIN_M + pitch) + 1)
            its = next(run for run in runs if run[-1] >= first)
            return Beside(float(its[0]), high, not under.any(), float(its[-1]))
    far = np.arange(max(0.003, pad), tip, 0.003)
    lane = np.column_stack((edge + far[:, None] * way, np.full(len(far), low)))
    unseen = far[~_in_view([eye for eye, _ in eyes], lane)]
    return Beside(float(unseen[0]), None) if len(unseen) else None


# ── the verb ─────────────────────────────────────────────────────────────────────────────────


class Params(v._Params):
    camera: str
    u: float
    v: float


CARD = (
    "The thing under a pixel of the last look, by depth: length, width from above, the yaw of its "
    "length, middle, top, how level that is, what it stands on, and grips with room: from above, "
    "over an edge, along a leaning wall, or at the open end of what lies. Takes no time. It ends "
    "at a step or crease: two that touch flush are one, as are narrow pieces with grooves. Says "
    "what is hidden: looks from other sides add up until a touch. camera as in locate."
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
    own = Own.of(seen)
    thing = await asyncio.to_thread(grow, cameras, camera.name, column, row, own, before(ctx))
    if isinstance(thing, Thing) and own is not None and (skin := own.skin(thing.points)).any():
        thing.handed = True
        if skin.mean() > 0.5:
            thing = "mostly the robot's own hand"
    state = await transport.get_state()
    left = f"{v._capital(v._left(state))}."
    if isinstance(thing, str):
        return VerbResult.fail(f"{here}: {thing}. {left}")
    memory = v._memory(ctx)
    looks = seen, *memory.looks
    size = placed.remember(memory, thing, float(seen.state.t))
    if own is not None and own.holds:  # what is measured then is where that is to go
        said = [f"{here}: {words(thing, grips=False)}", left]
    elif not ((thing.points > WORK_M[:, 0]) & (thing.points < WORK_M[:, 1])).all():
        # on the floor beside the table, as a thing that has fallen off it
        said = [f"{here}: {words(thing, grips=False)}", "The arm does not get to all of it.", left]
    elif (up := await _on_its_side(ctx, thing)) and not (
        await asyncio.to_thread(lies.name, memory, looks, thing, size)  # by an end that goes
    ):
        said = [f"{here}: {words(thing, grips=False)}", up, left]
    else:
        more = await asyncio.to_thread(whole_hand, looks, thing)
        if grips := await asyncio.to_thread(numbered, memory, looks, thing, size):
            more = told(grips, looks, thing)
        ups = lies.words(await asyncio.to_thread(lies.name, memory, looks, thing, size))
        more[-1:-1] = ups  # most of what lies is to go elsewhere, so the call for that stays last
        said = [f"{here}: {words(thing, grips=not grips)}", *more, left]
    if (age := state.t - seen.state.t) > v._step_s(ctx) / 2:
        said.insert(0, f"The picture is {age:.1f} s old: what moved since is no longer there.")
    return VerbResult.success("\n".join(said))


def _shut(thing: Thing) -> bool:
    """Whether a thing that is seen whole is closed on top and too wide for the hand both ways, and
    has no rim, no handle and no narrower part that the pads would close on from above. What else
    `named` finds on such a thing is a corner of it or a part of a round: 0 of 5 called fair held in
    our practice engine. What is flat and leans does not count: a hand gets round its edges."""
    ground = thing.low if thing.stands is None else thing.stands
    if min(thing.length, thing.width) <= GOES_M or thing.top - ground <= LEAST_HIGH_M:
        return False
    if any(isinstance(one, Hold) or one.size <= GOES_M for one in thing.told):
        return False
    if thing.part is not None or thing.slides is not None:
        return False
    if thing.on is not None or not thing.whole or edges.leans(thing.points):
        return False
    study = Study(Cloud(thing.points, thing.rest, ground, thing.fine))
    if _dips(study.cloud) > DIPS_M:
        return False
    fair = [one for one in study.down() if one.rate >= FAIR]
    return all(one.marks.widens > CORNER_M[0] for one in fair)


def _dips(cloud: Cloud) -> float:
    """How far under what stands on both sides of it a tenth of the outline of a thing lies at the
    least, seen from above. What nobody sees in there counts as deep."""
    low, cell = cloud.own[:, :2].min(axis=0), cloud.cell
    rows, columns = (np.ptp(cloud.own[:, :2], axis=0) / cell).astype(int) + 2
    high = _filled(_map(cloud.own, low, (int(rows), int(columns)), cell))
    rims = []
    for axis in (0, 1):
        a = np.moveaxis(high, axis, 0)
        both = np.maximum.accumulate(a, axis=0), np.maximum.accumulate(a[::-1], axis=0)[::-1]
        rims.append(np.moveaxis(np.minimum(*both), 0, axis))
    inside = np.isfinite(rim := np.maximum(*rims))
    deep = np.minimum(rim[inside] - high[inside], 1.0)
    return float(np.percentile(deep, 100 * (1 - DIPS)))


async def _on_its_side(ctx: VerbContext, thing: Thing) -> str:
    """What to do with a closed thing that is too wide for the hand as it lies: the call that brings
    it up on its side, if its height goes between the pads and it has room for that. Nothing where
    something else is to be said of it, as where no such call goes and the pads just close on it."""
    from roboglot_robolab.movements.tip_over import brings_up  # which measures by what is here

    if not await asyncio.to_thread(_shut, thing):
        return ""
    ground = thing.low if thing.stands is None else thing.stands
    if (high := thing.top - ground) > GOES_M:
        return "" if thing.told else "No side of it goes between the fingers."
    said = f"It is too wide for the hand as it lies, and {mm(high)} mm high"
    call_, why = await brings_up(ctx, thing)
    if call_:
        # which nobody needs who only asks where to put something
        said += f": on its side the pads close on that. To take it, {call_} brings it up so. "
        said += "Then look, and `measure` it as it stands."
        for one in thing.told[:1]:  # where that did not go
            yaw = round(math.degrees(_its(one).yaw))
            said += f" As it lies they close on it only wide open, at yaw {yaw}."
        return said
    return "" if thing.told else f"{said}{why}"


def _where(two: Sequence[Beside | None], *between: bool) -> str:
    """What of this stands beside something, between the pads or not: where, and how high."""
    return " and ".join(
        f"{1000 * one.off:.0f} mm to its {name}, up to z {round(one.top, 3) + 0.0:.3f}"
        for name, one in zip(("left", "right"), two, strict=True)
        if one is not None and one.top is not None and one.between in between
    )


def _level_words(top: Top) -> str:
    """How far off level a top is, if that is surely one or the other."""
    off = math.degrees(top.off)
    if off < LEVEL_DEG:
        return "Its top is level."
    if off < TILTS_DEG:
        return ""
    towards = round(v._wrapped(top.towards))
    return f"Its top is {off:.0f} degrees off level, lowest towards yaw {towards}."


def _far(thing: Thing, one: Grip | Hold) -> str:
    """How far a grip is from the middle of all of the thing, if that is far. Not of one that was
    placed by where a long thing balances, which says so itself, nor of one on something else that
    stands on the thing."""
    way, high = thing.middle - one.at[:2], one.at[2] if isinstance(one, Hold) else one.z
    far = float(np.hypot(*way))
    if far <= FAR_M or _its(one).since or thing.of_that:
        return ""
    off = thing.points[thing.points[:, 2] > high, :2] - thing.middle
    if (off @ way > ROUND_IT_M * far).any() and np.hypot(*off.T).min() > ROUND_IT_M:
        return ""  # its rim
    yaw = round(v._wrapped(math.atan2(way[1], way[0])))
    return f", {1000 * far:.0f} mm from the middle of the whole, which is towards yaw {yaw}"


def _grip_words(grip: Grip, size: str, where: str, far: str) -> str:
    """One grip from above that goes, and how far it is from the middle, if it is."""
    said = f"With the hand at yaw {round(math.degrees(grip.yaw))} the pads close on {size} mm at "
    said += f"{where}{_off(grip)}{far}"
    if also := _where(grip.also, True, False):
        said += f", with what stands {also}"
    unseen = [
        name
        for name, one in zip(("left", "right"), (grip.left, grip.right), strict=True)
        if one is not None and one.top is None
    ]
    if unseen:
        its = " and ".join(unseen)
        return f"{said}, but no camera sees whether the finger to its {its} has room."
    said += ", and both fingers have room"
    if grip.aside:
        said += f", {1000 * grip.aside:.0f} mm beside where it balances, {grip.since}"
    if over := _where((grip.left, grip.right), False, True):  # and both are under the fingertips
        ends = 1000 * (grip.top - grip.z + v.TIP_M)
        said += f". That is with the tool point at z {m(grip.z)} and no lower, over what stands "
        said += f"{over}: the ends of the pads hold its top {ends:.0f} mm"
    return f"{said}."


def _off(grip: Grip) -> str:
    """How far the hand is off the thing's middle, if it is."""
    off = 1000 * float(np.linalg.norm(grip.at - grip.middle))
    return f", {off:.0f} mm off its middle, away from what stands beside it" if off >= 0.5 else ""


def _piece_words(part: Piece, holds: Sequence[str]) -> list[str]:
    """What the pixel is on by itself, with how the hand takes it."""
    yaw = round(90 - (90 - math.degrees(part.yaw)) % 180)
    said = (
        f"The pixel is on a part that sticks out of it by {mm(part.off)} mm: {mm(part.length)} by "
        f"{mm(part.width)} mm from above, its length along yaw {yaw}, z {part.low:.3f} to "
        f"{part.top:.3f}.{' On that alone:' * bool(holds)}"
    )
    if part.alone:
        said = f"It hangs on something upright and sticks out of that by {mm(part.off)} mm."
    return [said, *holds]


def _hold_words(hold: Hold, far: str) -> str:
    """One grip that goes of a hand that need not point straight down, and how far it is from the
    middle, if it is."""
    yaw, pitch, roll = (round(x) + 0 for x in hold.angles)
    also = [
        f"{mm(one.off)} mm {name}"
        for one, name in zip(hold.grip.also, hold.sides, strict=True)
        if one is not None
    ]
    unseen = [
        name
        for one, name in zip((hold.grip.left, hold.grip.right), hold.sides, strict=True)
        if one is not None and one.top is None
    ]
    room, way = "and both fingers have room", ""
    if unseen:
        room = f"but no camera sees whether the finger {' and '.join(unseen)} it has room"
    if hold.begins is not None:
        way, whole = f", straight in from {v._numbers(hold.begins)}", "all of the hand has room"
        room = f"and by the looks {whole}, {room}" if unseen else f"and {whole}"
    if hold.grip.aside:
        room += f", {mm(hold.grip.aside)} mm beside where it balances, {hold.grip.since}"
    return (
        f"With the hand at pitch {pitch}, yaw {yaw}, roll {roll} the pads close on "
        f"{mm(hold.grip.size)} mm at {v._numbers(hold.at)}{_off(hold.grip)}{far}"
        f"{f', with what is {" and ".join(also)} it' if also else ''}{way}, {room}."
    )


def _its(one: Grip | Hold) -> Grip:
    return one if isinstance(one, Grip) else one.grip


def _refused(one: Grip | Hold) -> str:
    """A grip at which all of the hand cannot be: why, and neither where it is nor how wide the
    thing is there, for a pilot sends such numbers on."""
    if isinstance(one, Hold):
        met = " and ".join(
            f"{mm(side.off)} mm {name}"
            for side, name in zip((one.grip.left, one.grip.right), one.sides, strict=True)
            if side is not None and side.top is not None
        )
        yaw, pitch, roll = (round(x) + 0 for x in one.angles)
        why = one.grip.stuck or f"{NO_ROOM}a finger would run into what is {met} it"
        return f"At pitch {pitch}, yaw {yaw}, roll {roll} {why}."
    sides = [
        None if under else side
        for side, under in zip((one.left, one.right), one.under, strict=True)
    ]
    but = []
    if under := _where(sides, False):
        which = "both fingers" if " and " in under else "a finger"
        but.append(f"{which} would come down on what stands {under}")
    if between := _where(sides, True):
        but.append(f"the pads would close on what stands {between}, as well")
    why = one.stuck or f"{NO_ROOM}{', and '.join(but)}"
    return f"Straight down at yaw {round(math.degrees(one.yaw))} {why}."


def mm(size: float) -> str:
    return f"{1000 * size:.0f}"


def m(place: float) -> str:
    return f"{round(place, 3) + 0.0:.3f}"


def spot(at: np.ndarray) -> str:
    return f"({m(float(at[0]))}, {m(float(at[1]))})"


def _turned(yaw: float, by: float) -> int:
    return round(v._wrapped(math.radians(yaw + by)))


def _lies(thing: Thing) -> list[str]:
    """What else is to know of a thing whose grips are told by number: which way its open end is and
    where its foot, and what the pixel is on by itself."""
    lines = []
    if thing.end is not None:
        looks = round(math.degrees(math.atan2(thing.end.out[1], thing.end.out[0])))
        unsure = "" if thing.end.seen else ", if that is open, which no camera sees"
        lines.append(f"It lies with its open end towards yaw {looks}{unsure}. {_foot(thing)}")
    if thing.part is not None and thing.part.holds:
        lines += _piece_words(thing.part, [])
    return lines


def _foot(thing: Thing) -> str:
    assert thing.end is not None
    ground = thing.low if thing.stands is None else thing.stands
    return f"The foot, at its other end: {spot(thing.end.foot)}, z {m(ground)}."


def _ways_in(thing: Thing, yaw: int, back: bool) -> list[str]:
    """How to hold a thing, by the rules here: `yaw` is that of its length, as it is told, and
    `back` whether that is the other way round than `thing.yaw`."""
    told, lines = thing.told, list[str]()
    if thing.upper is not None:
        (long, wide, z), of = thing.upper, "of that " if thing.of_that else ""
        wider = "" if z is None else f", wider from z {m(z)} down"
        lines.append(f"The top 3 cm {of}are {mm(long)} by {mm(wide)} mm{wider}.")
    if thing.balance:
        towards = yaw if (thing.balance > 0) != back else _turned(yaw, 180)
        ahead = np.array([math.cos(thing.yaw), math.sin(thing.yaw)])
        there = thing.middle + thing.balance * ahead
        lines.append(
            f"By its width all along it should balance at {spot(there)}, "
            f"{mm(abs(thing.balance))} mm from its middle towards yaw {towards}."
        )
    off = math.degrees(thing.slope or 0.0)
    leans, along = f"leans {off:.0f} degrees off upright", "the hand along it"
    less = off - 90 + thing.along[0].angles[1] if thing.along else 0.0
    if less > FLUSH_DEG + STEP_DEG / 2:  # it comes in steps, and no last bit decides
        along = f"the hand, for its room, {less + 0.01:.0f} degrees less, so the pads may slide off"
    if thing.slides is not None:
        by = f"sides that lean in by {math.degrees(thing.slides):.0f} degrees"
        lines.append(
            f"Left out: a grip from above on {by}, for the pads slide off them."
            if thing.grips
            else f"From above the pads would only meet {by}, and slide off them."
        )
    if thing.end is not None:
        looks = round(math.degrees(math.atan2(thing.end.out[1], thing.end.out[0])))
        way = f"It lies with an open end towards yaw {looks}: hold"
        if not thing.end.seen:
            way = f"If its end towards yaw {looks} is open, which no camera sees, hold"
        way += " it by the upper wall there, one finger in the opening"
        if not thing.along[0].grip.goes:
            unsure = "" if thing.end.seen else ", if that is open, which no camera sees"
            way = f"It lies with its open end towards yaw {looks}{unsure}"
        lines.append(f"{way}. {_foot(thing)}")
    elif thing.here:
        rim, how = "but not where the pixel is, on a rim, a wall or a handle", ":"
        if thing.slope is None:
            how = ". Whether that leans is not seen, and the pads slide off what does:"
        elif thing.along:
            how = f". That {leans}, and {along}:"
        elif not thing.grips:
            how = f". That {leans}: the pads slide off it, and a hand has no room to lean along it."
        named = told[: len(thing.along) + len(thing.grips)]
        if named and thing.leant is None and not any(_its(one).goes for one in named):
            how = f". That {leans}." if thing.along else "."
        lines.append(f"From above it is too wide for the open hand, {mm(OPEN_M)} mm, {rim}{how}")
    elif thing.along:
        along = f", and {along}:" if thing.along[0].grip.goes else "."
        lines.append(f"Where the pads go it {leans}{along}")
    lines += [_hold_words(one, _far(thing, one)) for one in thing.along if one.grip.goes]
    said = thing.on if thing.of_that and thing.on is not None else thing.top
    leant = [] if thing.leant is None else [thing.leant.grip]
    for grip in [*leant, *(one for one in thing.grips if one.goes)][:2]:
        high = f", top z {m(grip.top)} there" if abs(grip.top - said) > SEEN_M else ""
        lines.append(_grip_words(grip, mm(grip.size), spot(grip.at) + high, _far(thing, grip)))
        if thing.leant is not None and grip is thing.leant.grip:
            lines[-1] = _hold_words(thing.leant, _far(thing, thing.leant))
        if grip.widens:
            lines.append("Its sides widen there, so the pads may slide off along it.")
        if (lean := grip.leans) is not None:
            on = "lower down too"
            if lean.upright is not None:
                on = f"upright from z {m(lean.upright)} down, {mm(lean.size)} mm apart"
            lines.append(
                f"Its sides lean in there by {math.degrees(lean.by):.0f} degrees, so the pads may "
                f"slide off upwards: {on}."
            )
    if (thing.here or thing.along) and not thing.grips:
        pass
    elif thing.slides is not None and not thing.grips:
        lines.append(
            "If it is hollow, look into its open end: the upper wall there goes between the pads."
        )
    elif not thing.grips and thing.width < THIN_M:
        lines.append("One side of it is seen, or it is too thin for the hand to feel it.")
    elif not thing.grips and (thing.part is None or len(thing.part.holds) < 2):
        lines.append(
            f"From above it is too wide for the open hand, {mm(OPEN_M)} mm: to hold it by a rim, "
            "a wall or a handle, point at that. If the pixel is on something under "
            f"{math.ceil(1000 * STEP_M)} mm thin that lies on it, depth may not part the two: "
            "locate that one's ends and sides."
        )
    holds = [one for one in told[len(thing.along) + len(thing.grips) :] if isinstance(one, Hold)]
    if thing.part is not None and holds:
        some = [_hold_words(one, _far(thing, one)) for one in holds if one.grip.goes]
        lines += _piece_words(thing.part, some)
    return lines


def _adds(thing: Thing) -> bool:
    """Whether it is any larger with what begins right beside it: if not, that is a side of it which
    another camera sees. In 111 of 486 answers of our flights it was."""
    assert thing.both is not None
    long, wide, _, top, low = thing.both
    foot = thing.low if thing.stands is None else thing.stands
    more = (long - thing.length, wide - thing.width, top - thing.top, foot - low)
    return max(map(float, more)) > ADDS_M


def words(thing: Thing, grips: bool = True) -> str:
    """A thing in a few lines: sizes in millimetres, places in metres, yaws in degrees. With the
    grips that were found here by the rules above, or without, where the pilot is told better ones
    (`named`)."""
    yaw = round(90 - (90 - math.degrees(thing.yaw)) % 180)  # over -90 and up to 90
    back = abs(math.degrees(thing.yaw) - yaw) % 360 > 90
    way = f"its length along yaw {yaw}"
    if thing.round_:
        way = "round"
    elif thing.length < 1.1 * thing.width:
        way = f"its sides along yaw {yaw} and {_turned(yaw, 90)}"
    under = f"on nothing level that is seen, lowest seen at z {m(thing.low)}"
    if thing.stands is not None:
        under = f"stands on z {m(thing.stands)}"
    lines, refused = list[str](), [_refused(one) for one in thing.told if not _its(one).goes]
    if grips and refused and len(refused) == len(thing.told) and thing.leant is None:
        first = refused.pop(next((i for i, one in enumerate(refused) if NO_ROOM in one), 0))
        lines.append(
            "no grip found here has room for all of the hand: "
            f"{first[0].lower()}{first[1:].replace(NO_ROOM, '')} If that is another thing, it has "
            "to go first, or `push` this one out from beside it."
        )
    lines.append(
        f"{mm(thing.length)} by {mm(thing.width)} mm from above, {way}; middle "
        f"{spot(thing.middle)}, top z {m(thing.top)}, {under}."
    )
    if thing.handed:
        lines.append(
            "The robot's own hand is right at it, so these sizes and grips may be partly the "
            "hand's, and what it hides is left out."
        )
    elif thing.level is not None and (said_ := _level_words(thing.level)):
        lines.append(said_)
    if thing.head is not None:
        begins, long, wide = thing.head
        lines.append(
            f"Its wider end, {mm(long)} by {mm(wide)} mm from {v._numbers(begins)} on, lies across "
            "a step and is counted in."
        )
    if thing.on is not None:
        lines.append(
            f"Something stands on it, a part of it or another thing, up to z {m(thing.on)}."
        )
    lines += [*_ways_in(thing, yaw, back), *refused] if grips else _lies(thing)
    ends = (f"end towards yaw {yaw}", f"end towards yaw {_turned(yaw, 180)}")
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
    if thing.looks > 1:
        lines.append(f"Seen in {thing.looks} looks.")
    if thing.moved:
        lines.append("Something has moved here since an earlier look, which does not count.")
    if thing.meets is not None and thing.both is not None and _adds(thing):
        long, wide, middle, top, low = thing.both
        lines.append(
            f"At {v._numbers(thing.meets)} something begins right beside it, another thing or more "
            f"of it: with that {mm(long)} by {mm(wide)} mm, middle {spot(middle)}, z {m(low)} to "
            f"{m(top)}."
        )
    return "\n".join(lines)
