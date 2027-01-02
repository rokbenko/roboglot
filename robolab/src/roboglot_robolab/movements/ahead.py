"""What stands ahead of a thing on its ground, and where that ground ends, by the looks so far.

Something that is tipped over, or pushed along, comes to where the hand never was: against what
stands there, or over the end of the table. The hand feels that when it is too late, and a look has
mostly shown it before. The thing hides some of the ground behind itself. There the ground is taken
to go on as it does beside it."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import base_for_point, pad_forward
from roboglot_robolab.movements import over
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Body

LOW_M = 0.02
"""What is no higher than this over the ground is in nobody's way."""
LEVEL_M, UNDER_M = 0.012, 0.01
"""What is so near to the height of the ground is ground. And where a look goes through so far under
that there is none."""
OWN_M, NEAR_M, HALF_M = 0.012, 0.01, 0.02
"""What is so near to the points of the thing, or no farther than this ahead of it, is the thing
itself. And it is taken to be at least so wide to both sides of the line, however little is seen."""
BESIDE_M = 0.025
"""What begins no farther ahead of it than this may be more of it, since what one look shows of a
thing ends at a crease. After 1 or 2 cm it was so at least 10 of 25 times in our practice flights,
and none of 6 times after 3 cm or more."""
LINE_M, HEIGHTS_M = 0.015, (0.02, 0.05, math.inf)
"""What stands so near to the line is met on it, at the height of the hand first."""
ROUND_M = 0.15
"""So far round the thing its ground is looked at."""
TRIED, FEW = 4, 3
"""So many points of what is met are tried in the pictures, and so many make something of it."""
EMPTY_M, EMPTY = 0.12, 0.8
"""Nothing stands before a place where the looks went through so much of so far on from there."""


Now = tuple[list[Any], s.Space]
"""The looks that still hold, the newest first, and what they show of all but the arm."""


@dataclass(frozen=True)
class Strip:
    """The ground ahead of a thing, as wide as the thing is."""

    met: np.ndarray | None
    """The nearest point of what stands there, or None."""
    on: float
    """And how far on that is."""
    top: float
    """How high up what stands there goes, in the robot's frame."""
    ends: float | None
    """How far on the ground ends, if it does."""
    unseen: float
    """The share of it of which no look shows anything."""

    @property
    def wrong(self) -> str:
        """What is in the way there, the nearest first, or nothing."""
        said = []
        if self.ends is not None:
            said.append((self.ends, f"after {100 * self.ends:.0f} cm the ground ends"))
        if self.met is not None:
            x, y = (round(float(a), 2) + 0.0 for a in self.met[:2])
            there = f"after {100 * self.on:.0f} cm something stands at ({x:.2f}, {y:.2f})"
            there += f", up to z {self.top:.2f}"
            there += ", another thing or more of it" if self.on < BESIDE_M else ""
            said.append((self.on, there))
        return " and ".join(words for _, words in sorted(said))


@dataclass(frozen=True)
class Ahead:
    """The looks so far, asked about the ground round one thing."""

    space: s.Space
    own: np.ndarray
    """The points of the thing that a look shows."""
    ground: float
    high: float
    """How high the thing is over that."""

    @classmethod
    def of(
        cls,
        body: Body,
        start: np.ndarray,
        way: np.ndarray,
        far: float,
        low: float,
        aside: float = LINE_M,
        now: Now | None = None,
    ) -> Ahead | None:
        """Of the thing that a level `way` from `start` meets first in so far, or passes no farther
        `aside` than so, on the ground that is nearest to the height `low`. None where the looks
        show none, or no longer hold. `now`: these looks, where somebody has them already."""
        if (now := now or looks_now(body)) is None:
            return None
        looks, space = now
        (on, left), z = _frame(space.points, start, way), space.points[:, 2]
        round_ = (on > -ROUND_M) & (on < far + ROUND_M) & (np.abs(left) < ROUND_M)
        if not round_.any():
            return None
        ground = _level(z[round_], low)
        line = (np.abs(left) < aside) & (on > -NEAR_M) & (on < far + NEAR_M)
        for high in HEIGHTS_M:
            some = np.flatnonzero(line & (z > ground + LEVEL_M) & (np.abs(z - start[2]) < high))
            nearest = space.points[some[np.argsort(on[some])[:TRIED]]]
            for look in looks if len(some) else ():
                if (own := over._shown(look, nearest)) is not None:
                    # what a picture shows of it may end at a crease, but on the line it goes on up
                    top = max(own[:, 2].max(), z[line & (on > on[some].min() - NEAR_M)].max())
                    return cls(space, own, ground, float(top) - ground)
        return None

    @classmethod
    def found(cls, body: Body) -> Iterator[Ahead]:
        """Of each thing that `measure` found in the looks that still hold, the newest first. It
        puts together what all of them show, and so it has all of something open, of which one
        picture shows `of` a wall."""
        if (now := looks_now(body)) is None:
            return
        times = [float(one.state.t) for one in now[0]]
        for its in v._memory(body.ctx).measured:
            if its.t in times:
                yield cls(now[1], its.points, its.foot, its.high)

    def on_way(self, start: np.ndarray, way: np.ndarray, far: float) -> bool:
        """Whether it stands on a level way from there, no farther on than so."""
        on, left = _frame(self.own, start, way)
        return int(((np.abs(left) < LINE_M) & (on > -NEAR_M) & (on < far)).sum()) >= FEW

    def near(self, at: np.ndarray, way: np.ndarray) -> np.ndarray:
        """The foot of its side that is nearest along that way, on the line through `at`."""
        back = float(np.percentile(_frame(self.own, at, way)[0], 2))
        return np.array([*(at[:2] + back * way[:2]), self.ground])

    def strip(
        self,
        at: np.ndarray,
        way: np.ndarray,
        far: float,
        slope: float = 0.0,
        drop: float = UNDER_M,
    ) -> Strip:
        """From the thing's side at `at` so far on along `way`. What stands there counts from
        `LOW_M` up, or from so much of the way there, where it does no harm that is lower. The
        ground ends where it goes down by `drop` at the least."""
        points = self.space.points
        (on, left), high = _frame(points, at, way), points[:, 2] - self.ground
        its = _frame(self.own, at, way)[1]
        right, left_ = min(-HALF_M, np.percentile(its, 1)), max(HALF_M, np.percentile(its, 99))
        some = np.flatnonzero(
            (on > NEAR_M)
            & (on < far)
            & (left > right)
            & (left < left_)
            & (high > np.maximum(LOW_M, slope * on))
        )
        own = np.column_stack((self.own, np.full(len(self.own), OWN_M)))
        some = some[~s.near_any(points[some], own)]
        # what is higher than it reaches hangs there, if a look went through under it
        tall = some[high[some] > far]
        under = np.column_stack(
            (points[tall, :2], np.full(len(tall), self.ground + LOW_M + far / 3))
        )
        some = np.setdiff1d(some, tall[self.space.known(under)])
        ends, unseen = self._ground(at, way, far, (right, left_), points[some], drop)
        if len(some) < FEW:
            return Strip(None, math.inf, -math.inf, ends, unseen)
        first = some[np.argmin(on[some])]
        return Strip(points[first], float(on[first]), float(points[some, 2].max()), ends, unseen)

    def _ground(
        self,
        at: np.ndarray,
        way: np.ndarray,
        far: float,
        sides: tuple[float, float],
        met: np.ndarray,
        drop: float,
    ) -> tuple[float | None, float]:
        """Where the ground ends in a strip, and how much of that no look shows."""
        along = np.arange(s.CELL_M / 2, far + ROUND_M / 2, s.CELL_M)
        across = np.arange(sides[0] - ROUND_M, sides[1] + ROUND_M, s.CELL_M)
        cells = np.empty((len(along), len(across), 3))
        cells[..., :2] = at[:2] + along[:, None, None] * way[:2]
        cells[..., :2] += across[:, None] * np.array([-way[1], way[0]])
        cells[..., 2] = self.ground

        def taken(points: np.ndarray) -> np.ndarray:
            out, (on, left) = np.zeros(cells.shape[:2], dtype=bool), _frame(points, at, way)
            i, j = (
                np.rint((x - a[0]) / s.CELL_M).astype(int) for x, a in ((on, along), (left, across))
            )
            ok = (i >= 0) & (j >= 0) & (i < len(along)) & (j < len(across))
            out[i[ok], j[ok]] = True
            return out

        level = taken(self.space.points[np.abs(self.space.points[:, 2] - self.ground) < LEVEL_M])
        none = self.space.known(cells - UNDER_M * v._Z) & ~level
        rows, columns = along < far, (across > sides[0]) & (across < sides[1])
        strip = np.ix_(rows, columns)
        seen = level | none | taken(met) | self.space.known(cells + 1.5 * LOW_M * v._Z)
        unseen = float((~seen[strip]).mean())
        if not (level.any() and none.any()):
            return None, unseen
        # what no look shows is as the nearest is that one does
        known, asked = np.argwhere(level | none), np.argwhere(rows[:, None] & columns)
        nearest = ((asked[:, None] - known) ** 2).sum(axis=2).argmin(axis=1)
        gone = none[tuple(known[nearest].T)].reshape(none[strip].shape)
        from_ = np.logical_and.accumulate(gone[::-1])[::-1]
        ends = np.where(from_.any(axis=0), along[from_.argmax(axis=0)], math.inf)
        if drop > UNDER_M:
            deep = self.space.known(cells[:, columns] - drop * v._Z)
            ends[~(deep & (along[:, None] >= ends)).any(axis=0)] = math.inf
        middle = float(np.median(ends))
        return middle if math.isfinite(middle) else None, unseen


def looks_now(body: Body) -> Now | None:
    """The looks that still hold, and what they show of all but the arm, or None where none does."""
    memory, arm = v._memory(body.ctx), body.arm
    looks = [one for one in (memory.shown, *memory.looks) if one and one.state.readable]
    if not looks or (memory.touched and memory.grip is None):
        return None
    at, turn, q = arm.leaves()
    mount = base_for_point(at, turn, pad_forward(arm.closure))
    return looks, s.Space.seen(looks, s.body_of(q, mount, arm.closure, s.lens_of(looks[0])))


def empty(body: Body, start: np.ndarray, way: np.ndarray) -> bool:
    """Whether the looks that still hold show that nothing stands right on from there."""
    if (now := looks_now(body)) is None:
        return False
    on = np.arange(s.CELL_M, EMPTY_M, s.CELL_M)[:, None]
    line = start + on * way + LOW_M * v._Z
    return float(now[1].known(line).mean()) >= EMPTY


def _frame(points: np.ndarray, at: np.ndarray, way: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far on along a level way from a place each point is, and how far to the left of it."""
    off = points[:, :2] - at[:2]
    return off @ way[:2], off @ np.array([-way[1], way[0]])


def _level(z: np.ndarray, near: float) -> float:
    """Of the levels at which a third as much is seen as at the fullest the nearest to a height."""
    levels = np.rint(z / (LEVEL_M / 2)).astype(int)
    which, many = np.unique(levels, return_counts=True)
    which = which[3 * many >= many.max()]
    level = which[np.argmin(np.abs(which * LEVEL_M / 2 - near))]
    return float(np.median(z[np.abs(levels - level) <= 1]))
