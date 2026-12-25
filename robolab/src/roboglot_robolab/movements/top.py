"""How far off level the top of a thing is, out of depth alone.

Its top is what a board laid on it would rest on: a face, or a rim all round a hollow. Seen from
above, the place that is highest over that plane lies on it in each direction from its middle, but
where something rises over it, as a handle or what is inside does, or where nobody sees it. What
has no such plane all round is not told: what is round on top touches a board at one place, and
what is round and lies touches it along one line."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CELL_M, CELLS = 0.003, 48
"""Of each place so wide, seen from above, the highest point counts, or of so many of them across a
thing that is larger."""
FLAT_M = 0.001
"""What is no farther than this over or under a plane is on it."""
WAYS, APART = 24, 5
"""In so many directions round the middle the highest place is looked for, and a plane goes through
three of them that are so many apart."""
SEEN, GAP = 17, 5
"""In so many of these directions the highest has to be on the plane, and in no more than so many
one after the other may it be elsewhere: a board would tip over there."""
OVER = 5
"""And in no more than so many something may rise over it."""
MOST = 0.7
"""The steepest plane, as its rise over its run: farther over than this another side is on top."""
UPPER_M, WIDE, PART, EDGE = 0.03, 0.6, 0.4, 0.4
"""The top goes over so much of the width of what is no deeper under it than this. Or it goes over
so much less of it and ends at a step, as that of a cap does: what lies up to three times `FLAT_M`
under it is no more than this share of it. Of something round that is twice as much as is on it."""
LEAST_M, SURE_DEG = 0.02, 0.5
"""A top that is narrower than this says too little, and so does one whose plane turns by more than
this if a quarter of the directions is left out: that is no plane."""
THREES = np.array(
    [
        (a, b, c)
        for a in range(WAYS)
        for b in range(a + APART, WAYS)
        for c in range(b + APART, min(WAYS, a + WAYS - APART + 1))
    ]
)


@dataclass(frozen=True)
class Top:
    """The plane of a thing's top."""

    off: float
    """How far off level it is, radians."""
    towards: float
    """The yaw towards which it is lowest, radians."""


def top_of(points: np.ndarray) -> Top | None:
    """The top of a thing by the points that are seen of it, if it is one plane and seen all
    round."""
    if len(points) < WAYS:
        return None
    at = _highest(points.astype(float))
    best, most = None, WAYS // 2 - 1
    for some in (at, at[at[:, 2] > at[:, 2].max() - UPPER_M]):
        if (found := _through(at, _middle(some))) is not None and found[1] > most:
            best, most = found
    if best is None:
        return None
    lie = best
    for _ in range(3):  # round its own middle, by the highest places alone
        on = np.abs(_over(at, lie)) <= FLAT_M
        if on.sum() < WAYS // 2:
            return None
        its, over = _crest(at, _middle(at[on]), lie)
        good = np.abs(over) <= FLAT_M
        if good.sum() < SEEN:
            return None
        lie = _fit(its[good])
    where = np.flatnonzero(good)
    if (over > FLAT_M).sum() > OVER or np.diff(np.append(where, where[0] + WAYS)).max() > GAP + 1:
        return None
    if math.hypot(lie[0], lie[1]) > MOST or not _wide(at, _over(at, lie)):
        return None
    if _turns(its, good, lie) > math.radians(SURE_DEG):
        return None
    return Top(math.atan(math.hypot(lie[0], lie[1])), math.atan2(-lie[1], -lie[0]))


def _turns(its: np.ndarray, good: np.ndarray, lie: np.ndarray) -> float:
    """By how much the plane through the highest places turns at the most, radians, if those in a
    quarter of the directions are left out."""
    most, up = 0.0, np.array([-lie[0], -lie[1], 1.0])
    for first in range(0, WAYS, WAYS // 8):
        some = good.copy()
        some[(first + np.arange(WAYS // 4)) % WAYS] = False
        rise = _fit(its[some])
        way = np.array([-rise[0], -rise[1], 1.0])
        by = math.atan2(float(np.linalg.norm(np.cross(up, way))), float(up @ way))
        most = max(most, by)
    return most


def _highest(points: np.ndarray) -> np.ndarray:
    """The highest point of each cell, seen from above."""
    low = points[:, :2].min(axis=0)
    cell = max(CELL_M, float(np.ptp(points[:, :2], axis=0).max()) / CELLS)
    x, y = ((points[:, :2] - low) / cell).astype(int).T
    cells = x * (int(y.max()) + 1) + y
    order = np.lexsort((points[:, 2], cells))
    which = cells[order]
    return np.asarray(points[order[np.append(which[1:] != which[:-1], True)]])


def _middle(points: np.ndarray) -> np.ndarray:
    return np.asarray((points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2)


def _ways(at: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """In which of the directions from a middle each point is."""
    off = at[:, :2] - middle
    way = np.floor(np.arctan2(off[:, 1], off[:, 0]) / (2 * math.pi) * WAYS)
    return np.asarray(way.astype(int) % WAYS)


def _over(at: np.ndarray, lie: np.ndarray) -> np.ndarray:
    """How far points are over a plane, square to it."""
    size = math.sqrt(1.0 + lie[0] ** 2 + lie[1] ** 2)
    return np.asarray((at[:, 2] - at[:, :2] @ lie[:2] - lie[2]) / size)


def _crest(at: np.ndarray, middle: np.ndarray, lie: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In each direction from a middle the place that is highest over a plane, of places as high the
    farthest, and how high: nan where nothing is seen."""
    way, over, far = _ways(at, middle), _over(at, lie), np.linalg.norm(at[:, :2] - middle, axis=1)
    out, high = np.full((WAYS, 3), np.nan), np.full(WAYS, np.nan)
    for n in np.unique(way):
        its = np.flatnonzero(way == n)
        its = its[over[its] >= over[its].max() - FLAT_M / 4]
        i = its[np.argmax(far[its])]
        out[n], high[n] = at[i], over[i]
    return out, high


def _fit(at: np.ndarray) -> np.ndarray:
    """The plane through some points: how it rises along x and along y, and its height at 0."""
    middle = at.mean(axis=0)
    off = at - middle
    slope, *_ = np.linalg.lstsq(off[:, :2], off[:, 2], rcond=None)
    return np.array([*slope, middle[2] - slope @ middle[:2]])


def _through(at: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, int] | None:
    """The plane through three of the highest places round a middle over which the least rises and
    on which in most directions the highest lies, and in how many."""
    way = _ways(at, middle)
    order = np.argsort(way, kind="stable")
    sorted_, way = at[order], way[order]
    first = np.flatnonzero(np.append(True, way[1:] != way[:-1]))
    crest, _ = _crest(at, middle, np.array([0.0, 0.0, 0.0]))
    a, b, c = (crest[THREES[:, n]] for n in range(3))
    with np.errstate(invalid="ignore", divide="ignore"):
        up = np.cross(b - a, c - a)
        rise = -up[:, :2] / up[:, 2:]
        good = np.hypot(*rise.T) <= MOST  # not where one of the three is not seen
    if not good.any():
        return None
    rise, a = rise[good], a[good]
    size = np.sqrt(1.0 + (rise**2).sum(axis=1))[:, None]
    high = a[:, 2] - (rise * a[:, :2]).sum(axis=1)
    over = sorted_[:, 2] - rise @ sorted_[:, :2].T - high[:, None]
    most = np.maximum.reduceat(over / size, first, axis=1)
    on, more = (np.abs(most) <= FLAT_M).sum(axis=1), (most > FLAT_M).sum(axis=1)
    many = np.where(more <= OVER, on, 0)
    if many.max() < WAYS // 2:
        return None
    i = int(np.argmax(many))
    return np.array([*rise[i], a[i, 2] - rise[i] @ a[i, :2]]), int(many[i])


def _wide(at: np.ndarray, over: np.ndarray) -> bool:
    """Whether what lies on a plane is wide enough, and is most of the upper part of the thing or a
    good part of it that ends at a step."""
    a, on = np.radians(np.arange(0.0, 180.0, 15.0)), np.abs(over) <= FLAT_M
    ways = np.stack((np.cos(a), np.sin(a)))
    its = np.ptp(at[on, :2] @ ways, axis=0)
    share = float((its / np.ptp(at[over > -UPPER_M, :2] @ ways, axis=0)).min())
    under = ((over < -FLAT_M) & (over > -3 * FLAT_M)).sum()
    if its.min() < LEAST_M or share < PART:
        return False
    return share >= WIDE or bool(under <= EDGE * on.sum())
