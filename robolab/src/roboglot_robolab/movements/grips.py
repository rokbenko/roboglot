"""Every way in which the hand could close on a thing, and how well each should hold.

`measure` knows the points of a thing and of what stands round it. Seen from where a hand comes,
these are heights over a plane: what is seen goes on down from there, as far as anybody can tell. So
for any turn of the hand and any place one can read off where the two pads would meet the thing,
over how much of them, and how its sides lean there, and whether something stands where a finger
goes. Nothing of that asks what the thing is.

What parts a grip that holds from one that slips was counted on 384 closings of our practice flights
and of a test on RoboLab's own simulator, by the true shapes. Before all it is how much of the pads
touches the thing once they stop at its widest: of light things 95 in 100 held where that was seven
tenths and more, and 46 where it was less than three. Then whether they close over a corner of it,
how heavy it is and how far beside the point where it balances they hold it, whether they do so with
their tips alone, how wide it is there, and how far off straight down the hand comes (`holds`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from roboglot_robolab import verbs as v

CELL_M, LEVEL_M = 0.003, 0.004
"""How fine the heights are: from place to place, and one level over the other."""
HALF_M, PAD_M, FINGER_M = 0.042, 0.0095, 0.015
"""How far each way the pads are open, how far each way along the thing they are wide, and how thick
a finger is."""
ROWS = -3, 4
"""In levels which part of the thing the pads meet, from the tool point: 1.2 cm on ahead of it and
1.6 cm behind."""
DEEP_M = (0.014, 0.020, 0.028, 0.036, 0.044)
"""How far under the top of what is between the fingers the tool point goes: no deeper than the palm
lets it, and as shallow as something low needs."""
YAWS, MANY, FEW = 18, 100, 24
"""How many turns of the hand are tried, half a circle in all, and at how many places each and for
each depth, at the most: straight down, and leaning. Round the best of them all places are tried,
which on 19 things found the same best grip as seven times as many places did."""
ROUND = tuple((k, i, j) for k in (-1, 0, 1) for i in (-1, 0, 1) for j in (-2, -1, 0, 1, 2))
"""Which places are round one: so many depths, rows and columns on."""
WAYS = ((65.0, range(-120, 121, 48)), (38.0, range(-90, 91, 45)), (8.0, range(-45, 46, 45)))
CLOSER, ROUGH_M = 3, 0.0055
"""The pitch of a hand that leans or comes level, with the ways in which it does, degrees off away
from the robot. And how many of the best of those are looked at more closely, once cells of so many
metres have found them."""
NEXT = 2 / 3
"""What touches a pad is what is in the same cell as the widest of the thing. What is in the next
one, some 3 mm farther in, counts for so much of that."""
LEAST, WIDEST_M = 0.02, 0.0835
"""What share of the pads has to be covered at the least, and how wide a thing is at the most that
goes between them."""
UNKNOWN = 0.5
"""How much less a grip is worth if nobody has seen the places for its fingers. In made scenes 10 of
the 19 fingers that the looks did not show a place for would have stood in something (`over.SEEN`),
and most of what is hidden behind a thing itself is free."""
ROUND_IT = 8
"""And so many cells round all that are asked for lie, where somebody else names a grip."""
OVER_M = 0.002
"""How far over the ground the lowest of the open fingertips stays."""
MASS_KG, DENSE, MOST_KG = 0.1, 400.0, 0.8
"""What a thing is taken to weigh where nobody has weighed it: so much, and for its size so many
kilograms to a cubic metre more, up to the last. What is larger than that is hollow, most likely."""
LONG_M, LONGER, SLICE_M = 0.15, 1.7, 0.01
"""What balances by its width all along: what is this long, and so many times as long as wide. And
how thick the slices are. On 34 long things that were seen nearly whole that was 7 mm off in the
middle, and what is filled down to the ground 15."""
NEAR_M = 0.12
"""What is farther than this from a thing is in the way of no hand on it, as far as is asked."""
IN_IT_M, ON_IT_M, FULL = 0.003, 0.012, 0.6
"""What lies inside the outline of a thing, seen from above, by so little beyond it, and no higher
over its top than this, is of it: a lid in its rim, the far wall of something hollow. That goes for
things that fill so much of the outline: what lies in the bend of a long one is something else."""
APART_M, APART_DEG = 0.03, 35.0
"""Grips nearer to each other than this, and turned alike, are one: the best of them is told."""

BASE, TOUCHES, TIPS, BESIDE, TORQUE = 3.00, -0.71, -0.92, -0.25, -0.60
CORNER, WEIGHS, WIDE, OFF, TILTS = -1.0, -2.12, -0.75, -0.57, -0.91
"""The fit over those 384 closings (`holds`). Fitted to the other tasks alone, 97 in 100 held of
those that it gave 9 in 10 and more, 90 of those with 8 to 9 in 10, 73 of those with 6 to 8 in 10,
and 15 of those with less than 4 in 10. What a corner costs is set by hand: there were only 19 light
things that got wider by 2 cm and more, the fit gave them 49 in 100, and 21 held."""
CORNER_M = 0.015, 0.035
"""From where to where that comes to count, by how much wider a thing gets over the pads."""
HIGH, HIGH_M, ENOUGH_M = 1.5, 0.1, 0.036
"""Of two grips that are about as good the one that has the thing nearer over where it balances
comes first. So much of a grip's rate each metre over that costs, up to so far, which is 2 in 100
for 1.5 cm: how deep the pads went made no odds in 208 closings on things over 4.5 cm high, but a
hand that leans under something heavy bears it only from near there (`take.UNDER_M`). Deeper than
the last costs as much again, for from 4 cm on the palm stands on the thing."""


@dataclass(frozen=True)
class Cloud:
    """What is seen of a thing and round it."""

    own: np.ndarray
    rest: np.ndarray
    """(n, 3): the points of the thing, and those of all else but the arm."""
    ground: float
    """How high what it stands on is."""
    fine: float = CELL_M
    """How far apart the points are."""

    @property
    def cell(self) -> float:
        return max(CELL_M, 1.2 * self.fine)

    def thinned(self) -> Cloud:
        """The same with no more points than the cells need, and with nothing that a hand on the
        thing never comes to."""
        size, low, high = (
            self.cell / 2,
            self.own.min(axis=0) - NEAR_M,
            self.own.max(axis=0) + NEAR_M,
        )
        near = self.rest[((self.rest > low) & (self.rest < high)).all(axis=1)]
        own, rest = _thin(self.own, size), _thin(near, size)
        a = np.arange(0.0, 2 * np.pi, np.pi / 18)
        round_ = np.stack((np.cos(a), np.sin(a)))
        out = (own[:, :2] @ round_).max(axis=0)
        within = (rest[:, :2] @ round_ <= out + IN_IT_M).all(axis=1)
        within &= _full(own, self.cell, round_, out) > FULL
        within &= rest[:, 2] < own[:, 2].max() + ON_IT_M
        within &= rest[:, 2] > max(self.ground, float(own[:, 2].min())) + IN_IT_M
        return replace(self, own=np.concatenate((own, rest[within])), rest=rest[~within])


@dataclass(frozen=True)
class Marks:
    """What is good and bad about a grip, by the looks."""

    touches: float
    """The share of a pad that touches the thing once they stop at its widest: the smaller of the
    two."""
    tips: float
    """How far on from the tool point the middle of what touches is, towards the fingertips."""
    widens: float
    """How much wider the thing is at one edge of the pads than at the other: over a corner it is
    squeezed out."""
    wide: float
    """How far apart the pads are as they stop."""
    off: float
    """How far the middle of the thing is there from the middle between them."""
    beside: float
    """How far beside the point where the thing balances they hold it, level and square to the line
    on which they close."""
    tilts: float
    """How far off straight down the hand points, degrees."""
    kg: float
    unseen: float = 0.0
    """The share of the places for both fingers that no camera has seen."""
    high: float = 0.0
    """How far over where the thing balances they hold it, back along the fingers, and twice as much
    as they go deeper than `ENOUGH_M`."""

    @property
    def holds(self) -> float:
        """What share of such grips should hold, by the closings counted above."""
        its = self.touches, self.tips, self.widens, self.wide, self.off, self.beside, self.tilts
        return 1 / (1 + math.exp(-float(_sums(*(np.array([x]) for x in (*its, self.kg)))[0])))


@dataclass(frozen=True)
class Rated:
    """One way to close on a thing."""

    at: np.ndarray
    """The tool point."""
    hand: np.ndarray
    """The hand, 3 by 3: the way its fingers point, the way its pads part, and the third."""
    marks: Marks

    @property
    def rate(self) -> float:
        """What it is worth."""
        return self.marks.holds * (1 - UNKNOWN * self.marks.unseen)

    @property
    def order(self) -> float:
        """What it is ranked by."""
        return self.rate - HIGH * self.marks.high


def _sums(
    touches: np.ndarray,
    tips: np.ndarray,
    widens: np.ndarray,
    wide: np.ndarray,
    off: np.ndarray,
    beside: np.ndarray,
    tilts: np.ndarray,
    kg: np.ndarray,
) -> np.ndarray:
    """What the marks of many grips add up to, for `Marks.holds`."""
    begins, full = CORNER_M
    return np.asarray(
        BASE
        + TOUCHES * (1 - touches)
        + TIPS * np.clip(1000 * tips, 0, 12) / 10
        + CORNER * np.clip((widens - begins) / (full - begins), 0, 1)
        + BESIDE * np.minimum(1000 * beside, 100) / 50
        + TORQUE * np.minimum(1000 * kg * v.G_M_S2 * beside, 300) / 100
        + WEIGHS * np.minimum(kg, 2.0)
        + WIDE * np.maximum(0.0, 1000 * wide - 70) / 10
        + OFF * np.minimum(1000 * abs(off), 25) / 20
        + TILTS * tilts / 50
    )


def worst(m: Marks) -> dict[str, float]:
    """What each mark takes from a grip, by how much the odds that it holds fall: of its nature and
    not of the thing's, so without the weight."""
    others = "tips", "widens", "wide", "off", "beside", "tilts"
    good = {"touches": 1.0} | dict.fromkeys(others, 0.0)
    its = {name: getattr(m, name) for name in good}

    def added(changes: dict[str, float]) -> float:
        now = its | changes
        some = (np.array([x]) for x in (*(now[name] for name in good), m.kg))
        return float(_sums(*some)[0])

    out = {name: added({}) - added({name: best}) for name, best in good.items()}
    return out | {"unseen": math.log(1 - UNKNOWN * min(m.unseen, 0.99))}


def balance(cloud: Cloud) -> tuple[np.ndarray, float]:
    """Where a thing should balance and what it should weigh, equally heavy all through: a long one
    by its width slice by slice, which says more than how high it lies, and any other filled from
    what is seen of it down to the ground."""
    own, cell = cloud.own, cloud.cell
    flat = own[:, :2] - own[:, :2].mean(axis=0)
    long = np.linalg.eigh(flat.T @ flat)[1][:, 1]
    side = np.array([-long[1], long[0]])
    s, t = own[:, :2] @ long, own[:, :2] @ side
    if np.ptp(s) > max(LONG_M, LONGER * np.ptp(t)):
        n = ((s - s.min()) / SLICE_M).astype(int)
        some = [n == k for k in range(n.max() + 1)]
        slices = np.array(
            [
                (s[g].mean(), np.ptp(t[g]), (t[g].max() + t[g].min()) / 2, own[g, 2].mean())
                for g in some
                if g.sum() > 2
            ]
        )
        if len(slices):  # or so little of it is seen that no slice has more than two points
            at, wide, across, z = slices.T
            its = np.maximum(wide, cell) ** 1.5
            where = float((its * at).sum() / its.sum())
            thick = np.minimum(np.maximum(z - cloud.ground, cell), wide)
            here = int(abs(at - where).argmin())
            middle = where * long + across[here] * side
            whole = float((np.maximum(wide, cell) * thick).sum()) * SLICE_M
            return np.array([*middle, z[here] - thick[here] / 2]), MASS_KG + DENSE * whole
    low = own[:, :2].min(axis=0)
    size = np.ptp(own[:, :2], axis=0)
    shape = int(size[0] / cell) + 3, int(size[1] / cell) + 3
    heights = _filled(_map(own, low - cell, shape, cell))
    high = np.where(np.isfinite(heights), np.maximum(heights - cloud.ground, 0.002), 0.0)
    i, j = np.indices(shape)
    whole = float(high.sum())
    middle = [
        float((high * (low[0] + (i - 1) * cell)).sum()) / whole,
        float((high * (low[1] + (j - 1) * cell)).sum()) / whole,
        cloud.ground + float((high * high).sum()) / whole / 2,
    ]
    return np.array(middle), MASS_KG + DENSE * whole * cell * cell


def _full(own: np.ndarray, cell: float, round_: np.ndarray, out: np.ndarray) -> float:
    """How much of the outline of a thing it fills, seen from above, with what it closes round."""
    low = own[:, :2].min(axis=0)
    rows, columns = (np.ptp(own[:, :2], axis=0) / cell).astype(int) + 2
    shape = int(rows), int(columns)
    is_ = np.isfinite(_filled(_map(own, low, shape, cell)))
    both = np.ones(shape, dtype=bool)
    for axis in (0, 1):
        a = np.moveaxis(is_, axis, 0)
        between = np.maximum.accumulate(a, axis=0) & np.maximum.accumulate(a[::-1], axis=0)[::-1]
        both &= np.moveaxis(between, 0, axis)
    at = low + cell * np.moveaxis(np.indices(shape), 0, -1).reshape(-1, 2)
    return float(both.sum() / max((at @ round_ <= out).all(axis=1).sum(), 1))


def _thin(points: np.ndarray, size: float) -> np.ndarray:
    """One point for each cell of space that has any."""
    if not len(points):
        return points
    cells = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    many = cells.max(axis=0) + 1
    _, first = np.unique(
        (cells[:, 0] * many[1] + cells[:, 1]) * many[2] + cells[:, 2], return_index=True
    )
    return np.asarray(points[first])


def _map(points: np.ndarray, low: np.ndarray, shape: tuple[int, int], cell: float) -> np.ndarray:
    """The highest of the points in each cell, and less than nothing where there is none. `low` is
    the middle of the first."""
    i, j = ((points[:, :2] - low) / cell + 0.5).T.astype(np.int64)
    inside = (i >= 0) & (j >= 0) & (i < shape[0]) & (j < shape[1])
    out = np.full(shape[0] * shape[1], -np.inf, dtype=np.float32)
    np.maximum.at(out, (i * shape[1] + j)[inside], points[inside, 2].astype(np.float32))
    return out.reshape(shape)


def _filled(heights: np.ndarray) -> np.ndarray:
    """The same with its holes closed, up to two cells wide: between two points of a surface that
    runs away from the camera there is more of it."""
    out = heights
    for pick, edge in ((np.maximum, -np.inf), (np.minimum, np.inf)):
        for axis in (0, 1):
            a = np.moveaxis(out, axis, 0)
            more = np.full((1, a.shape[1]), edge, dtype=np.float32)
            b = pick(pick(a, np.vstack((a[1:], more))), np.vstack((more, a[:-1])))
            out = np.moveaxis(b, 0, axis)
    return np.maximum(heights, out)


def _most(heights: np.ndarray, axis: int, before: int, after: int) -> np.ndarray:
    """The highest from so many cells before each to so many after it, along an axis."""
    a, spans = np.moveaxis(heights, axis, -1), 1
    out = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(before, after)], constant_values=-np.inf)
    while spans < before + after + 1:  # each is by now the highest of so many
        by = min(spans, before + after + 1 - spans)
        out = np.maximum(out[..., :-by], out[..., by:])
        spans += by
    return np.moveaxis(out, -1, axis)


def upended(way: np.ndarray) -> np.ndarray:
    """All of it turned so that a hand that points this way comes from above: 3 by 3."""
    if abs(way[2]) > 0.999:
        return np.eye(3)
    left = np.array([-way[1], way[0], 0.0]) / math.hypot(way[0], way[1])
    return np.stack((np.cross(left, -way), left, -way))


def _one_way(
    cloud: Cloud,
    way: np.ndarray,
    yaws: Sequence[float],
    middle: np.ndarray,
    kg: float,
    most: int,
    many: int = FEW,
) -> Iterator[Rated]:
    """The best grips of a hand that points one way, at each of these turns about it."""
    for yaw in yaws:
        yield from _closings(*_plane(cloud, way, yaw, middle, kg), most, many)


def _plane(
    cloud: Cloud, way: np.ndarray, yaw: float, middle: np.ndarray, kg: float, wide: int = 0
) -> tuple[np.ndarray, np.ndarray, _Plane]:
    """The heights of a thing and of all else over the plane square to a hand that points one way
    and is turned so far about it, and that plane."""
    turn, cell = upended(way), cloud.cell
    half, pad, thick = _in_cells(cell)
    edge = np.array([pad + 1 + wide, half + thick + 1 + wide]) * cell
    c, s = math.cos(yaw), math.sin(yaw)
    axes = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ turn
    mine, others = cloud.own @ axes.T, cloud.rest @ axes.T
    low, high = mine[:, :2].min(axis=0) - edge, mine[:, :2].max(axis=0) + edge
    shape = int((high[0] - low[0]) / cell) + 2, int((high[1] - low[1]) / cell) + 2
    own, rest = (_filled(_map(some, low, shape, cell)) for some in (mine, others))
    hand = np.column_stack((way, axes[1], np.cross(way, axes[1])))
    return own, rest, _Plane(low, cell, axes.T, hand, cloud.ground, axes @ middle, kg)


def _in_cells(cell: float) -> tuple[int, int, int]:
    """How far each way the pads are open and wide, and how thick a finger is, in cells."""
    return round(HALF_M / cell), round(PAD_M / cell), round(FINGER_M / cell)


@dataclass(frozen=True)
class _Plane:
    """The plane that a hand comes down on square, and what the thing on it weighs."""

    low: np.ndarray
    """The middle of its first cell."""
    cell: float
    back: np.ndarray
    """From the plane to the robot's frame, 3 by 3."""
    hand: np.ndarray
    ground: float
    weight: np.ndarray
    """Where the thing balances, on the plane."""
    kg: float


def _closings(
    mine: np.ndarray, others: np.ndarray, on: _Plane, most: int, many: int
) -> Iterator[Rated]:
    """The best grips of a hand turned one way, by the heights under it."""
    cell, back, hand = on.cell, on.back, on.hand
    half, pad, thick = _in_cells(cell)
    middles = np.arange(half + thick, mine.shape[1] - half - thick)
    if not len(middles):
        return
    # how high goes what is between the fingers, and what stands where they go or between them
    all_ = np.maximum(mine, others)
    finger = _most(_most(all_, 0, pad + 1, pad + 1), 1, 0, thick - 1)
    fingers = np.maximum(finger[:, middles + half], finger[:, middles - half - thick + 1])
    between = _most(_most(others, 0, pad, pad), 1, half - 1, half - 1)[:, middles]
    top = _most(_most(mine, 0, pad, pad), 1, half, half)[:, middles]
    # the height of the tool point in the world is linear over the plane
    up = back[2, 2]
    s, t = on.low[0] + np.arange(mine.shape[0]) * cell, on.low[1] + middles * cell
    level = back[2, 0] * s[:, None] + back[2, 1] * t[None]
    reach = v.TIP_M * abs(hand[2, 0]) + pad * cell * abs(hand[2, 2])
    least = on.ground + OVER_M + reach + (half + thick) * cell * abs(hand[2, 1])
    goes = np.isfinite(top)
    goes[:pad], goes[-pad - 1 :] = False, False
    places, frees, heights = [], [], []
    for n, deep in enumerate(DEEP_M):
        with np.errstate(invalid="ignore"):
            z = top - deep
            if up > 0.05:  # else it comes level, and its height is the plane's own
                z = np.maximum(z, (least - level) / up)
            free = goes & (fingers <= z - v.TIP_M + 0.001) & (between <= z - v.TIP_M + 0.004)
            free &= (top > z + ROWS[0] * LEVEL_M) & (level + up * z >= least - 0.001)
        frees.append(free)
        heights.append(z)
        i, j = np.nonzero(free)
        every = 1 + len(i) // many
        places.append(np.stack((np.full(len(i), n), i, j))[:, ::every])
    free, z, some = np.stack(frees), np.stack(heights), np.concatenate(places, axis=1)
    if not some.shape[1]:
        return
    its = _rates(mine, all_, (some[1], some[2], z[tuple(some)]), on)[0]
    best_ = some[:, np.argsort(-its)[:most]]
    more = (best_[:, :, None] + np.array(ROUND).T[:, None]).reshape(3, -1)
    more = more[:, ((more >= 0) & (more < np.array(free.shape)[:, None])).all(axis=0)]
    more = np.unique(more[:, free[tuple(more)]], axis=1)
    yield from _rated(mine, all_, (more[1], more[2], z[tuple(more)]), on, most)


def _rated(
    mine: np.ndarray, all_: np.ndarray, places: tuple[np.ndarray, ...], on: _Plane, most: int
) -> Iterator[Rated]:
    """The best of the grips at these places of the plane: rows, columns from the first that a hand
    fits at, and heights."""
    rate, at, marks, tilts = _rates(mine, all_, places, on)
    for n in np.argsort(-rate)[:most]:
        if np.isfinite(rate[n]):
            its = {name: float(one[n]) for name, one in marks.items()}
            yield Rated(on.back @ at[:, n], on.hand, Marks(**its, tilts=tilts, kg=on.kg))


def _rates(
    mine: np.ndarray, all_: np.ndarray, places: tuple[np.ndarray, ...], on: _Plane
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], float]:
    """What the marks of the grips at these places add up to, where these are on the plane, the
    marks by their names, and how far off straight down the hand points."""
    cell, back, hand = on.cell, on.back, on.hand
    half, pad, thick = _in_cells(cell)
    i, j, z = places
    j = j + half + thick
    s, t = on.low[0] + i * cell, on.low[1] + j * cell
    known = np.isfinite(all_).astype(np.float32)
    begins = np.stack((j + half, j - half - thick + 1))
    unseen = 1 - _mean(known, i, begins, pad, thick).mean(axis=0)
    covered, touches, tips, widens, wide, off, reach = _marks(mine, i, j, z, on)
    along, deep = s - on.weight[0], z - on.weight[2]
    # how far beside where it balances the line runs on which the pads close, level
    gap = along[:, None] * back[:, 0] + deep[:, None] * back[:, 2]
    gap -= (gap @ hand[:, 1])[:, None] * hand[:, 1]
    beside = np.hypot(gap[:, 0], gap[:, 1])
    tilts = math.degrees(math.acos(min(1.0, max(-1.0, -hand[2, 0]))))
    same = (np.full(len(i), x) for x in (tilts, on.kg))
    rate = _sums(touches, tips, widens, wide, off, beside, *same)
    high = np.clip(deep, 0, HIGH_M) + 2 * np.clip(reach - ENOUGH_M, 0, HIGH_M)
    rate += np.log1p(-UNKNOWN * unseen) - 8 * HIGH * high  # so much the odds move for the share
    rate[(covered < LEAST) | (wide > WIDEST_M)] = -np.inf
    marks = dict(touches=touches, tips=tips, widens=widens, wide=wide, off=off, beside=beside)
    return rate, np.stack((s, t, z)), marks | {"unseen": unseen, "high": high}, tilts


def _marks(
    mine: np.ndarray, i: np.ndarray, j: np.ndarray, z: np.ndarray, on: _Plane
) -> tuple[np.ndarray, ...]:
    """What the two pads would meet at each of these places: how much of them has something of the
    thing between, how much touches and how far on from the tool point, how much wider the thing
    gets over them, how far apart they stop, how far its middle is off, and how far back from the
    tool point it reaches there."""
    half, pad, _ = _in_cells(on.cell)
    lane, across = np.arange(-pad, pad + 1), np.arange(-half, half + 1)
    patch = mine[i[:, None, None] + lane[:, None], j[:, None, None] + across]
    levels = np.arange(ROWS[0], ROWS[1] + 1) * LEVEL_M
    solid = patch[:, None] >= (z[:, None] + levels)[:, :, None, None].astype(np.float32)
    met = solid.any(axis=-1)
    a = np.where(met, solid.argmax(axis=-1), 2 * half).astype(np.float32)
    b = np.where(met, 2 * half - solid[..., ::-1].argmax(axis=-1), 0).astype(np.float32)
    first, last = a.min(axis=(1, 2)), b.max(axis=(1, 2))
    touches, ahead = [], []
    for gap in (a - first[:, None, None], last[:, None, None] - b):
        on_it = met * np.where(gap < 0.5, 1.0, np.where(gap < 1.5, NEXT, 0.0))
        many = on_it.sum(axis=2)
        touches.append(on_it.mean(axis=(1, 2)))
        ahead.append(-(many @ levels) / np.maximum(many.sum(axis=1), 1e-6))
    n = np.maximum(met.sum(axis=(1, 2)), 1)
    middle = ((a + b) * met).sum(axis=(1, 2)) / n / 2
    # how the width changes from lane to lane: a straight line through all of them
    of_lane = lane - ((met * lane).sum(axis=(1, 2)) / n)[:, None, None]
    slope = (met * of_lane * (b - a)).sum(axis=(1, 2)) / np.maximum(
        (met * of_lane**2).sum(axis=(1, 2)), 1e-6
    )
    return (
        met.mean(axis=(1, 2)),
        np.minimum(*touches),
        (ahead[0] + ahead[1]) / 2,
        abs(slope) * len(lane) * on.cell,
        np.maximum(last - first, 0.5) * on.cell,
        (middle - half) * on.cell,
        patch.max(axis=(1, 2)) - z,
    )


def _mean(some: np.ndarray, i: np.ndarray, begins: np.ndarray, pad: int, thick: int) -> np.ndarray:
    """The mean of a finger's cells, from each of these places on along the second axis."""
    lane, along = np.arange(-pad, pad + 1), np.arange(thick)
    wide = np.pad(some, ((0, 0), (0, thick)))
    return np.asarray(
        wide[i[None, :, None, None] + lane[:, None], begins[..., None, None] + along].mean(
            axis=(2, 3)
        )
    )


DOWN = np.array([0.0, 0.0, -1.0])


def ways(away: float) -> list[np.ndarray]:
    """The ways in which a hand may point that does not come from straight above: leaning, and
    nearly level only about away from the robot, whose yaw is `away`."""
    out = []
    for pitch, turns in WAYS:
        out += [_way(pitch, away + math.radians(by)) for by in turns]
    return out


def _way(pitch: float, yaw: float) -> np.ndarray:
    a = math.radians(pitch)
    return np.array([math.cos(a) * math.cos(yaw), math.cos(a) * math.sin(yaw), -math.sin(a)])


def alike(one: Rated, other: Rated) -> bool:
    """Whether two grips are one for a pilot: near each other, and turned alike."""
    if float(np.linalg.norm(one.at - other.at)) > APART_M:
        return False
    least = math.cos(math.radians(APART_DEG))
    return bool(
        one.hand[:, 0] @ other.hand[:, 0] > least and abs(one.hand[:, 1] @ other.hand[:, 1]) > least
    )


def best(some: Iterable[Rated]) -> list[Rated]:
    """The same, the best first, and of those that are alike only the best."""
    out: list[Rated] = []
    for one in sorted(some, key=lambda x: -x.order):
        if not any(alike(one, other) for other in out):
            out.append(one)
    return out


class Study:
    """A thing, thinned and weighed once, for all that is asked of it."""

    def __init__(self, cloud: Cloud, kg: float | None = None) -> None:
        self.cloud = cloud.thinned()
        self.middle, looks = balance(self.cloud)
        self.kg = min(looks, MOST_KG) if kg is None else kg  # unless somebody has weighed it

    def down(self, most: int = 6) -> list[Rated]:
        """The best grips straight from above for each turn of the hand, the best first."""
        yaws = np.pi * np.arange(YAWS) / YAWS
        its = self.middle, self.kg
        some = _one_way(self.cloud, DOWN, yaws.tolist(), *its, most, MANY)
        return sorted(some, key=lambda one: -one.order)

    def leaning(
        self, away: float, goes: Callable[[list[Rated]], list[Rated]] = lambda some: some
    ) -> list[Rated]:
        """The best grips of a hand that leans, or comes level: roughly from all sides, and then
        more closely round the best of those that go. `away`: the yaw of the way from the robot to
        it."""
        turns = (np.pi * np.arange(6) / 6).tolist()
        its = self.middle, self.kg
        coarse = replace(self.cloud, fine=max(self.cloud.fine, ROUGH_M / 1.2))
        size = coarse.cell / 2
        coarse = replace(coarse, own=_thin(coarse.own, size), rest=_thin(coarse.rest, size))
        rough = [one for way in ways(away) for one in _one_way(coarse, way, turns, *its, 1)]
        out = best(goes(rough))[:CLOSER]
        for one in tuple(out):
            way = one.hand[:, 0]
            pitch, yaw = math.degrees(math.asin(-way[2])), math.atan2(way[1], way[0])
            for up, by in ((0, 0), (12, 0), (-12, 0), (0, 20), (0, -20)):
                turned = math.radians(by) / max(math.cos(math.radians(pitch)), 0.3)
                to = _way(min(pitch + up, 85.0), yaw + turned)
                shuts = upended(to) @ one.hand[:, 1]
                about = math.atan2(-shuts[0], shuts[1])
                near = [about + math.radians(x) for x in (-12, 0, 12)]
                out += _one_way(self.cloud, to, near, *its, 1)
        return sorted(out, key=lambda one: -one.order)

    def given(self, at: np.ndarray, hand: np.ndarray) -> Rated | None:
        """One grip that somebody else names, rated as the ones that are found here: its tool point,
        and the hand as in `Rated`. None where the pads would have nothing of the thing between
        them. What stands where its fingers go counts for nothing here."""
        shuts = upended(hand[:, 0]) @ hand[:, 1]
        yaw = math.atan2(-shuts[0], shuts[1])
        mine, others, on = _plane(self.cloud, hand[:, 0], yaw, self.middle, self.kg, ROUND_IT)
        half, pad, thick = _in_cells(on.cell)
        s, t, z = on.back.T @ at
        i, j = round((s - on.low[0]) / on.cell), round((t - on.low[1]) / on.cell)
        if not pad <= i < mine.shape[0] - pad - 1:
            return None
        if not half + thick <= j < mine.shape[1] - half - thick:
            return None
        place = np.array([i]), np.array([j - half - thick]), np.array([z])
        return next(_rated(mine, np.maximum(mine, others), place, on, 1), None)
