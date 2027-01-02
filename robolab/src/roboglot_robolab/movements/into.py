"""The level way under what hangs over a place, and out from under that again.

What stands in a cupboard, in a case on its side or under a board has something over it. A hand
that comes down from above meets that, and so does what a hand takes up in there. Such a place is
open to a side. In front of that the hand comes down, goes in level, and level out again the same
way.

Which way is out the hand itself says: where one that leans has its wrist, and for one that points
straight down square to the line on which its pads close, for so they pass by what they let go of.
How far out nothing hangs over it any more, and whether it touches nothing till there, is worked out
on what the looks show before anything moves. No other way is looked for, and none is tried."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import base_for_point, matrix, pad_forward
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.over import APART_M, ARM_IN_M, COLUMN_M, Free, arm_in

FAR_M, STEP_M, MORE = 0.45, 0.01, 2
"""How far out a place is looked for over which nothing hangs, how finely, and so many steps farther
out the hand goes where that is free too: a look is good to a centimetre."""
UPS_M = (0.03, 0.02, 0.04, 0.01, 0.05, 0.06)
"""So far over where it is to stand a thing goes in, the first that is free: over the lip that many
a case has in front, and under what hangs there. One counts where there is room `SPARE_M` under and
over it as well, or at least to one of these sides: a thin board may lie just between two of the
parts that the hand is taken for."""
SPARE_M = 0.01
DROPS_M = (0.0, 0.01, 0.02)
"""And by so much lower than it is held it comes out, where it touches what hangs over it."""
STEEP = math.cos(math.radians(75.0))
"""A hand whose fingers go level by less than this share of their way points straight down."""
UPRIGHT = 0.3
"""And one whose pads close along a line that is level by less than this closes up and down."""
OVER_M, LOW_M = 0.45, 0.25
"""What hangs higher than the first of these over a part of the hand is over no way that it goes,
and what hangs no higher than the second keeps it from going up."""
NEAR_M, IN_M = 0.01, 0.006
"""What is no farther than this from a hand that has let go of something was there before it opened,
and is not met on its way out. And so much may one of its parts stand in something: it is rounder
than the hand is, and a look is not so good."""
EDGE_M, FEW = 0.01, 2
"""So much at the edge of a part of the hand does not count where it is asked what hangs over it,
and so few points neither: what stands right beside a hand looks as if it went into it a little."""
IN_PARTS, ARM_STEP_M = 3, 0.02
"""The arm behind the hand is looked at in so many places of the level way, and after so much each
where it goes up or back."""
BACK_STEPS = 8
"""So many steps the open hand draws back along its fingers before it goes level out, if it has
room there: a finger that is inside of what it has let go of would take that along. Something hollow
that it had by the wall was tipped over so four times on our practice engine."""
NEARER_M = 0.003
"""On that way no part of the hand comes nearer than this to what it stood beside at the start, and
`SPARE_M` stays free round it else. Once its back came up against what hung over it by so few
millimetres that the looks had it free, and took the whole case along."""


CELL_M, TURN_DEG = 0.01, 15
"""How finely it is asked whether a thing goes level out from a place, and which way."""
WIDE_DEG = 45.0
"""A way out stays by so much off those that meet a wall beside it, if so many go."""


@dataclass(frozen=True)
class Into:
    """The level way out from a place."""

    out: np.ndarray
    """Which way that is, of length 1."""
    far: float
    """How far out nothing hangs over the hand and what it holds, metres. 0 where nothing does at
    the place itself."""
    up: float
    """How far over its place the thing goes in, metres, less than nothing where it comes out so
    much lower than it is held."""

    @property
    def yaw(self) -> int:
        """Towards which yaw it is open, degrees."""
        return round(math.degrees(math.atan2(self.out[1], self.out[0])))

    def inside(self, at: np.ndarray) -> np.ndarray:
        """Where the tool point is at the end of the level way in, for one that is to stand here."""
        return np.asarray(at + self.up * v._Z)

    def front(self, at: np.ndarray) -> np.ndarray:
        """And where that way begins, in front of the opening."""
        return np.asarray(at + self.up * v._Z + self.far * self.out)


def opens(
    points: np.ndarray, foot: np.ndarray, middle: np.ndarray, height: float, top: float, low: float
) -> float | None:
    """Towards which yaw a thing that stands in a place goes level out from under what hangs over
    it, or None where by the looks it does not. `foot` are the cells that it stands on, from that
    `middle` on, and it goes from that `height` up to `top`. From `low` on something hangs over it.
    Between walls that is square to the opening, the middle of all ways side by side that go, and
    where it is open to many sides it is the one that is towards the robot."""
    up = min(max(low - top - CELL_M, CELL_M), max(UPS_M))  # it goes over a lip so high
    n = math.ceil((FAR_M + float(np.abs(foot).max())) / CELL_M) + 1
    at, z = np.rint((points[:, :2] - middle) / CELL_M).astype(int) + n, points[:, 2]
    near = ((at >= 0) & (at <= 2 * n)).all(axis=1)
    at, z = at[near], z[near]
    stands, hangs = (np.zeros((2 * n + 1, 2 * n + 1), dtype=bool) for _ in range(2))
    stands[tuple(at[(z > height + up) & (z <= min(top + up, low - s.CELL_M / 2))].T)] = True
    hangs[tuple(at[(z > top) & (z < top + OVER_M)].T)] = True
    turns = np.radians(np.arange(0, 360, TURN_DEG))
    ways = np.column_stack((np.cos(turns), np.sin(turns)))
    far = np.arange(0.0, FAR_M, CELL_M)
    cells = np.rint((ways[:, None, None] * far[:, None, None] + foot) / CELL_M).astype(int) + n
    free, goes = (~some[cells[..., 0], cells[..., 1]].any(axis=2) for some in (hangs, stands))
    first = free.argmax(axis=1)
    ok = np.array([one.any() for one in free])
    ok &= [bool(one[: k + 1].all()) for one, k in zip(goes, first, strict=True)]
    here = math.degrees(math.atan2(-middle[1], -middle[0]))
    if ok.all() or not ok.any():
        return here if ok.any() else None
    out = list[float]()
    begins = [k for k in np.flatnonzero(ok) if not ok[k - 1]]
    for k in begins:
        many = int(np.argmin(np.roll(ok, -k)))
        half = (many - 1) / 2 * TURN_DEG
        one, spare = k * TURN_DEG + half, max(0.0, half - WIDE_DEG)
        out.append(one + min(max(off(here, one), -spare), spare))
    return min(out, key=lambda one: abs(off(one, here)))


def off(yaw: float, other: float) -> float:
    """How far a yaw is off another, from -180 to 180 degrees."""
    return (yaw - other + 180.0) % 360.0 - 180.0


def stands_under(top: float, its: np.ndarray, rest: np.ndarray) -> float | None:
    """Towards which yaw it is open where something stands that something else hangs over, degrees:
    a thing with such a top, of which these points are seen, and this `rest` round it. None where
    nothing hangs over it by the looks, and where that is open to no side."""
    middle = (its[:, :2].min(axis=0) + its[:, :2].max(axis=0)) / 2
    foot = np.unique(np.rint((its[:, :2] - middle) / CELL_M).astype(int), axis=0)
    n = int(np.abs(foot).max())
    stands = np.zeros((2 * n + 1, 2 * n + 1), dtype=bool)
    stands[tuple((foot + n).T)] = True
    cells = np.rint((rest[:, :2] - middle) / CELL_M).astype(int) + n
    near = ((cells >= 0) & (cells <= 2 * n)).all(axis=1)
    over = rest[near, 2][stands[tuple(cells[near].T)]]
    over = over[(over > top + 2 * CELL_M) & (over < top + OVER_M)]
    if len(over) <= FEW:
        return None
    return opens(rest, foot * CELL_M, middle, float(its[:, 2].min()), top, float(over.min()))


def outs(at: np.ndarray, turn: np.ndarray) -> list[np.ndarray]:
    """Which ways are level out for a hand that is turned like this: one, or both along its open
    side for a hand that points down, that towards the robot first."""
    ahead, shuts, _ = matrix(turn).T
    side = np.cross(v._Z, shuts)
    if float(np.linalg.norm(side)) < UPRIGHT:
        side = ahead * [1.0, 1.0, 0.0]
    side = side / max(float(np.linalg.norm(side)), 1e-9)
    if abs(leans := float(ahead @ side)) > STEEP:
        return [np.asarray(-math.copysign(1.0, leans) * side)]
    nearer = -math.copysign(1.0, float(side @ at)) * side
    return [nearer, -nearer]


class _Swath:
    """What spheres come by on a level way out, wherever so high over where they are it begins: each
    point over the stretch of the way on which it is met, for all that are no farther aside than a
    sphere needs room. They are the same at every height, and so they are looked for once."""

    def __init__(
        self,
        points: np.ndarray,
        spheres: np.ndarray,
        needs: np.ndarray,
        out: np.ndarray,
        low: float,
        high: float,
        over: float = 0.0,
        far: float = FAR_M,
    ) -> None:
        """It is asked between these heights, `low` and `high`, so `far` out, and for what hangs up
        to so much `over` them."""
        axes, most = np.column_stack((out, np.cross(v._Z, out), v._Z)), float(needs.max())
        p, c = points @ axes, spheres @ axes
        a, b = c.min(axis=0) - most, c.max(axis=0) + most
        a[2], b[0], b[2] = a[2] + low, b[0] + far, b[2] + high + over
        p = p[((p > a) & (p < b)).all(axis=1)]
        pairs = [np.empty((3, 0))]
        for i in range(0, len(p), 2000):
            some = p[i : i + 2000]
            left = needs**2 - (some[:, None, 1] - c[:, 1]) ** 2
            j, k = np.nonzero(left > 0)
            pairs.append(np.stack((some[j, 0] - c[k, 0], some[j, 2] - c[k, 2], left[j, k])))
        self.ahead, self.higher, self.left = np.concatenate(pairs, axis=1)
        near = (self.higher > low - most) & (self.higher < high + most)
        self.near = self.ahead[near], self.higher[near], self.left[near]

    def stands(self, up: float) -> bool:
        """Whether one of the spheres stands in something where it begins, so much higher."""
        ahead, higher, left = self.near
        return bool((left > (higher - up) ** 2 + ahead**2).any())

    def met(self, up: float) -> np.ndarray:
        """At which steps one of them does, on the way out from there."""
        ahead, higher, left = self.near
        half = left - (higher - up) ** 2
        ok = half > 0
        return self._steps(ahead[ok], half[ok])

    def hangs(self, up: float, over: float) -> np.ndarray:
        """And at which steps something hangs over one of them, up to so much higher."""
        higher = self.higher - up
        ok = (higher > 0) & (higher < over)
        return self._steps(self.ahead[ok], self.left[ok])

    @staticmethod
    def _steps(ahead: np.ndarray, square: np.ndarray) -> np.ndarray:
        many, half = round(FAR_M / STEP_M) + 1, np.sqrt(square)
        ends = np.ceil((ahead - half) / STEP_M), np.floor((ahead + half) / STEP_M) + 1
        begun, left = (
            np.bincount(np.clip(one, 0, many).astype(int), minlength=many + 1) for one in ends
        )
        return np.asarray(np.cumsum(begun - left)[:many] > 0)


def finds(
    points: np.ndarray,
    parts: np.ndarray,
    needs: np.ndarray,
    at: np.ndarray,
    turn: np.ndarray,
    ups: Sequence[float] = UPS_M,
    near: np.ndarray | None = None,
    over: float = OVER_M,
) -> Into | None:
    """The level way out from a pose of the tool point, for a hand and what it holds, which are
    `parts` round that point and need so much room each. `near`: the points that it is not to stand
    in, where it stands right at some of the others already. `over`: so far up something hangs over
    its way. None where it is free on none."""
    needs = np.maximum(needs, APART_M)
    stood, ways = at + parts @ matrix(turn).T, outs(at, turn)
    between = min(ups) - SPARE_M, max(ups) + SPARE_M
    if near is None:  # most that do not go stand in something right there, which is soon told
        here = _Swath(points, stood, needs, ways[0], *between, far=0.0)
        if not (ups := _roomy(here, ups)):
            return None
    all_ = [_Swath(points, stood, needs, out, *between, over) for out in ways]
    its = all_ if near is None else [_Swath(near, stood, needs, out, *between) for out in ways]
    for up in ups:
        found = list[Into]()
        for out, hang, stand in zip(ways, all_, its, strict=True):
            free = ~hang.hangs(up, over)
            if not free.any():
                continue
            goes = ~stand.met(up)
            if goes[: (first := int(free.argmax())) + 1].all():
                more = 0
                while first and more < MORE and (free & goes)[first + more + 1 :][:1].any():
                    more += 1
                found.append(Into(out, (first + more) * STEP_M, up))
        if found:
            return min(found, key=lambda one: one.far)
    return None


def _roomy(its: _Swath, ups: Sequence[float]) -> list[float]:
    """Those of these heights at which it stands in nothing, first those with the most room."""
    room = dict[int, bool]()

    def free(mm: int) -> bool:
        if mm not in room:
            room[mm] = not its.stands(mm / 1000)
        return room[mm]

    spare = round(1000 * SPARE_M)
    some = [round(1000 * up) for up in ups]
    sides = {mm: free(mm - spare) + free(mm + spare) for mm in some if free(mm)}
    return [mm / 1000 for mm in sorted(sides, key=lambda mm: -sides[mm]) if sides[mm]]


def room_over(
    points: np.ndarray,
    parts: np.ndarray,
    needs: np.ndarray,
    at: np.ndarray,
    turn: np.ndarray,
    most: float,
    hand: int | None = None,
) -> float:
    """How far straight up a hand gets there, and what it holds, before it comes upon something that
    hangs over it, up to so far. `hand`: how many of the parts are its own, if not all.

    What stands right beside it hangs over nothing, however high it goes. So of each part of the
    hand so much at its edge does not count (`EDGE_M`), of what it holds no cell that has not some
    of it all round, and a few points alone are no board (`FEW`)."""
    hand = len(parts) if hand is None else hand
    spheres = parts @ matrix(turn).T
    n = math.ceil((float(np.abs(spheres[:, :2]).max()) + float(needs.max())) / STEP_M) + 1
    line = np.arange(-n, n + 1) * STEP_M
    tops = np.full((2 * n + 1, 2 * n + 1), -math.inf)
    for (x, y, z), need in zip(spheres[:hand], needs[:hand], strict=True):
        off = (line[:, None] - x) ** 2 + (line - y) ** 2
        over = off < max(0.0, need - EDGE_M) ** 2
        tops[over] = np.maximum(tops[over], z + np.sqrt(need**2 - off[over]))
    if hand < len(parts):
        i, j = (np.rint(spheres[hand:, :2] / STEP_M).astype(int) + n).T
        own = np.full(tops.shape, -math.inf)
        np.maximum.at(own, (i, j), spheres[hand:, 2])
        its = own > -math.inf
        for axis in (0, 1):
            its &= np.roll(own > -math.inf, 1, axis) & np.roll(own > -math.inf, -1, axis)
        tops = np.maximum(tops, np.where(its, own, -math.inf))
    off = points - at
    cells = np.rint(off[:, :2] / STEP_M).astype(int) + n
    near = ((cells >= 0) & (cells <= 2 * n)).all(axis=1)
    left = off[near, 2] - tops[tuple(cells[near].T)]
    left = np.sort(left[(left > 0) & (left < most)])
    return float(left[FEW]) if len(left) > FEW else most


def is_low(points: np.ndarray, at: np.ndarray, turn: np.ndarray) -> bool:
    """Whether something hangs so low over an open hand there that it cannot go up."""
    return room_over(points, *of_hand(), at, turn, LOW_M) < LOW_M


def arm_goes(
    points: np.ndarray,
    q: Any,
    closure: float,
    at: np.ndarray,
    turn: np.ndarray,
    way: np.ndarray,
    most: float,
) -> float:
    """How far the hand goes that way from there, up to so far, before the arm behind it comes into
    something: a board may hang higher than the hand itself gets. What the arm is beside where that
    begins does not count, and nor does how far it gets at all."""
    ahead, q, deep = pad_forward(closure), kinematics.START_RAD if q is None else q, ARM_IN_M
    steps = math.ceil(most / ARM_STEP_M)
    for step in range(steps + 1):
        to = base_for_point(at + min(step * ARM_STEP_M, most) * way, turn, ahead)
        if isinstance(held := kinematics.inverse(to, q), kinematics.Unreachable):
            break
        q, into = held.q, arm_in(points, held.q)[0]
        if not step:
            deep = max(deep, into + NEARER_M)
        elif into > deep:
            return (step - 1) * ARM_STEP_M
    return most


def lets_go(
    points: np.ndarray,
    q: Any,
    at: np.ndarray,
    turn: np.ndarray,
    far: float = BACK_STEPS * STEP_M,
) -> tuple[float, Into] | None:
    """The way out for a hand that has just opened round something: how far back along its fingers,
    which is as far as it has room there, and the level way from that. One that leaves room round
    the arm behind it goes first, and then one on which that gets by at all: the hand stands up to
    1 cm higher than it was sent once it has let go. None where nothing hangs low over it or over
    that arm as it draws `far` back, or no such way is free."""
    (parts, needs), ahead = of_hand(), matrix(turn)[:, 0]
    if not is_low(points, at, turn) and arm_goes(points, q, 0.0, at, turn, -ahead, far) >= far:
        return None
    stood, back = at + parts @ matrix(turn).T, 0
    near = points[~s.near_any(points, np.column_stack((stood, needs)), NEAR_M)]
    most = float(needs.max()) + 2 * SPARE_M
    least = np.minimum(needs + SPARE_M, s.nearest(points, stood, most)[0]) - NEARER_M
    while back < BACK_STEPS:
        next_ = stood - (back + 1) * STEP_M * ahead
        if (s.nearest(points, next_, most)[0] < least).any():
            break
        back += 1
    some = list[tuple[float, Into, list[tuple[np.ndarray, np.ndarray]]]]()
    for so_far in (step * STEP_M for step in range(back, -1, -1)):
        begins = at - so_far * ahead
        if so_far and not list(arms(points, q, 0.0, [(begins, turn)])):
            continue
        one = finds(points, parts, needs, begins, turn, (0.0,), near)
        if one is not None and (one.far or so_far):
            ends = np.linspace(begins, begins + one.far * one.out, IN_PARTS)
            some.append((so_far, one, [(to, turn) for to in ends]))
    for more in (ARM_STEP_M, 0.0):
        for so_far, one, goes in some:
            if len(list(arms(points, q, 0.0, goes, more))) == len(goes):
                return so_far, one
    return some[0][:2] if some else None


def others(free: Free, at: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """All that the looks show but what the hand holds, here and where it was before."""
    load, points = free.load, free.load.others
    if not len(load.hangs):
        return points
    own = np.vstack([a + load.hangs @ matrix(b).T for a, b in (*load.held, (at, turn))])
    return points[~s.near_any(points, np.column_stack((own, np.full(len(own), COLUMN_M))))]


def to_place(
    free: Free, at: np.ndarray, turn: np.ndarray, now: Any, over: float = OVER_M
) -> Into | None:
    """The level way for what the hand holds to a place that something hangs over, up to so far:
    `at` is where the tool point is once it stands there, and `now` where it is, and how it is
    turned."""
    return finds(others(free, *now), free.load.at, free.load.needs, at, turn, over=over)


def from_here(free: Free, at: np.ndarray, turn: np.ndarray) -> Into | None:
    """The level way out for the hand as it is, with what it holds."""
    load, drops = free.load, [-one for one in DROPS_M]
    its = others(free, at, turn), load.at, load.needs, at, turn
    if (way := finds(*its, drops, load.points)) is not None:
        return way
    # what has not been lifted slides over what it stands on
    low = float((load.at @ matrix(turn).T)[:, 2].min()) + at[2]
    return finds(*its, (0.0,), load.points[load.points[:, 2] > low + SPARE_M])


def over_it(
    free: Free,
    at: np.ndarray,
    turn: np.ndarray,
    most: float = OVER_M,
    arm: v.Arm | None = None,
    now: Any = None,
) -> float:
    """How far straight up the hand gets from there with what it holds before it comes upon what
    hangs over it by the looks, up to so far. `arm`: as it is there, where that is to have room
    behind the hand as well. `now`: where the tool point is, and how it is turned, if not there."""
    load, points = free.load, others(free, *(now or (at, turn)))
    most = room_over(points, load.at, load.needs, at, turn, most, load.hand)
    return most if arm is None else arm_goes(points, arm.q, arm.closure, at, turn, v._Z, most)


def arms(
    points: np.ndarray,
    q: Any,
    closure: float,
    poses: Sequence[tuple[np.ndarray, np.ndarray]],
    more: float = 0.0,
) -> Iterator[Any]:
    """The joints with which the arm holds the hand at each of these poses, one after the other,
    as long as it gets there and stands in nothing, with so much `more` room round it."""
    ahead, q = pad_forward(closure), kinematics.START_RAD if q is None else q
    for at, turn in poses:
        held = kinematics.inverse(base_for_point(at, turn, ahead), q)
        if isinstance(held, kinematics.Unreachable):
            return
        if arm_in(points, held.q)[0] > ARM_IN_M - more:
            return
        q = held.q
        yield q


def along(way: Into, at: np.ndarray, turn: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The poses of a level way in at which the arm is looked at, from in front to the place."""
    front, inside = way.front(at), way.inside(at)
    shares = np.linspace(0.0, 1.0, IN_PARTS)
    return [(front + share * (inside - front), turn) for share in shares] + [(at, turn)]


def gets_in(
    points: np.ndarray, q: Any, way: Into, at: np.ndarray, turn: np.ndarray, more: float = 0.0
) -> bool:
    """Whether the arm behind the open hand gets along such a way and down to the place, with so
    much `more` room round it than it needs."""
    poses = along(way, at, turn)
    return len(list(arms(points, q, 0.0, poses, more))) == len(poses)


def thinned(parts: np.ndarray, cell: float = 0.02) -> np.ndarray:
    """One of these points for each cell so large: a thing as large as a hand takes needs no more
    to be held against a map that has one for each centimetre."""
    _, first = np.unique(np.rint(parts / cell).astype(int), axis=0, return_index=True)
    return np.asarray(parts[first])


def of_hand(closure: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The hand by itself: its parts round the tool point, and what room each needs."""
    hand = s.Hand.of(closure)
    return hand.at, hand.radii - IN_M
