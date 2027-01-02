"""The grips on something flat that leans: across its thickness, with the hand along its face.

A board, a book or a tray that leans out of a box or on a wall has no two upright sides for a hand
from straight above: that closes on a slope, and slides off it. Between the pads it lies flat only
if the fingers point along its face. So they go in over its edges, down the slope at the end that
sticks out and level at its sides, one finger over it and one under it.

What leans out of something rests on its rim and on the ground in it, and as long as it does these
bear it: the hand at its end has little to lift, however far from there the thing balances. Lifted
clear as it leans, something heavy turns between the pads or slips out of them. So it is drawn up
over that rim with the hand turning as it gets steeper."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements import placed
from roboglot_robolab.movements.body import Body, Lay, call

LEANS_DEG = 12.0, 78.0
"""From where to where the face of a thing is off level for these grips to be looked for. What is
nearer to level or to upright a hand takes from straight above, or from a side."""
FLAT_M, SHARE = 0.004, 0.6
"""What is no farther than this off a plane is of a face, as keys and the grooves between them are,
and so much of all that is seen of a thing has to be of its largest one."""
PLANES, TURNED = 64, 3
"""Through how many threes of its points a plane is laid to find that, and how often the best one is
laid anew through all that is on it."""
THICK_M, THIN_M = 0.07, 0.0015
"""How thick it is at the most, for one finger to have room over it and one under it. And of how
large a cell of space one point is enough to tell."""
ASIDE_DEG = (0.0, 25.0, -25.0, 50.0, -50.0)
"""By how much a hand may be turned over the face, off square to the edge that it goes in over: the
pads lie as flat then, and the arm may get there where it does not get there square."""
UP = 0.1
"""How far up the fingers point at the most, as a sine: a hand that comes from under a thing has
what that stands on in its way."""
DEEP_M, EACH = (0.036, 0.028, 0.020), 2
"""How deep over an edge the tool point goes, the deepest first for which the hand has room: with
the first the palm is just before the edge. And how many places along it are kept for each way."""
NEAR_M, BESIDE_M, FEW, OWN_M = (0.025, 0.04), 0.04, 5, 0.006
"""What a thing leans on is no farther over its face than the first, and under what is seen of its
thickness than the second, since that may hide some of it, or so far beside it at the most, where so
many points show it. What is no farther than the last from its own sides, or from its top end, is
taken for these: of a side that is seen aslant some pixels are always left over."""
BEHIND_M, HIGH_M, PAST_M = 0.45, 0.02, 0.015
"""And it is in that where something stands so near behind its low end at most, higher than that by
the second. It is out of it where its low end is past it by the last."""
OVER_M, TOP_M, LIFT_M = 0.03, 0.03, 0.03
"""So far over what it leaned on its low end goes. What leans on something with its top end, up to
the second from there, only stands beside it. And so far the hand lifts what it has closed on."""
STEEP_DEG, BENDS = (60.0, 50.0, 40.0), 24
"""How steep something gets as it comes out, off level: the first of these for which the arm gets
there. The steeper it hangs the less it turns between the pads, but the one under it has to bear
some of it, or it slides out between them: so that leans by 30 degrees at the least, as a hand does
that lifts something heavy (`grips.LEAN_DEG`). And in so many parts that way is laid out."""
SPEED_M_S, NEARLY_M, END_M = 0.15, 0.03, 0.01
"""How fast the hand goes on that way, if nobody says. Who names no less than all of it but for the
second has it go to its end. And what is no higher than the last over the lowest of a thing is of
its low end."""
CLOSED_M, ALIKE = 0.02, math.cos(math.radians(10.0))
"""A hand that has closed so near to a grip, its pads turned no farther off, has closed there."""
FLAT, ACROSS = math.sin(math.radians(20.0)), math.cos(math.radians(20.0))
"""Pads that close on a face farther off square to it than the last, and not along it up to the
first, lie on it with an edge alone. In our practice engine 1 of 18 grips that went over no edge
held a flat thing that leans by 15 to 60 degrees."""
DEEPER, SQUARER = 1.0, 0.1
"""Of two grips that hold as well the one that is deeper over its edge comes first, by so much of a
share for each metre of that, and the one that is square to it, by so much for each radian off."""


@dataclass(frozen=True)
class Face:
    """The largest flat face of a thing that leans."""

    at: np.ndarray
    """Its middle."""
    normal: np.ndarray
    """Square to it, up."""
    along: np.ndarray
    """The way of its length, in the plane."""
    length: float
    width: float
    thick: float
    """How far under it more of the thing is seen."""

    @property
    def leans(self) -> float:
        """How far off level it is, degrees."""
        return math.degrees(math.acos(min(1.0, float(self.normal[2]))))

    @property
    def up(self) -> np.ndarray:
        """The steepest way up over it."""
        way = np.array([0.0, 0.0, 1.0]) - self.normal[2] * self.normal
        return np.asarray(way / float(np.linalg.norm(way)))

    @property
    def across(self) -> np.ndarray:
        return np.cross(self.normal, self.along)

    def has(self, points: np.ndarray) -> np.ndarray:
        """Which of some points lie in the box of the thing, as far as that is known."""
        off = points - self.at
        under = -(off @ self.normal)
        inside = (np.abs(off @ self.along) < self.length / 2 - FLAT_M) & (under > -FLAT_M)
        inside &= np.abs(off @ self.across) < self.width / 2 - FLAT_M
        return np.asarray(inside & (under < max(self.thick, FLAT_M)))

    def half(self, way: np.ndarray) -> float:
        """How far it reaches from its middle along a way in its plane."""
        by = self.length * abs(float(self.along @ way)), self.width * abs(float(self.across @ way))
        return sum(by) / 2

    @property
    def balances(self) -> np.ndarray:
        """Where it should balance: in the middle of its thickness."""
        return self.at - self.thick / 2 * self.normal


def _level(way: np.ndarray) -> np.ndarray:
    """The same way from above."""
    return np.array([way[0], way[1], 0.0]) / float(np.hypot(way[0], way[1]))


def face_of(points: np.ndarray) -> Face | None:
    """The face by the points that are seen of a thing, if it has one that leans."""
    if len(points) < PLANES:
        return None
    plane = _plane(points)
    if plane is None:
        return None
    normal, off = plane
    on = points[np.abs(points @ normal - off) <= FLAT_M]
    leans = math.degrees(math.acos(min(1.0, float(normal[2]))))
    if len(on) < SHARE * len(points) or not LEANS_DEG[0] < leans < LEANS_DEG[1]:
        return None
    along, across, at = _sides(on, normal)
    under = off - points @ normal
    length, width = (float(np.ptp(on @ way)) for way in (along, across))
    return Face(at, normal, along, length, width, float(np.clip(np.percentile(under, 98), 0, None)))


def leans(points: np.ndarray) -> bool:
    """Whether what is seen of a thing is flat and leans, so that a hand gets round its edges."""
    face = face_of(g._thin(points, THIN_M))
    return face is not None and face.thick <= THICK_M


def _plane(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The plane that has the most of some points on it: its normal, up, and how far up along that
    it is."""
    some = np.random.default_rng(0).integers(0, len(points), (PLANES, 3))
    a, b, c = (points[some[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    far = np.linalg.norm(normals, axis=1)
    normals, a = normals[far > 1e-6] / far[far > 1e-6, None], a[far > 1e-6]
    if not len(normals):
        return None
    on = np.abs(points @ normals.T - (a * normals).sum(axis=1)) <= FLAT_M
    k = int(on.sum(axis=0).argmax())
    normal, its = normals[k], points[on[:, k]]
    for _ in range(TURNED):
        middle = its.mean(axis=0)
        normal = np.linalg.eigh((its - middle).T @ (its - middle))[1][:, 0]
        its = points[np.abs((points - middle) @ normal) <= FLAT_M]
        if len(its) < 3:
            return None
    normal = normal * math.copysign(1.0, float(normal[2]))
    return np.asarray(normal), float(its.mean(axis=0) @ normal)


def _sides(on: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The way of the length of the smallest box round what lies on a plane, in that plane, that
    across it, and its middle."""
    one = np.cross(normal, [0.0, 0.0, 1.0])
    one = one / float(np.linalg.norm(one))
    two = np.cross(normal, one)
    flat = np.stack((on @ one, on @ two), axis=1)
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for a in np.radians(np.arange(0.0, 90.0, 1.5)):
        ways = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        its = flat @ ways.T
        low, high = its.min(axis=0), its.max(axis=0)
        size = high - low
        if best is None or size[0] * size[1] < best[0]:
            best = float(size[0] * size[1]), size, ways, (low + high) / 2
    assert best is not None
    _, size, ways, middle = best
    axes = ways @ np.stack((one, two))
    at = middle @ axes + float(on.mean(axis=0) @ normal) * normal
    if size[0] < size[1]:
        axes = axes[::-1]
    return axes[0], axes[1], at


def _leans_on(face: Face, rest: np.ndarray, far: np.ndarray) -> tuple[np.ndarray, float] | None:
    """What a thing leans on where its low end is in that: the last point of it up along the slope,
    under the middle of the thing, and how high its top is. That is what of all else is right under
    its face, or beside it at that height. None where it leans on nothing with more than its top, or
    where nothing stands behind its low end: then it only has to be taken off. `far`: all else,
    from farther away."""
    side, level = np.cross(face.normal, face.up), _level(face.up)
    half, wide = face.half(face.up), face.half(side)

    def seen(points: np.ndarray) -> tuple[np.ndarray, ...]:
        off = points - face.at
        return off @ face.up, -(off @ face.normal), np.abs(off @ side)

    along, under, beside = seen(rest)
    near = (beside < wide + BESIDE_M) & (np.abs(along) < half - OWN_M)
    near &= (under > -NEAR_M[0]) & (under < face.thick + NEAR_M[1])
    near &= np.abs(beside - wide) > OWN_M
    some = np.sort(along[near])
    if len(some) < FEW or some[-FEW] > half - TOP_M:
        return None
    low = face.at - half * face.up - face.thick * face.normal
    off = far - low
    behind = (off @ level < 0) & (off @ level > -BEHIND_M) & (np.abs(off @ side) < wide)
    if int((behind & (off[:, 2] > HIGH_M)).sum()) < FEW:
        return None
    on = face.at + float(some[-FEW]) * face.up - face.thick * face.normal
    return on, float(np.sort(rest[near, 2])[-FEW])


@dataclass(frozen=True)
class Edge(g.Rated):
    """A grip across the thickness of what leans. Its marks are those of every other grip, as they
    count here. Of what comes out of something one finger is under it, and that bears the rest: so
    of its weight only what pulls down along its slope has to be held by the pads, `beside` is how
    far the hand is beside the line on which it comes out, through where it balances, and how far
    off straight down the hand points is no matter."""

    face: Face
    deep: float
    """How deep over the edge the tool point is, metres."""
    aside: float
    """How far off square to the edge the fingers point, radians."""
    on: np.ndarray | None
    """The last point up along its slope of what it leans on, or None where it is in nothing."""
    rim: float
    """How high the top of that is."""

    @property
    def order(self) -> float:
        return self.rate + DEEPER * self.deep - SQUARER * self.aside

    @property
    def below(self) -> float:
        """How far down along its slope its low end is from the tool point."""
        return self.face.half(self.face.up) + float((self.at - self.face.at) @ self.face.up)

    def slides(self, one: g.Rated) -> bool:
        """Whether the pads of another grip close on the face aslant: they slide off it."""
        across = abs(float(one.hand[:, 1] @ self.face.normal))
        return FLAT < across < ACROSS


@dataclass(frozen=True)
class Held:
    """What the hand has by a grip over its edge, with the tool point there and turned like that."""

    edge: Edge
    at: np.ndarray
    turn: np.ndarray
    up: np.ndarray
    """The way up along its slope, as the hand is turned now."""

    @property
    def low(self) -> np.ndarray:
        """Where its low end is."""
        return np.asarray(self.at - self.edge.below * self.up)

    @property
    def is_in(self) -> bool:
        """Whether its low end still is in what it leaned on: no higher than that, nor past it."""
        if (on := self.edge.on) is None or self.low[2] > self.edge.rim + OVER_M / 2:
            return False
        return float((self.low - on) @ _level(self.up)) < PAST_M

    def out(self, steep: float, least: bool = False) -> Lay:
        """The way of the hand on which it comes out of that: it goes on leaning on the same point,
        its low end goes along the ground to right under there, and the hand turns with it until it
        is so steep, degrees. Then straight up, until its low end is over that even where the thing
        has turned between the pads by then and hangs straight down, or with `least` only where it
        has not."""
        assert self.edge.on is not None
        far, level = self.edge.below, _level(self.up)
        begins = max(math.asin(min(1.0, float(self.up[2]))), math.radians(LEANS_DEG[0] / 2))
        lean = np.linspace(begins, max(begins, math.radians(steep)), BENDS)
        off = self.edge.on - self.low
        high = max(0.0, float(off[2]))
        beside = high * math.cos(begins) - float(off @ level) * math.sin(begins)  # its own line
        ahead = far * np.cos(lean) + (beside - high * np.cos(lean)) / np.sin(lean)
        rises = far * np.sin(lean)
        ways = np.outer(ahead - ahead[0], level) + np.outer(rises - rises[0], v._Z)
        low = float(self.at[2] + ways[-1, 2] - (rises[-1] if least else far))
        more = ways[-1] + max(0.0, self.edge.rim + OVER_M - low) * v._Z
        points, lean = self.at + np.vstack((ways, more)), np.append(lean, lean[-1])
        gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            so_far = share * float(gone[-1])
            at = np.array([np.interp(so_far, gone, points[:, k]) for k in range(3)])
            by = float(np.interp(so_far, gone, lean)) - begins
            return at, multiply(turned(np.cross(level, v._Z), by), self.turn)

        return lambda begin: (where, float(gone[-1]), float(lean[-1] - begins))


def by_cm(one: g.Rated) -> int:
    """How far the hand goes after that grip until what it is on is out of what it leans in, or 0
    where the grip is over no edge, or the thing in nothing."""
    if not isinstance(one, Edge) or one.on is None:
        return 0
    its = Held(one, one.at + LIFT_M * v._Z, np.array([1.0, 0.0, 0.0, 0.0]), one.face.up)
    return _cm(its.out(STEEP_DEG[0]))


def lying(one: g.Rated) -> tuple[float, float] | None:
    """How long and how wide what is drawn out by that grip is once it lies, or None where nothing
    is: let go of on its low end it tips over, and as it leans it is shorter from above."""
    if not isinstance(one, Edge) or one.on is None:
        return None
    return max(one.face.length, one.face.width), min(one.face.length, one.face.width)


def _cm(lay: Lay) -> int:
    """How long a way is, in whole centimetres."""
    return math.ceil(100 * lay((np.zeros(3), np.zeros(4), None))[1])


def closed_on(memory: Any) -> Edge | None:
    """The grip over an edge by which the hand has closed on what was measured, or None where it has
    that by another, or nothing."""
    if placed.held(memory) is None:
        return None
    at, turn, _ = memory.closed
    for one in memory.grips:
        edge, near = one.rated, float(np.linalg.norm(one.at - at)) < CLOSED_M
        if near and isinstance(edge, Edge) and abs(shuts(turn) @ edge.hand[:, 1]) > ALIKE:
            return edge
    return None


def held(body: Body) -> Held | None:
    """What the hand has so, or None."""
    memory, (at, turn, _) = v._memory(body.ctx), body.arm.leaves()
    if not body.arm.holds or memory.closed is None or (edge := closed_on(memory)) is None:
        return None
    up = matrix(turn) @ matrix(memory.closed[1]).T @ edge.face.up
    return Held(edge, at, turn, np.asarray(up))


def is_in(body: Body) -> bool:
    """Whether what the hand has over its edge still is in what it leans on."""
    return (its := held(body)) is not None and its.is_in


def way_out(body: Body) -> Lay | None:
    """The way of the hand that brings what it has over its edge out of what that leans in, or None
    where it is in nothing, or the arm gets nowhere on such a way."""
    if (its := held(body)) is None or not its.is_in:
        return None
    for steep, least in product(STEEP_DEG, (False, True)):
        with suppress(v._No):
            body.goes_by([lay := its.out(steep, least)], SPEED_M_S)
            return lay
    return None


def keeps(body: Body, hung: Any, at: np.ndarray, turn: np.ndarray, t: float) -> np.ndarray:
    """Keep what has come out so as it hangs there now, its points, with the hand there at that
    time: from here on it is carried like that, and set down on its low end. Turned back to how it
    leaned, something heavy slides out of the hand. Let go of on that end it tips over to the side
    of the hand, so the middle of where it comes to lie is half of its length from there. `hung`:
    how it is turned in the hand (`tilts.Hung`)."""
    memory, its = v._memory(body.ctx), held(body)
    assert its is not None
    size, face, points = hung.its.size, its.edge.face, hung.now(at, turn)
    ahead, foot = _level(its.up), float(points[:, 2].min())
    far, wide = 2 * face.half(face.up), 2 * face.half(np.cross(face.normal, face.up))
    low = points[points[:, 2] < foot + END_M].mean(axis=0)
    lies = np.array([ahead[1], -ahead[0]]) if wide > far else ahead[:2]
    now = replace(
        size,
        middle=low[:2] + far / 2 * ahead[:2],
        yaw=math.degrees(math.atan2(lies[1], lies[0])),
        length=max(far, wide),
        width=min(far, wide),
        foot=foot,
        high=float(np.ptp(points[:, 2])),
        points=points,
        round_=False,
        t=t,
        up=None,
    )
    memory.measured = (now, *memory.measured)[: placed.MANY]
    memory.closed = at, turn, t
    memory.places = tuple(replace(one, of=now) if one.of is size else one for one in memory.places)
    return np.asarray(points)


def comes_out(body: Body) -> str:
    """The call that comes next where the hand has something by its edge that still is in what it
    leans on, or nothing."""
    if (lay := way_out(body)) is None:
        return ""
    return (
        f"Its low end still is in what it leans on: {call('pull', by_cm=_cm(lay))} draws it up "
        "over that, and the hand turns with it."
    )


def shuts(turn: np.ndarray) -> np.ndarray:
    """The line on which the pads of a hand that is turned so close."""
    return np.asarray(matrix(turn)[:, 1])


def grips(
    study: g.Study, own: np.ndarray, rest: np.ndarray, all_: np.ndarray | None = None
) -> list[Edge]:
    """The best grips over the edges of what leans, with the hand along its face: the best of each
    way in, the best way first, then the second of each, for where the arm does not get one way it
    gets there no deeper either. `own` and `rest`: the points of the thing and of all else near it.
    `all_`: what the looks show from farther away too, for what it leans in may be wide. What a
    study fills a thing with that stands on the ground is under one that leans, and not of it."""
    size = study.cloud.cell / 2
    own = g._thin(own, size)
    if (face := face_of(own)) is None or face.thick > THICK_M:
        return []
    low, high = own.min(axis=0) - g.NEAR_M, own.max(axis=0) + g.NEAR_M
    far = rest if all_ is None else all_
    rest = g._thin(rest[((rest > low) & (rest < high)).all(axis=1)], size)
    of_it = face.has(rest)  # as a groove between two keys is, which ends the thing for `measure`
    its = copy.copy(study)
    its.cloud = replace(study.cloud, own=np.concatenate((own, rest[of_it])), rest=rest[~of_it])
    its.middle, on = face.balances, _leans_on(face, its.cloud.rest, far)
    some = (one for to in _inwards(face) for one in _over(its, face, *to, on))
    nth, out = Counter[bytes](), list[tuple[int, Edge]]()
    for one in sorted(some, key=lambda one: -one.order):
        way = (np.rint(50 * one.hand[:, 0]) + 0.0).tobytes()
        nth[way] += 1
        out.append((nth[way], one))
    return [one for _, one in sorted(out, key=lambda its: its[0])]


def _inwards(face: Face) -> Iterator[tuple[np.ndarray, float]]:
    """The ways in over its four edges, but for those from under it, and how far each goes to its
    middle."""
    for way, size in ((face.along, face.length), (face.across, face.width)):
        for inward in (way, -way):
            if inward[2] <= UP:
                yield inward, size / 2


def _over(
    study: g.Study,
    face: Face,
    inward: np.ndarray,
    half: float,
    on: tuple[np.ndarray, float] | None,
) -> Iterator[Edge]:
    """The best grips over one edge, square to it and turned over the face: of what is to come out
    those near the middle of that edge, and of all else those near where it balances."""
    side, line = np.cross(face.normal, inward), np.cross(face.normal, face.up)
    near = study.middle - half * inward * (on is not None)
    slides, out = math.sin(math.radians(face.leans)), (None, 0.0) if on is None else on
    for by in ASIDE_DEG:
        a = math.radians(by)
        way = math.cos(a) * inward + math.sin(a) * side
        if way[2] > UP:
            continue
        shuts = g.upended(way) @ face.normal
        turn = math.atan2(-shuts[0], shuts[1])
        for one in g._one_way(study.cloud, way, [turn], near, study.kg, EACH):
            begins, off = _reaches(study.cloud.own, one), face.balances - one.at
            between = float(off @ face.normal) * face.normal  # as far from one pad as the other
            for deep in DEEP_M:
                its = study.given(one.at + between + (deep - begins) * way, one.hand)
                if its is not None:
                    marks, beside = its.marks, abs(float((its.at - face.balances) @ line))
                    if on is not None:
                        kg = slides * study.kg
                        marks = replace(marks, beside=beside, tilts=0.0, kg=kg, along=0.0)
                    yield Edge(its.at, its.hand, marks, face, deep, abs(a), *out)


def _reaches(own: np.ndarray, one: g.Rated) -> float:
    """How far back from the tool point of a grip the thing reaches between the fingers."""
    off = (own - one.at) @ one.hand
    near = (np.abs(off[:, 1]) < g.HALF_M) & (np.abs(off[:, 2]) < g.PAD_M)
    return -float(off[near, 0].min()) if near.any() else 0.0
