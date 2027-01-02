"""The grips that the pilot is told of a thing, each by a number that `take` finds it by.

`measure` finds grips by rules of its own, and `grips` finds more. Here all are rated alike, by how
such grips have held, and those are left out at which by the looks the hand or the arm would stand
in something. The best few get a number, which stays theirs for all of the episode. So no pilot has
to copy the six numbers of a pose, or to reckon a point of its own: on our practice flights and in a
test on RoboLab's own simulator a weaker LLM brought up what it took in 65 of 100 `take`s at a grip
that had been named, and in 25 at points that it had reckoned itself."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import from_matrix, matrix, pixel_of
from roboglot_robolab.movements import edges, into
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements.body import call
from roboglot_robolab.movements.over import Grip, Over

TOLD, TRIED = 3, 12
"""How many grips are told, and for how many it is asked at the most whether the arm gets there."""
ENOUGH = 0.75
"""From what share on, of such grips that hold, nobody looks for one of a hand that leans."""
GOOD, FAIR = 0.8, 0.6
"""And from which on a grip is called good, and fair: of the closings that `grips` was fitted to
90 in 100 held with 0.8 and more, 72 with 0.6 to 0.8, and 27 with less."""
BEGINS_M = 0.10
"""How far back along its fingers the hand begins to come straight in."""
COUNTS, TELLS = 0.25, 2
"""What a mark has to take from the odds of a grip to be told as a reason, and how many are."""
ON_IT_M = 0.015
"""A point no farther than this beside a thing, over it or under it counts as on it."""
SAME_M, SAME = 0.004, math.cos(math.radians(4.0))
"""Grips no farther apart than this, and the hand turned no farther than so, are the same one."""
STEEP, LOOKS_M, SPARE = 0.87, (0.3, 0.5), 1.15
"""How steeply a camera has to look down on a thing, as a sine, to have seen from above whether the
fingers have room beside it. And from how near and how far that look is that the pilot is told ready
to send: so far that by so much more than all of the thing is in the picture."""
SIDE_PITCH, SIDE_M, SIDE_DEG, NEAR_M = 25, 0.3, 30.0, 0.05
"""And how steeply, and from how far, a thing is looked at that stands under something. A camera
that has looked at it from as near, or so much farther, and so little off that side, has done so."""
GOES_ON_M, SOUGHT_M = 0.03, 0.15
"""By how much a long thing may go on beyond an end where no camera sees for nobody to know where it
balances, and how far it is looked for there at the most. In a test on RoboLab's own simulator that
place was 7 to 26 cm off in 14 of the 14 cases in which not all of a thing had been seen."""


@dataclass(frozen=True)
class Named:
    """One grip, as the pilot is told it."""

    number: int
    at: np.ndarray
    angles: v.Angles
    begins: np.ndarray
    """Where the tool point is as the hand begins to come straight in."""
    rated: g.Rated
    t: float
    """The simulated time of the look that it is from."""
    foot_m: float
    """How far under the tool point the thing stands."""
    size: Any = None
    """The thing that it is on, as it was measured (`placed.Size`)."""
    look: str = ""
    """The call that looks from above before that (`_looks_first`), if one is needed."""

    @property
    def share(self) -> float:
        return self.rated.rate


def hand_of(angles: v.Angles) -> np.ndarray:
    """The hand as `grips` has it: the way its fingers point, the way its pads part, the third."""
    return np.asarray(matrix(v.rotation_of(*angles)))


def _known(thing: Any, study: g.Study) -> list[g.Rated]:
    """The grips that `measure` found on a thing by its own rules, for which the hand has room."""
    its = [
        (np.array([*one.at, one.z]), (math.degrees(one.yaw), 90.0, 0.0))
        for one in thing.grips
        if one.goes
    ]
    holds = [*thing.along, *(thing.part.holds if thing.part is not None else [])]
    holds += [thing.leant] if thing.leant is not None else []
    its += [(np.asarray(one.at, dtype=float), one.angles) for one in holds if one.grip.goes]
    rated = (study.given(at, hand_of(angles)) for at, angles in its)
    return [one for one in rated if one is not None]


class _Room:
    """The looks, against which grips are held, and how the hand is turned now."""

    def __init__(self, looks: Sequence[Any], top: float, over: Over | None = None) -> None:
        self.over, self.top = over or Over(looks), top
        turn = matrix(np.asarray(looks[0].state.tool)[3:])
        self.yaw = math.degrees(math.atan2(turn[1, 0], turn[0, 0]))

    def free(self, some: Sequence[g.Rated]) -> list[tuple[g.Rated, list[Grip]]]:
        """Those of the grips at which by the looks nothing stands in the way of the hand, each with
        how the hand goes there: as it is, or with the pads changed over, and first that which is
        nearer to how it is turned now."""
        here = [Grip(one.at, v.angles_of(from_matrix(one.hand)), self.top) for one in some]
        met = self.over.meets([to for one in here for to in (one, one.half_round())])
        out = []
        for one, to, *its in zip(some, here, met[::2], met[1::2], strict=True):
            both = [way for way, by in zip((to, to.half_round()), its, strict=True) if by is None]
            if both:
                both.sort(key=lambda way: -math.cos(math.radians(way.angles[0] - self.yaw)))
                out.append((one, both))
        return out

    def goes(self, some: Sequence[g.Rated]) -> list[tuple[g.Rated, Grip]]:
        """The best of these, no two of them alike, to which the arm gets too (`_next`). One from
        straight above for which the arm would have to fold over on the last way counts if there is
        no other, since the hand may come there folded so from the start."""
        out, else_ = list[tuple[g.Rated, Grip]](), list[tuple[g.Rated, Grip]]()
        left, tried = self.free(some), 0
        while left and len(out) < TOLD and tried < TRIED:
            one, both = _next(left, out)
            if any(g.alike(one, other) for other, _ in out):
                continue
            tried += 1
            its = [to for to in both if self.over.arm_meets(to) is None]
            if to := next((to for to in its if self.over.goes_in(to)), None):
                out.append((one, to))
            elif its and its[0].angles[1] == 90:
                else_.append((one, its[0]))
        return out or else_[:1]


def _next[T](
    left: list[tuple[g.Rated, T]], out: Sequence[tuple[g.Rated, Any]]
) -> tuple[g.Rated, T]:
    """Take from these the best grip for when those that are out already have brought nothing up.
    The best three by themselves often sit on one part of a thing, and fail there all three for the
    same reason: in a test each of 14 such was on one rim, and none held."""
    failed = [one.at for one, _ in out]
    return left.pop(max(range(len(left)), key=lambda n: left[n][0].after(failed).order))


def name(memory: Any, looks: Sequence[Any], thing: Any, size: Any = None) -> list[Named]:
    """Rate the grips on a thing, keep those that by these looks go, the newest first, and give the
    best of them numbers."""
    looks = [seen for seen in looks if seen.state.readable]
    if not looks or not len(thing.points):
        return []
    ground = thing.low if thing.stands is None else thing.stands
    study = g.Study(g.Cloud(thing.points, thing.rest, ground, thing.fine), _weighs(memory, thing))
    room = _Room(looks, thing.top)
    failed = [at for at, _ in memory.missed]

    def after(some: Sequence[g.Rated]) -> list[g.Rated]:
        return [one.after(failed) for one in some]

    found = room.goes(after([*_known(thing, study), *study.down()]))
    over = room.goes(after(edges.grips(study, thing.points, thing.rest, room.over.points)))
    if max((one.rate for one, _ in (*found, *over)), default=0.0) < ENOUGH:
        away = math.atan2(float(study.middle[1]), float(study.middle[0]))
        leans = study.leaning(away, lambda some: [one for one, _ in room.free(some)])
        found += room.goes(after(leans))
    if over and isinstance(edge := over[0][0], edges.Edge):
        # it leans: across its thickness the pads lie flat on it, and else they slide off it
        found = [its for its in found if not edge.slides(its[0])] + over
    told = list[tuple[g.Rated, Grip]]()
    while found and len(told) < TOLD:
        told.append(_next(found, told))
    out, t = [], float(looks[0].state.t)
    for one, to in told:
        first = partial(_looks_first, looks=looks, thing=thing)
        out.append(keep(memory, one, to, t, ground, size, first))
    return out


def _weighs(memory: Any, thing: Any) -> float | None:
    """How many kilograms a thing weighs, if the last heavy one that the arm has weighed is where
    this is."""
    if memory.kilos is None:
        return None
    at, kg = memory.kilos
    beside = np.hypot(*(np.asarray(thing.points)[:, :2] - at[:2]).T).min()
    on_it = beside <= ON_IT_M and thing.low - ON_IT_M <= at[2] <= thing.top + ON_IT_M
    return float(kg) if on_it else None


def keep(
    memory: Any,
    one: g.Rated,
    to: Grip,
    t: float,
    ground: float,
    size: Any,
    looks: Callable[[Named], str] = lambda its: "",
) -> Named:
    """Give a grip its number: that which it had, if the pilot was told of it before."""
    number = next(
        (old.number for old in memory.grips if _same(old, to)),
        1 + max((old.number for old in memory.grips), default=0),
    )
    begins = to.at - BEGINS_M * hand_of(to.angles)[:, 0]
    its = Named(number, to.at, to.angles, begins, one, t, float(to.at[2] - ground), size)
    its = replace(its, look=looks(its))
    memory.grips = (*(old for old in memory.grips if old.number != number), its)
    return its


def called(share: float) -> str:
    """What a grip is called that holds in so many of such cases."""
    return "good" if share >= GOOD else "fair" if share >= FAIR else "poor"


def _same(old: Named, to: Grip) -> bool:
    """Whether a grip is one that the pilot was told before: that one keeps its number."""
    near = float(np.linalg.norm(old.at - to.at)) < SAME_M
    return near and float((hand_of(old.angles) * hand_of(to.angles)).sum()) > 1 + 2 * SAME


def why(one: g.Rated, whole: bool = True) -> str:
    """The worst about a grip, with its numbers, or nothing where nothing is bad. `whole`: whether
    all of the thing is seen, so that where it balances is known."""
    m, drawn = one.marks, edges.by_cm(one) > 0
    line = "the line on which it comes out" if drawn else "where it should balance"
    parts = {
        "beside": f"{1000 * m.beside:.0f} mm beside {line}" * (whole or drawn),
        "touches": f"only {100 * m.touches:.0f} % of the pads touch it",
        "tips": "the pads hold it with their tips alone",
        "widens": "the pads close over a corner of it, which slips out",
        "tilts": f"the hand leans {m.tilts:.0f} degrees",
        "wide": f"{1000 * m.wide:.0f} mm is nearly as wide as the hand opens",
        "along": f"it balances {1000 * m.along:.0f} mm off to one side of both pads, so it tips",
        "unseen": "no camera sees whether a finger has room",
        "after": "a grip so near has just brought nothing up",
    }
    costs = sorted(g.worst(m).items(), key=lambda its: its[1])
    bad = [parts[name] for name, cost in costs if parts.get(name) and cost < -COUNTS]
    return " and ".join(bad[:TELLS])


def _goes_on(thing: Any) -> bool:
    """Whether a long thing may go on beyond one of its ends, so that where it balances is not
    known."""
    ends = [min(side.hidden, SOUGHT_M) for side in thing.sides[:2]]
    return max(ends, default=0.0) > GOES_ON_M and thing.length + sum(ends) > g.LONG_M


def _looks_first(one: Named, looks: Sequence[Any], thing: Any) -> str:
    """The call that looks from above before a grip is gone to, where the looks so far do not show
    whether its fingers have room, or all of a long thing. Or nothing where they do. What stands
    under something shows from above only that, and is looked at from the side that is open."""
    blind = one.share < GOOD and g.worst(one.rated.marks)["unseen"] < -COUNTS
    if isinstance(one.rated, edges.Edge) or not (blind or _goes_on(thing)):
        return ""  # what is under a thing that leans shows from no higher up
    some = [one for one in looks if one.state.readable]
    if (opens := into.stands_under(thing.top, thing.points, thing.rest)) is not None:
        return _from_the_side(some, thing, opens)
    return _from_above(some, thing)


def _from_the_side(looks: Sequence[Any], thing: Any, opens: float) -> str:
    """The call that looks at a thing from the side to which it is open there. Or nothing where a
    camera has looked at it so, and from as near, already."""
    at, far = np.array([*thing.middle, (thing.top + thing.low) / 2]), LOOKS_M[1]
    turn = math.radians(opens + 180.0)
    ahead = np.array([math.cos(turn), math.sin(turn), 0.0])
    for camera in (one for look in looks for one in look.cameras.values() if v._placed(one)):
        off = at - camera.pose[:3, 3]
        near = float(np.linalg.norm(off))
        if near < far + NEAR_M and float(off @ ahead) > math.cos(math.radians(SIDE_DEG)) * near:
            return ""
    x, y, z = (round(float(a), 3) + 0.0 for a in at)
    yaw = round(into.off(opens + 180.0, 0.0))
    return (
        f'`look_at` {{"x": {x}, "y": {y}, "z": {z}, "yaw": {yaw}, "pitch": {SIDE_PITCH}, '
        f'"distance": {SIDE_M}}}'
    )


def _from_above(looks: Sequence[Any], thing: Any) -> str:
    """The call that looks down on all of a thing, and on where it may go on. Or nothing where a
    camera has looked down on that already."""
    front, back, left, right = [min(side.hidden, SOUGHT_M) for side in thing.sides] or [0.0] * 4
    ahead = np.array([math.cos(thing.yaw), math.sin(thing.yaw), 0.0])
    along = (thing.length / 2 + front) * ahead, -(thing.length / 2 + back) * ahead
    beside = np.array([-ahead[1], ahead[0], 0.0])
    across = (thing.width / 2 + left) * beside, -(thing.width / 2 + right) * beside
    corners = np.array([*thing.middle, thing.top]) + [a + b for a in along for b in across]
    middle = corners.mean(axis=0)
    for camera in (one for look in looks for one in look.cameras.values() if v._placed(one)):
        height, width = camera.depth.shape
        up = camera.pose[2, 3] - thing.top > STEEP * np.linalg.norm(camera.pose[:3, 3] - middle)
        at = [pixel_of(camera, one) for one in corners]
        if up and all(far > 0 and 0 <= u < width and 0 <= w < height for u, w, far in at):
            return ""
    return look_down(looks, corners)


def look_down(looks: Sequence[Any], corners: np.ndarray) -> str:
    """The call that looks straight down on all of these points, with the hand turned as little as
    can be."""
    middle, hand = corners.mean(axis=0), np.asarray(looks[0].state.tool)[:3]
    seen = [one for look in looks for one in look.cameras.values() if v._placed(one)]
    on_hand = min(seen, key=lambda one: float(np.linalg.norm(one.pose[:3, 3] - hand)))
    yaw = round(math.degrees(math.atan2(on_hand.pose[0, 0], -on_hand.pose[1, 0]))) + 0
    up_ = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
    sizes = [abs((corners - middle) @ way).max() for way in (np.cross(up_, v._Z), up_)]
    wide = [on_hand.k[n, n] / side for n, side in enumerate(on_hand.depth.shape[::-1])]
    far = SPARE * max(2 * size * by for size, by in zip(sizes, wide, strict=True))
    near, most = LOOKS_M
    x, y, z = (round(float(a), 3) + 0.0 for a in middle)
    return (
        f'`look_at` {{"x": {x}, "y": {y}, "z": {z}, "yaw": {yaw}, "pitch": 90, '
        f'"distance": {round(min(max(far, near), most), 2)}}}'
    )


def words(some: Sequence[Named], looks: Sequence[Any], thing: Any) -> list[str]:
    """The grips for the pilot, a line for each, and the call to send next: that which takes the
    first, or a look from above where the looks so far do not show whether its fingers have room,
    or all of a long thing."""
    out, part = [], _goes_on(thing)
    for one in some:
        yaw, pitch, roll = (round(a) + 0 for a in one.angles)
        turned = f"yaw {yaw}" + f", pitch {pitch}, roll {roll}" * (pitch != 90)
        edge, drawn = isinstance(one.rated, edges.Edge), edges.by_cm(one.rated) > 0
        good = one.share >= GOOD and (drawn or not part)  # else it may balance far from there
        called = "good" if good else "fair" if one.share >= FAIR else "poor"
        reason = why(one.rated, not part)
        out.append(
            f"Grip {one.number}, {called}: {1000 * one.rated.marks.wide:.0f} mm between the pads "
            f"at {v._numbers(one.at)}, {turned}{', over its edge' if edge else ''}"
            f"{f': {reason}' if reason and not good else ''}."
        )
    first = some[0]
    if isinstance(first.rated, edges.Edge):
        out.append(
            "It leans, and flat between the pads it lies only over its edge"
            + ". By that it is drawn up over what it leans on, as the next answer says"
            * (edges.by_cm(first.rated) > 0)
            + f": {call('take', grip=first.number)}."
        )
    elif look := _looks_first(first, looks, thing):
        since = "An end of it may be hidden, so where it balances is not known. " if part else ""
        where = "from above" if '"pitch": 90' in look else "in from the side that is open"
        since += "" if where == "from above" else "Something hangs over it. "
        out.append(f"{since}Look {where} before that, and `measure` again: {look}.")
    else:
        out.append(
            f'`take` {{"grip": {first.number}}} goes there and in by itself. Its foot is then '
            f"{1000 * first.foot_m:.0f} mm under the tool point."
        )
    return out


def find(memory: Any, number: int) -> Named | str:
    """The grip of this number, or what to say where there is none."""
    for one in memory.grips:
        if one.number == number:
            return replace(one)
    last = max((one.number for one in memory.grips), default=0)
    return f"there is no grip {number}: `measure` names them" + f", the last was {last}" * bool(
        last
    )
