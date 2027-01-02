"""To which side a place is open that something hangs over, and how a thing is to be held for that.

A hand that has a thing from above has the arm over it, by 33 cm. In a cupboard, in a case on its
side or under a board there is no room for that, and the thing gets in there only in a hand that
comes level, or nearly so, from the side that is open. So how it is taken decides whether it goes
there at all, and `room`, which is asked before that or with the thing in the hand, says it with the
number of a grip that does both: it comes up by that where it stands, and gets in there.

All of it is worked out on what the looks show, and nothing moves."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import from_matrix, matrix
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements import into, named, placed
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.over import (
    ARM_IN_M,
    MEETS_M,
    SEEN_M,
    Grip,
    Measured,
    Over,
    _down_to,
    arm_in,
)

PITCHES = (60.0, 45.0, 30.0, 15.0)
"""How a hand may be turned that comes in from a side: the steeper the better it holds."""
SQUARE_DEG, ROUND_M = 50.0, 0.35
"""And how far off the way in it may point there. So far round all of the way in the arm behind the
hand may be."""
ROUND = (0.0, 30.0, -30.0, 60.0, -60.0)
"""From which sides something round is taken, by how far off the way from the robot to it."""
FOLDS_M, ROOM_M = 0.02, 0.01
"""So much room is to be left on the level way in round the arm, and so much round the hand and the
thing, if any grip leaves it. `carry` reckons that way anew, by what the looks show once the hand
has the thing and from where the arm is then. What only just goes here may not go there."""
TIGHT = 0.6
"""And a grip by which it only just goes counts for so much of one that leaves that room."""
WIDE_M, OFF_M = 0.05, 0.015
"""Something that is this wide between the pads is taken by its middle where the grip is no farther
off that than this: the hand opens by 8.5 cm, and with so little room a finger comes down on it."""
TIPS_M, WALL_M = (-0.01, 0.005, 0.02), 0.005
"""Where along a finger, back from the tool point, it is asked whether it would stand inside the
thing, and how far in that begins."""
UPPER = 0.7
"""How far up a thing a hand has it that is asked after before any grip is."""
TURNS_DEG = 45.0
"""Two grips for which the hand turns by no more than this more or less count as alike."""
EACH, TRIED = 1, 24
"""How many grips are looked at for each turn of the hand, and for how many it is asked at the most
whether the arm gets there."""
BACKS_M = (0.0, 0.008, 0.016, 0.024)
"""By how much less deep the hand has the thing where it has no room otherwise: something nearly as
wide as it opens goes in only as far as its knuckles."""


Flies = Callable[[Grip, np.ndarray, v.Angles, into.Into], list[Any] | None]
"""The arm's joints on such a way in with the thing that it has taken by a grip, to where the tool
point is at its place, turned so. None where it does not get there, and nothing where nobody can
tell them."""


class Level:
    """The hand with a thing in it, held against the looks on its level way in to a place."""

    def __init__(self, over: Over, like: v.Angles) -> None:
        self.over, self.like = over, like
        self.at, self.needs = into.of_hand()
        self.known = dict[int, tuple[Measured, np.ndarray]]()
        self.study: g.Study | None = None
        self.found = dict[float, list[tuple[g.Rated, list[Grip]]]]()
        """What was found already, by which way a hand points there."""
        self.held = dict[bytes, bool]()

    def _own(self, held: placed.Held) -> tuple[np.ndarray, np.ndarray]:
        """The points of the thing round the tool point, and all else that the looks show."""
        size = held.size
        if id(size) not in self.known:
            own = s._thinned(size.points)
            foot, below = _down_to(own, size.foot + SEEN_M)
            hidden = np.append(np.zeros(len(own)), below)
            its = Measured(held, np.vstack((own, foot)), hidden)
            self.known[id(size)] = its, self.over.points[its._beside(self.over.points)]
        its, rest = self.known[id(size)]
        return Measured(held, its.own, its.hidden).hangs, rest

    def gets_in(
        self,
        held: placed.Held,
        spot: placed.Spot,
        flies: Callable[[np.ndarray, v.Angles, into.Into], list[Any] | None] | None = None,
    ) -> int:
        """Whether a hand that has the thing so gets in level to that place with it: 2 if with room
        to spare (`FOLDS_M`, `ROOM_M`), 1 if with none, and 0 if it does not. `flies`: how the arm
        is folded on that way as it comes from where it has the thing."""
        sure = 0
        own, points = self._own(held)
        parts = np.vstack((self.at, into.thinned(own)))
        needs = np.append(self.needs, np.full(len(parts) - len(self.at), MEETS_M))
        near = np.abs(points[:, :2] - spot.middle).max(axis=1) < into.FAR_M + ROUND_M
        points = points[near]
        for at, angles in placed.goals(held, spot, self.like):
            turn = v.rotation_of(*angles)
            if not any(self._opens(out, spot) for out in into.outs(at, turn)):
                continue
            if not any(True for _ in into.arms(points, self.over.q, 0.0, [(at, turn)])):
                continue
            if (way := into.finds(points, parts, needs, at, turn)) is None:
                continue
            roomier = into.finds(points, parts, needs + ROOM_M, at, turn)
            spare, way = roomier is not None, roomier or way
            if flies is not None and not into.gets_in(points, self.over.q, way, at, turn):
                continue  # so the whole way, of which few are worked out, is left to those that may
            joints = [] if flies is None else flies(at, angles, way)
            if joints is None:
                continue
            if joints and all(q is not None for q in joints):
                deep = max(arm_in(points, q)[0] for q in joints)
                roomy, goes = deep <= ARM_IN_M - FOLDS_M, deep <= ARM_IN_M
            else:
                roomy = into.gets_in(points, self.over.q, way, at, turn, FOLDS_M)
                goes = roomy or into.gets_in(points, self.over.q, way, at, turn)
            if roomy and spare:
                return 2
            sure = sure or int(goes)
        return sure

    def passes(self, middle: np.ndarray, foot: float, high: float, opens: float) -> int:
        """With how many of these leans (`PITCHES`) an open hand gets level in over a place from
        the side to which that is open, as if it had something so high by its upper half: a quick
        look at a place, before any grip is held against it."""
        at, points = np.array([*middle, foot + UPPER * high]), self.over.points
        points = points[np.abs(points[:, :2] - middle).max(axis=1) < into.FAR_M + ROUND_M]
        turns = [v.rotation_of(opens + 180.0, pitch, 0.0) for pitch in PITCHES]
        ways = [into.finds(points, self.at, self.needs, at, turn) for turn in turns]
        return sum(
            way is not None and into.gets_in(points, self.over.q, way, at, turn)
            for way, turn in zip(ways, turns, strict=True)
        )

    @staticmethod
    def _opens(out: np.ndarray, spot: placed.Spot) -> bool:
        """Whether a way out is one to the side to which a place is open, if that is known."""
        yaw = math.degrees(math.atan2(out[1], out[0])) + 180.0
        return spot.faces is None or abs(into.off(yaw, spot.faces)) <= SQUARE_DEG

    def in_it(self, size: placed.Size, to: Grip) -> bool:
        """Whether a finger of the open hand would stand inside the thing where no look has seen: in
        what is solid, for all that anybody knows. Of something with a corner towards the camera a
        look shows two sides, and there the pads seem to close on what is a centimetre wide."""
        ahead, side, _ = matrix(v.rotation_of(*to.angles)).T
        out = (g.HALF_M + g.FINGER_M / 2) * side
        some = np.array([to.at + sign * out - back * ahead for sign in (1, -1) for back in TIPS_M])
        a, off = math.radians(size.yaw), some[:, :2] - size.middle
        along = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        half = np.array([size.length, size.width]) / 2 - WALL_M
        inside = (np.abs(off @ along.T) < half).all(axis=1) & (some[:, 2] < size.foot + size.high)
        return bool((inside & ~self.over.known(some)).any())

    def reaches(self, to: Grip) -> bool:
        """Whether the arm holds the open hand at a grip, with nothing in its way there."""
        return self.over.arm_meets(to) is None and self.over.goes_in(to)

    def anew(
        self,
        looks: Any,
        size: placed.Size,
        spot: placed.Spot,
        flies: Flies | None = None,
        least: float = 0.0,
    ) -> tuple[float, g.Rated, Grip] | None:
        """The best grip of a hand that leans, of those by which the thing comes up where it stands
        and gets in to that place, and by which the arm `flies` there: how well it holds, by `TIGHT`
        less where it only just gets in. None where there is none better than `least`."""
        if spot.faces is None or not len(size.points):
            return None
        best: tuple[float, g.Rated, Grip] | None = None
        some = self._grips(looks, size, list(_facing(size, spot)))[:TRIED]
        for one, both in sorted(some, key=partial(_comes, spot.faces)):
            if one.rate <= least:
                continue
            for to in filter(self._holds, both):  # the wrist may have turn left there for one alone
                held = placed.Held(size, to.at, v.rotation_of(*to.angles))
                sure = self.gets_in(held, spot, None if flies is None else partial(flies, to))
                if sure == 2:
                    return one.rate, one, to
                if sure and TIGHT * one.rate > least:
                    least = TIGHT * one.rate
                    best = least, one, to
        return best

    def other(
        self, looks: Any, size: placed.Size, reaches: Callable[[Grip], bool]
    ) -> tuple[g.Rated, Grip] | None:
        """The grip of a hand that leans that holds best, of those to which the hand gets."""
        if not len(size.points):
            return None
        for one, both in self._grips(looks, size, list(_facing(size)))[:TRIED]:
            if (to := next(filter(self._holds, both), None)) is not None and reaches(to):
                return one, to
        return None

    def _holds(self, to: Grip) -> bool:
        """The same as `reaches`, worked out once for each grip and way round."""
        key = to.at.tobytes() + str(to.angles).encode()
        if key not in self.held:
            self.held[key] = self.reaches(to)
        return self.held[key]

    def _grips(
        self, looks: Any, size: placed.Size, yaws: list[float]
    ) -> list[tuple[g.Rated, list[Grip]]]:
        """The grips of a hand that comes from these sides for which it has room, the best first,
        each with the two ways round. They are the same for all places."""
        if self.study is None:
            self.study = g.Study(g.Cloud(size.points, size.rest, size.foot, size.fine))
        study, room = self.study, named._Room(looks, size.foot + size.high, self.over)
        for yaw in (yaw for yaw in yaws if yaw not in self.found):
            some = list[g.Rated]()
            for way in (g._way(pitch, yaw) for pitch in PITCHES):
                some += g._one_way(study.cloud, way, [0.0], study.middle, study.kg, EACH)
            some = [_middled(study, size, one) for one in some]
            its = room.free(list(self._drawn(study, some)))
            self.found[yaw] = [one for one in its if not self.in_it(size, one[1][0])]
        out = [one for yaw in yaws for one in self.found[yaw]]
        return sorted(out, key=lambda one: -one[0].rate)

    def _drawn(self, study: g.Study, some: list[g.Rated]) -> Iterator[g.Rated]:
        """These grips, each of them so deep over the thing as the open hand has room there."""
        backs = [
            Grip(one.at - back * one.hand[:, 0], v.angles_of(from_matrix(one.hand)), 0.0)
            for one in some
            for back in BACKS_M
        ]
        met = self.over.meets(backs)
        for n, one in enumerate(some):
            for k in range(n * len(BACKS_M), (n + 1) * len(BACKS_M)):
                if met[k] is None:
                    its = study.given(backs[k].at, one.hand)
                    yield from [its] if its is not None else []
                    break


def _middled(study: g.Study, size: placed.Size, one: g.Rated) -> g.Rated:
    """The same grip, but with the pads as far from both sides of something that is nearly as wide
    as the hand opens: where a look shows one side of that alone a grip may be named beside it."""
    side = one.hand[:, 1]
    off = float((size.middle - one.at[:2]) @ side[:2])
    if one.marks.wide < WIDE_M or abs(off) > OFF_M:
        return one
    return study.given(one.at + off * side, one.hand) or one


def _comes(faces: float, its: tuple[g.Rated, list[Grip]]) -> tuple[int, int]:
    """Which grip is asked after first: of those that hold as well, that for which the hand turns
    less from the thing to the open side of its place. With much of a turn to go the wrist may run
    out of it."""
    rate, ahead = its[0].rate, its[0].hand[:, 0]
    turns = abs(into.off(math.degrees(math.atan2(ahead[1], ahead[0])), faces))
    return (rate < named.GOOD) + (rate < named.FAIR), round(turns / TURNS_DEG)


def _facing(size: placed.Size, spot: placed.Spot | None = None) -> Iterator[float]:
    """Which ways a hand may point that comes from a side and closes across a thing, where that
    stands, for it to point in at the open side of the place then: in radians. Or without a place
    all that point away from the robot."""
    away = math.degrees(math.atan2(size.middle[1], size.middle[0]))
    if size.round_:
        yield from (math.radians(away + by) for by in ROUND)
        return
    for yaw in (size.yaw + quarter for quarter in (0.0, 90.0, 180.0, 270.0)):
        if spot is None or spot.faces is None:
            if abs(into.off(yaw, away)) < 90:
                yield math.radians(yaw)
            continue
        turns = [spot.faces - yaw]
        if spot.yaw is not None:
            square = abs(size.length - size.width) < placed.SQUARE_M
            halves = (0.0, 90.0, 180.0, 270.0) if square else (0.0, 180.0)
            turns = [spot.yaw - size.yaw + by for by in halves]
        if any(abs(into.off(yaw + turn, spot.faces)) <= SQUARE_DEG for turn in turns):
            yield math.radians(yaw)
