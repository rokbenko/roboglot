"""How to hold what lies on its side for it to come up on its foot, and round what it comes up.

The grips that `named` finds hold best, near where a thing balances. What is to stand in the end is
held otherwise: near the end that comes up, so that the hand has room under it when it is level, and
square to the thing's own line. By as much as the hand is turned off that the thing leans at last.

Something hollow is held by its upper wall at its open end, one finger in the opening, by a hand
that is halfway down already. As it comes up the pads draw that wall flat between them, so the thing
turns by itself until its foot is ahead of the fingers, and the hand turns only by the rest.

So each such grip gets a number of its own, as those of `named` do, and with it goes what it is for:
the foot, and which end comes up. `stand_up` does all of it by that number."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    PAD_CLOSURE,
    PAD_GAP_M,
    base_for_point,
    matrix,
    multiply,
    pad_forward,
    turned,
)
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements import placed
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Where, call
from roboglot_robolab.movements.named import BEGINS_M, FAIR, Named, _Room, _same, hand_of
from roboglot_robolab.movements.opening import End
from roboglot_robolab.movements.over import IN_M as INTO_M
from roboglot_robolab.movements.over import Grip
from roboglot_robolab.movements.space import Hand

INTO_DEG = (55.0, 45.0, 65.0, 35.0)
"""How steeply the hand comes to a wall at an open end, in the order in which it is asked whether
that goes. On our practice engine hollow things held so at 55 came up on their foot in 24 of 24
tries and at 45 in 20 of 24. At 70 one in four did not even come up."""
THIN_M, CLEAR_M = 0.006, 0.004
"""How thick such a wall is about, and how far over the ground the lower fingertip stays."""
OVER_M, BESIDE_M, IN_M = 0.01, 0.015, (-0.03, 0.05)
"""What is so much higher than that wall, so near beside the grip and so far in from there, is its
handle, and in the way of the outer finger. `measure` may take that for something that stands on it.
That finger closed on such a one each time, in 4 goes with one thing on our practice engine."""
LONG, SLIM, WIDE_M = (0.06, 0.30), 6.0, 0.080
"""How long what is stood up is, metres, how many times as long as thick, and how wide between the
pads at the most: anything slimmer does not stand."""
LIES = 1.1
"""And so many times as long as high, or it stands already."""
FOOT_M, NEAR_M = 0.03, 0.008
"""What stands has a foot so wide at the least, both ways, as it is seen so near to that end: what
runs out into an edge or into a neck there falls over. On our practice engine one that was stood on
such an edge, 2 mm wide, was over two thirds of a second after the hand had let go of it."""
ENDS_M, STEP_M, SEEN = 0.016, 0.006, 6
"""How near to the end that comes up it is held: so near that all of a pad is on it, and in such
steps on from there, wherever so many points of it are seen between the pads."""
LEANS_DEG, ACROSS = (0.0, 30.0, 45.0, 60.0), 0.35
"""By how much a hand leans over the open end that holds something nearer to its foot across, as by
a handle on top of it: by so much it points down at last, where it else would end level and in the
ground. And up to which cosine off square to its own line a grip goes across it."""
LEVEL_M, DEEP_M, LESS_M = 0.05, 0.036, 0.020
"""And how far from its foot at the least: a hand is as high as that when it is level at last. The
tool point goes to half its height, but no farther under its top than the palm lets it. Where that
does not go it goes less deep: fingers have less room between them farther up, and the upper edges
of what is nearly as wide as the hand opens are in their way there."""
CLEARS_M = 0.01
"""A way after which the open hand is so far over the ground goes before one that only just is: a
level hand reaches 2 cm lower with its camera under it than with that on top."""
SHARE, WIDE, THICK_M = 0.75, 0.5, 0.03
"""What share of such grips has to hold, balance left out, for the first of them to do: what stands
on its foot meanwhile needs no more. And how wide the thing is there at the least, as a share of its
width: by a thin edge on that end, 6 to 20 mm wide, the hand lost one on its way up in 3 of 3 goes
on our practice engine. Where one narrowed between the pads (`CORNER_M`) it slid out both times. So
wide is enough for each."""
FLAT, FULL = 0.75, 0.6
"""What is wider than the hand opens comes up by a narrower half, as by a neck. Its foot is seen to
be so wide then, as a share of its width, and it is so many times as high as wide. What stands, with
a handle or a spout to one side, is round across from that, and what is lower lies flat."""
RISES_M = 0.01
"""How much higher the whole of it is at the end of the way round, so that a foot named too near by
as much is not pressed on the ground."""
SPINS = (0, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 150, -150, 180)
"""By how many degrees the hand turns about the upright line on its way, in the order in which they
are tried."""
DROP_M, OFF = 0.02, 0.2
"""Where a look goes through so far under the ground there is none. What stands up round its foot
comes down beyond that, by as much as it is high now, and no more than this share of the place is to
be past the end of the ground, nor its middle nearer to that than half so much."""
STEPS, SETTLES = 24, 4
"""How finely the arm's way is laid out to ask whether it goes."""
OTHERS_M, GROUND_M = 0.012, 0.01
"""What is so near to the points of the thing is the thing, and no higher over the ground than this
is that. All else is not to be where the hand ends."""


@dataclass(frozen=True)
class Upright(Named):
    """A grip to stand something up by. It has no `size`, so nobody takes it for one to carry by."""

    foot: Any = None
    """The lower edge of the end that stays down, in its middle."""
    up: Any = None
    """The level way from there to the end that comes up."""
    slack: float = 0.0
    """By how much the thing turns between the pads before the hand turns with it, radians."""
    of: Any = None
    """The thing, as it was measured (`placed.Size`)."""
    spin: float = 0.0
    """By how much the hand turns aside on its way, radians: the least with which the arm goes and,
    if any does, the hand ends where by the looks nothing else stands."""
    top: str = ""
    """Where the end is that comes up, in words, if either may."""
    spins: tuple[int, ...] = SPINS
    """And by how many degrees the hand may turn aside for the thing to come down on the ground."""


@dataclass(frozen=True)
class Up:
    """The way of a hand that holds something, round the foot of that until it stands."""

    at: np.ndarray
    turn: np.ndarray
    foot: np.ndarray
    line: np.ndarray
    """What it goes round, level and square to the thing's own line."""
    slack: float = 0.0
    """How much of the turn the hand leaves to the thing (`Upright`)."""
    whole: float = math.pi / 2

    @property
    def turns(self) -> float:
        """By how much the hand turns, radians."""
        return max(0.0, self.whole - self.slack)

    def pose(self, spin: float) -> Where:
        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            gone = self.whole * share
            aside, by = turned(v._Z, spin * share), turned(self.line, -gone)
            hand = turned(self.line, -max(0.0, gone - self.slack))
            at = self.foot + matrix(multiply(aside, by)) @ (self.at - self.foot)
            return at + share * RISES_M * v._Z, multiply(multiply(aside, hand), self.turn)

        return where

    def stands(self, spin: float) -> float:
        """How high the tool point is once the thing stands."""
        return float(self.pose(spin)(1.0)[0][2]) - RISES_M

    def clears(self, by: float = -INTO_M) -> bool:
        """Whether the open hand is over the ground then, by so much."""
        turn = self.pose(0.0)(1.0)[1]
        return self.stands(0.0) + under(turn) > float(self.foot[2]) + by


def under(turn: np.ndarray) -> float:
    """How high the lowest of an open hand turned so is over its tool point: under it, below 0."""
    hand = Hand.of(0.0)
    return float((hand.at @ matrix(turn)[2] - hand.radii).min())


def _on_side(length: float, width: float, high: float) -> bool:
    """Whether what is so large lies on its side, and would stand on its end."""
    thick = min(width, high)
    long = LONG[0] <= length <= LONG[1] and length >= LIES * high and length > width
    return long and thick >= FOOT_M and length <= SLIM * thick


def uprights(size: placed.Size) -> list[np.ndarray]:
    """Which way that line of a thing points, as it was measured, that is upright once it stands:
    to its open end, to either end of something closed that lies, and up where it stood."""
    if size.up is not None:
        return [size.up]
    if _on_side(size.length, size.width, size.high):
        a = math.radians(size.yaw)
        along = np.array([math.cos(a), math.sin(a), 0.0])
        return [along, -along]
    return [v._Z]


def name(memory: Any, looks: Sequence[Any], thing: Any, size: Any = None) -> list[Upright]:
    """The grips to stand up what lies there, one for each of its ends that may come up, with their
    numbers. None where it does not lie, or no such grip goes."""
    looks = [seen for seen in looks if seen.state.readable]
    if not looks or not len(thing.points) or (thing.round_ and thing.level is not None):
        return []  # round from above and level on top: it stands
    ground = thing.low if thing.stands is None else thing.stands
    study = g.Study(g.Cloud(thing.points, thing.rest, ground, thing.fine))
    room, out = _Room(looks, thing.top), []
    free, lands = _beside(room, thing, ground), _on_ground(room, thing)
    ends: Iterator[tuple[np.ndarray, np.ndarray, Some, str]]
    if (end := thing.end or thing.opens) is not None:
        by = chain(_by_wall(thing, end, study, ground), _by_side(memory, study, size, end))
        ends = iter([(end.foot, end.out, by, "")])
    else:
        ends = _ends(thing, study, ground)
    for foot, way, some, top in ends:
        up, at = np.array([*way, 0.0]), np.array([*foot, ground])
        spins = lands(at, up)
        for one, slack in some if spins else ():
            if (found := _goes(room, one, at, up, slack, free, spins)) is None:
                continue
            to, spin = found
            begins = to.at - BEGINS_M * hand_of(to.angles)[:, 0]
            t, high = float(looks[0].state.t), float(to.at[2] - ground)
            its = Upright(0, to.at, to.angles, begins, one, t, high, None, "", at, up, slack)
            its = replace(its, of=size, spin=spin, top=top, spins=spins)
            out.append(_numbered(memory, its, to))
            break
    return out


def _numbered(memory: Any, its: Upright, to: Grip) -> Upright:
    old = next((one for one in memory.grips if isinstance(one, Upright) and _same(one, to)), None)
    last = max((one.number for one in memory.grips), default=0)
    its = replace(its, number=last + 1 if old is None else old.number)
    memory.grips = (*(one for one in memory.grips if one.number != its.number), its)
    return its


Some = Iterator[tuple[g.Rated, float]]
"""Grips, the better ones first, each with how far the thing turns between the pads by itself."""


def _by_wall(thing: Any, end: End, study: g.Study, ground: float) -> Some:
    """The ways to its upper wall at its open end, one finger in there: the thing turns by itself
    until that wall lies flat between the pads. None where its handle is on top there."""
    off = np.concatenate((thing.points, thing.rest)) - end.wall
    into, beside = -off[:, :2] @ end.out, off[:, :2] @ np.array([-end.out[1], end.out[0]])
    near = (into > IN_M[0]) & (into < IN_M[1]) & (np.abs(beside) < BESIDE_M)
    if (near & (off[:, 2] > OVER_M)).sum() >= SEEN:
        return
    at = end.wall - np.array([0.0, 0.0, THIN_M / 2])
    yaw = math.degrees(math.atan2(-end.out[1], -end.out[0]))
    for down in INTO_DEG:
        a = math.radians(down)
        low = at[2] - v.TIP_M * math.sin(a) - v.OPEN_MM / 2000 * math.cos(a)
        if low >= ground + CLEAR_M:
            yield _rated(study, at, hand_of((yaw, down, 90.0))), a


def _by_side(memory: Any, study: g.Study, size: Any, end: End) -> Some:
    """The grips that `measure` has named for it already, the best first, such as on a wall at its
    side or across its handle, and after them those across it with a hand that leans over its open
    end: what they hold does not turn between the pads."""
    own = [one for one in memory.grips if size is not None and one.size is size]
    own = sorted((one for one in own if one.share >= FAIR), key=lambda one: -one.share)
    out = np.array([*end.out, 0.0])
    yield from ((one.rated, 0.0) for one in own)
    for one in own:
        for degrees in LEANS_DEG[1:] if abs(float(one.rated.hand[:, 1] @ out)) < ACROSS else ():
            leans = matrix(turned(np.cross(v._Z, out), math.radians(degrees)))
            its = study.given(one.at, leans @ one.rated.hand)
            if its is not None and replace(its.marks, beside=0.0).holds >= FAIR:
                yield its, 0.0


def _rated(study: g.Study, at: np.ndarray, hand: np.ndarray) -> g.Rated:
    """A grip with what the looks tell of it, or with nothing where they have nothing between the
    pads: an edge of a wall is little to see."""
    if (one := study.given(at, hand)) is not None:
        return one
    return g.Rated(at, hand, g.Marks(0.0, 0.0, 0.0, THIN_M, 0.0, 0.0, 0.0, study.kg))


def _ends(
    thing: Any, study: g.Study, ground: float
) -> Iterator[tuple[np.ndarray, np.ndarray, Some, str]]:
    """Both ends of what lies and is closed: the foot, which way the other end is, the grips there
    from straight above, square across it, and where that end is."""
    long, high, neck = thing.length, thing.top - ground, thing.width > WIDE_M
    if not (_on_side(long, thing.width, high) and thing.whole):
        return
    if neck and high < FULL * thing.width:
        return
    ahead = np.array([math.cos(thing.yaw), math.sin(thing.yaw)])
    aside, hand = np.array([-ahead[1], ahead[0]]), hand_of((math.degrees(thing.yaw), 90.0, 0.0))
    off = thing.points[:, :2] - thing.middle
    along, across = off @ ahead, off @ aside
    for way in (1.0, -1.0):
        if _foot(thing, along, across, -way, ground) < FOOT_M:
            continue
        last = -way * along > (-way * along).max() - NEAR_M
        if neck and np.ptp(across[last]) < FLAT * thing.width:
            continue
        some = list[tuple[float, g.Rated]]()
        for from_end in np.arange(ENDS_M, long / 2 if neck else long - LEVEL_M, STEP_M):
            off_m = way * (long / 2 - from_end)
            if (here := np.abs(along - off_m) < g.PAD_M).sum() < SEEN:
                continue
            middle = float(across[here].min() + across[here].max()) / 2
            top = float(thing.points[here, 2].max())
            half = max((top + ground) / 2, top - DEEP_M, ground + v.TIP_M + g.OVER_M)
            for z in dict.fromkeys((half, max(half, top - LESS_M))):
                at = np.array([*(thing.middle + off_m * ahead + middle * aside), z])
                if (one := study.given(at, hand)) is not None and one.marks.wide <= WIDE_M:
                    some.append((replace(one.marks, beside=0.0).holds, one))
        its, least = [one.marks for _, one in some], min(WIDE * thing.width, THICK_M)
        well = [k.wide >= least and k.widens <= g.CORNER_M[0] for k in its]
        good = [
            one for (share, one), wide in zip(some, well, strict=True) if wide and share >= SHARE
        ]
        last = sorted(zip(well, some, strict=True), key=lambda its: (not its[0], -its[1][0]))
        rest = [one for wide, (share, one) in last if not wide or share < SHARE]
        end = thing.middle + way * long / 2 * ahead
        said = f"({end[0]:z.2f}, {end[1]:z.2f})"
        yield 2 * thing.middle - end, way * ahead, ((one, 0.0) for one in (*good, *rest)), said


def _foot(thing: Any, along: np.ndarray, across: np.ndarray, way: float, ground: float) -> float:
    """How wide what lies is at one of its ends, the narrower way, metres: across as it is seen, and
    up and down by how far its upper side there is over its middle. As wide as it is anywhere where
    nothing is seen of that end."""
    here = way * along > thing.length / 2 - NEAR_M
    if here.sum() < SEEN:
        return float(min(thing.width, thing.top - ground))
    left, right = np.percentile(across[here], (2, 98))
    over = float(np.percentile(thing.points[here, 2], 98)) - (thing.top + ground) / 2
    return min(float(right - left), 2 * over)


def _beside(room: _Room, thing: Any, ground: float) -> Callable[[np.ndarray, np.ndarray], bool]:
    """Whether the open hand has room at a pose, and as it draws back from there, beside all that
    the looks show but the thing itself."""
    own, over = s._thinned(thing.points), copy.copy(room.over)
    its = s.near_any(over.points, np.column_stack((own, np.full(len(own), OTHERS_M))))
    over.points = over.points[~its & (over.points[:, 2] > ground + GROUND_M)]
    return lambda at, turn: over.meets([Grip(at, v.angles_of(turn), thing.top)])[0] is None


def _on_ground(room: _Room, thing: Any) -> Callable[[np.ndarray, np.ndarray], tuple[int, ...]]:
    """By how many degrees the hand may turn aside for what goes up round a foot to come down on the
    ground there, and not past the end of it. What no look shows of that is as the nearest is that
    one does: right behind an end the ground itself hides how deep it goes."""

    def lands(foot: np.ndarray, up: np.ndarray) -> tuple[int, ...]:
        aside = np.cross(v._Z, up)
        left, right = np.percentile((thing.points - foot) @ aside, (2, 98))
        on = np.arange(s.CELL_M / 2, max(thing.top - foot[2], s.CELL_M), s.CELL_M)
        by = np.arange(left + s.CELL_M / 2, right, s.CELL_M)
        place = (by[:, None, None] * aside - on[:, None] * up).reshape(-1, 3)
        n = math.ceil(float(np.abs(place).max()) * math.sqrt(2) / s.CELL_M) + 2
        cells = s.CELL_M * np.mgrid[-n : n + 1, -n : n + 1, 0:1].reshape(3, -1).T
        past = cells[room.over.known(foot + cells - DROP_M * v._Z)]
        off = room.over.points - foot
        level = off[
            (np.abs(off[:, 2]) < GROUND_M) & (np.abs(off[:, :2]) < n * s.CELL_M).all(axis=1)
        ]

        def nearest(some: np.ndarray, at: np.ndarray) -> np.ndarray:
            flat = np.linalg.norm(at[:, None, :2] - some[:, :2], axis=2)
            return np.asarray(flat.min(axis=1, initial=math.inf))

        past = past[nearest(level, past) > s.CELL_M]
        out, half = [], float(thing.top - foot[2]) / 2
        for one in SPINS:
            at = place @ matrix(turned(v._Z, math.radians(one))).T
            share = float((nearest(past, at) < nearest(level, at)).mean())
            if share <= OFF and nearest(past, at.mean(axis=0, keepdims=True))[0] > half:
                out.append(one)
        return tuple(out)

    return lands


def _goes(
    room: _Room,
    one: g.Rated,
    foot: np.ndarray,
    up: np.ndarray,
    slack: float,
    free: Callable[[np.ndarray, np.ndarray], bool],
    spins: Sequence[int] = SPINS,
) -> tuple[Grip, float] | None:
    """How the hand goes to such a grip, if it has room there and the arm gets there, all the way
    round and back out, as it is or with its fingers changed over, and the turn aside on the way."""
    line, some = np.cross(v._Z, up), list[tuple[Grip, Up]]()
    for _, both in room.free([one]):
        for to in both:
            if room.over.arm_meets(to) is None and room.over.goes_in(to):
                some.append((to, Up(to.at, v.rotation_of(*to.angles), foot, line, slack)))
    for by in (CLEARS_M, -INTO_M):
        for to, way in some:
            if way.clears(by):
                spin = _turns_aside(room.over.q, way, one.marks.wide, free, spins)
                if spin is not None:
                    return to, spin
    return None


def _turns_aside(
    q: Any,
    way: Up,
    wide: float,
    free: Callable[[np.ndarray, np.ndarray], bool],
    spins: Sequence[int] = SPINS,
    back: float = 0.08,
) -> float | None:
    """The least of these turns aside with which the arm goes round the foot from there and gets its
    open hand out of there again, and first one that ends where that is `free`. None where it goes
    no way."""
    mount = base_for_point(way.at, way.turn, pad_forward(0.0))
    held = kinematics.inverse(mount, kinematics.START_RAD if q is None else q)
    if isinstance(held, kinematics.Unreachable):
        return None
    goes: float | None = None
    ahead = pad_forward(float(np.interp(wide, PAD_GAP_M[::-1], PAD_CLOSURE[::-1])))
    for degrees in spins:
        where = way.pose(math.radians(degrees))
        shares = np.linspace(0.0, 1.0, STEPS + round(STEPS * abs(degrees) / 90))[1:]
        rows = [where(float(share)) for share in shares]
        at, end = rows[-1]
        low = at - 2 * RISES_M * v._Z
        rows += [(at + s * (low - at), end) for s in np.linspace(0.0, 1.0, SETTLES)[1:]]
        out = -back * matrix(end)[:, 0]
        rows += [(low + s * out, end) for s in np.linspace(0.0, 1.0, 2 * SETTLES)[1:]]
        poses = [base_for_point(*row, ahead) for row in rows]
        if len(kinematics.along(poses, held.q)) == len(poses):
            if free(low, end):
                return math.radians(degrees)
            goes = math.radians(degrees) if goes is None else goes
    return goes


def words(some: Sequence[Upright]) -> list[str]:
    """What an answer of `measure` says of them: the call that does all of it."""
    if not some:
        return []
    if not some[0].top:
        return [f"To stand it up on its foot: {call('stand_up', grip=some[0].number)}."]
    each = ((call("stand_up", grip=one.number), one.top) for one in some)
    calls = ", or ".join(f"{one} with its end at {top} on top" for one, top in each)
    return [f"To stand it up: {calls}."]
