"""Whether all of the hand has room where its fingers have, and how it could come instead.

`measure` looks beside a thing for the fingers that go down there. What comes after them is wider:
their own links, the palm, the wrist with what rides on it, and the arm. So beside something tall,
or under a roof, both fingers have room and the hand never gets there. Here it is asked of the map
of `space.py`, which has all that was seen since something was last touched."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise, product
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    PAD_CLOSURE,
    PAD_GAP_M,
    angle_between,
    as_pose,
    base_for_point,
    matrix,
    pad_forward,
    pad_gap,
    slerp,
)
from roboglot_robolab.movements import edges, placed
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Body, Short, call
from roboglot_robolab.movements.earlier import GONE_M
from roboglot_robolab.movements.own import Own

IN_M, TIPS_IN_M, ARM_IN_M = 0.004, 0.006, 0.012
"""The hand has no room where it would stand in something by more than this, and its fingertips and
the arm behind it by more than these: the thing between the tips may be as wide as they are open,
and the arm's spheres are larger than it is. Counted with a strict engine, see the protocol."""
BACK_M, STEP_M = 0.06, 0.02
"""So far back along its fingers it needs room too, since it comes in straight, and this often that
is looked at."""
UNDER_M, SHORT_M = 0.02, 0.01
"""A grip from above has room if it has it so far under the top of the thing, which is as deep as
the pilot goes of itself, or so little before its end: there the hand closes as well."""
DOWN_DEG = 0.5
"""A hand whose pitch is so near to 90 points straight down: one that was sent there reads so to a
rounding only, and was refused for that where 2 mm higher it had room."""
LEANS_DEG = (15, 30, 45, 60, 75, 90)
SEEN = 0.8
"""Where the looks saw less than so much of the place for a finger of a leaning hand, nobody knows
whether it has room. So it was, in 25 made scenes, for 10 of the 11 fingers that would have stood in
something by over 4 mm, and for 9 of the 39 others."""
COVER_M = 0.05
"""Of something solid the looks show its upper side alone, and all under that looks free. So a hand
that leans has no room where more than a fifth of a finger, or of another part of it, would be
hidden with such a side right over it, no farther up than this. On a board that leaned by 28 degrees
that was a level hand with one finger in the board or under it, at 9 of 9 places."""
NEAR_BY_M, FAR_BY_M = (0.01, -0.01, 0.02, -0.02), (0.03, -0.03, 0.04, -0.04, 0.05, -0.05)
"""So far ahead of a grip straight down, and behind it, another one is looked for where all of the
hand has room. The near ones come before a hand that leans: 2 cm beside where it balances a thing
was held as well as right there, 12 of 12 times, and from 35 mm on in 15 of 24."""
PAD_M, LOW_M, HOLD_M = 0.011, 0.003, 0.01
"""How far a fingertip reaches to both sides along the thing, how far over what that stands on the
lowest of a leaning hand stays, and how much of the thing it has to have between its tips there."""
THIN_M, THIN_UP_M, THIN_PITCH = 0.015, 0.021, 35.0
"""What lies with its top so little over what it lies on is taken first by a hand that leans along
it to such a pitch, its tool point so high over that. Bars with round sides, 5 to 13 mm high, were
held so by a strict engine in 39 of 39 tries, and in 2 of 12 straight down: while the fingers close
`take` draws the hand back along them, and straight down that lifts the pads over what is thin.
Nothing between 13 and 15 mm high was tried."""
COLUMN_M = 0.03
"""Points no farther than this beside another are of the same thing, for how high that goes."""
WAY_M, WAY_RAD = 0.01, math.radians(4.0)
"""How far apart the poses are at which a way of the loaded hand is held against the map."""
TRIED = 4
"""So many of the points between the pads are tried for the thing they are of, the middle first."""
OUT_M, LONG_M, HIDDEN = 0.035, 0.45, 4
"""What is in the hand is seen beside the pads, so far on from there at the least. All that hangs
together with that may be held, unless some of it is so far off: then it is more than the thing.
And behind a finger so many cells of it are hidden."""
PARTS, NEAR_M, ROUND_M, MOST = 3, 0.25, 0.10, 500
"""It is held if it has no more than so many times the points of the thing that a picture shows
there, since one shows a part only, or, where none shows any, if all of it is so near. And where the
thing hangs together with all the rest, what is so near to it may be of it too. A thing of more
points than the last is no longer one that a hand lifts, but what it was lifted off is in it: then
only what is between the pads is held for sure."""
STANDING = 1200
"""What goes a low way stands by itself. A box of 9 x 5 x 18 cm has 600 points where two cameras see
all of its sides, and few larger things fit into the hand. So many may be of what was measured as
well, if it is higher than wide or flat and held over its edge."""
OF_IT_M, SEEN_M, SWUNG, SHOWN = 0.015, 0.004, 0.15, 12
"""What is no farther than the first from what was measured of a thing, or from its box, may be of
it too. And its lowest point is so much lower than the lowest that a look shows. It hangs otherwise
in the hand than it stood where a camera sees through such a share of its points, and through all
that is no farther than the first from each of these: of those points that nothing hides from it,
and at the least so many as here."""
CLOSED_M = 0.06
"""What older looks show so near to where the hand has closed since is the thing that it closed on,
or stood right at it, and is where that is now."""
MEETS_M, HIGHER_M, CLEAR_M = 0.005, 0.01, 0.03
"""What hangs from the hand meets a thing where a point of the one comes so near to one of the
other, and that goes so much higher than the lower side of the first. And so far over it the hand
is told to go."""
TALLER_M = 0.05
"""What stands right beside a thing hangs together with it in the looks. Where that goes so much
higher than the thing it is taken for another: a head is seldom so much higher than its handle."""
FOOT_M, LEVEL = 0.03, 3
"""What of a thing goes down to so little over the lowest that is seen of it goes on down to what it
stands on, where nobody sees that it does not. It stands on the highest level round it that shows a
third of the points or more that the fullest one shows: a table and a lid do, and the tops of what
stands on them do not."""
CLOSE_M = 0.006
"""So near over what stands there a hand that is to go freely may pass on the way that it was given,
where no better one is free. In flights in Isaac Sim an open hand that left a container hooked its
wall in 4 of 4 ways on which its lowest was to pass 0.1 cm over that or less, and in none of 4 at
1.1 cm and more: this is half way between."""
APART_M = 0.007
"""The map has a point for each centimetre, so all of a surface is this near to one. On its way the
hand touches what is so near to the middle of one of its spheres, however thin that is: those of its
tips are 15 mm across."""
ASIDE_M = (0.1, 0.2, 0.3)
"""So far a hand that something is over is drawn out first, in what is named instead of its way."""
ROUNDS = 4
"""So often a way over what stands there is laid higher: up there it may pass something else."""
MET_M, GOES_M, NEAR_HAND_M, LEAVES = 0.02, 0.005, 0.4, 0.3
"""What has stopped the hand or the arm stands no farther from it than the first of these, by looks
that are good to a centimetre, and half as far where the way did not lead into it, but along it. A
part that was to go on by less than the second is not what was stopped, nor one that was to go away
from what it stands at, by the cosine between the two. And of the arm where no look shows anything,
what is so near to the fingertips is named."""
GOES_ON_M = 0.02
"""Points no farther apart than this, one over the other, are of one upright side. What goes
straight up has come up beside such a side so far, and may go on. The map has a point for each
centimetre: at the side of something round that one camera sees, they were 9 mm apart at the most.
"""


NO_ROOM = "there is no room: "
"""How it begins to say of a grip what the hand would stand in there."""


@dataclass(frozen=True)
class Grip:
    """The tool point of an open hand that is about to close, its yaw, pitch and roll, and how high
    what it closes on goes."""

    at: np.ndarray
    angles: v.Angles
    top: float

    def half_round(self) -> Grip:
        """With the two pads changed over: the same grip, and the hand's other side goes first."""
        yaw, pitch, roll = self.angles
        if abs(pitch - 90) < DOWN_DEG:
            return replace(self, angles=((yaw + 360.0) % 360.0 - 180.0, pitch, roll))
        return replace(self, angles=(yaw, pitch, (roll + 360.0) % 360.0 - 180.0))


@dataclass(frozen=True)
class Meets:
    """What the hand or the arm would stand in."""

    part: str
    at: np.ndarray
    top: float


def arm_in(points: np.ndarray, q: np.ndarray) -> tuple[float, int]:
    """By how much the arm at these joints stands in these points at the most, and in which."""
    if not len(points):
        return -math.inf, 0
    skin = s.skin(q)
    far, which = s.nearest(points, skin[:, :3], 0.1)
    into = skin[:, 3] - far
    worst = int(into.argmax())
    return float(into[worst]), int(which[worst])


class Over:
    """The map, and the open hand that is held against it."""

    def __init__(self, looks: Sequence[Any]) -> None:
        now = looks[0].state
        own = s.body_of(now.q, now.tool, float(now.gripper), s.lens_of(looks[0]))
        space = s.Space.seen(looks, own)
        self.points, self.known, self.q = space.points, space.known, now.q
        self.hand = s.Hand.of(0.0)  # a camera on it touches nothing in the robot's own file
        tips = [i % len(s._FINGER) >= s._SWINGS for i in range(2 * len(s._FINGER))]
        tips += [False] * (len(self.hand.parts) - len(tips))
        self.least = np.where(tips, -TIPS_IN_M, -IN_M)

    def meets(self, grips: Sequence[Grip], more: float = 0.0) -> list[Meets | None]:
        """What the hand meets at each of these grips, or on its last way there, if it is to have
        so much `more` room round it than it needs."""
        if not len(grips) or not len(self.points):
            return [None] * len(grips)
        far, which = s.nearest(self.points, self._comes(grips).reshape(-1, 3), 0.1)
        spare = far.reshape(len(grips), -1, len(self.least)) - self.hand.radii - self.least - more
        which = which.reshape(spare.shape)
        out: list[Meets | None] = []
        for own, near in zip(spare, which, strict=True):
            i, j = np.unravel_index(int(own.argmin()), own.shape)
            out.append(None if own[i, j] >= 0 else self._told(self.hand.parts[j], near[i, j]))
        return out

    def _comes(self, grips: Sequence[Grip]) -> np.ndarray:
        """(places, spheres, 3): the hand at each of these grips and on its last way there."""
        back = np.arange(0.0, BACK_M + 1e-9, STEP_M)
        turns = np.array([matrix(v.rotation_of(*grip.angles)) for grip in grips])
        at = np.array([g.at - back[:, None] * r[:, 0] for g, r in zip(grips, turns, strict=True)])
        return self.hand.stands(at.reshape(-1, 3), np.repeat(turns, len(back), axis=0))

    def sees(self, grip: Grip, side: str) -> bool:
        """Whether the looks show the place for the left or the right finger at a grip, and on its
        last way there. What they do not show counts as free in all else."""
        its = [part == f"{side} {s.FINGERS}" for part in self.hand.parts]
        return bool((self.known(self._comes([grip])[:, its]).mean(axis=1) >= SEEN).all())

    def goes_under(self, grip: Grip) -> bool:
        """Whether a part of the hand, at a grip or on its last way there, would be right under an
        upper side that the looks show, where none of them shows that there is room."""
        at = self._comes([grip])
        up = np.arange(s.CELL_M, COVER_M + 1e-9, s.CELL_M)[:, None, None, None] * v._Z
        far, _ = s.nearest(self.points, (at + up).reshape(-1, 3), 0.1)
        under = (far.reshape(len(up), *at.shape[:2]) < APART_M).any(axis=0) & ~self.known(at)
        parts = np.array(self.hand.parts)
        return any(under[:, parts == part].mean() > 1 - SEEN for part in set(self.hand.parts))

    def arm_meets(self, grip: Grip, more: float = 0.0) -> Meets | str | None:
        """What the arm behind the hand meets there, with so much `more` room round it than it
        needs, or why it cannot hold the hand so."""
        ahead = pad_forward(0.0)
        mount = base_for_point(grip.at, v.rotation_of(*grip.angles), ahead)
        held = kinematics.inverse(mount, kinematics.START_RAD if self.q is None else self.q)
        if isinstance(held, kinematics.Unreachable):
            return held.why
        into, point = arm_in(self.points, held.q)
        return None if into <= ARM_IN_M - more else self._told("arm", point)

    def goes_in(self, grip: Grip) -> bool:
        """Whether the arm goes on from where the hand begins to come straight in as far as the
        grip, folded there as it would be from now."""
        ahead, turn = pad_forward(0.0), v.rotation_of(*grip.angles)
        back = np.linspace(BACK_M, 0.0, 20)[:, None] * matrix(turn)[:, 0]
        first, *way = (base_for_point(at, turn, ahead) for at in grip.at - back)
        held = kinematics.inverse(first, kinematics.START_RAD if self.q is None else self.q)
        if isinstance(held, kinematics.Unreachable):
            return False
        return not isinstance(kinematics.follow(way, held.q), kinematics.Unreachable)

    def _told(self, part: str, point: Any) -> Meets:
        at = self.points[point]
        beside = np.linalg.norm(self.points[:, :2] - at[:2], axis=1) < COLUMN_M
        return Meets(part, at, float(self.points[beside, 2].max()))

    def leaning(self, grip: Grip, ground: float) -> Iterator[Grip]:
        """The same grip from above with the hand leant to both sides, round the line on which its
        pads close: the least first. None on what is so low that it would lie under them."""
        yaw, pitch, _ = grip.angles
        for lean in LEANS_DEG if pitch == 90 and grip.top - ground >= LOW_M + HOLD_M else ():
            a = math.radians(90 - lean)
            low = ground + v.TIP_M * math.sin(a) + PAD_M * math.cos(a) + LOW_M
            at = np.array([*grip.at[:2], max(float(grip.at[2]), low)])
            for turned in (0.0, 180.0):
                facing = (yaw + turned + 180.0) % 360.0 - 180.0
                yield replace(grip, at=at, angles=(facing, 90.0 - lean, 0.0))


def whole_hand(looks: Sequence[Any], thing: Any) -> list[str]:
    """Hold the grips that `measure` found on a thing against these looks, the newest first. One
    that has room for all of the hand only with that turned half round is turned so, in `thing`, and
    what comes back says why. One that has none either way gets the reason (`stuck`), and where no
    other goes, `thing` gets one like it that does, if there is any: farther along it, or with the
    hand leaned over it. What lies flat and thin gets a hand that leans along it in any case, where
    one goes. Nothing is asked while the hand holds something."""
    looks = [seen for seen in looks if seen.state.readable]
    own = Own.of(looks[0]) if looks else None
    if own is None or own.holds or not thing.told:
        return []
    over, out, told = Over(looks), [], [id(one) for one in thing.told]
    held = [
        (grips, i, grip, _stands(over, grip), _stands(over, grip.half_round()))
        for grips, i, grip in _grips(thing)
    ]
    some, goes = False, False
    for grips, i, _, first, second in held:
        some |= id(grips[i]) in told and isinstance(first, Meets) and second is not None
    stuck: list[tuple[Any, Grip]] = []
    for grips, i, grip, first, second in held:
        named = id(grips[i]) in told
        if isinstance(first, Meets) and second is None:
            goes, grips[i] = goes or named, _turned(grips[i], grip.half_round())
            out.append(f"Turned by 180 degrees, {_named(grip)}, {_words(grip, first)}.")
        elif first is None or second is None or not some:
            goes = goes or named
        else:
            its = getattr(grips[i], "grip", grips[i])
            its.stuck = f"the arm does not hold the hand: {first}"
            if isinstance(first, Meets):
                by = "too" if isinstance(second, Meets) else "the arm does not hold it"
                its.stuck = f"{NO_ROOM}{_words(grip, first)}, and turned by 180 degrees {by}"
            if named and grip.angles[1] == 90:
                stuck.append((its, grip))
    thing.leant = _over_thin(over, thing)
    if not goes and thing.leant is None:
        no_finger = [one for one in thing.told if not hasattr(one, "angles") and one.free == 2]
        _instead(over, thing, [*stuck, *((one, _down(one, thing.top)) for one in no_finger)])
    return out


def _over_thin(over: Over, thing: Any) -> Any:
    """The hand leaned along what lies flat and thin, over a grip across it: from the end that is
    nearer to the robot first, where the arm has more room to lean, else from the other. None where
    all of the hand goes in from neither, and where the thing is not thin or has no clear length."""
    flat = thing.stands is not None and thing.top - thing.stands < THIN_M
    if not flat or thing.here or thing.of_that or thing.round_:
        return None
    if thing.length < 1.1 * thing.width:  # `measure` names no way that its length runs either
        return None
    for its in thing.grips:
        by = its.yaw - thing.yaw
        if abs(math.cos(by)) < abs(math.sin(by)) or any(its.also) or its.free > 1:
            continue  # not across it, or a finger would come down on what stands beside
        at = np.array([*its.at, thing.stands + THIN_UP_M])
        away = math.atan2(at[1], at[0])
        for turned in sorted((its.yaw, its.yaw + math.pi), key=lambda yaw: -math.cos(yaw - away)):
            to = Grip(at, (v._wrapped(turned), THIN_PITCH, 0.0), its.top)
            if over.meets([to])[0] is None and over.arm_meets(to) is None and over.goes_in(to):
                same = math.cos(turned - its.yaw) > 0
                return _leant(over, its if same else _turned(its, _down(its, 0.0).half_round()), to)
    return None


def _instead(over: Over, thing: Any, stuck: Sequence[tuple[Any, Grip]]) -> None:
    """Give `thing` a grip that has room for all of the hand in the place of these, each with how it
    is held against the map: the same a little farther along, else the hand leaned over it, the
    least that goes, else farther along by more, and else leaned over one a little farther along."""
    ground = thing.low if thing.stands is None else thing.stands
    mine = [one for one in stuck if any(one[0] is own for own in thing.grips) and thing.shifted]

    def found(some: Sequence[tuple[Any, Grip]], far: Sequence[float], leans: bool) -> bool:
        """The first of these, each so far along the thing, at which all of the hand has room."""
        ways: list[tuple[Any, float, Any, Grip]] = []
        for (its, grip), by in product(some, far):
            if (one := thing.shifted(its, by, False) if by else its) is not None:
                at = _down(one, one.top) if by else grip
                turns = over.leaning(at, ground) if leans else (at, at.half_round())
                ways += [(its, by, one, turn) for turn in turns]
        ways.sort(key=lambda way: (-way[3].angles[1], way[2].aside))
        for (its, by, one, to), meets in zip(ways, over.meets([w[3] for w in ways]), strict=True):
            if meets is not None:
                continue
            if by:  # and the fingers, which may move it aside
                if (real := thing.shifted(its, by, True)) is None:
                    continue
                to = replace(to, at=to.at + np.array([*(real.at - one.at), 0.0]))
                if over.meets([to])[0] is not None:
                    continue
                one = real
            if over.arm_meets(to) is not None or (leans and over.goes_under(to)):
                continue
            if math.cos(math.radians(to.angles[0]) - one.yaw) < 0:
                one = _turned(one, replace(to, angles=(to.angles[0], 90.0, 0.0)))
            if leans:
                thing.leant = _leant(over, one, to)
            else:
                thing.grips.insert(0, one)
            return True
        return False

    if not (found(mine, NEAR_BY_M, False) or found(stuck, (0.0,), True)):
        found(mine, FAR_BY_M, False) or found(mine, NEAR_BY_M, True)


def stands(looks: Sequence[Any], at: np.ndarray, turn: np.ndarray) -> str:
    """What all of the hand, or the arm behind it, would stand in at a grip by these looks, for a
    hand that something has stopped on its way there; nothing where they show nothing."""
    return each_stands(looks, [Grip(at, v.angles_of(turn), float(at[2]))])[0]


def each_stands(looks: Sequence[Any], grips: Sequence[Grip], over: Over | None = None) -> list[str]:
    """The same for each of some grips. `over`: the map of these looks, where there is one."""
    looks = [seen for seen in looks if seen is not None and seen.state.readable]
    if not looks:
        return [""] * len(grips)
    over = over or Over(looks)
    met = [_stands(over, grip) for grip in grips]
    return [
        _words(grip, one) if isinstance(one, Meets) else ""
        for grip, one in zip(grips, met, strict=True)
    ]


class Between:
    """What is between the open pads at a grip, by these looks, and all else that they show over
    what the fingers reach down to: a hand that takes it goes up from there and not down."""

    def __init__(self, looks: Sequence[Any], at: np.ndarray, turn: np.ndarray, gap: float) -> None:
        self.goes = 0.0, 0.0
        """How far it goes beside the tool point, along the level line on which the pads close,
        metres: to the side where the hand's own axis points, and to the other. All counts that
        hangs together with it, since a head may be higher or lower than its handle."""
        self.over: Over | None = None
        looks = [seen for seen in looks if seen is not None and seen.state.readable]
        if not looks:
            return
        self.over, axes, half = Over(looks), matrix(turn), gap / 2 + PAD_M
        points = self.over.points
        under = max(0.0, -axes[2, 0]) * v.TIP_M + abs(axes[2, 1:]) @ [gap / 2, PAD_M]
        self.over.points = points = points[points[:, 2] > at[2] - under + MEETS_M]
        off = (points - at) @ axes
        between = (np.abs(off) < np.array([BACK_M, half, PAD_M])).all(axis=1)
        inside = np.flatnonzero(np.abs(off[:, 1]) < half)  # the two fingers stand beside it
        if (own := _together(off[inside], between[inside], 0)) is None:
            return
        own = inside[own[0]]
        goes_along = np.zeros(len(points), dtype=bool)
        if (its := _together(off, between, 0)) is not None:
            level = axes[:, 1] * [1.0, 1.0, 0.0]
            far = off[its[0]] @ axes.T @ (level / max(float(np.linalg.norm(level)), 1e-6))
            self.goes = max(0.0, float(far.max())), max(0.0, -float(far.min()))
            goes_along = its[0] & (points[:, 2] <= points[own, 2].max() + TALLER_M)
        goes_along[own] = True
        self.over.points = points[~goes_along]
        wide = float(np.ptp(off[between, 1]))
        self.over.hand = s.Hand.of(float(np.interp(wide, PAD_GAP_M[::-1], PAD_CLOSURE[::-1])))

    def meets(self, at: np.ndarray, turn: np.ndarray, q: Any = None) -> str:
        """What the hand would stand in there, closed on what was between its pads and turned like
        this, or the arm behind it at these joints; nothing where the looks show nothing."""
        over = self.over
        if over is None or not len(over.points):
            return ""
        spheres = over.hand.stands(at[None], matrix(turn)[None])[0]
        far, which = s.nearest(over.points, spheres, 0.1)
        spare = far - over.hand.radii - over.least
        worst = int(spare.argmin())
        into, point = (-math.inf, 0) if q is None else arm_in(over.points, q)
        if spare[worst] >= 0 and into <= ARM_IN_M:
            return ""
        part, point = (over.hand.parts[worst], which[worst]) if spare[worst] < 0 else ("arm", point)
        return _words(Grip(at, v.angles_of(turn), float(at[2])), over._told(part, point))


Pose = tuple[np.ndarray, np.ndarray]
"""Where the tool point is, and how the hand is turned."""


ANYWAY = "With anyway true it goes there even so."
"""How a movement ends that does not set out by these words: the caller may know better."""


def _from(z: float) -> str:
    return f"from z {z:.2f}"


def in_the_way(
    body: Body,
    way: Sequence[Pose],
    over: Callable[[float], str] = _from,
    *,
    low: bool = False,
    slides: float = 0.0,
) -> str:
    """What stands, by the looks so far, in the way of the hand and of what hangs from it, straight
    from one of these poses to the next, the first of which is where it is: where, how high, and
    from which height on the hand would go over it, in the words of `over`. Nothing where they show
    nothing there, nor where nobody knows what stands where. `low`: what `loaded` says of one.
    `slides`: how far what hangs may have come down in the hand by the end of the way."""
    arm, load = body.arm, loaded(body, low=low)
    if load is None or (met := load.meets(way, slides)) is None:
        return ""
    what = "the lower side of what you hold" if len(load.radii) > load.hand else "the fingertips"
    goes = way[met.leg + 1][0] - way[met.leg][0]
    if float(np.linalg.norm(goes[:2])) < WAY_M < abs(goes[2]):
        rises = bool(goes[2] > 0)
        said = f"on the way {'up' if rises else 'down'} the hand, or what it holds, would meet what"
        beside = " If that stands beside it and not over it, go up with `move_tool` first."
        return f"{said} is at {v._numbers(met.at)}.{beside * (rises and not low)}"
    said = (
        f"what stands at ({met.at[0]:.2f}, {met.at[1]:.2f}) is {met.top:.2f} m high, "
        f"{100 * (met.top - met.low):.0f} cm higher than {what} on this way"
    )
    slid = f" if that slides down in the hand by {100 * met.slid:.0f} cm, as what is so heavy may"
    said += f"{slid if met.slid else ''}."
    higher = 0.0
    for _ in range(3):
        higher += met.top - met.low + CLEAR_M
        up = [way[0], *((at + higher * v._Z, turn) for at, turn in way[1:])]
        if (met := load.meets(up, slides)) is None:
            ahead = pad_forward(arm.closure)
            mounts = np.array([base_for_point(at, turn, ahead) for at, turn in up[1:]])
            turns = np.array([matrix(mount[3:]) for mount in mounts])
            if not kinematics._which_hold(turns, mounts[:, :3]).all():
                return f"{said} The arm does not get over it like that: go round it."
            past = over(math.ceil(100 * up[1][0][2]) / 100)
            return f"{said} Go over it {past}{'' if low else ', or round it'}."
    return f"{said} Go round it."


@dataclass(frozen=True)
class _Met:
    """What the loaded hand meets on a way: where, how high that goes, how low the lowest of the
    load is there, on which stretch of the way, and how far the load slides by its end then."""

    at: np.ndarray
    top: float
    low: float
    leg: int
    slid: float = 0.0


def _poses(way: Sequence[Pose]) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """The poses at which a way is held against the map: on which stretch of it each is, where the
    tool point is there, and how the hand is turned, as a matrix."""
    for leg, ((a, begin), (b, end)) in enumerate(pairwise(way)):
        far, turns = float(np.linalg.norm(b - a)), angle_between(begin, end)
        for share in np.linspace(0.0, 1.0, 1 + math.ceil(max(far / WAY_M, turns / WAY_RAD))):
            yield leg, a + share * (b - a), matrix(slerp(begin, end, float(share)))


def _rising(way: Sequence[Pose]) -> set[int]:
    """Which stretches of a way go straight up or down, with the hand as it is."""
    return {
        leg
        for leg, ((a, begin), (b, end)) in enumerate(pairwise(way))
        if np.linalg.norm((b - a)[:2]) < WAY_M and angle_between(begin, end) < WAY_RAD
    }


class _Load:
    """The closed hand with what hangs from it, as points and spheres round the tool point, and all
    that the looks show but that."""

    def __init__(
        self,
        points: np.ndarray,
        arm: v.Arm,
        hangs: np.ndarray,
        held: Sequence[Pose],
        seen: np.ndarray,
        hidden: np.ndarray,
        ground: float = -math.inf,
        *,
        known: Callable[[np.ndarray], np.ndarray] | None = None,
        by: float = WAY_M,
        eyes: Sequence[Any] = (),
    ) -> None:
        """`points`: what is for sure of something else, of all that was `seen`. `hidden`: how far
        each point of what hangs there is under the lowest that is seen of it there. `ground`: how
        high that under it is. `known`: which places some look has seen (`space.Space.known`). `by`:
        how much farther from it than it needs what is there already is left out. `eyes`: those of
        the looks that have shown all this."""
        (at, turn, _), hand = arm.leaves(), s.Hand.of(arm.closure)
        self.seen, self.ground, self.others, self.known, self.by = seen, ground, points, known, by
        self.hangs, self.held, self.hidden, self.eyes = hangs, held, hidden, eyes
        self.points, self.at, self.radii, self.hand = points, hand.at, hand.radii, len(hand.radii)
        self.needs = hand.radii - TIPS_IN_M
        if len(hangs):
            for place, turned in (*held, (at, turn)):
                own = place + hangs @ matrix(turned).T
                own = np.column_stack((own, np.full(len(own), COLUMN_M)))
                self.points = self.points[~s.near_any(self.points, own)]
            self.at, none = np.vstack((hand.at, hangs)), np.zeros(len(hangs))
            self.radii = np.append(hand.radii, none)
            self.needs = np.append(self.needs, none + MEETS_M)
        self._squares = dict[float, tuple[np.ndarray, np.ndarray]]()
        # what is as near as that already is not met on the way
        now = at + self.at @ matrix(turn).T
        here = np.column_stack((now, self.needs))
        self.points = self.points[~s.near_any(self.points, here, by)]
        self.since = now[:, 2]
        """From how low each point of the load has come straight up to where it is, if the hand did
        nothing else since it closed or was seen."""
        for place, turned in held:
            was = place + self.at @ matrix(turned).T
            under = np.linalg.norm((was - now)[:, :2], axis=1) < WAY_M
            self.since = np.where(under, np.minimum(self.since, was[:, 2]), self.since)
        self.since[self.hand :] += hidden  # and what hides that hides the foot of others too

    def nearest(self, at: np.ndarray, most: float) -> tuple[np.ndarray, np.ndarray]:
        """`space.nearest` of the points. Most of a hand with something tall in it is far above all
        that it goes over, and there none of them is looked for."""
        far, which = np.full(len(at), most), np.zeros(len(at), dtype=int)
        some = np.flatnonzero(at[:, 2] < self._tops(at[:, :2], most) + most)
        far[some], which[some] = s.nearest(self.points, at[some], most)
        return far, which

    def _tops(self, over: np.ndarray, most: float) -> np.ndarray:
        """How high the points go at the most that are no farther than `most` beside each of these.
        Some that are a little farther off count too."""
        if not len(self.points):
            return np.full(len(over), -math.inf)
        if most not in self._squares:  # the highest in each square as wide, and then of nine
            low = self.points[:, :2].min(axis=0)
            i, j = np.floor((self.points[:, :2] - low) / most).astype(int).T + 2
            highest = np.full((int(i.max()) + 3, int(j.max()) + 3), -math.inf)
            np.maximum.at(highest, (i, j), self.points[:, 2])
            for axis in (0, 1):
                beside = [np.roll(highest, by, axis=axis) for by in (-1, 0, 1)]
                highest = np.max(beside, axis=0)
            self._squares[most] = low, highest
        low, highest = self._squares[most]
        ends = np.array(highest.shape) - 1
        cells = np.clip(np.floor((over - low) / most) + 2, 0, ends).astype(int)
        return np.asarray(highest[cells[:, 0], cells[:, 1]])

    def unseen(self, places: np.ndarray) -> np.ndarray:
        """Which of these places no look has seen, where that is known of any."""
        none = np.zeros(len(places), dtype=bool)
        return none if self.known is None else ~self.known(places)

    def top(self, point: np.ndarray, of: np.ndarray | None = None) -> float:
        """How high what is at this point goes, of the points for sure of something else or of
        these, one of which it is."""
        of = self.others if of is None else of
        return float(of[np.linalg.norm(of[:, :2] - point[:2], axis=1) < COLUMN_M, 2].max())

    def came_along(self, point: np.ndarray, i: int) -> bool:
        """Whether what is at this point goes on down to where a point of the load began: then it
        stands beside the load, which has come up along it, and does not hang over it."""
        near = np.linalg.norm(self.seen[:, :2] - point[:2], axis=1) < WAY_M
        heights = np.sort(self.seen[near, 2])
        between = heights[(heights > self.since[i]) & (heights <= point[2])]
        return bool(np.diff(between, prepend=self.since[i]).max(initial=0.0) <= GOES_ON_M)

    def meets(self, way: Sequence[Pose], slides: float = 0.0) -> _Met | None:
        """What it meets first on the straight way by these poses, with the least slide down in the
        hand, evenly on the way, of all up to `slides`."""
        for down in np.arange(0.0, slides + s.CELL_M / 2, s.CELL_M):
            if (met := self._meets(way, float(down))) is not None:
                return replace(met, slid=float(down))
        return None

    def _meets(self, way: Sequence[Pose], down: float) -> _Met | None:
        """The same for one such slide. What is no higher than its lower side at the lowest of the
        poses is ground, and that it may touch right beside something too."""
        poses, rises = [(leg, at + self.at @ turn.T) for leg, at, turn in _poses(way)], _rising(way)
        for (_, spheres), share in zip(poses, np.linspace(0.0, 1.0, len(poses)), strict=True):
            spheres[self.hand :, 2] -= share * down
        lowest = min(float((spheres[:, 2] - self.radii).min()) for _, spheres in poses)
        if down:  # what comes down onto the ground stands there, and is no lower
            lowest = max(lowest, self.ground)
        points = self.points[self.points[:, 2] > lowest + HIGHER_M]
        if not len(points):
            return None
        begins = dict[int, np.ndarray]()  # where the load is as each part of it begins
        for leg, spheres in poses:
            begin = begins.setdefault(leg, spheres)
            far_, which = s.nearest(points, spheres, float(self.needs.max()))
            bottoms = spheres[:, 2] - self.radii
            for i in np.flatnonzero(far_ < self.needs):
                point = points[which[i]]
                beside = np.linalg.norm(points[:, :2] - point[:2], axis=1) < COLUMN_M
                over = np.linalg.norm(spheres[:, :2] - point[:2], axis=1) < COLUMN_M
                top = float(points[beside, 2].max())
                if top <= float(bottoms[over].min(initial=bottoms[i])) + HIGHER_M:
                    continue
                was, now = (np.linalg.norm(one[i, :2] - point[:2]) for one in (begin, spheres))
                # beside what it has come up along it may go on, and away from that
                if (leg not in rises and now < was - 0.001) or not self.came_along(point, int(i)):
                    return _Met(point, top, float(bottoms.min()), leg)
        return None


Rows = Sequence[tuple[int, Any]]
"""The arm's joints at some steps of a way, each with the stretch of it that they are on."""
THING = "thing"
"""What the part is called that is no part of the hand but hangs from it."""


@dataclass(frozen=True)
class Stands:
    """What the looks show in the way of a hand that is to go freely, or of the arm behind it."""

    at: np.ndarray
    top: float
    clear: float
    """How far over it the lowest of the hand would pass, metres: less than nothing is into it."""
    leg: int
    """On which stretch of the way."""
    part: str

    def __str__(self) -> str:
        where = f"what stands at ({self.at[0]:z.2f}, {self.at[1]:z.2f})"
        if self.part == "arm":
            return f"the arm behind the hand would stand in {where}, {self.top:.2f} m high"
        cm = math.floor(100 * self.clear + 0.5)
        goes = f"goes {-cm} cm under that" if cm < 0 else f"passes it by {cm} cm only"
        lowest = "the lowest of what you hold" if self.part == THING else "the lowest of the hand"
        return f"{where} is {self.top:.2f} m high, and {lowest} {goes} on this way"


@dataclass(frozen=True)
class Found:
    """How a hand gets to where it was sent, by the looks so far."""

    met: Stands | None = None
    """What stands in the straight way there."""
    way: list[Pose] | None = None
    """Another way that goes over that. None where it is to go straight."""
    no: str = ""
    """What keeps it from there on either way, in words. Nothing where it goes."""
    leg: int = 0
    """On which stretch of the straight way that is."""
    older: Found | None = None
    """What keeps it from there by looks from before something was last touched, where these know of
    nothing."""


@dataclass(frozen=True)
class Stopped:
    """What the looks know of the place where something has stopped the hand or the arm."""

    said: str
    shown: bool = False
    """Whether they show what it was."""
    unseen: np.ndarray | None = None
    """Where no look has seen anything of it, if that is why they do not."""


class Free:
    """The hand and the arm, held against what the looks show on a way that is to meet nothing."""

    def __init__(self, load: _Load, arm: v.Arm, more: Free | None = None) -> None:
        """`more`: the same with what looks from before the last touch have shown as well, if they
        have. That alone keeps the hand from nowhere, but it goes over it where it can."""
        self.load, self.parts, self.holds = load, s.Hand.of(arm.closure).parts, arm.holds
        self.more = more
        self.beside = load.seen
        """What the arm may meet: all but what it is near to as it stands."""
        if arm.q is not None:
            now = s.skin(arm.q) - [0.0, 0.0, 0.0, ARM_IN_M]
            self.beside = load.seen[~s.near_any(load.seen, now, load.by)]

    @classmethod
    def of(cls, body: Body) -> Free | None:
        """The hand as `loaded` has it, or None where nobody knows what stands where."""
        load = loaded(body)
        if load is None or not len(load.points):
            return None
        return cls(load, body.arm, _with_older(body, load))

    @classmethod
    def last(cls, body: Body) -> Free | None:
        """The same by the last look alone, for a hand that has been stopped after something was
        touched: most of it still stands as it was. None where there is no look, or where nobody
        knows what the hand holds."""
        look, arm = v._memory(body.ctx).shown, body.arm
        if look is None or not look.state.readable:
            return None
        if arm.holds:
            load = loaded(body, old=True)
            if load is None or not len(load.points):
                return None
            return cls(load, arm, _with_older(body, load))
        at, turn, q = arm.leaves()
        mount = base_for_point(at, turn, pad_forward(arm.closure))
        space = s.Space.seen([look], s.body_of(q, mount, arm.closure, s.lens_of(look)))
        none, points = np.empty((0, 3)), space.points
        if not len(points):
            return None
        unseen = np.empty(0)
        load = _Load(points, arm, none, [], points, unseen, known=space.known, eyes=space.eyes)
        return cls(load, arm, _with_older(body, load))

    def now(self, arm: v.Arm) -> Free:
        """The same looks, with the hand where it is by now and in it what hung there before. It
        stands against something, so what it does not go into counts, however near that is."""
        load = self.load
        some = load.others, arm, load.hangs, load.held, load.seen, load.hidden, load.ground
        more = None if self.more is None else self.more.now(arm)
        return Free(_Load(*some, known=load.known, by=0.0, eyes=load.eyes), arm, more)

    def stopped(self, arm: v.Arm) -> Stopped:
        """What the looks know of what has stopped the hand or the arm behind it, by `arm` as it was
        then: still sent on against that. It stands nearest to a part that was to go into it."""
        load, points = self.load, self.load.others
        ends = (arm.at, arm.turn), (arm.sent_at, arm.sent_turn)
        stood, due = (at + load.at @ matrix(turn).T for at, turn in ends)
        needs, own = load.needs, len(load.at)
        if arm.q is not None:
            skin = s.skin(arm.q)
            goes = skin[:, :3] + arm.sent_at - arm.at
            goes = goes if arm.q_sent is None else s.skin(arm.q_sent)[:, :3]
            stood, due = np.vstack((stood, skin[:, :3])), np.vstack((due, goes))
            needs = np.append(needs, skin[:, 3] - ARM_IN_M)
        far = np.linalg.norm(due - stood, axis=1)
        out, axis = (due - stood) / np.maximum(far, 1e-6)[:, None], matrix(arm.turn)[:, 0]
        behind = (arm.at + v.TIP_M * axis - stood) @ axis  # the fingertips
        on = np.linspace(0.0, 1.0, 2 + int(far.max() / s.CELL_M))[:, None, None]
        spare, which = s.nearest(points, (stood + on * (due - stood)).reshape(-1, 3), 0.1)
        spare, near = spare.reshape(len(on), -1) - needs, which[: len(stood)]
        aside = np.where(spare[1:].min(axis=0) < np.minimum(spare[0], 0.0), 0.0, MET_M / 2)
        to = points[near] - stood  # and what it was to go away from is not what stopped it
        ahead = (to * out).sum(axis=1) > -LEAVES * np.linalg.norm(to, axis=1)
        score = np.where((far > GOES_M) & ahead, spare[0] + aside, math.inf)
        if (i := int(score.argmin())) >= 0 and score[i] < MET_M:
            part = f"the {self.parts[i]}" if i < load.hand else "what you hold"
            if i >= own:
                part = f"the arm, {100 * behind[i]:.0f} cm behind the fingertips,"
            at = points[near[i]]
            over = at[2] - stood[i, 2] > SEEN * float(np.linalg.norm(at - stood[i]))
            where = f"over it, at {v._numbers(at)}"
            where = where if over else f"at {v._numbers(at)}, up to z {load.top(at):.3f}"
            return Stopped(f"By the looks {part} stands against what is {where}.", shown=True)
        # so far off, since what is nearer to where the arm stood in a look counts as the arm
        front = stood + out * (needs + s.OWN_M + MET_M)[:, None]
        hidden = (far > GOES_M) & load.unseen(front)
        arms, where = hidden & (np.arange(len(hidden)) >= own), ""
        if arms.any():
            nearer = arms & (behind < NEAR_HAND_M)
            arms = nearer if nearer.any() else arms
            low, high = (round(100 * float(f(behind[arms]))) for f in (np.min, np.max))
            how = f"{low} to {high}" if high > low else f"{high}"
            rises = float(out[arms, 2].mean())
            side = "above" if rises > SEEN else "above or beside"
            side = "under or beside" if rises < -LEAVES else side
            where = f"{side} the arm, {how} cm behind the fingertips"
        if hidden[:own].mean() > 1 - SEEN:
            place = front[:own][hidden[:own]].mean(axis=0)
            about = ", ".join(f"{a + 0.0:.2f}" for a in place.round(2))
            also = f", nor what is {where}" if where else ""
            said = f"No look shows what stands there, at about ({about}){also}."
            return Stopped(said, unseen=place)
        if where:
            said = (
                "By the looks nothing stands against the hand: what stopped it may be "
                f"{where}, where no look shows anything."
            )
            return Stopped(said, unseen=front[arms].mean(axis=0))
        said = "By the looks nothing stands there: it may have come along with the hand."
        return Stopped(said)

    def between(self, line: np.ndarray) -> bool:
        """Whether something stands on this line of sight by the looks."""
        return bool((s.nearest(self.load.others, line, 0.1)[0] < s.CELL_M).any())

    def finds(
        self,
        way: Sequence[Pose],
        rows: Rows,
        lay: Callable[[Sequence[Pose]], Rows | None] | None = None,
    ) -> Found:
        """How the hand gets from the first of these poses to the last: straight, or by the one way
        over what stands there (`over`), where `lay` finds that the arm goes that. `rows` are the
        arm's joints on the straight way, and `lay` gives back those on another. Without it there is
        the straight way alone, and for a hand that holds something, which is not sent elsewhere
        than it was told. A way that is free by all that older looks have shown too goes first."""
        if self.more is None:
            return self._finds(way, rows, lay)
        if not (older := self.more._finds(way, rows, lay)).no:
            return older
        found = self._finds(way, rows, lay)
        return found if found.no or found.way is not None else replace(found, older=older)

    def _finds(
        self,
        way: Sequence[Pose],
        rows: Rows,
        lay: Callable[[Sequence[Pose]], Rows | None] | None = None,
    ) -> Found:
        """The same by these looks alone."""
        if (ends := self.stands_in(way[-1])) is not None:
            at, turn = way[-1]
            there = _words(Grip(at, v.angles_of(turn), float(at[2])), ends)
            return Found(no=f"there {there}", leg=len(way) - 2)
        if (behind := self.arm_meets(rows[-1:])) is not None:
            return Found(no=f"there {behind}", leg=len(way) - 2)
        met, arm = self.meets(way), self.arm_meets(rows)
        if (first := arm or met) is None:
            return Found()
        near = arm is None and first.clear >= (0.0 if self.holds else CLOSE_M)
        if self.holds or lay is None:
            return Found(first) if near else Found(first, no=str(first), leg=first.leg)
        other = self.over(way)
        if isinstance(other, Stands):
            how = ("straight up from here", "over that", "straight down there")[other.leg]
            why = f"{how} it would meet what is at {v._numbers(other.at)}"
        elif (theirs := lay(other)) is None:
            why = "over that the arm does not get"
        elif (meets := self.arm_meets(theirs)) is not None:
            same = arm is not None and np.linalg.norm(meets.at - arm.at) < NEAR_M
            why = f"on the way over that {'too' if same else meets}"
        else:
            return Found(met or arm, other)
        return Found(first) if near else Found(first, no=f"{first}, and {why}", leg=first.leg)

    def meets(self, way: Sequence[Pose], by: float = 0.0) -> Stands | None:
        """What the hand would pass lowest over on the straight way by these poses, of all that it
        goes into, or over by less than `CLEAR_M`. Nearer than that to either end so much less
        counts: there it stands, or is to go. And the level that it passes over is the ground.
        `by`: how much farther off all it is to stay, on a way that nobody but us has named."""
        load, poses = self.load, list(_poses(way))
        legs, ats = [leg for leg, _, _ in poses], np.array([at for _, at, _ in poses])
        spheres = np.array([at + load.at @ turn.T for _, at, turn in poses])
        gone = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(ats, axis=0), axis=1)))
        ends = np.minimum(gone, gone[-1] - gone)[:, None]
        lower = np.minimum(CLEAR_M, ends)[..., None] * v._Z
        # what is under it counts for a hand so much lower, and what is over it for this one
        at, more = np.stack((spheres, spheres - lower)), np.array([by, 0.0])[:, None, None]
        needs = np.maximum(load.needs + np.minimum(more, ends), APART_M)
        found = load.nearest(at.reshape(-1, 3), float(needs.max()))
        far, which = (one.reshape(needs.shape) for one in found)
        near = far < needs
        which = np.where(near[0], which[0], which[1])
        pose, i = np.nonzero(near.any(axis=0))
        if not len(pose):
            return None
        points, bottoms = load.points[which[pose, i]], spheres[..., 2] - load.radii
        columns, its = np.unique(which[pose, i], return_inverse=True)
        tops = np.array([load.top(load.points[one]) for one in columns])[its]
        over = np.linalg.norm(spheres[pose, :, :2] - points[:, None, :2], axis=2) < COLUMN_M
        over[np.arange(len(pose)), i] = True
        lows = np.where(over, bottoms[pose], math.inf)
        clear, low = lows.min(axis=1) - tops, lows.argmin(axis=1)
        ground, rises = self._passes(spheres[..., :2], bottoms), _rising(way)
        sinks = {leg for leg in rises if way[leg + 1][0][2] < way[leg][0][2]}
        into = far[0] < load.needs
        for n in np.argsort(clear):
            leg = legs[pose[n]]
            if clear[n] > -HIGHER_M and tops[n] <= ground + HIGHER_M:
                continue
            begun, now = (
                float(np.linalg.norm(spheres[one, i[n], :2] - points[n, :2]))
                for one in (legs.index(leg), pose[n])
            )
            nears = leg not in rises and now < begun - 0.001
            through = leg in sinks and bool(into[pose[n], i[n]])
            # beside what it has come up along it may go on, and away from that
            if nears or through or not load.came_along(points[n], int(i[n])):
                part = self.parts[low[n]] if low[n] < load.hand else THING
                return Stands(points[n], float(tops[n]), float(clear[n]), leg, part)
        return None

    def _passes(self, over: np.ndarray, bottoms: np.ndarray) -> float:
        """How high the level is that these spheres pass over, by how low each of them is."""
        points, line = self.load.points, np.array([1.0, 1e4])
        mine, its = np.unique(np.rint(over / s.CELL_M).reshape(-1, 2) @ line, return_inverse=True)
        lowest = np.full(len(mine), math.inf)
        np.minimum.at(lowest, its.reshape(-1), bottoms.reshape(-1))
        cells = np.rint(points[:, :2] / s.CELL_M) @ line
        at = np.minimum(np.searchsorted(mine, cells), len(mine) - 1)
        under = points[(mine[at] == cells) & (points[:, 2] < lowest[at] + MEETS_M), 2]
        return _level(under) if len(under) else -math.inf

    def stands_in(self, pose: Pose) -> Meets | None:
        """What the hand itself would stand in at a pose. What it holds may be meant to stand."""
        load, (at, turn) = self.load, pose
        needs = load.needs[: load.hand]
        far, which = s.nearest(load.points, at + load.at[: load.hand] @ matrix(turn).T, 0.1)
        i = int((far - needs).argmin())
        if far[i] >= needs[i]:
            return None
        point = load.points[which[i]]
        return Meets(self.parts[i], point, load.top(point))

    def arm_meets(self, rows: Rows) -> Stands | None:
        """What the arm behind the hand would stand in deepest at any of these joints."""
        worst, met = ARM_IN_M, None
        for leg, q in rows:
            into, which = arm_in(self.beside, q)
            if into > worst:
                point = self.beside[which]
                top = self.load.top(point, self.beside)
                worst, met = into, Stands(point, top, -into, leg, "arm")
        return met

    def over(self, way: Sequence[Pose], *, stays: bool = False) -> list[Pose] | Stands:
        """The one other way from the first of these poses to the last: straight up, level across,
        turning there, and straight down, so high that the lowest of the hand passes by `CLEAR_M`
        over what the looks show. Or what stands in that way too. `stays`: it ends so high over the
        last of them, and does not go down there."""
        (at, begins), (to, ends) = way[0], way[-1]
        z = float(max(at[2], to[2]))
        for more in range(ROUNDS, 0, -1):
            up, across = (np.array([*one[:2], z]) for one in (at, to))
            goes = [(at, begins), (up, begins), (across, ends), (across if stays else to, ends)]
            if (met := self.meets(goes, WAY_M)) is None:
                rises, _, sinks = (float(np.linalg.norm(b[0] - a[0])) for a, b in pairwise(goes))
                return goes[rises < v.CREEP_M : 3 if sinks < v.CREEP_M else 4]
            if not met.leg or (met.leg == 2 and not stays) or more == 1:
                return met
            # it is to stay `WAY_M` farther off than that, so a way that is over it by just as
            # much goes higher too, and not round and round as high as it is
            z = max(z + WAY_M, math.ceil(100 * (z + CLEAR_M - met.clear) - 1e-6) / 100)
        raise AssertionError("it has come to an end above")

    def others(self, way: Sequence[Pose]) -> Iterator[list[Pose]]:
        """More ways from the first of these poses to the last, for a pilot to choose: over what
        stands there, but first back along the fingers or towards the robot, where something is over
        the hand, and in along the fingers, where something is over the place it goes to."""
        blocks = self.over(way)
        (at, begins), (to, ends) = way[0], way[-1]
        froms, tos = [at], [to]
        if isinstance(blocks, Stands) and blocks.leg == 0:
            level = np.array([*at[:2], 0.0]) / max(float(np.linalg.norm(at[:2])), 1e-6)
            back = (matrix(begins)[:, 0], level)
            froms = [at - by * one for by in ASIDE_M for one in back]
        elif isinstance(blocks, Stands) and blocks.leg == 2:
            tos = [to - by * matrix(ends)[:, 0] for by in ASIDE_M]
        for a, b in product(froms, tos):
            goes = self.over([(a, begins), (b, ends)])
            if isinstance(goes, Stands):
                continue
            whole = [*([] if a is at else [way[0]]), *goes, *([] if b is to else [way[-1]])]
            if self.meets(whole, WAY_M) is None:
                yield whole


def way_to(
    body: Body, free: Free | None, pose: Pose, speed: float, *, anyway: bool = False
) -> v._Way:
    """How the hand gets to a pose of its tool point, as `move_tool` gets anywhere: straight, or
    over what the looks show in that way. Raises why it does not, `v._No` for the arm and
    `v._InTheWay` for what stands there. Nothing moves."""
    like = v._memory(body.ctx).angles
    turns = zip(("yaw", "pitch", "roll"), v.angles_of(pose[1], like), strict=True)
    place = zip("xyz", map(float, pose[0]), strict=True)
    asked = v.MoveToolParams(**dict([*place, *turns]), speed=speed)
    work = (like, body.step_s, body.joint)
    goals, legs, how = v._worked_out(body.arm, [asked], *work)
    return v._freely(free, body.arm, [asked], v._Way(goals, legs, how), work, anyway=anyway)


def way_home(body: Body, free: Free | None) -> tuple[str, str]:
    """The call that takes the hand to the start pose, from where most goes again, and what an
    answer says of that where nothing goes that is near to what was asked for: no call, and what
    stands in the way, where by the looks neither that nor another way there is free."""
    start = [v.MoveToolParams.model_validate(v.START)]
    work = (v._memory(body.ctx).angles, body.step_s, body.joint)
    try:
        way = v._Way(*v._worked_out(body.arm, start, *work))
        v._freely(free, body.arm, start, way, work, instead=v.OTHER_ROUNDS)
    except v._InTheWay as no:
        if no.call:
            return no.call, f"To the start pose this does: {no.call}."
        return "", f"Nor does the way to the start pose: {no.no}."
    go = call("move_tool", **v.START)
    return go, f"The start pose does: {go}."


async def go_by(body: Body, way: v._Way) -> v.Arm | None:
    """Take the hand along such a way, with the weight of what it holds. None where it got to the
    end, else the arm as it was where it went no further, before it was let off."""
    memory, body.shown = v._memory(body.ctx), way.shown
    for leg in way.legs:
        memory.angles = leg.goal.angles
        try:
            body.arm, there = await v._go(body.ctx, body.arm, leg)
        except v._Lost:
            memory.weight = None
            await body.let_off()
            raise Short("Stopped on the way: what the hand held is gone.") from None
        if not there:
            stopped = body.arm
            await body.let_off()
            return stopped
    return None


def loaded(body: Body, *, low: bool = False, old: bool = False) -> _Load | None:
    """The hand and what hangs from it, held against all else that the looks so far show. None where
    they show nothing, where nobody knows what the hand holds, and where the arm has met something
    since: then nobody knows what stands where. What the hand itself has taken up since, or stood
    somewhere else, is all that is not where they have it (`verbs._Taken`). A `low` way leads past
    where the thing itself stood in them, so there nothing counts that hung together with it, but
    for what is much taller. And where the hand has only just taken it, it reaches down to what it
    stands on. `old`: by the last look even where the arm has met something since."""
    memory, arm = v._memory(body.ctx), body.arm
    looks = [one for one in (memory.shown, *memory.looks) if one is not None and one.state.readable]
    if not looks:
        return None
    taken, had = _taken(memory), not memory.touched  # whether it held it in those looks already
    if taken is None and old and memory.closed is not None:
        *grip, closed = memory.closed
        had = closed <= looks[0].state.t
        taken = () if had else (v._Taken((grip[0], grip[1])),)
    if taken is None:
        return None
    at, turn, q = arm.leaves()
    mount = base_for_point(at, turn, pad_forward(arm.closure))
    space = s.Space.seen(looks, s.body_of(q, mount, arm.closure, s.lens_of(looks[0])))
    # where the hand had what it holds in each look, or came to take it, or let go of the last thing
    held = [_stood(look) for look in looks] if had else []
    for one in taken:
        if one.gap_m is None:
            held = [one.grip] if one.grip is not None else held
        elif (rest := _without(looks[0], space.points, one)) is None:
            return None
        else:
            space.points, held = rest, [one.stands] if one.stands else []
    points = space.points
    hangs, stands = np.empty((0, 3)), np.ones(len(points), dtype=bool)
    hidden: np.ndarray = np.empty(0)
    if arm.holds:
        if not held or (taken and taken[-1].gap_m is not None):
            return None
        gap, most = arm.gap_mm / 1000, STANDING if low else MOST
        if (its := Measured.of(memory)) is not None:
            hangs, stands, hidden = its.loads(memory, looks[0], points, *held[0], gap, had)
        elif (told := _hangs(looks[0], points, *held[0], gap, had, most)) is not None:
            (hangs, stands), hidden = told, np.zeros(len(told[0]))
        else:
            return None
        if low and len(hangs):
            own = held[0][0] + hangs @ matrix(held[0][1]).T
            stands &= ~_with(points, own) | (points[:, 2] > own[:, 2].max() + TALLER_M)
            if not had:
                foot, below = _foot(space, own)
                hangs = np.vstack((hangs, (foot - held[0][0]) @ matrix(held[0][1])))
                hidden = np.append(hidden, below)
    ground = _ground(points[stands], at + hangs @ matrix(turn).T) if len(hangs) else None
    ground = -math.inf if ground is None else ground
    some = points[stands], arm, hangs, held, points, hidden, ground
    return _Load(*some, known=space.known, eyes=space.eyes)


def _with_older(body: Body, load: _Load) -> Free | None:
    """A load held against what looks from before the last touch have shown as well."""
    points = older(v._memory(body.ctx), load.eyes)
    if not len(points):
        return None
    others, seen = (np.vstack((some, points)) for some in (load.others, load.seen))
    some = others, body.arm, load.hangs, load.held, seen, load.hidden, load.ground
    return Free(_Load(*some, known=load.known, by=load.by, eyes=load.eyes), body.arm)


def older(memory: v._Memory, eyes: Sequence[Any]) -> np.ndarray:
    """What the looks before something was last touched have shown and none since sees through,
    those with these `eyes` neither. Once the hand closes on something all looks but the last used
    to be forgotten, and what it holds is often before the lens in that one. Where the hand has
    closed since a look nothing of that counts, nor anything of a thing that was measured there, and
    nothing of what hung from the hand in a look."""
    stood = memory.stood or s.Stood.none()

    def stands(look: Any, points: np.ndarray) -> np.ndarray:
        gap = pad_gap(float(look.state.gripper))
        rest = _without(look, points.astype(np.float64), v._Taken(None, gap))
        return points[:0] if rest is None else rest

    for number, look in reversed(memory.older):
        before = [grip for n, grip in memory.hands if n < number]
        if look.state.readable:
            held = bool(before) and before[-1] is not None
            stood = stood.then(number, look, *([partial(stands, look)] if held else []))
    memory.stood, memory.older = stood, ()
    gone = np.zeros(len(stood.points), dtype=bool)
    for number, grip in memory.hands if len(gone) else ():
        if grip is None:
            continue
        its = np.linalg.norm(stood.points - grip[0], axis=1) < CLOSED_M
        if (size := next((one for one in memory.measured if one.between(*grip)), None)) is not None:
            its |= _inside(size, stood.points)
        gone |= its & (stood.looks <= number)
    return s.Stood(stood.points[~gone], stood.looks[~gone]).without(eyes).points.astype(np.float64)


def _inside(size: placed.Size, points: np.ndarray) -> np.ndarray:
    """Which points are in the box of a thing as it stood when it was measured, or right beside."""
    c, d = math.cos(math.radians(size.yaw)), math.sin(math.radians(size.yaw))
    x, y = (points[:, :2] - size.middle).T
    off = np.abs(np.column_stack((c * x + d * y, c * y - d * x)))
    inside = (off <= np.array([size.length, size.width]) / 2 + OF_IT_M).all(axis=1)
    return np.asarray(
        inside & (points[:, 2] > size.foot + MEETS_M) & (points[:, 2] < size.foot + size.high)
    )


def _taken(memory: v._Memory) -> tuple[v._Taken, ...] | None:
    """What the hand has closed on since the last look, or None where more than that was touched."""
    if not memory.touched:
        return ()
    if memory.taken is None and memory.grip is not None:
        return (v._Taken(memory.grip),)
    if memory.taken is None and memory.hopped is not None:
        grip, stands = memory.hopped
        return (v._Taken(grip, pad_gap(0.0), stands),)
    return memory.taken


def _without(look: Any, points: np.ndarray, one: v._Taken) -> np.ndarray | None:
    """What stands where, by these points of a look, once the hand has taken a thing up and let go
    of it: nothing where that was, and the thing where it stands now, if anyone knows. None where
    nobody knows what of all that it is. Where the hand has closed on nothing, what is near there
    may have been shoved, so nothing counts of that."""
    if one.empty and one.grip is not None:
        far = np.linalg.norm(points - one.grip[0], axis=1) > ROUND_M
        return np.asarray(points[far])
    at, turn = one.grip or _stood(look)
    told = _hangs(look, points, at, turn, one.gap_m or 0.0, one.grip is None)
    if told is None:
        return None
    hangs, sure = told
    own = at + hangs @ matrix(turn).T
    if len(own):
        sure = sure & ~s.near_any(points, np.column_stack((own, np.full(len(own), COLUMN_M))))
    if one.stands is None:
        return np.asarray(points[sure])
    at, turn = one.stands
    return np.vstack((points[sure], at + hangs @ matrix(turn).T))


def _ground(points: np.ndarray, own: np.ndarray) -> float | None:
    """How high the ground round a thing is of which the points in `own` are seen (`LEVEL`), or
    None where no look shows any under it."""
    near = np.linalg.norm(points[:, :2] - own[:, :2].mean(axis=0), axis=1) < NEAR_M
    under = points[near & (points[:, 2] < float(own[:, 2].min()) + HIGHER_M), 2]
    if not len(under):
        return None
    return _level(under)


def _level(heights: np.ndarray) -> float:
    """The highest level that shows as many of these as `LEVEL` asks for."""
    levels = np.rint(heights / s.CELL_M).astype(int)
    which, many = np.unique(levels, return_counts=True)
    return float(heights[levels == which[LEVEL * many >= many.max()].max()].mean())


def _foot(space: s.Space, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What others hide of a thing that stands, of which the points in `own` are seen: straight down
    from the lowest of them, to what it stands on or to where a look went through. And how far under
    the lowest of its column each of these is."""
    lowest = float(own[:, 2].min())
    if (ground := _ground(space.points, own)) is None:
        return own[:0], np.empty(0)
    foot, below = [own[:0]], [np.empty(0)]
    for column, end in zip(*_columns(own), strict=True):
        down = np.arange(end - s.CELL_M, ground - s.CELL_M / 2, -s.CELL_M)
        if end < lowest + FOOT_M and len(down):
            its = np.column_stack((np.tile(column, (len(down), 1)), down))
            its = its[~np.logical_or.accumulate(space.known(its))]
            foot.append(its)
            below.append(end - its[:, 2])
    return np.vstack(foot), np.concatenate(below)


def _stood(look: Any) -> Pose:
    """Where the tool point was in a look."""
    pose, ahead = as_pose(look.state.tool), pad_forward(float(look.state.gripper))
    return pose[:3] + ahead * matrix(pose[3:])[:, 0], pose[3:]


def _hangs(
    look: Any,
    points: np.ndarray,
    at: np.ndarray,
    turn: np.ndarray,
    gap: float,
    held: bool,
    most: int = MOST,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The points of what is between the pads there, as a look shows it, from the tool point and as
    the hand is turned, none where that shows nothing of what was `held` by then; and which of all
    points are for sure of something else. Or None where nobody knows what it is."""
    off, sure = (points - at) @ matrix(turn), np.ones(len(points), dtype=bool)
    beside = gap / 2 + OUT_M if held else PAD_M
    between = (np.abs(off) < np.array([BACK_M, gap / 2 + PAD_M, beside])).all(axis=1)
    if held and not between.any():
        return off[between], sure
    its, far = np.zeros(len(points), dtype=bool), math.inf
    if held and (both := _together(off, between)) is not None:
        its, sure = both
        far = float(np.linalg.norm(off[its], axis=1).max())
    near = points[between][np.argsort(np.linalg.norm(off[between], axis=1))[:TRIED]]
    hangs = off[its]
    if (thing := _shown(look, near)) is None:
        if far > NEAR_M:
            return None
    elif far > ROUND_M and not 0 < len(hangs) <= PARTS * len(thing):
        hangs = (thing - at) @ matrix(turn)
        if held and far > NEAR_M:
            sure = _apart(off, hangs)
    return (hangs, sure) if len(hangs) <= most else (off[between], _apart(off, hangs))


@dataclass(frozen=True)
class Measured:
    """What the hand holds, as it was measured before the hand closed on it."""

    its: placed.Held
    own: np.ndarray
    """Its points as it stood then, and more straight down from the lowest of them to its foot."""
    hidden: np.ndarray
    """And how far under the lowest of its column that was seen each of these is."""

    @classmethod
    def of(cls, memory: v._Memory) -> Measured | None:
        """None where nobody has measured it, or where that has taken more for it than what a hand
        lifts."""
        if (its := placed.held(memory)) is None:
            return None
        own = s._thinned(its.size.points)
        flat = edges.closed_on(memory) is not None  # most of its points are of its one face
        if len(own) > (STANDING if flat or its.size.high > its.size.width else MOST):
            return None
        foot, below = _down_to(own, its.size.foot + SEEN_M)
        return cls(its, np.vstack((own, foot)), np.append(np.zeros(len(own)), below))

    @property
    def hangs(self) -> np.ndarray:
        """The same from the tool point, and as the hand is turned."""
        return np.asarray((self.own - self.its.at) @ matrix(self.its.turn))

    @property
    def sizes(self) -> tuple[float, float, float]:
        return self.its.size.length, self.its.size.width, self.its.size.high

    def now(self, at: np.ndarray, turn: np.ndarray) -> np.ndarray:
        """Where it is with the hand there, if it hangs as it stood."""
        return np.asarray(at + self.hangs @ matrix(turn).T)

    def swung(self, look: Any) -> bool:
        """Whether a look with it in the hand shows that it hangs otherwise."""
        own = self.now(*_stood(look))
        cameras = (camera for camera in look.cameras.values() if v._placed(camera))
        return any(_gone(camera, own) > SWUNG for camera in cameras)

    def loads(
        self,
        memory: v._Memory,
        look: Any,
        points: np.ndarray,
        at: np.ndarray,
        turn: np.ndarray,
        gap: float,
        had: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As `_hangs` has it: what hangs from the hand, and which of all points are for sure of
        something else. And how far each of the first is under what was seen of it. A look that
        shows it in the hand seldom shows all of it, or takes what stands beside it for a part of
        it. So it says how it hangs only where that is otherwise than it stood, and by itself only
        where all of it is seen: else by the turn with which what was measured fits it."""
        from roboglot_robolab.movements import tilts  # which asks `_ground`
        from roboglot_robolab.movements.hangs import Hangs  # and this `_hangs`

        if not had:
            return self.hangs, self._beside(points), self.hidden
        if not self.swung(look):
            then = self.its.at + (points - at) @ matrix(turn) @ matrix(self.its.turn).T
            return self.hangs, self._beside(then), self.hidden
        seen = _hangs(look, points, at, turn, gap, True, STANDING)
        if seen is not None and len(seen[0]):
            now = Hangs(at + seen[0] @ matrix(turn).T, points[:0], at, turn)
            if now.whole(self.sizes):
                return *seen, np.zeros(len(seen[0]))
        if (hung := tilts.hung(memory, look)) is not None:
            own = s._thinned(hung.now(at, turn))
            return (own - at) @ matrix(turn), _apart(points, own), np.zeros(len(own))
        return self.hangs, _apart(points, self.now(at, turn)), self.hidden

    def _beside(self, points: np.ndarray) -> np.ndarray:
        """Which points are for sure of something else, with it where it stood."""
        near = np.column_stack((self.own, np.full(len(self.own), OF_IT_M)))
        return np.asarray(~(_inside(self.its.size, points) | s.near_any(points, near)))


def _gone(camera: Any, own: np.ndarray) -> float:
    """What share of these points a camera sees through, and through all that is near them, of those
    that nothing hides from it."""
    p, k = (own - camera.pose[:3, 3]) @ camera.pose[:3, :3], camera.k
    p = p[p[:, 2] > 0.02]
    high, wide = camera.depth.shape
    w, u = (p[:, i] * k[i, i] / p[:, 2] + k[i, 2] - 0.5 for i in (1, 0))
    inside = (w >= 0) & (w <= high - 1) & (u >= 0) & (u <= wide - 1)
    if not inside.any():
        return 0.0
    deep = p[inside, 2]
    off = np.linspace(-1.0, 1.0, 9)[None, :] * (OF_IT_M * k[0, 0] / deep)[:, None]
    rows = np.clip(np.rint(w[inside, None] + off), 0, high - 1).astype(int)
    columns = np.clip(np.rint(u[inside, None] + off), 0, wide - 1).astype(int)
    seen = camera.depth[rows[:, :, None], columns[:, None, :]].reshape(len(deep), -1)
    nearest = np.where(np.isfinite(seen) & (seen > 0), seen, math.inf).min(axis=1)
    shown = nearest > deep - GONE_M
    if int(shown.sum()) < SHOWN:
        return 0.0
    return float((nearest > deep + GONE_M).sum() / shown.sum())


def _down_to(own: np.ndarray, foot: float) -> tuple[np.ndarray, np.ndarray]:
    """Points straight down from the lowest of these to so high, and how far under the lowest of its
    column each is."""
    columns, ends = _columns(own)
    out, below = [own[:0]], [np.empty(0)]
    for column, end in zip(columns, ends, strict=True):
        if end < float(own[:, 2].min()) + FOOT_M and end > foot:
            down = np.append(np.arange(end - s.CELL_M, foot, -s.CELL_M), foot)
            out.append(np.column_stack((np.tile(column, (len(down), 1)), down)))
            below.append(end - down)
    return np.vstack(out), np.concatenate(below)


def _columns(own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where some points are from above, cell by cell, and how high the lowest of each is."""
    cells, of = np.unique(np.rint(own[:, :2] / s.CELL_M).astype(int), axis=0, return_inverse=True)
    ends = np.full(len(cells), math.inf)
    np.minimum.at(ends, of.reshape(-1), own[:, 2])
    return cells * s.CELL_M, ends


def _with(points: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Which points hang together with these ones of a thing, over what it stands on: they may be of
    it too. In a picture its head may be no part of its handle."""
    over, middle = points[:, 2] > own[:, 2].min() + MEETS_M, own.mean(axis=0)
    its = np.zeros(len(points), dtype=bool)
    near = s.near_any(points[over], np.column_stack((own, np.full(len(own), s.CELL_M))))
    if (both := _together(points[over] - middle, near, 0)) is not None:
        its[over] = both[0]
        return its
    return ~_apart(points, own) & over


def _apart(points: np.ndarray, some: np.ndarray) -> np.ndarray:
    """Which points are so far from all of these that they are surely of something else."""
    return ~s.near_any(points, np.column_stack((some, np.full(len(some), ROUND_M))))


def _shown(look: Any, some: np.ndarray) -> np.ndarray | None:
    """The points of the thing that a camera shows at the first of these places where one does."""
    from roboglot_robolab.movements.measure import Thing, _pixels, grow  # which asks `whole_hand`

    cameras = {name: one for name, one in look.cameras.items() if v._placed(one)}
    for point, (name, camera) in product(some, cameras.items()):
        column, row, deep = (float(one) for one in _pixels(camera, point))
        high, wide = camera.depth.shape
        if not (deep > 0 and 0 <= column <= wide - 1 and 0 <= row <= high - 1):
            continue
        if abs(float(camera.depth[round(row), round(column)]) - deep) > MEETS_M:
            continue
        thing = grow(cameras, name, round(column), round(row), Own.of(look))
        if isinstance(thing, Thing) and len(thing.points):
            return s._thinned(thing.points)
    return None


def _together(
    points: np.ndarray, some: np.ndarray, hidden: int = HIDDEN
) -> tuple[np.ndarray, np.ndarray] | None:
    """Which points hang together with some of them, from one cell to the next, and which are for
    sure of something else, or None where the first go on for farther from the middle than a thing
    does. The fingers hide some of it, so many cells wide, so what is near and hangs together with
    nothing that goes on like that is of it too, if it is no larger. If it is, nobody knows."""
    cells = [tuple(cell) for cell in np.rint(points / s.CELL_M).astype(int).tolist()]
    far = {cell for cell, off in zip(cells, points, strict=True) if off @ off > LONG_M**2}
    left = set(cells)

    def piece(todo: list[tuple[int, ...]]) -> set[tuple[int, ...]]:
        got, goes_on = set(), False
        while todo:
            cell = todo.pop()
            if cell in left:
                left.remove(cell)
                got.add(cell)
                goes_on |= cell in far
                if cell not in far:
                    todo += _beside(cell, 1)
        return set() if goes_on else got

    found = new = piece([cells[i] for i in np.flatnonzero(some)])
    if not found:
        return None
    unsure = set[tuple[int, ...]]()
    while new:
        near, new = {one for cell in new for one in _beside(cell, hidden)} & left, set()
        for one in map(piece, ([cell] for cell in near)):
            if len(one) <= len(found):
                new |= one
            else:
                unsure |= one
        found = found | new
    its = np.array([cell in found for cell in cells])
    return its, ~its & np.array([cell not in unsure for cell in cells])


def _beside(cell: tuple[int, ...], many: int) -> list[tuple[int, ...]]:
    """The cells up to so many beside one."""
    return list(product(*(range(n - many, n + many + 1) for n in cell)))


def _stands(over: Over, grip: Grip) -> Meets | str | None:
    """What the hand meets there, or the arm behind it, or why the arm cannot hold it so."""
    low, grips = float(grip.at[2]), [grip]
    if abs(grip.angles[1] - 90) < DOWN_DEG:
        high = max(low + SHORT_M, grip.top - UNDER_M)
        for z in np.arange(low + SHORT_M, high + 0.001, SHORT_M):
            grips.append(replace(grip, at=np.array([*grip.at[:2], z])))
    first, *more = [
        met or over.arm_meets(one) for met, one in zip(over.meets(grips), grips, strict=True)
    ]
    return None if None in more else first


def _lists(thing: Any) -> list[list[Any]]:
    """The grips from above that `measure` found on a thing, the one that leans along its rim,
    and those of a part of it."""
    return [thing.grips, thing.along, thing.part.holds if thing.part is not None else []]


def _grips(thing: Any) -> Iterator[tuple[list[Any], int, Grip]]:
    """Every grip of a thing for which the fingers have room, or nobody sees that they have not,
    with the list that it is in and its place there."""
    for grips in _lists(thing):
        for i, one in enumerate(grips):
            if hasattr(one, "angles") and one.grip.free < 2:
                top = thing.top if grips is thing.along else thing.part.top
                yield grips, i, Grip(np.asarray(one.at), one.angles, top)
            elif not hasattr(one, "angles") and one.free < 2:
                yield grips, i, _down(one, thing.top)


def _down(grip: Any, top: float) -> Grip:
    """`measure`'s own grip from above."""
    return Grip(np.array([*grip.at, grip.z]), (math.degrees(grip.yaw), 90.0, 0.0), top)


def _turned(grip: Any, by: Grip) -> Any:
    """`measure`'s own grip or hold with the hand turned as `by` says, half round."""
    if hasattr(grip, "angles"):  # what is to its left and right goes by its yaw
        sides = grip.sides[::-1] if by.angles[1] == 90 else grip.sides
        return replace(grip, angles=by.angles, sides=sides)
    left, right, also = grip.right, grip.left, grip.also[::-1]
    return replace(grip, yaw=math.radians(by.angles[0]), left=left, right=right, also=also)


def _leant(over: Over, its: Any, by: Grip) -> Any:
    """`measure`'s own grip from above with the hand leaned over it like that, all of which has room
    there by the looks: only for which of its fingers no camera sees that is still to be told."""
    from roboglot_robolab.movements.measure import Beside, Hold

    left, right = (None if over.sees(by, side) else Beside(0.0, None) for side in ("left", "right"))
    begins = by.at - BACK_M * matrix(v.rotation_of(*by.angles))[:, 0]
    its = replace(its, left=left, right=right, stuck="")
    return Hold(its, by.at, by.angles, ("to the left of", "to the right of"), begins)


def _named(grip: Grip) -> str:
    yaw, pitch, roll = (round(a) + 0 for a in grip.angles)
    return f"at {f'pitch {pitch}, ' * (pitch != 90)}yaw {yaw}{f', roll {roll}' * bool(roll)}"


def _words(grip: Grip, meets: Meets) -> str:
    """What stands there, as seen from between the fingers."""
    yaw, off = math.radians(grip.angles[0]), meets.at[:2] - grip.at[:2]
    ahead = float(off @ [math.cos(yaw), math.sin(yaw)])
    left = float(off @ [-math.sin(yaw), math.cos(yaw)])
    what = "the arm behind the hand" if meets.part == "arm" else f"the {meets.part}"
    side = ("to its left", "to its right") if abs(left) >= abs(ahead) else ("ahead", "behind it")
    by = left if abs(left) >= abs(ahead) else ahead
    here = "right over it" if meets.at[2] > grip.at[2] + v.TIP_M else "right there"
    where = f"{100 * abs(by):.0f} cm {side[by < 0]}" if abs(by) >= 0.02 else here
    x, y = (round(float(a), 3) + 0.0 for a in meets.at[:2])
    return f"{what} would stand in what is {where}, at ({x:.3f}, {y:.3f}), up to z {meets.top:.3f}"
