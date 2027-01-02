"""Tip something over that cannot be gripped where it balances, or up on its side.

What stands tall is held from above only near its top, since the palm is on it before the pads are
at its middle. There something heavy slides out of them, whether the hand leans or not. Once it lies
on its side the same hand closes on it right where it balances. And what lies flat is often too wide
for the hand, and on its narrow side it is not.

That takes no grip, only a push at one side: the thing turns about the lower edge of its other side,
and once its middle is over that it goes on by itself. In our practice flights the pilots had the
idea at once, and what they lacked were the numbers. With the hand shut, square to the long side, at
its middle, and that edge named to 2 cm, 6 of 6 went over, and with one of these wrong 0 of 9. The
looks know them (`ahead.py`). So they are asked before anything moves, a call that is off is not
begun, and its answer has the one that is right. The same goes for a thing that has no room to fall.
With a `yaw` the hand comes from wherever it is: straight up, across, and down behind the thing.

What lies flat is carried up by nothing but what rubs at its side. By the forces in our practice
engine that goes well in a narrow band: with too little push the fingertips slip up along its side,
and with too much it slides. Both hang on its weight and on what it lies on, which no picture shows.
So the hand first pushes level, harder and harder, until the thing slides, and goes round with a
share of that. On ground that rubs with 1.25 there 16 of 16 boxes came up so, of 0.15 to 2 kg, 9 to
15 cm wide and 3.5 to 6 high, where before a press had to be named that fits the weight. On ground
that rubs with 1.0 it was 8 of 8, and with 0.75 3 of 4: more of them slide away there.

RoboLab's own arm has little hold to the side in the middle of the table, and pushes in blows there.
Of 16 boxes put down at random 5 did not come up, all where it is so. Now the elbow goes out to one
side on the way behind the thing (`elbow.py`), and the same 16 came up, and 16 others.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from pydantic import Field

from roboglot.verbs.registry import VerbContext
from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix, pad_forward
from roboglot_robolab.movements import anew
from roboglot_robolab.movements.ahead import EMPTY_M, LINE_M, Ahead, Strip, empty, looks_now
from roboglot_robolab.movements.body import (
    FINGER_M,
    THERE,
    Begin,
    Body,
    Lay,
    Place,
    Short,
    Way,
    Where,
    call,
    movement,
    straight,
    touch,
)
from roboglot_robolab.movements.elbow import Folded, out
from roboglot_robolab.movements.held import pixel
from roboglot_robolab.movements.measure import _along, _box
from roboglot_robolab.movements.over import ARM_IN_M, arm_in, in_the_way
from roboglot_robolab.movements.push import far_side

if TYPE_CHECKING:
    from roboglot_robolab.movements.measure import Thing

FEELS_M_S, FEELS_N = 0.05, 2.0
"""How it comes up to the side. What stands is moved by little more than that, high up."""
THIN_M = FINGER_M + 0.005
"""An edge so near behind the tool point at the touch is on the side that was touched, and not on
the other one: the shut hand reaches a finger's thickness ahead of its tool point. What stands as
high as the palm meets that first, 3 to 4 cm ahead. So the answer says how far it was, for a pilot
who knows how wide the thing is."""
LIGHT_M, LEVEL_M = 0.01, 0.015
"""What gives way by so much before it is felt is light, and it goes round it all the same. That
counts from where the looks show its side, so near to the height of the fingertips."""
STANDS, ENDS = 0.9, 0.7
"""How far on, in shares of its height, what stands behind that edge is in its way, and the end of
its ground. What stands farther on it slides down, and it comes to lie flat all the same. And where
the ground goes on for so much, it stays on that: in a small program of our own a box of 1 kg went
over the end up to 0.65 of its height and stayed from 0.7 on."""
LEANS = math.tan(math.radians(15))
"""What would hold it up by no more than this, over its way there, does no harm where it falls."""
HIDDEN = 0.5
"""From this share on that no look shows of the place where it falls, that is worth a word."""
LOOK = " Look what became of it."

BACK_M, LOOKS_M, NEXT_M = 0.35, 0.03, 0.06
"""How far back from the named edge the thing is looked for, and how high over the ground first. An
edge at the near side of one thing, and no farther than the last behind another, is that one's."""
LOWER_M, ASIDE_M = 0.05, 0.03
"""Where nothing is found so, it is looked for on ground so much lower, for an edge that was named
at the top of the thing, and so far beside that line. Something long lay so low on it, for all but
its one end, that a call was refused which the answer before it had named."""
EDGE_M, SQUARE_DEG, ASIDE = 0.02, 8.0, 0.25
"""How far from its far lower edge a named one may be, how far off square to its side the way, and
how far beside the middle of that the hand may push, in shares of its length. In a small program of
our own a box still came up with the edge named 1 to 3 cm too far, by how hard it was pressed, the
way 5 to 15 degrees off, and 4 cm beside its middle, and not with more of any."""
ROUND = 0.08
"""What changes its width by less than this all round has no side to be square to (`_box`)."""
UNDER, UNDER_M, OVER_M = 1 / 3, (0.015, 0.04), 0.008
"""How far under its top the fingertips push, as a share of its height, with the least and the most,
and how high they stay at the least over what it stands on."""
FLAT, LONG = 0.18, 1.2
"""What lies does not come up where they push no higher than this share of its width: they slip up
along it, or it slides. A box 2.5 cm high and 13 cm wide came up 0 of 5 times in our practice
engine. What is so much longer one way than the other goes with less over its long side."""
SLIPS_UP = math.tan(math.radians(15))
"""Of a thing that lies and whose near side leans in by more than this no call is named: the
fingertips would slip up along it. Nothing of that kind was tried in our practice engine. What
stands goes over by the push alone, wherever that meets it so high up."""
WALL_M = 0.025
"""What is no thicker than this may be a wall of something larger."""
PASSES_M = 0.005
"""Fingertips no lower than this under its top pass over it: 6 to 9 mm were enough in our practice
flights."""
BEHIND_M, CLEAR_M, NEAR_M = 0.03, 0.03, 0.12
"""How far behind its near side the shut fingers come down, and by how much they pass over all that
the looks show so near to the way there."""
DOWN_M_S, SLANTS_M = 0.25, 0.012
"""How fast it comes down there. And so far aslant that way is held against the looks, from one side
and the other: of what is right under a hand that goes straight down `in_the_way` says nothing."""

RISES_N_S, SLIDES_M, BEGINS, MOST_FEELS_N = 12.0, 0.0025, 0.2, 25.0
"""How fast the level push grows, by how much the thing has to give way to have slid or leaned, by
what share of that it begins to, and the push from which on it goes round all the same."""
SHARE, LEAST_N, HARDER = 0.6, 0.5, 1.25
"""It goes round with this share of what made the thing slide as its level push, and presses towards
the edge with no less than the second, and no more than so many times that share. By the forces in
our practice engine what is a quarter to a third as high at the fingertips as it is wide does not
slide up to 0.65 of that push, on any ground, and does not slip off them from 0.35 to 0.45 of it
on, on ground that rubs with 1.0 and more."""
RUBS = 1.5
"""And no less than so many times what drags on them: they rub with 0.8 there."""
RESTS_STEPS = 2
"""For so many steps it presses with that share and stays low, before it goes up. The push falls to
that from all that made the thing slide, and goes under it as it falls: a hand that went up in the
same step pulled with 3 N where 1 N pressed, and slipped."""
SLOW_M_S, FAST_M_S, SLOW_DEG, FAST_DEG = 0.03, 0.12, 6.0, 20.0
"""It begins slowly, where the thing weighs most and slips off soonest, and speeds up from the first
of these angles to the second."""
UNFELT, NUMB_M_S = 0.1, 0.05
"""And no faster than the second where the arm has little hold to that side. From the first share of
a push on that the hand does not feel (`Body.unfelt`) its readings do not say that nothing leans on
it."""
LIGHT_M_S = 0.02
"""And by so much for each newton of that press at the most: what the arm trails by at full speed
reads as 1 to 2 N, and so much presses it off what is light."""
OUTRUNS_M = 0.002
"""A side that is flat is farther from the far edge the higher up on it. So a hand that is farther
from that by this than where it began goes ahead of the thing, up along its side: it goes slower
from there on, and waits at twice as much."""
AHEAD_RAD, SMOOTHS = 0.35, 0.35
"""How far ahead of itself the hand is sent at the most, and how much of a new reading counts for
what the thing drags with."""
PAST_DEG, ON_M = 12.0, 0.03
"""It ends so far past where the thing falls by itself, since that trails the hand by up to 7. Where
no look shows that, so far past the edge: over the edge it goes on level."""
EASES, EASES_N, TRAILS_DEG = 0.15, 0.3, 7.0
"""Where the thing falls by itself, and over the edge, the hand presses with no more than this
share, and no less than the second. With all of it, what weighs little was drawn on over its other
side. But the thing trails the hand by up to the third: one was let go so at 67 of 69 degrees, and
fell back. So the press goes down to that over so many degrees more."""
STANDS_M = 0.015
"""What stands on its side then goes as high as it was wide, give or take this."""
DRAGS_N, TELLS_N, LEFT_STEPS = 0.8, 3.0, 5
"""What leans on the fingertips drags on them by the first. In free air they read up to 0.6. After
so many steps without it a thing has left them that had dragged with the second before, by the
middle one of as many readings, since one jolt is no weight. Of what drags with less nobody can
tell: it goes all the way round with that."""
STALLS_DEG, STALLS_STEPS = 1.0, 15
"""It gives up where it has come no farther round by the first in so many steps, a second. In our
practice engine it had waited for a light box for 7 s so, and nothing came of that."""
SLIPS_M = 0.008
"""Where they were no higher than this under its top by then they did not slip off over that: the
thing went ahead of them."""
MOST_N, HARD_STEPS = 60.0, 3
"""It gives up where it felt more for so many steps."""
FIRM_KG = 2
"""What did not give at the push that it goes round with all the same weighs more, on ground that
rubs with 1.25."""
SLID_M = 0.03
"""What has slid so far does not lift any more."""
HALF = 0.5
"""What stopped leaning on them before so much of the way to where it falls by itself stood back."""
UP_M = 0.10
"""How far the hand goes up at the end, so that it stands in nobody's way, nor in the next look's.
In our practice flights it often stayed, and came down on the thing with the next move."""
WIDE_M = 0.078
"""What is wider does not go between the pads (`measure`)."""
SAME_M = 0.01
"""What is as high here as `measure` found it, give or take this, is that thing."""


class Params(v._Params):
    x: float
    y: float
    z: float
    yaw: float | None = Field(None, ge=-360.0, le=360.0)
    anyway: bool = False


CARD = (
    "Tip over what stands, or up on its narrow side what lies too wide for the hand. x, y, z: the "
    "lower edge of its far side, at the middle, to 2 cm. yaw: the way it goes over, square to its "
    "long side: from wherever it is the shut hand comes down behind the thing, finds out how hard "
    "to push, and goes up after it until it tips. Without yaw: level from where it is. If the "
    "looks speak against it, it stays and names the right call, unless anyway."
)


@dataclass(frozen=True)
class _Side:
    """A thing as the looks show it, tipped one level way that is square to its side."""

    ahead: Ahead
    way: np.ndarray
    foot: np.ndarray
    """The middle of its far lower edge."""
    wide: float
    """How far it goes along that way, metres."""
    long: float
    """And across it."""

    @classmethod
    def of(cls, ahead: Ahead, way: np.ndarray) -> _Side:
        """By that of its square ways that is nearest to this one."""
        yaw, uneven = _box(ahead.own)
        if uneven > ROUND:
            quarter = math.pi / 2
            way = _level(yaw + quarter * round((math.atan2(way[1], way[0]) - yaw) / quarter))
        (near, far), (right, left) = (_along(ahead.own, w[:2]) for w in (way, _left(way)))
        foot = far * way + (right + left) / 2 * _left(way)
        # and as high as it goes there, and not what stands behind it on that line or against it
        points, top = ahead.space.points, float(ahead.own[:, 2].max())
        on, aside = points[:, :2] @ way[:2], points[:, :2] @ _left(way)[:2]
        its = _within(on, near, far) & _within(aside, right, left)
        high = min(ahead.high, float(points[its, 2].max(initial=top)) - ahead.ground)
        its_own = replace(ahead, high=high)
        return cls(its_own, way, np.array([*foot[:2], ahead.ground]), far - near, left - right)

    @property
    def near(self) -> np.ndarray:
        return self.foot - self.wide * self.way

    @property
    def top(self) -> float:
        return self.ahead.ground + self.ahead.high

    @property
    def tips(self) -> float:
        """How high the fingertips push."""
        under = float(np.clip(UNDER * self.ahead.high, *UNDER_M))
        return max(self.ahead.ground + OVER_M, self.top - under)

    @property
    def falls(self) -> float:
        """From how far round on it falls by itself, degrees."""
        return math.degrees(math.atan2(self.wide, self.ahead.high))

    @property
    def flat(self) -> bool:
        """Whether it lies, and too flat to come up."""
        low = self.tips - self.ahead.ground < FLAT * self.wide
        return low and self.ahead.high < self.wide

    @property
    def leans_in(self) -> bool:
        """Whether its near side leans in up to there by so much that they would slip up along."""
        up = self.tips - self.ahead.ground
        return self.meets(self.tips) - float(self.near @ self.way) > LEVEL_M + SLIPS_UP * up

    @property
    def over_short(self) -> bool:
        """Whether it lies and goes over its short side."""
        return self.ahead.high < self.wide and self.wide > LONG * self.long

    def stands_at(self, edge: np.ndarray) -> np.ndarray:
        """Where its middle is once it stands on its side behind that edge."""
        return edge + self.ahead.high / 2 * self.way + self.wide / 2 * v._Z

    def before(self, edge: np.ndarray, way: np.ndarray) -> np.ndarray:
        """Where on the line to that edge its near side is."""
        return edge - float((edge - self.near) @ self.way) / float(way @ self.way) * way

    def meets(self, z: float) -> float:
        """How far along the way its near side is at that height, by what is seen of it there."""
        own = self.ahead.own
        level = own[np.abs(own[:, 2] - z) < LEVEL_M]
        return _along(level if len(level) else own, self.way[:2])[0]

    def strip(self) -> Strip:
        """The place where it falls."""
        return self.ahead.strip(self.foot, self.way, self.ahead.high, LEANS)

    @property
    def params(self) -> dict[str, float]:
        """What the call that tips it so names."""
        x, y, z = (round(float(a), 3) + 0.0 for a in self.foot)
        return {"x": x, "y": y, "z": z, "yaw": round(math.degrees(math.atan2(*self.way[1::-1])))}

    def call(self) -> str:
        """The call that tips it so."""
        return call("tip_over", **self.params)


@dataclass(frozen=True)
class _Plan:
    """What is known of a call before anything moves."""

    edge: np.ndarray
    way: np.ndarray
    side: _Side | None
    comes: list[Way]
    """The ways by which the hand gets behind the thing, where it is to come by itself."""
    told: str
    """With what to end the answer."""


async def run(body: Body, p: Params) -> str:
    if body.arm.holds:
        raise Short("Not moved: the hand holds something. Put that down first.")
    memory = v._memory(body.ctx)
    if p.yaw is not None and (memory.touched or memory.shown is None):
        await anew.look(body)  # which costs the arm no time, and shows how it stands by now
    # in a thread, so that a heartbeat need not wait for the sums
    plan = await asyncio.to_thread(_planned, body, p)
    way, side = plan.way, plan.side
    if plan.comes:
        await _goes(body, plan.comes, 0)
    if not body.arm.closed:
        await body.close()
        if body.arm.holds:
            raise Short(f"Not moved on: the hand closed on something, {body.arm.gap_mm:.0f} mm.")
        body.arm = await v._read(body.ctx)  # so that what comes after knows it shut on nothing too
    body.bare = True
    if plan.comes and side is not None:
        folded = await asyncio.to_thread(_folded, body, plan.comes, side)
        await _goes(body, plan.comes, 1, folded)
        await _goes(body, plan.comes, 2, folded)
    start, turn, _ = body.arm.leaves()
    front, feels = _corner(turn, way), touch(way, FEELS_N)
    its = math.inf if side is None else side.meets(float(start[2]) - v.TIP_M)

    def gives(body: Body) -> float:
        """How far the fingers are past where the looks show its side."""
        return -math.inf if side is None else float((body.arm.at + front) @ side.way) - its

    end = await body.seek(
        np.array([*plan.edge[:2], start[2]]),
        speed=FEELS_M_S,
        by=lambda body: feels(body) or gives(body) > LIGHT_M,
    )
    at = body.arm.at
    if end == THERE:
        went = 100 * float(np.linalg.norm(at - start))
        raise Short(
            f"Felt no push of {FEELS_N:g} N on {went:.0f} cm, up to over that edge. Look: what is "
            "light may lie there all the same, or that is its near edge."
        )
    wide = float((plan.edge - at) @ way)
    touched = f"touched at {v._numbers(at)}, {100 * wide:.0f} cm before that edge"
    body.done.append(touched)
    if wide < THIN_M:
        raise Short("Not gone round: that is its near edge. Name the one on its other side.")
    slid = float(np.clip(gives(body), 0.0, 1.5 * LIGHT_M))
    round_it = _Round(body, plan.edge + slid * way, way, side)
    try:
        await body.led(round_it)
    except v._No as no:
        round_it.ends = f"from {round_it.got:.0f} degrees on the arm goes no further: {no.wrong}"
    stands = await _stands(body, round_it, side)
    went, said = _said(plan, round_it, stands, f"{body.took:.1f} s")
    with suppress(v._No):  # then it stays
        await body.line(body.arm.at + UP_M * v._Z, speed=v.SPEED_M_S)
    if not went:
        raise Short(said)
    return f"{v._capital(touched)}, {said}"


async def _stands(body: Body, way: _Round, side: _Side | None) -> bool | None:
    """Whether what lay flat stands on its side now, by feeling for it from above its middle. None
    for what was to fall over, since that lies far below then."""
    if side is None or side.ahead.high > side.wide or way.ends or way.stood_back:
        return None
    top = side.stands_at(way.circle.middle) + side.wide / 2 * v._Z
    over = top + STANDS_M * v._Z - way.corner
    try:
        if await body.line(over, speed=v.SPEED_M_S, until=touch(-v._Z)) == THERE:
            down = over - 2 * STANDS_M * v._Z
            return await body.seek(down, speed=FEELS_M_S, by=touch(-v._Z, FEELS_N)) != THERE
    except v._No:
        pass
    return None


def _folded(body: Body, ways: list[Way], side: _Side) -> Folded | None:
    """How the arm gets its elbow out to one side on its way behind the thing, where it would have
    little hold to the side as it goes round with that, and where by the looks it has the room."""
    points = side.ahead.space.points
    return out(body, ways[1:3], ways[3:], lambda q: arm_in(points, q)[0] > ARM_IN_M)


async def _goes(body: Body, ways: list[Way], i: int, folded: Folded | None = None) -> None:
    """One of the ways up, across and down behind the thing. The last stops at what it touches."""
    lay, speed = ways[i]
    on, fold = ways[i + 1 :], None
    if folded is not None:
        on, fold = [], folded.ends[i - 1]
        speed /= folded.times if i == 1 else 1.0
    at, turn = lay(body.arm.leaves())[0](1.0)
    if i == 0:  # straight up, with the fingers as they are: they are not shut yet
        at = np.array([*body.arm.leaves()[0][:2], at[2]])
    way = at - body.arm.leaves()[0]
    if float(np.linalg.norm(way)) <= v.ARRIVED_M and i < 2:
        return
    stops = touch(way) if i == 2 else None
    end = await body.line(at, turn, speed=speed, until=stops, on=on, fold=fold)
    if end != THERE:
        met = f"on its way {('up', 'across', 'down behind it')[i]} the hand met something"
        raise Short(f"Not tipped: {met} at {v._numbers(body.arm.at)}. Look what stands there.")


def _planned(body: Body, p: Params) -> _Plan:
    """What the looks say of a call. Raises `Short` where they speak against it, with the one call
    that is right by them, if there is one."""
    start, edge = body.arm.leaves()[0], np.array([p.x, p.y, p.z])
    if p.yaw is None:
        way = (edge - start) * [1.0, 1.0, 0.0]
        far = float(np.linalg.norm(way))
        if far < v.ARRIVED_M:
            raise Short(
                "Not moved: the hand is over that edge. Begin beside the thing's near side."
            )
        way /= far
    else:
        way = _level(math.radians(p.yaw))
    thing = _meant(body, edge, way)
    if thing is None and p.yaw is None:
        return _Plan(edge, way, None, [], f" No look had shown where it falls.{LOOK}")
    if thing is None:
        its = (one for one in Ahead.found(body) if one.on_way(edge, -way, BACK_M))
        if (thing := next(its, None)) is None:
            raise Short(f"Not moved: {_nothing(body, edge, way)}")
    side = _Side.of(thing, way)
    off, (room, told) = _off(side, edge, way), _falls(side)
    comes, stuck = _comes(body, side, edge, way) if p.yaw is not None else ([], "")
    if p.yaw is None and not off:
        off = _begins_off(side, body)
    why = ", and ".join(one for one in (off, room) if one) or stuck
    if p.anyway:
        body.shown = why
        return _Plan(edge, way, side, comes, told or LOOK)
    if not why:
        return _Plan(edge, way, side, comes, told)
    # what lies flat slides on before the hand until it falls off what it lies on
    anyway = "" if side.flat else " With anyway true it goes as you named it."
    raise Short(f"Not moved: {why}. {_instead(body, side)}{anyway}")


def _nothing(body: Body, edge: np.ndarray, way: np.ndarray) -> str:
    """What to say where no thing is known that stands before an edge, and the call that goes on
    from there. In 67 of our practice flights 11 such calls were refused, all with the advice to
    look first and none with a call: for a place that no look showed, for one where nothing stood,
    and for one that the answer before it had named itself."""
    shown, near = v._memory(body.ctx).shown, edge + LOOKS_M * v._Z
    wall = Ahead.of(body, near, -way, BACK_M, float(edge[2]))
    if wall is not None and shown is not None:
        cameras = {name: one for name, one in shown.cameras.items() if v._placed(one)}
        off = np.linalg.norm(wall.own - wall.own.mean(axis=0), axis=1)
        if (its := pixel(cameras, wall.own[np.argsort(off)])) is not None:
            measures = call("measure", camera=its[0], u=its[1], v=its[2])
            return (
                "by the looks so far only a wall stands before that edge, as of something open. "
                f"`measure` finds all of it, and then the same call goes by that: {measures}."
            )
    if not empty(body, edge, -way):
        return (
            "no look so far shows what stands before that edge. Look there first: "
            f"{anew.looks_at(body, edge)}. Or bring the shut hand beside it and leave yaw out."
        )
    said = f"by the looks so far nothing stands in the {100 * EMPTY_M:.0f} cm before that edge"
    behind = next((one for one in Ahead.found(body) if one.on_way(edge, way, EMPTY_M)), None)
    behind = behind or Ahead.of(body, near, way, EMPTY_M, float(edge[2]))
    for thing, words in (
        (behind, "What stands behind it goes over its own far edge by"),
        (next(Ahead.found(body), None), "What was measured last goes over by"),
    ):
        if thing is None:
            continue
        side = _Side.of(thing, way)
        if _stays(body, side, side.foot, side.way) is None:
            return f"{said}. {words} {side.call()}."
    return f"{said}. `measure` what is to go over, and name its far lower edge by what that says."


def _instead(body: Body, side: _Side) -> str:
    """The call that is right by the looks, in the words of an answer: the same way, or else the
    other way round, or over its long side."""
    left = _left(side.way)
    ways = [
        ("By the looks this is right", side.way),
        ("The other way round it goes", -side.way),
        *(("Over its long side it goes", way) for way in (left, -left) if side.over_short),
    ]
    for words, way in ways:
        one = _Side.of(side.ahead, way)
        if one.flat or _falls(one)[0] or _comes(body, one, one.foot, one.way)[1]:
            continue
        unseen = ", though most of the place where it falls no look shows"
        return f"{words}{unseen if one.strip().unseen > HIDDEN else ''}: {one.call()}."
    return f"By the looks it goes over no other side either.{' `push` moves it along.' * side.flat}"


async def brings_up(ctx: VerbContext, thing: Thing) -> tuple[str, str]:
    """For `measure`: the call that brings a closed thing that lies up on a narrow side, so that its
    height goes between the pads then, or what to say where none does. Nothing moves for it."""
    arm = v.Arm.of(await ctx.transport.get_state(), v._memory(ctx).bare)
    if arm is None:
        return "", "."
    return await asyncio.to_thread(_brings_up, Body(ctx, arm, arm, False), thing)


def _brings_up(body: Body, thing: Thing) -> tuple[str, str]:
    side, whys = _goes_over(body, thing, short=False)
    if side is not None:
        return side.call(), ""
    if not (why := next((why for why in whys if why), "")):
        return "", ": on its side the pads would close on that, and `tip_over` is for that."
    if why == FLAT_IT_IS:
        return "", f", {why} to be tipped up on its side. `push` moves it along."
    would = f": on its side the pads would close on that, but {why}."
    return "", f"{would} `push` can bring it to a freer place."


def lays_down(body: Body, thing: Thing) -> tuple[dict[str, float] | None, str]:
    """For `take`: with what `tip_over` lays down what stands too tall for the hand, on its narrow
    side, so that the pads get at the place where it balances. Or why that does not go by the looks,
    as far as they tell."""
    side, whys = _goes_over(body, thing, short=True)
    if side is not None:
        return side.params, ""
    return None, next((why for why in whys if why), "")


def _goes_over(body: Body, thing: Thing, *, short: bool) -> tuple[_Side | None, list[str]]:
    """A thing as it goes over one of its sides, or why it does not, side by side: over a long one
    first, or over a `short` one alone where it has such. Then away from the robot, then from where
    the hand is."""
    ground = thing.low if thing.stands is None else thing.stands
    yaw, high, at = _level(thing.yaw), thing.top - ground, body.arm.leaves()[0][:2]
    wide_ways = [(way, thing.width) for way in (_left(yaw), -_left(yaw))]
    long_ways = [(way, thing.length) for way in (yaw, -yaw)]
    uneven = thing.length > LONG * thing.width
    ways = long_ways if short and uneven else [*wide_ways, *long_ways]

    def last(its: tuple[np.ndarray, float]) -> tuple[bool, float, float]:
        way, wide = its
        over_short = wide > LONG * min(thing.length, thing.width)
        away = float(way[:2] @ thing.middle / max(float(np.linalg.norm(thing.middle)), 1e-9))
        return over_short, -round(away, 1), float(way[:2] @ (at - thing.middle))

    side, whys = None, list[str]()
    for way, wide in sorted(ways, key=last):
        edge = np.array([*(thing.middle + wide / 2 * way[:2]), ground])
        # what one look rules out needs no other, and what goes is looked at along its own line,
        # as `tip_over` does it then
        why = _stays(body, _Side.of(side.ahead, way), edge, way) if side is not None else None
        if why is None:
            its = _meant(body, edge, way)
            side = None if its is None else _Side.of(its, way)
            if side is None or abs(side.ahead.high - high) > SAME_M:
                side = None  # with that look something else is taken for it
                continue
            if (why := _stays(body, side, edge, way)) is None:
                return side, whys
        whys.append(why)
    return None, whys


FLAT_IT_IS = "too flat"


def _stays(body: Body, side: _Side, edge: np.ndarray, way: np.ndarray) -> str | None:
    """Why no call is named that tips a thing so, or "" where there is nothing to tell of it. None
    where it goes."""
    if side.flat:
        return FLAT_IT_IS
    if _off(side, edge, way) or (side.leans_in and side.ahead.high < side.wide):
        return ""
    if met := _in_the_way(side.strip(), side.ahead.high):
        to = round(math.degrees(math.atan2(way[1], way[0])))
        return f"it has no room here to go over, towards yaw {to} {met}"
    return _comes(body, side, side.foot, side.way)[1] or None


def _meant(body: Body, edge: np.ndarray, way: np.ndarray) -> Ahead | None:
    """The thing over whose far edge a call goes: the first one back from there. A pilot may name
    that edge some centimetres too far on, where the next thing begins. None for something open too,
    since a look shows no more of that as one than a wall of it."""

    now = looks_now(body)

    def back(at: np.ndarray) -> Ahead | None:
        for lower, aside in product((0.0, LOWER_M), (LINE_M, ASIDE_M)):
            start, low = at + (LOOKS_M - lower) * v._Z, float(edge[2]) - lower
            if (its := Ahead.of(body, start, -way, BACK_M, low, aside, now)) is not None:
                return its
        return None

    if (thing := back(edge)) is None:
        return None
    near, foot = thing.near(edge, way), thing.near(edge, -way)
    if float((foot - near) @ way) < WALL_M:
        whole = float((far_side(thing, near, foot, way) - near) @ way)
        ahead = float((far_side(thing, foot, near, -way) - foot) @ -way)
        if max(whole, ahead) > 2 * WALL_M:
            return None
    if float((edge - near) @ way) < float((foot - edge) @ way):
        other = back(np.array([*(near - 2 * LIGHT_M * way)[:2], edge[2]]))
        if other is not None and abs(float((edge - other.near(edge, -way)) @ way)) < NEXT_M:
            return other
    return thing


def _off(side: _Side, edge: np.ndarray, way: np.ndarray) -> str:
    """What of a call does not fit the thing as the looks show it, or nothing."""
    if side.flat:
        flat = f"{1000 * side.ahead.high:.0f} mm high and {1000 * side.wide:.0f} wide that way"
        return f"it lies too flat to come up, {flat}"
    beyond = float((edge - side.foot) @ side.way)
    if abs(beyond) > EDGE_M:
        there = "beyond" if beyond > 0 else "before"
        return f"that point is {abs(100 * beyond):.1f} cm {there} its far lower edge"
    if (over := float(edge[2] - side.ahead.ground)) > EDGE_M:
        return f"that point is {100 * over:.1f} cm over what it stands on"
    turned = math.degrees(math.acos(min(1.0, float(way @ side.way))))
    if turned > SQUARE_DEG:
        return f"that way is {turned:.0f} degrees off square to its side"
    aside = abs(float((side.before(edge, way) - side.near) @ _left(side.way)))
    if aside > ASIDE * side.long:
        return f"that way goes {100 * aside:.0f} cm beside the middle of its side"
    return ""


def _begins_off(side: _Side, body: Body) -> str:
    """The same of where the hand begins, if it does not come by itself."""
    at, turn, _ = body.arm.leaves()
    tips = at + _corner(turn, side.way)
    if float((tips - side.near) @ side.way) > EDGE_M:
        return "the hand is over it and not beside it"
    if tips[2] > side.top - PASSES_M:
        return f"the fingertips are at z {tips[2]:.3f} and pass over its top at {side.top:.3f}"
    if side.ahead.high > side.wide and tips[2] < side.ahead.ground + side.ahead.high / 3:
        return "the fingertips are too low to tip what is so tall"
    return ""


def _falls(side: _Side) -> tuple[str, str]:
    """Why a thing has no room to fall over its far edge, by the looks so far, or nothing; and with
    what to end the answer once it was tipped there."""
    high, place = side.ahead.high, side.strip()
    if wrong := _in_the_way(place, high):
        return f"what falls there is {100 * high:.0f} cm high, and behind that edge {wrong}", ""
    if place.ends is not None:
        ends = f" The ground ends {100 * place.ends:.0f} cm behind that edge"
        return "", f"{ends}, less than its height: look whether it stayed on."
    if place.unseen > HIDDEN:
        return "", f" No look had shown most of the place where it falls.{LOOK}"
    lies, other = min(high, side.long), min(high, side.wide)
    if lies > WIDE_M >= other:
        wide = f"{1000 * lies:.0f} mm wide then, and over its longer side {1000 * other:.0f}"
        return "", f" By the looks it lies {wide}.{LOOK}"
    return "", LOOK


def _in_the_way(place: Strip, high: float) -> str:
    """What of that place leaves no room for something so high, in words, or nothing."""
    met = place.met if place.on < STANDS * high else None
    ends = None if place.ends is None or place.ends > ENDS * high else place.ends
    return replace(place, met=met, ends=ends).wrong


def _comes(body: Body, side: _Side, edge: np.ndarray, way: np.ndarray) -> tuple[list[Way], str]:
    """The ways by which the shut hand gets behind a thing from where it is, and why it does not, or
    nothing: straight up, across, straight down, on to its side, and round that edge."""
    (at, turn, _), arm = body.arm.leaves(), body.arm
    shut = at + (pad_forward(1.0) - pad_forward(arm.closure)) * matrix(turn)[:, 0]
    hand = replace(body, arm=replace(arm, closure=1.0, closed=True, at=shut, sent_at=shut))
    near = side.before(edge, way)
    meets = np.array([*(near - FINGER_M * way)[:2], side.tips + v.TIP_M])
    begin, points = meets - BEHIND_M * way, side.ahead.space.points
    along = begin[:2] - shut[:2]
    share = np.clip((points[:, :2] - shut[:2]) @ along / max(float(along @ along), 1e-9), 0.0, 1.0)
    beside = np.linalg.norm(points[:, :2] - shut[:2] - share[:, None] * along, axis=1) < NEAR_M
    over = float(points[beside, 2].max(initial=side.top)) + v.TIP_M + CLEAR_M
    z = max(float(shut[2]), over)
    high, across = np.array([*shut[:2], z]), np.array([*begin[:2], z])
    yaw, tried = math.degrees(math.atan2(way[1], way[0])), list[tuple[list[Way], str]]()
    turns = [v.rotation_of(yaw + by, 90.0, 0.0) for by in (0.0, 180.0)]
    for to in sorted(turns, key=lambda to: v.angle_between(turn, to)):
        ways: list[Way] = [
            (straight(high, turn), v.SPEED_M_S),
            (straight(across, to), v.SPEED_M_S),
            (straight(begin, to), DOWN_M_S),
            (straight(meets, to), FEELS_M_S),
            (_arc(edge, way), FAST_M_S),
        ]
        met = ""
        for aside in (SLANTS_M * way, -SLANTS_M * way):
            poses = [(shut, turn), (high, turn), (across + aside, to), (begin, to)]
            met = met or in_the_way(hand, poses)
        done, last, _ = hand.reaches(ways)
        # where and how high that is, and not how to go over it: the way here is not the pilot's
        met = met.partition(". ")[0].rstrip(".")
        stuck = f"the hand does not get behind it: {met}" if met else ""
        if done < len(ways):
            stuck = (
                f"on its way behind it and round the arm gets no farther than {v._numbers(last)}"
            )
        if not stuck:
            return ways, ""
        tried.append((ways, stuck))
    return tried[0]


def _arc(edge: np.ndarray, way: np.ndarray) -> Lay:
    """The way round that edge from wherever the hand is, until the fingertips are over it."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        at, turn, _ = begin
        round_it = _Circle(at + _corner(turn, way), edge, way)
        whole = max(0.0, math.pi / 2 - round_it.first)

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            return round_it.at(round_it.first + share * whole) - _corner(turn, way), turn

        return where, round_it.radius * whole, 0.0

    return lay


def _within(places: np.ndarray, low: float, high: float) -> np.ndarray:
    """Which of these are between two sides of a thing: not right at one of them, since something
    else may stand against that, or a little past them where it is thin."""
    by = LIGHT_M if high - low > 4 * LIGHT_M else -LIGHT_M
    return np.asarray((places > low + by) & (places < high - by))


def _level(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


def _left(way: np.ndarray) -> np.ndarray:
    return np.array([-way[1], way[0], 0.0])


def _corner(turn: np.ndarray, way: np.ndarray) -> np.ndarray:
    """From the tool point to the lower corner at the front of the shut fingers. That is what pushes
    from the first degree on, since a thing leans away from the rest. A circle through anything else
    of the hand takes that corner over its top before it falls: a box of 4.5 cm came to 56 degrees
    in each of 8 tries so, and stood back."""
    return np.asarray(v.TIP_M * matrix(turn)[:, 0] + FINGER_M * way)


class _Circle:
    """Round an edge, by how far from it and how far round: from 0, on the ground before it, to a
    quarter of a turn right over it."""

    def __init__(self, first: np.ndarray, edge: np.ndarray, way: np.ndarray) -> None:
        self.way = way
        self.middle = edge + float((first - edge) @ _left(way)) * _left(way)
        self.radius, self.first = self.of(first)

    def of(self, at: np.ndarray) -> tuple[float, float]:
        back, up = -float((at - self.middle) @ self.way), float((at - self.middle)[2])
        return math.hypot(back, up), math.atan2(up, back)

    def out(self, angle: float) -> np.ndarray:
        return -math.cos(angle) * self.way + math.sin(angle) * v._Z

    def on(self, angle: float) -> np.ndarray:
        return math.sin(angle) * self.way + math.cos(angle) * v._Z

    def at(self, angle: float, closer: float = 0.0) -> np.ndarray:
        return self.middle + (self.radius - closer) * self.out(angle)


class _Round:
    """The way round an edge, found as it is gone (`Body.led`). First it pushes level, harder and
    harder, until the thing gives way. Then it goes up along a circle: along that it goes by place,
    and towards the edge by push, with a share of what was felt, and what rubs carries the side up.
    Over the edge it goes on level."""

    def __init__(self, body: Body, edge: np.ndarray, way: np.ndarray, side: _Side | None) -> None:
        (self.start, self.turn, _), self.way = body.arm.leaves(), way
        self.corner = _corner(self.turn, way)
        self.circle = _Circle(self.start + self.corner, edge, way)
        self.falls = math.inf if side is None else side.falls
        """From how far round on the thing falls by itself, degrees, if a look showed it."""
        self.lies = side is not None and side.ahead.high < side.wide
        self.top = math.inf if side is None else side.top - SLIPS_M
        """So high the fingertips have slipped off over its top, and not lower."""
        self.push, self.pushes, self.level = 1.0, list[float](), 0.0
        """How hard it pushes level, what was felt of that, and with what it goes round then."""
        self.rest, self.numb = RESTS_STEPS, False
        """How long it rests before that, and whether, since the thing was last felt, the hand has
        been where it does not feel it (`Body.unfelt`): then nobody can tell that it left."""
        self.angle, self.on = 0.0, 0.0
        """How far round it is to be by now, and how far past the edge."""
        self.drag, self.most, self.got, self.felt, self.high = 0.0, 0.0, 0.0, 0.0, -math.inf
        """What the thing drags with, now and at the most, how far round the hand got, how far the
        thing was felt, both degrees, and how high the fingertips were there."""
        self.slid, self.left, self.hard, self.firm, self.ends = 0.0, 0, 0, False, ""
        self.up, self.drags = -math.inf, deque[float](maxlen=LEFT_STEPS)
        """How high the fingertips are, and the last readings of what the thing drags with."""
        self.best, self.stalls = -math.inf, 0
        """The farthest round that counted as farther, and for how many steps it has not since."""

    def __call__(self, body: Body) -> Place | None:
        circle, felt, at = self.circle, body.felt, body.arm.at + self.corner
        radius, angle = circle.of(at)
        if not self.level:
            went = float((body.arm.at - self.start) @ self.way)
            unfelt = body.unfelt(self.way)  # there by what it is sent to push, until it goes on
            if not unfelt or went <= BEGINS * SLIDES_M:
                self.pushes.append(-float(felt @ self.way) + unfelt * self.push)
            self.firm = went <= SLIDES_M
            if self.firm and self.push < MOST_FEELS_N:
                self.push += RISES_N_S * body.step_s
                to = self.start + body.yields(self.push * self.way)
                return Place(to, self.turn, np.zeros(3), np.zeros(3))
            most = max(float(np.median(self.pushes[i : i + 3])) for i in range(len(self.pushes)))
            self.level = max(LEAST_N, SHARE * most)
            if self.lies:  # and slid then: so did the edge
                slides = float(np.clip(went, 0.0, 2 * SLIDES_M))
                circle.middle = circle.middle + slides * self.way
        if self.rest:
            self.rest -= 1
            to = body.arm.at + body.yields(self.level * self.way)
            circle.radius, self.angle = circle.of(at)
            return Place(to, self.turn, np.zeros(3), np.zeros(3))
        nearer = circle.radius - radius
        if self.lies and nearer > 0 and self.left < LEFT_STEPS:  # it slides, and so does its edge
            slides = nearer * max(0.0, math.cos(angle))
            circle.middle, self.slid = circle.middle + slides * self.way, self.slid + slides
            radius, angle = circle.of(at)
        over = self.angle >= math.pi / 2
        on = circle.on(math.pi / 2 if over else angle)
        drag = -float(felt @ on)
        numb = body.unfelt(on) > UNFELT
        self._takes(at, radius, angle, drag, float(np.linalg.norm(felt)), numb)
        if self._ended():
            return None
        quick = float(np.clip((self.got - SLOW_DEG) / (FAST_DEG - SLOW_DEG), 0.0, 1.0))
        speed = min(SLOW_M_S + (FAST_M_S - SLOW_M_S) * quick, SLOW_M_S + LIGHT_M_S * self.level)
        if body.unfelt(self.way) > UNFELT:  # it goes on late there, and is up before that
            speed = min(speed, NUMB_M_S)
        if self.lies and angle < math.pi / 4:  # ahead of its side, and so higher up along that
            speed *= float(np.clip(2.0 - (radius - circle.radius) / OUTRUNS_M, 0.0, 1.0))
        if over:
            self.on += speed * body.step_s
            ahead = float((circle.middle - at) @ self.way) + self.on
        else:
            self.angle = min(self.angle + speed / radius * body.step_s, angle + AHEAD_RAD)
            ahead = radius * (self.angle - angle)
        # Level it pushes with that share, of which what drags on it is a part.
        drags = max(0.0, self.drag)
        press = (self.level - drags * math.sin(angle)) / max(0.1, math.cos(angle))
        press = float(np.clip(max(press, RUBS * drags), LEAST_N, HARDER * self.level))
        # and where no look shows from where on it falls, nothing drags on them once it has
        past = 1.0 if over or self.gone else (self.got - self.falls) / TRAILS_DEG
        if past > 0:
            press += min(past, 1.0) * (max(EASES_N, EASES * self.level) - press)
        inward = circle.out(math.pi / 2 if over else angle)
        left = _left(self.way)
        beside = float((self.start - body.arm.at) @ left)
        to = at + ahead * on + beside * left + body.yields(drags * on - press * inward)
        return Place(to - self.corner, self.turn, speed * on, np.zeros(3))

    def _takes(
        self, at: np.ndarray, radius: float, angle: float, drag: float, hard: float, numb: bool
    ) -> None:
        """Take in what the last step showed. Where the arm is numb to the side, less than what the
        thing dragged with before tells nothing."""
        self.got, self.up = math.degrees(angle - self.circle.first), float(at[2])
        self.slid = max(self.slid, self.circle.radius - radius)
        self.hard = self.hard + 1 if hard > MOST_N else 0
        farther = self.got >= self.best + STALLS_DEG
        self.best, self.stalls = (self.got, 0) if farther else (self.best, self.stalls + 1)
        if numb and drag < self.drag:
            self.numb, self.left = True, 0
            return
        self.drag += SMOOTHS * (drag - self.drag)
        self.drags.append(drag)
        if len(self.drags) == LEFT_STEPS:
            self.most = max(self.most, float(np.median(self.drags)))
        self.left = self.left + 1 if drag < DRAGS_N else 0
        if not self.left:
            self.felt, self.high, self.numb = self.got, self.up, False

    def _ended(self) -> bool:
        """Whether it goes no further from there, and why, if that is not where it was to go."""
        if self.slid > SLID_M and not (self.on or self.gone):
            if self.up < self.top:
                self.ends = f"it slid {100 * self.slid:.0f} cm and did not lift"
            elif self.got < HALF * self.falls < math.inf and not self.firm:  # and went on over that
                self.ends = f"the fingertips slipped off over its top at {self.felt:.0f} degrees"
            return True
        if self.hard >= HARD_STEPS:
            self.ends = f"it came to {self.got:.0f} degrees and does not give at {MOST_N:g} N"
        elif self.stalls >= STALLS_STEPS and not (self.on or self.gone):
            self.ends = f"it came to {self.got:.0f} degrees and no farther: it slides on instead"
        elif self.left >= LEFT_STEPS and self.stood_back:
            return True
        return bool(self.ends) or self.on >= ON_M or self.got >= self.falls + PAST_DEG

    @property
    def gone(self) -> bool:
        """Whether a thing of which no look shows from where on it falls has gone over by itself."""
        return self.falls == math.inf and self.left >= LEFT_STEPS

    @property
    def stood_back(self) -> bool:
        """Whether the thing left the fingertips too soon to have gone over, by the looks and by
        what the hand felt. Below its top it can only have gone ahead of them."""
        soon = self.falls < math.inf and self.felt < HALF * self.falls and not self.numb
        return soon and self.high > self.top and self.most > TELLS_N


def _said(plan: _Plan, way: _Round, stands: bool | None, took: str) -> tuple[bool, str]:
    """Whether the thing went over, as far as anybody knows, and the answer. `stands`: whether it
    was felt on its side then, if it was felt for."""
    side, felt = plan.side, f"{way.felt:.0f} degrees"
    falls = f"past {way.falls:.0f} it falls by itself"
    if way.firm and not way.ends and (way.stood_back or stands is False):
        way.ends = (
            f"it did not give at {MOST_FEELS_N:g} N, so it weighs over {FIRM_KG} kg or is fixed"
        )
    if not way.ends and way.stood_back:
        way.ends = f"it came to {felt} and stood back, {falls}"
    if not way.ends and stands is False:
        way.ends = f"it was felt up to {felt}, {falls}, and it does not stand there: it slid or "
        way.ends += "slipped off"
    if way.ends:
        said = f"Not tipped: {way.ends}. Took {took}. Look."
        if side is not None and side.over_short:
            said += " It was pushed at its short side, and over its long one it goes with less."
        return False, said
    said = f"went {way.got:.0f} degrees round, took {took}: "
    if stands and side is not None:
        middle = v._numbers(side.stands_at(way.circle.middle))
        return True, f"{said}it stands on its side now, its middle at {middle}.{plan.told}"
    said += f"felt it up to {felt}" if way.felt else "felt nothing of it on the way"
    said += f", and {falls}" if side is not None else ""
    return True, f"{said}.{plan.told}"


tip_over = movement(run)
