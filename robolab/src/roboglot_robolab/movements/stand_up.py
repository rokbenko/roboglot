"""Stand up what lies, or what hangs askew in the hand, and let go of it as it stands.

What is gripped near one end and lifted hangs askew: its weight turns it between the pads by any
part of the way. In 23 such lifts that others recorded of RoboLab's own arm its middle came to hang
within 20 degrees of straight below in 5, 20 to 45 off in 7, and further off in 11. Set down like
that, it falls over. And a hand that turns by 90 degrees to right it runs out of wrist where it
points straight away from the robot or back to it.

So what lies is not lifted. The hand goes round the far end's lower edge and turns with the thing,
so that nothing has to turn between the pads, and that end stays where it was. What hangs in the
hand already is turned by as much as a look says that it is off upright, over its middle. Where the
wrist has no way, the hand turns about the upright line as well, by as little as it needs: what
stands is the same whichever way it was turned.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import replace
from itertools import product

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import angle_between, matrix
from roboglot_robolab.movements import anew, bring, named, set_down, take, tilts
from roboglot_robolab.movements.body import (
    LOST,
    THERE,
    Body,
    Lay,
    Short,
    call,
    movement,
    straight,
    touch,
)
from roboglot_robolab.movements.lies import RISES_M, SPINS, Up, Upright, uprights

IN_M_S = 0.15
"""How fast the open hand goes in to a grip."""
ROUND_M_S, MOST_N = 0.12, 40.0
"""How fast the hand goes round, and what push on it ends that."""
STANDS_N, STANDS_S = 2.0, 0.33
"""So much push from below is the ground: what hangs only lightly in the hand slides up in it and
never pushes with the 5 N of a touch. And it may stand before the way down begins, so that no push
is new there: what hangs pulls the hand down, so one that is pushed up for so long holds something
that stands. If that is wrong once, it is let go 1 cm over the ground. On our practice engine 11 of
19 stood by then. With the touch alone the hand slid down along 6 of them by 2 to 5 cm, and at 5 it
would have said that it touched nothing."""
GROUND_N, GIVES_M = 8.0, 0.04
"""An end that was named too near is pressed on the ground on the way. From so much push up on the
hand it gives way to that, by so far at the most."""
LEAST_M = 0.04
"""An end nearer than so to the tool point is not the far one, or there is no room between it and
the tool point for a level hand, which is 7 cm thick."""
LIFTED_M = 0.01
"""A hand so far from where it closed has lifted what it holds."""
LEANS_DEG = 10.0
"""What leans no more than so is let go of: it comes to stand by itself. So is what something ends
the way of no farther from its end, which there mostly is the ground."""
WALL = 0.5
"""Pads that close on a line steeper than 30 degrees have a wall between them and not the thing: it
lies along them, so it is upright once the fingers point straight down."""
MORE_M, UNDER_M = 0.10, 0.02
"""Turns aside from which the arm could draw back by so much more, and with its wrist no further
under the hand than so, go before the others. What stands there pushes the arm a little off what was
reckoned: with 4 cm more or none, 2 of 60 flights on our practice engine ended with an arm that
could not draw back and held on to what stood already. And under a hand that ends level and low the
wrist would be in the ground: by the kinematics in 4 of 127 holds, and with another turn aside in
none."""


Spins = tuple[int, ...]


class Params(v._Params):
    grip: int | None = Field(None, ge=1)
    x: float | None = None
    y: float | None = None
    z: float | None = None
    back_cm: float = Field(8.0, ge=1.0, le=30.0)
    anyway: bool = False


CARD = (
    "Stand up what lies, or hangs askew in the hand. grip: the number `measure` names for it: the "
    "hand goes there, closes, turns it up round its foot, opens as it stands and goes back by "
    "back_cm, 8 if left out. Without grip: what the hand holds, by a look at how it hangs: turned "
    "until it would stand, and set down. x, y, z: its foot, the low edge of the end that stays "
    "down, if nobody measured it. It stops at 40 N, still holding. Look whether it stands."
)


async def run(body: Body, p: Params) -> str:
    way: Up | tilts.Rights
    spins: Spins = SPINS
    first, had = None, take._Grip((), body.arm)
    if p.grip is not None and (its := await asyncio.to_thread(_has_it, body, p.grip)) is not None:
        (x, y, z), spins = map(float, its.foot), its.spins
        p = p.model_copy(update={"grip": None, "x": x, "y": y, "z": z})
    if p.grip is not None:
        way, (first, spins), had = await _takes(body, p)
    else:
        way = await _held(body, p)
    try:
        if first is None and not way.clears():  # of a numbered one `measure` has seen to that
            raise v._No("the hand would end level, and lower than it is thick")
        spin = await asyncio.to_thread(_finds, body, way, p.back_cm / 100, first, spins)
    except v._No as no:
        begins = "Not moved" if p.grip is None else "Closed on it and no more"
        why = f"the arm cannot turn it up from here: {no.wrong}"
        raise Short(f"{begins}: {why}. {_anew()}") from None
    begun, up = body.arm, 0.0

    def gives(body: Body) -> bool:
        nonlocal up
        over = max(0.0, float(body.felt[2]) - GROUND_N)
        up = min(GIVES_M, up + float(body.yields(over * v._Z)[2]) / 2)
        body.aside = up * v._Z
        return False

    lay = _lay(way, spin)(body.arm.leaves())
    end = await body.way(*lay, speed=ROUND_M_S, until=gives, most_n=MOST_N)
    whole, turns = math.degrees(way.whole), angle_between(way.turn, way.pose(spin)(1.0)[1])
    gone = whole * angle_between(begun.turn, body.arm.turn) / max(turns, 1e-6)
    if end == LOST:
        how = f"what it held is gone, {gone:.0f} of {whole:.0f} degrees round"
        raise await take._anew(body, had, how)
    if end != THERE and whole - gone > LEANS_DEG:
        hard, then = float(np.linalg.norm(body.felt)), _anew()
        if isinstance(way, Up) and await asyncio.to_thread(bring.held, body) is not None:
            then = f"{call('stand_up')} turns it by the rest, by a look at how it hangs now."
        raise Short(
            f"Stopped {gone:.0f} of {whole:.0f} degrees round, with {hard:.0f} N: something is in "
            f"the way of the hand or of the thing, and it is still held. {then}"
        )
    far = f"{whole:.0f}" if end == THERE else f"{gone:.0f} of {whole:.0f}"
    aside = f", turning {abs(math.degrees(spin)):.0f} degrees aside" if spin else ""
    if isinstance(way, tilts.Rights):
        body.done.append(f"turned it by {far} degrees{aside}")
        high = await _is_upright(body, p, way.ground)
    else:
        body.done.append(f"went {far} degrees round its foot{aside}")
        high = await _is_upright(body, p, float(way.foot[2]))
    stood, under = way.stands(spin) + up, set_down.UNDER_M
    if high is not None:  # so low its foot is by that look, and the hand need not feel it
        stood, under = min(high, float(body.arm.at[2])), set_down.KNOWN_M
    elif p.grip is None and isinstance(way, Up):  # what `take` lifted stays on top, and what has
        under = set_down.DOWN_CM / 100 - RISES_M  # turned hangs higher
    down = set_down.Params.model_validate({"z": stood, "back_cm": p.back_cm})
    met, ups = touch(-v._Z, STANDS_N), deque[float](maxlen=round(STANDS_S / body.step_s))

    def stands(body: Body) -> bool:
        ups.append(float(body.felt[2]))
        return met(body) or (len(ups) == ups.maxlen and float(np.median(ups)) > STANDS_N)

    return await set_down.put(body, down, by=stands, under=under, known=high is not None)


def _anew() -> str:
    """What goes instead: another grip, which only something that lies there has."""
    return (
        f"Set it down, {call('set_down')}, and `measure` it there: the answer names the grip to "
        "stand it up by, if one goes."
    )


def _has_it(body: Body, number: int) -> Upright | None:
    """A numbered grip on a thing that the hand has taken by another one since, or None where it has
    not: that hangs there already, and is stood up from there."""
    its = named.find(v._memory(body.ctx), number)
    if not body.arm.closed or not body.arm.holds or not isinstance(its, Upright):
        return None
    held = bring.held(body)
    return its if held is not None and held.size is its.of else None


async def _takes(body: Body, p: Params) -> tuple[Up, tuple[float, Spins], take._Grip]:
    """Go to the grip and close there: the way up from there, the turn aside on that with which it
    was named and all that may be instead, and what is known of the grip. Raises where nothing is in
    the hand then."""
    memory = v._memory(body.ctx)
    its = named.find(memory, p.grip or 0)
    if isinstance(its, str):
        raise Short(f"Not moved: {its}.")
    if not isinstance(its, Upright):
        raise Short(
            f"Not moved: grip {its.number} is one to take it by. To stand something up `measure` "
            "names another, where it lies on its side and the arm can turn it up."
        )
    if await asyncio.to_thread(bring._is_gone, memory, replace(its, size=its.of)):
        raise Short(f"Not moved: what grip {its.number} was on is no longer there. `measure` it.")
    if body.arm.closed and not body.arm.holds and not body.arm.asks:
        await take._opens(body)
    to = await bring.to_grip(body, its.number, (None, None, None), p.anyway, either=False)
    looks = () if memory.touched else (memory.shown, *memory.looks)
    start, turn, _ = body.arm.leaves()
    if await body.line(to, speed=IN_M_S) != THERE:
        body.done.append(await take._stopped(body, start, to, turn, looks))
    await body.close()
    closed = body.arm
    if closed.holds:
        await body.tells()
    had = take._Grip(looks, closed)
    if not body.arm.holds:
        raise await take._anew(body, had, "it holds nothing there")
    body.done.append(f"closed on {closed.gap_mm:.0f} mm at {v._numbers(closed.at)}")
    way = Up(*closed.leaves()[:2], its.foot, np.cross(v._Z, its.up), its.slack)
    return way, (its.spin, its.spins), had


async def _held(body: Body, p: Params) -> Up | tilts.Rights:
    """The way up for what the hand holds already: by how it was measured and, once that is lifted,
    by a look at how it hangs now, or else round the foot that the pilot names."""
    if not body.arm.closed or not body.arm.holds:
        raise Short(
            "Not moved: the hand holds nothing. `measure` what lies there: its answer names the "
            "grip to stand it up by."
        )
    if None in (p.x, p.y, p.z) and (p.x, p.y, p.z) != (None, None, None):
        raise Short("Not moved: name all of x, y and z of its foot, or none of them.")
    foot = _foot(p)
    memory, its = v._memory(body.ctx), await asyncio.to_thread(bring.held, body)
    at, turn, _ = body.arm.leaves()
    lies = None if its is None or _far(at, its.at) > LIFTED_M else tilts.as_closed(memory)
    if its is not None and lies is not None:
        up = lies.line(at, turn, foot)
        if abs(float(up[2])) < WALL:  # it lies there
            own = its.size.points @ up
            end = np.array([*(its.size.middle - (its.size.middle @ up[:2]) * up[:2]), 0.0])
            foot = end + float(own.min()) * up + its.size.foot * v._Z
            return Up(at, turn, foot, np.cross(v._Z, up), _slack(body))
    look = None if its is None else await anew.picture(body)
    found = None if look is None else await asyncio.to_thread(tilts.hung, memory, look)
    if found is not None:
        ground = await asyncio.to_thread(found.ground, look)
        return found.rights(at, turn, found.line(at, turn, foot), ground)
    if foot is not None:
        return _round(body, foot)
    why = "nobody has measured it" if its is None else "the cameras see too little of it there"
    raise Short(f"Not moved: how it hangs is not known, since {why}. {_anew()}")


def _foot(p: Params) -> np.ndarray | None:
    return None if None in (p.x, p.y, p.z) else np.array([p.x, p.y, p.z], dtype=float)


def _far(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.linalg.norm(one - other))


def _slack(body: Body) -> float:
    """How far what the hand holds turns by itself as it comes up: a wall that is aslant between the
    pads until it lies flat there, and what is held across not at all."""
    upright, _ = body.level() or (body.arm.leaves()[1], None)
    hand = matrix(upright)  # a lean for what is heavy makes no wall
    if abs(float(hand[2, 1])) <= WALL:
        return 0.0
    return math.asin(float(np.clip(-hand[2, 0], 0.0, 1.0)))


def _round(body: Body, foot: np.ndarray) -> Up:
    """The way round a foot that the pilot has named."""
    at, turn, _ = body.arm.leaves()
    off = (at - foot) * [1.0, 1.0, 0.0]
    far = float(np.linalg.norm(off))
    if far < LEAST_M or at[2] < foot[2]:
        raise Short(
            f"Not moved: that point is {100 * far:.0f} cm beside the tool point and "
            f"{100 * (at[2] - foot[2]):.0f} cm under it. It is to be the lower edge of the end "
            f"that stays down, {100 * LEAST_M:.0f} cm or more beside."
        )
    return Up(at, turn, foot, np.cross(v._Z, off / far), _slack(body))


def _finds(
    body: Body,
    way: Up | tilts.Rights,
    back: float,
    first: float | None = None,
    spins: Spins = SPINS,
) -> float:
    """The least of these turns about the upright line with which the arm can go all of the way,
    down to the ground and back from there, radians, where the one that is to come `first` cannot
    that."""
    refused: v._No | None = None
    begin, some = body.arm.leaves(), [math.radians(one) for one in spins]
    for well, spin in product((True, False), some if first is None else [first, *some]):
        at, turn = way.pose(spin)(1.0)
        low = np.array([*at[:2], way.stands(spin) - 0.01])
        out = low - (back + well * MORE_M) * matrix(turn)[:, 0]
        ways = _lay(way, spin), straight(low, turn), straight(out, turn)
        try:
            _, _, q = body.goes_by(ways, ROUND_M_S, begin)
        except v._No as no:
            refused = refused or no
            continue
        wrist, _, hand = kinematics.link_points(q)[5:, 2] if body.joint else np.zeros(3)
        if not well or wrist > hand - UNDER_M:
            return spin
    assert refused is not None
    raise refused


def _lay(way: Up | tilts.Rights, spin: float) -> Lay:
    where = way.pose(spin)
    points = np.array([where(share)[0] for share in np.linspace(0.0, 1.0, 25)])
    metres = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return lambda _: (where, metres, way.turns + abs(spin))


async def _is_upright(body: Body, p: Params, ground: float) -> float | None:
    """How high the hand is once it stands, by a look at what it has turned up, or None where that
    does not show it. What still leans is not let go of: it may have turned in the hand, or never
    have come up with it."""
    look = await anew.picture(body)
    now = None if look is None else await asyncio.to_thread(tilts.hung, v._memory(body.ctx), look)
    if now is None:
        return None
    at, turn, _ = body.arm.leaves()
    off = math.degrees(math.acos(float(np.clip(now.line(at, turn, _foot(p))[2], -1.0, 1.0))))
    its = now.its.size
    either = its.up is None and len(uprights(its)) > 1
    than = "upright" if either or its.up is not None else "how it stood"
    if off > LEANS_DEG:
        raise Short(
            f"Not let go: by a look it is still {off:.0f} degrees off {than}. {call('stand_up')} "
            "turns it by that."
        )
    if either and p.grip is None and p.x is None:
        than += ", though no look told which of its ends is to be on top"
    body.done.append(f"by a look it is {off:.0f} degrees off {than}")
    return float(at[2] - now.now(at, turn)[:, 2].min()) + ground


stand_up = movement(run)
