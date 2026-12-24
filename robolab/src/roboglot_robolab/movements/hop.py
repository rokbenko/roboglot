"""Set something heavy over, before it has slid out of the hand.

What is heavy slides out of the pads by the second and not by the metre, and at rest it hardly
does: in what others recorded of RoboLab's own arm a box of 1 kg was out of the hand after 1.3 to
2.4 s of moving. So a quick way loses less of it than a careful one, and a short one less than a
long one. This goes the whole way in low hops. Each closes, goes a few centimetres up, across and
down until the thing stands, and opens. Between two of them nothing slides, and at the end the open
hand stands round it still.

On our practice engine, whose hand is as weak as in those recordings, it was begun from 24 places
in the practice scenes where a pilot's grip on something of 0.5 to 1.5 kg had failed. 18 stood
within 10 cm of a place 25 cm on, and 16 of them within 4. A hand that leans brought 1 of 26 there
(`take`, `carry`, `set_down`). Of 60 made things of 0.5 to 1.6 kg, 15 to 50 cm on, 41 stood within
4 cm of their place, and 28 by the hand that leans.

It goes on from a closed hand as well. Of 20 made things of 0.6 to 1.1 kg, 30 to 60 cm on, 17 stood
within 10 cm of their place where `take` had closed on them and `carry` had named the hop, 10 of
them within 4. From the open hand round them it was 18 and 13, and 3 by `take` and `carry` with lean
0 and `set_down`, which is what pilots did in our practice flights.

Hops of 12 cm lose fewer of the flat things and more of the tall ones, which from above can only be
gripped near their top, and swing. And every centimetre up and down again is time in the air. In
one hop of 20 cm onto something 15 cm high 6 of 10 flat things from those places stood up there and
none of 16 that are tall or round.

Into something it is easier, for there the thing may fall. A box of 1 kg came over a wall of 19 cm
in 22 of 24 single hops that began 7 cm beside it, and in 21 of 24 that let go behind it from up
there, standing or on its side. A hand that leans brought it over in 11 of 12 on its side, held
where it balances, and in none of 12 standing, held near its top (`tip_over`). A long tool of 0.9 kg
with a heavy end and things of 1.5 and 2.5 kg slip out before they are over a wall."""

from __future__ import annotations

import asyncio
import math
from itertools import pairwise

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import (
    LOST,
    THERE,
    TOUCH_N,
    Begin,
    Body,
    Lay,
    Short,
    Where,
    movement,
)
from roboglot_robolab.movements.over import in_the_way

UP_M_S, FALL_M_S = 0.5, 0.4
NEAR_M, DOWN_M_S, HELD_M = 0.006, 0.05, 0.003
"""So near over the height at which it is to stand it is quick, and from there on it goes slowly
until something bears it. What has slid down in the hand stands sooner: an arm that comes to rest by
so much over where it was sent is held up already."""
UNDER_M, HIGH_M = 0.04, 0.05
"""So far under that height it still looks for what it is to stand on. And stopped from below by so
much over it, it stands on something else, and is not let go."""
STEP_M = 0.03
"""So much higher or lower the ground may be there for a way of several hops, with 1 cm to spare for
that look: in between nobody has said where it changes."""
BESIDE_M = 0.04
"""An arm that ends so far beside its place was held up on the way. It does not know the weight yet
and gives way to it, by up to 1 cm for each kilogram to a side too."""
OVER_M_S = 0.2
STANDS_M, STANDS_M_S, STANDS_N = 0.1, 0.1, 8.0
"""What the hand holds as it is called may hang in the air, as after a `take`. So far down at the
most, and so fast, it is lowered first until something bears it with so much: what had tipped in the
hand pushes up with less as it turns back, until it lies flat."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    each_cm: float = Field(8.0, ge=3.0, le=50.0)
    over_cm: float = Field(3.0, ge=1.0, le=25.0)
    drop: bool = False
    speed: float = Field(v.SPEED_MAX_M_S, ge=0.2, le=v.SPEED_MAX_M_S)


CARD = (
    "Set over what is too heavy to carry, from where the hand is round it, open or closed: "
    "straight to x, y in quick hops, each_cm at most, 8 if left out. Each closes, goes over_cm, 3 "
    "if left out, over the higher place, across, down until it stands, and opens round it. z: the "
    "tool point's height there; left out, as now. Onto something, or over a wall: hop close, then "
    "in one, each_cm 30. drop true lets go up there. In the air it feels nothing: look."
)


def _stops(start: np.ndarray, to: np.ndarray, each: float) -> list[np.ndarray]:
    """Where the tool point is each time that the thing stands, the last of them its place. In
    between nobody has said how high the ground is: it is quick as far as the higher of the two
    heights, and looks for the ground from there."""
    many = math.ceil(float(np.linalg.norm((to - start)[:2])) / each - 0.01)
    way, high = to - start, max(float(start[2]), float(to[2]))
    return [np.array([*(start + n / many * way)[:2], high]) for n in range(1, many)] + [to]


def _way(at: np.ndarray, top: float, speed: float, drop: bool = False) -> Lay:
    """Up to that height, level until over the point, and down to it unless the thing is to fall
    from up there, as the hand is turned."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        start, turn, _ = begin
        corners = np.array([start, [*start[:2], top], [*at[:2], top], at])[: 3 if drop else 4]
        metres = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        ends = np.append(0.0, np.cumsum(metres / [UP_M_S, speed, FALL_M_S][: len(metres)]))

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            now = share * ends[-1]
            return np.array([np.interp(now, ends, axis) for axis in corners.T]), turn

        return where, float(metres.sum()), float(ends[-1]) * v.TURN_RAD_S

    return lay


async def run(body: Body, p: Params) -> str:
    if body.arm.closed and not body.arm.holds:
        raise Short("Not moved: the hand is closed on nothing. Open it round the thing first.")
    if (had := body.arm.closed) and not p.drop:
        if (leans := body.level()) is not None:
            await _levels(body, *leans)
        await _stands(body)
    no = "Not set over" if body.done else "Not moved"
    (start, turn, _), memory = body.arm.leaves(), v._memory(body.ctx)
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm((to - start)[:2]))
    if far < v.ARRIVED_M:
        raise Short(f"{no}: name x, y, the tool point where the thing is to stand.")
    stops = _stops(start, to, p.each_cm / 100)
    if p.drop and len(stops) > 1:
        raise Short(
            f"{no}: with drop it goes there in one hop, and that is {100 * far:.0f} cm. Hop "
            "close to there first, and then name each_cm as long as what is left."
        )
    if len(stops) > 1 and abs(float(to[2] - start[2])) > STEP_M:
        raise Short(
            f"{no}: the ground there is {100 * abs(float(to[2] - start[2])):.0f} cm "
            f"{'higher' if to[2] > start[2] else 'lower'}, and between two hops the thing has to "
            f"stand. Hop close to there first, and that last way in one, with each_cm as long."
        )
    top = max(float(start[2]), float(to[2])) + p.over_cm / 100
    lays = [_way(at + NEAR_M * v._Z, top, p.speed, p.drop) for at in stops]
    await asyncio.to_thread(body.goes_by, lays, p.speed)  # before anything is gripped
    known = memory.looks, memory.touched, memory.grip

    def over(z: float) -> str:
        cm = math.ceil(100 * (z - top) + p.over_cm)
        return f"with over_cm {cm}" if cm <= 25 else "with `take`, lean 30, and `carry`"

    way = [(start, turn)]
    for a, b in pairwise([start, *stops]):
        way += [(np.array(at), turn) for at in ([*a[:2], top], [*b[:2], top], b)]
    way = way[:3] if p.drop else way
    stood, begun, pushed = start, 0, 0.0
    for nth, (at, lay) in enumerate(zip(stops, lays, strict=True)):
        if not body.arm.closed:
            await body.close()
        if not body.arm.holds:
            first = "What it set over does not stand between the fingers" if nth else "Not moved"
            raise Short(f"{first}: the hand closed on nothing, to {body.arm.gap_mm:.0f} mm.")
        if not nth:
            if met := await asyncio.to_thread(in_the_way, body, way, over, low=True):
                if not had:  # what it had before may not be let go of
                    await body.open()
                    await body.line(start, turn, speed=OVER_M_S)  # the pads draw back as they open
                    memory.looks, memory.touched, memory.grip = known  # it stands as they showed it
                stand = "" if p.drop else " If it is to stand on that, name z for there."
                stand += "" if had else " It had closed on it, and opened again."
                raise Short(f"{no}: {met}{stand}")
            wide = "something thin" if body.arm.thin else f"{body.arm.gap_mm:.0f} mm"
            body.done.append(f"closed on {wide}")
            begun = len(body.done)
        if p.drop:
            return await _drops(body, at, lay, start, p.speed)
        stood = await _hop(body, at, turn, lay, start, to, p.speed)
        pushed = max(pushed, float(body.felt[2]))
        on = f"{100 * float(np.linalg.norm((stood - start)[:2])):.0f} cm on"
        body.done[begun:] = [on if len(stops) == 1 else f"{nth + 1} of {len(stops)} hops, {on}"]
    over_m = float(stood[2] - to[2])
    early = f", {1000 * over_m:.0f} mm over that height: it slid down so far, or stands higher"
    body.done += [
        f"stood with the tool point at {v._numbers(stood)}{early if over_m > v.ARRIVED_M else ''}",
        f"opened to {body.arm.gap_mm:.0f} mm",
        f"took {body.took:.1f} s",
    ]
    said = f"{v._capital(', '.join(body.done))}. The hand is open round it still"
    if pushed >= TOUCH_N:
        said += f", and was pushed up with {pushed:.0f} N as it went back down round it"
    return f"{said}: look whether it stands."


async def _levels(body: Body, turn: np.ndarray, named: v.Angles) -> None:
    """Level a hand that `take` or `carry` leaned, where it is, as `set_down` does: what is let go
    of aslant falls over. What `drop` lets fall may do that, and the lean holds it until then."""
    memory = v._memory(body.ctx)
    end = await body.line(body.arm.leaves()[0], turn, speed=OVER_M_S)
    if end == LOST:
        raise Short("What the hand held is gone, as the hand levelled before the first hop.")
    if end != THERE:
        memory.level = turn, named, body.arm.leaves()[1]
        raise Short(
            "Not set over: something kept the hand from levelling, which it does before the first "
            "hop. Go up and away from that with `carry` first."
        )
    memory.angles = named
    body.done.append("levelled the hand")


async def _stands(body: Body) -> None:
    """Lower what the hand holds until something bears it: a hop begins from the ground."""
    high = body.arm.leaves()[0]
    end = await body.seek(high - STANDS_M * v._Z, speed=STANDS_M_S, newtons=STANDS_N)
    down = 100 * float(high[2] - body.arm.at[2])
    if end == LOST or not body.arm.holds:
        raise Short(f"What the hand held is gone, {down:.0f} cm further down, before any hop.")
    if end == THERE:
        raise Short(
            f"Not set over: a hop begins where the thing stands, and {down:.0f} cm further down "
            "nothing bears it yet. `set_down` goes on down with it."
        )
    if down >= 1:
        body.done.append(f"lowered it {down:.0f} cm until it stood")


def _gone(here: np.ndarray, start: np.ndarray, to: np.ndarray) -> Short:
    """What is lost over its place has fallen onto it, or beside it: only a look can tell."""
    went, beside = (float(np.linalg.norm((here - at)[:2])) for at in (start, to))
    there = (
        ", over its place: it fell there or shortly before, so look" if beside <= BESIDE_M else ""
    )
    return Short(f"What the hand held is gone, {100 * went:.0f} cm on{there}.")


async def _drops(body: Body, to: np.ndarray, lay: Lay, start: np.ndarray, speed: float) -> str:
    """Up, across, and open: over a wall there is often no room for the hand to go down with it."""
    end = await body.way(*lay(body.arm.leaves()), speed=speed)
    here = body.arm.at
    if end == LOST or not body.arm.holds:
        raise _gone(here, start, to)
    went, beside = (float(np.linalg.norm((here - at)[:2])) for at in (start, to))
    if beside > BESIDE_M:
        raise Short(
            f"The arm got no further, {100 * went:.0f} cm on, at {v._numbers(here)}, and holds "
            "there."
        )
    await body.open()
    body.done += [
        f"{100 * went:.0f} cm on",
        f"let go up there, with the tool point at {v._numbers(here)}",
        f"opened to {body.arm.gap_mm:.0f} mm",
        f"took {body.took:.1f} s",
    ]
    return f"{v._capital(', '.join(body.done))}. It fell from there: look where it lies."


async def _hop(
    body: Body,
    to: np.ndarray,
    turn: np.ndarray,
    lay: Lay,
    start: np.ndarray,
    goal: np.ndarray,
    speed: float,
) -> np.ndarray:
    """One hop of the way from `start` to `goal` with what the hand has closed on, and where the
    tool point was as it stood. After it the hand is open round it, as low and turned as it is to
    close the next time."""
    end = await body.way(*lay(body.arm.leaves()), speed=speed)
    here = body.arm.at
    went = f"{100 * float(np.linalg.norm((here - start)[:2])):.0f} cm on"
    if end == LOST:
        raise _gone(here, start, goal)
    if float(np.linalg.norm((here - to)[:2])) > BESIDE_M:
        raise Short(f"The arm got no further, {went}, at {v._numbers(here)}, and holds there.")
    if end == THERE or here[2] < to[2] + NEAR_M + HELD_M:
        # Straight down from where the hand is. Towards `to` it would go the last millimetres to a
        # side meanwhile, along what stands already, and hold it further off its balance each time.
        end = await body.seek(np.array([*here[:2], to[2] - UNDER_M]), speed=DOWN_M_S)
        await body.still()
    if end == LOST or not body.arm.holds:
        raise _gone(body.arm.at, start, goal)
    stood = body.arm.at
    over_m, there = float(stood[2] - to[2]), f"with the tool point at {v._numbers(stood)}"
    if end == THERE:
        raise Short(f"Not let go: nothing stopped it from below, {there}. `set_down` goes on down.")
    if over_m > HIGH_M:
        raise Short(
            f"Not let go: something stopped it from below {there}, still {100 * over_m:.0f} cm "
            "over that height. Go up and past that, or name another z."
        )
    await body.open()
    # The pads draw back as they open. And the weight has bent the arm: left so, the hand would
    # lean a little more with every hop, until what is tall falls over.
    at, _, _ = body.arm.leaves()
    await body.line(np.array([*stood[:2], min(at[2], to[2])]), turn, speed=OVER_M_S)
    return stood


hop = movement(run)
