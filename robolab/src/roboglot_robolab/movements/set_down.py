"""Set down what the hand holds, or what hangs on it, and draw back from it.

Down until it stands, still, open, out: each of the four is where plain moves go wrong. In 1,268
releases that others recorded of RoboLab's own arm, 60 of 70 things that stood within 5 mm of their
place and leaned under 5 degrees stayed as they were let go. Of those let go while the hand still
moved it was 23 of 119, and of those pressed on as the hand opened 1 of 7. A finger that stands in
a thing or through it takes it along: with a turn of 45 degrees and more on the spot it came free in
25 of 45 such cases, with less in 26 of 172. What is as wide as the open hand no turn is known to
free, and on our practice engine it jams what has corners.

A hand that leans for what is heavy (`take`, `carry`) comes down as it leans, and is levelled once
the lower side stands, so that the thing never hangs in a level hand that moves. Where nobody had
named a height it was levelled in the air first, and a box of 1 kg that had hung still all the way
slid out of it within a second, in 4 of 4 goes on our practice engine."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from itertools import chain

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements import bring, hangs, into
from roboglot_robolab.movements.body import (
    BEARS_KG,
    BLOCKED,
    LOST,
    THERE,
    TOUCH_N,
    TOUCHED,
    Begin,
    Body,
    Short,
    Way,
    call,
    movement,
    straight,
    touch,
)
from roboglot_robolab.movements.over import Free
from roboglot_robolab.movements.under import Under

DOWN_M_S, DOWN_CM, MOST_CM = 0.05, 10.0, 40.0
"""How fast it goes down where nobody knows how far, how far where nobody says, and at the most,
whatever is named."""
NEAR_M, NEAR_M_S = 0.02, 0.2
"""Where the height is known at which it will stand, or the looks show it, the hand is this quick
until so far over it. In our flights on RoboLab's own simulator 36 of 40 things that stood in the
end had been stopped under 2 cm over that height, and 39 under 3."""
LAID_M = 0.03
"""And until so far over it where the thing is to be laid down there: an end of it hangs lower."""
UNDER_M, OVER_M, HIGH_M = 0.04, 0.01, 0.05
"""So far under that height the hand still looks for what it is to stand on. From so far over it on
the answer says that something touched too early, and from `HIGH_M` on it is not let go: it met
something else, such as the rim of what it is to go into. On our practice engine what came to stand
was stopped at most 2 cm over that height, and what weighs over 600 g slides down by up to 5 cm in
the hand on its way. Where nobody names one it is the height at which the thing stands on what is
under its middle, by the looks (`Under`)."""
KNOWN_M = 0.015
"""And so far where the height was measured: what is felt no sooner is light, and slides up in the
hand."""
LOWER_M = 0.05
"""By so much more over the height that is given a leaning hand has to expect the lower side of what
it holds: what is 14 cm wide stands 3 cm earlier so than level, at 30 degrees."""
UP_M = 0.05
"""So far up a look shows how something hangs that stands on what it is not to stand on."""
SLID_UP = "Something thin may have slid up between the fingers, so look where its lower end is."
DEEP_M = 0.05
"""So far under the tool point the foot of something is taken to be that nobody has measured. Twice
or half as far puts a hand that levels by 30 degrees 3 to 7 mm beside its height."""
LEVEL_RAD = math.radians(5.0)
"""So far off level it may let go: under that 60 of 70 things stayed as they were."""
LEVELS_N = 25.0
"""What it may press with while it is levelled. The way down to its height goes with that, so a
thing that has slid down in the hand is pushed up again."""
TURNS, GIVES_N, GIVES = 2.5, 2.0, 0.5
"""The thing turns over the edge that it stands on, and not round the tool point: over its foot by
4 cm, that goes 2 cm to a side meanwhile, at 30 degrees. So it is levelled so many times as slowly
as a hand may turn, and in each step the hand goes along by this share of what the arm gives way to
the push from that side, counted from so many newtons on: a hand that turns in free air reads up to
1.8 N there. On our practice engine a thing whose edge did not slide stayed as it stood and rolled
out of the hand that turned."""
CLEAR_M, CLEAR_M_S, OUT_M_S, BACK_M = 0.03, 0.08, 0.25, 0.08
"""The fingers leave what stands between them slowly for so far, so as not to draw it along, and
then come back so far in all where nobody says."""
EDGE_RAD = math.radians(1.5)
"""So near its limit a joint may not come on a way that is only laid out: once it is there the arm
stands a millimetre beside that, and by as little a way back out had run into the limit."""
SPARE_M = 0.005
"""So much sooner than where the arm can go no lower the hand stops looking for the ground."""


class Params(v._Params):
    place: int | None = Field(None, ge=1)
    z: float | None = None
    down_cm: float = Field(DOWN_CM, ge=0.5, json_schema_extra={"maximum": MOST_CM})
    back_cm: float = Field(100 * BACK_M, ge=1.0, le=30.0)
    turn: float = Field(0.0, ge=-90.0, le=90.0)


CARD = (
    "Set down what the hand holds: down until something stops it, open, and back along the "
    "fingers by back_cm (8). place: the one `carry` took it to. Or z: the tool point's height when "
    "it stands: quickly to 2 cm over it, slowly to 4 cm under it; over 5 cm above it, or in the "
    "air, it is kept. With neither by the looks, down_cm (10) at most; kept too if far over what "
    "is there. It levels a leaning hand. turn: only where a finger stands in it: 45 to 90."
)


Lays = Callable[[Body, np.ndarray, float], Awaitable[None]]
"""Brings the rest of something down, once an end of it has touched: from where the hand came from,
and to which height."""


async def run(body: Body, p: Params) -> str:
    leans = await hangs.leans(body)
    if p.place is None:
        return await put(body, p) + leans
    place = p.place
    z, fits = await bring.on_place(body, place)
    p = p.model_copy(update={"z": z} if p.z is None else {"place": None})
    said = await put(body, p, under=KNOWN_M, known=True, fits=fits)
    bring.use(v._memory(body.ctx), place)
    return said + leans


async def _levelled(
    body: Body,
    down: np.ndarray,
    height: float | None,
    foot: float,
    turn: np.ndarray,
    named: v.Angles,
    end: str,
) -> str:
    """Down with the hand as it leans until something stops it, and then level, on the way to where
    it is to stand. `THERE` where nothing bears the thing by then, `TOUCHED` where it stands.
    `height`: how high the hand is to be then, or None where nobody knows: so it stays leaning where
    nothing stops it, and so it does where something does far over that. `foot`: how far its foot is
    under the tool point."""
    if end == THERE:
        end = await body.seek(down, speed=DOWN_M_S)
    here, leans, _ = body.arm.leaves()
    high = None if height is None else float(here[2]) - height
    if end == LOST or (end == THERE if high is None else high > LOWER_M + HIGH_M):
        return end
    lean, half_m = v.angle_between(leans, turn), body.arm.gap_mm / 2000
    to, across = here.copy(), matrix(turn)[:, 1]
    if end != THERE:  # its lower side stands, and its foot hangs less low so than in a level hand
        to[2] += foot * (1.0 - math.cos(lean)) - half_m * math.sin(lean)

    def along(body: Body) -> bool:
        push = float(body.felt @ across)
        more = math.copysign(max(0.0, abs(push) - GIVES_N), push)
        body.aside = body.aside + GIVES * float(body.yields(more * across) @ across) * across
        return False

    where, metres, radians = straight(to, turn)(body.arm.leaves())
    end = await body.way(
        where, metres, TURNS * radians, speed=NEAR_M_S, until=along, most_n=LEVELS_N
    )
    left = v.angle_between(body.arm.leaves()[1], turn)
    if end == BLOCKED and left > LEVEL_RAD:
        raise _aslant(body, float(to[2]) if height is None else height, turn, named, left)
    v._memory(body.ctx).angles = named
    if end == LOST:
        return LOST
    stands = end == BLOCKED or (await body.still())[2] >= TOUCH_N
    return TOUCHED if stands else THERE


def _aslant(body: Body, z: float, turn: np.ndarray, named: v.Angles, left: float) -> Short:
    """Something stopped the hand before it was level, as the table does where the thing stands
    higher than was reckoned. It ends there and holds on, since what is let go of aslant falls over,
    and names the two calls that go on from here: a little higher the hand has room to turn."""
    here, leans, _ = body.arm.leaves()
    v._memory(body.ctx).level = turn, named, leans
    yaw, pitch, roll = map(round, named)
    up = round(float(here[2]) + OVER_M, 3)
    levels = call("move_tool", z=up, yaw=yaw, pitch=pitch, roll=roll, speed=NEAR_M_S)
    return Short(
        "Not let go: something stopped the hand as it levelled, and it leans by "
        f"{math.degrees(left):.0f} degrees still. {100 * OVER_M:.0f} cm higher it may have room: "
        f"{levels}, and then {call('set_down', z=round(z, 3))} again."
    )


def _gets_down(
    body: Body, ways: Sequence[Way], lowest: float, least: float, back: float
) -> tuple[float, bool]:
    """How far down the arm can go on these ways, the last of which goes to `lowest`, and whether
    each has to be laid out for those after it too. Raises, before anything moves, where that is
    over `least`, and what goes instead."""
    many, at, ahead = body.reaches(ways)
    if many == len(ways):
        return lowest, ahead
    if many >= len(ways) - 1 and at[2] <= least:
        spare = min(float(at[2]) + SPARE_M, float(body.arm.leaves()[0][2]))
        return max(lowest, spare), ahead
    wrong = f"straight down from here the arm gets no lower than z {at[2]:.3f}"
    if at[2] <= least:
        wrong = f"the arm cannot level the hand at z {at[2]:.3f}"
    instead = list(_instead(body, least, back))
    goes = f"It goes {', or '.join(instead)}" if instead else "No turn or place tried near it goes"
    raise Short(f"Not moved: {wrong}, as it is folded now. {goes}.")


def _instead(body: Body, z: float, back: float) -> Iterator[str]:
    """How the hand has to be turned first, or where it has to be, to go straight down to that
    height and draw back from there: the first of each kind with which the arm can."""
    (start, turn, _), leans = body.arm.leaves(), body.level()
    level, named = leans or (turn, v._memory(body.ctx).angles)
    goal = v._Goal(start, level, named or v.angles_of(level), NEAR_M_S)
    upright = dict(zip(("yaw", "pitch", "roll"), map(float, map(round, goal.angles)), strict=True))
    turns = v._other_turns(goal, held=True, loaded=True)
    kinds: tuple[tuple[str, Iterable[dict[str, float]]], ...] = (
        ("with the hand turned to {} first", chain([upright] if leans else [], turns)),
        ("from {}", (place for place in v._other_places(goal) if "z" not in place)),
    )
    here = dict(zip("xyz", map(float, start), strict=True))
    for said, asks in kinds:
        for changes in asks:
            ask = v.MoveToolParams.model_validate(here | changes)
            [there] = v._goals(body.arm, [ask], goal.angles, level)
            with contextlib.suppress(v._No):
                begin = body.goes_by([straight(there.at, there.turn)], NEAR_M_S)
                goes_in(body, begin, z, there.turn, back)
                yield said.format(v._named(changes))
                break


def goes_in(body: Body, begin: Begin, z: float, turn: np.ndarray, back: float = BACK_M) -> None:
    """Raises `v._No` where the arm does not get straight down from there to so high with the hand
    turned so, or from there not so far back out, or only with a joint all but at its limit."""
    at, out = np.array([*begin[0][:2], z]), matrix(turn)[:, 0]
    for to, speed in [(at, NEAR_M_S), *_out(at, out, back)]:
        begin = body.goes_by([straight(to, turn)], speed, begin)
        if begin[2] is not None:
            low, high = kinematics.LIMITS_RAD.T
            if min(float((begin[2] - low).min()), float((high - begin[2]).min())) < EDGE_RAD:
                raise v._No("a joint comes to its limit there")


def _out(at: np.ndarray, out: np.ndarray, back: float) -> list[tuple[np.ndarray, float]]:
    """Where the open hand draws back to from there, and how fast: in two parts."""
    return [(at - min(CLEAR_M, back) * out, CLEAR_M_S), (at - back * out, OUT_M_S)]


def _gets_back(
    body: Body, stood: np.ndarray, turn: np.ndarray, out: np.ndarray, back: float
) -> tuple[float, str]:
    """How far back from there the open hand goes, and what the answer says of that: less than was
    asked for where the arm has no way so far. That is no reason not to let go of what stands. Two
    answers of a test named the arm's reach, with the thing at its place, and the pilot went to look
    for another."""
    for far in (back, back / 2, min(CLEAR_M, back)):
        with contextlib.suppress(v._No):
            body.goes(stood - far * out, turn)
            return far, "" if far == back else ", as far as the arm gets"
    return 0.0, ", since the arm gets no farther there"


def _around(body: Body) -> np.ndarray | None:
    """What the looks show round the hand but for what it holds, or None where nobody knows."""
    free = Free.of(body) or Free.last(body)
    return None if free is None else into.others(free, *body.arm.leaves()[:2])


def _on_what(body: Body, below: Under | None, stands: float | None) -> str:
    """What the thing stands on that was stopped too high, as far as the looks tell it, and the call
    that goes on from there. `stands`: how high the hand is once it stands on what is under its
    middle."""
    here = body.arm.at
    up = [{"verb": "carry", "params": {"z": float(here[2]) + UP_M}}, {"verb": "observe"}]
    goes_up = call("robot_run_verbs", steps=up)
    if below is None or stands is None:
        what = "An end of it may stand there, or a part of it on something higher"
        return f"{what}. Go up and look how it hangs: {goes_up}."
    if float(here[2]) - stands <= HIGH_M:
        return "By the looks so far it stands there on what is under its middle."
    if below.on_end(here):
        return f"It stands on its lower end: {call('lay_down', z=stands)}."
    return f"Something higher is under a part of it. Go up and past that: {goes_up}."


def _further(body: Body, below: Under | None) -> str:
    """How far from what is under it the thing is still, by the looks, where it has touched nothing,
    and the call that goes on down to that. Nothing where nobody knows, or it should have touched it
    by now."""
    here = body.arm.at
    touches = None if below is None else below.touches(here)
    if touches is None or (left := float(here[2]) - touches) < OVER_M:
        return ""
    goes = call("set_down", z=touches)
    return f"By the looks so far it is still {100 * left:.0f} cm over what is under it: {goes}."


async def _gone(body: Body, said: str, back: float) -> Short:
    """What is said where nothing is in the hand any more, by its fingers and by its wrist. It opens
    and draws back all the same: should something hang there after all, it lies where it was to go,
    and the next look shows the place and not the hand."""
    here, turn, _ = body.arm.leaves()
    await body.open()
    with contextlib.suppress(v._No):
        for to, speed in _out(here, matrix(turn)[:, 0], back):
            await body.line(to, speed=speed)
    came = 100 * float((here - body.arm.at) @ matrix(turn)[:, 0])
    return Short(f"{said} It opened all the same and drew back {came:z.0f} cm: look where it lies.")


async def put(
    body: Body,
    p: Params,
    lays: Lays | None = None,
    *,
    by: Callable[[Body], bool] | None = None,
    under: float = UNDER_M,
    known: bool = False,
    fits: bool = True,
) -> str:
    """Down until something stops it, and let go of it there, or once `lays` has laid it down.
    `by`: the rule that tells it on the slow part of the way, where it is not a touch, and `under`:
    how far under the height that is given that part goes on. `known`: whether that height was
    measured, so that what is too light to be felt stands there. `fits`: whether it has room there,
    since what has none is stopped earlier and has to lean on that."""
    if body.arm.closed and await body.tells() == LOST:
        raise await _gone(body, "The hand is closed on nothing.", p.back_cm / 100)
    wide = body.arm.holds and not body.arm.thin
    memory = v._memory(body.ctx)
    below = await asyncio.to_thread(Under.of, body) if lays is None and by is None else None
    around = await asyncio.to_thread(_around, body)
    taken = memory.taken if memory.touched else ()  # what is known of all else holds after it too
    (start, turn, _), leans = body.arm.leaves(), body.level()
    lowest = start[2] - min(p.down_cm, MOST_CM) / 100 if p.z is None else p.z - under
    named_z = "that z" if p.place is None else f"its height at place {p.place}"
    if lowest >= start[2]:
        raise Short(f"Not moved: the tool point is more than {100 * under:g} cm under {named_z}.")
    end, now, ways = THERE, turn, list[Way]()
    if leans is not None:
        turn, named = leans
        if lays is not None:  # a level hand lays it down
            ways, now = [(straight(start, turn), NEAR_M_S)], turn
    first = len(ways)
    leaned = leans is not None and (p.z is None or not first)  # by more than it is known to reach
    near_m = (NEAR_M if lays is None else LAID_M) + LOWER_M * leaned
    stand = p.z
    if below is not None and stand is None:  # by the looks, once the first of it stands
        stand = await asyncio.to_thread(below.touches, start)
    elif below is not None and stand is not None:  # they may show more there than was named
        looks = await asyncio.to_thread(below.stands, float(start[2]))
        stand = stand if looks is None else max(stand, looks)
    near = np.array([*start[:2], start[2] if stand is None else max(stand + near_m, lowest)])
    quick = start[2] > near[2]
    ways += [(straight(near, now), NEAR_M_S)] if quick else []
    height = p.z  # at which a leaning hand is level again, as far as anybody knows
    if height is None and stand is not None and stand >= lowest:
        height = stand
    if now is not turn and height is not None:
        level = np.array([*start[:2], height])
        ways += [(straight(level, now), DOWN_M_S), (straight(level, turn), NEAR_M_S)]
        now = turn
    ways.append((straight(np.array([*start[:2], lowest]), now), DOWN_M_S))
    least = float(start[2]) - SPARE_M if p.z is None else p.z + (0.0 if lays is None else near_m)
    whole = lowest
    back = p.back_cm / 100
    lowest, ahead = await asyncio.to_thread(_gets_down, body, ways, lowest, least, back)
    if first:
        levels = straight(start, turn)(body.arm.leaves())
        end = await body.way(*levels, speed=NEAR_M_S, on=ways[1:] if ahead else ())
        if end == BLOCKED and body.felt[2] < TOUCH_N:  # not from below: nothing bears it there
            v._memory(body.ctx).level = turn, named, body.arm.leaves()[1]
            raise Short(
                "Not let go: something kept the hand from levelling, which it does before it goes "
                "down. Carry it away from that first."
            )
        v._memory(body.ctx).angles, leans = named, None
    if end == THERE and quick:
        met, on = touch(near - start), ways[first + 1 :] if ahead else ()
        end = await body.line(near, speed=NEAR_M_S, until=met, on=on)
    if leans is not None and end != LOST:
        down = np.array([*start[:2], lowest if height is None else height])
        foot = DEEP_M if below is None else below.foot
        end = await _levelled(body, down, height, foot, turn, named, end)
    if end == THERE and v.angle_between(body.arm.leaves()[1], turn) <= LEVEL_RAD:
        here, _, _ = body.arm.leaves()
        end = await body.seek(np.array([*here[:2], lowest]), speed=DOWN_M_S, by=by)
    last = body.held_at if end == LOST and body.held_at is not None else body.arm.at
    went = max(0.0, 100 * float(start[2] - last[2]))
    gone = f"What the hand held is gone, {went:z.0f} cm further down."
    if end == LOST:
        raise await _gone(body, gone, back)
    if end == THERE and not known:
        no_lower = ", the most at once" if p.z is None and p.down_cm > MOST_CM else ""
        no_lower = ", and the arm gets no lower there" if lowest > whole else no_lower
        further = "" if lowest > whole else await asyncio.to_thread(_further, body, below)
        raise Short(
            f"Not let go: it felt no touch on {went:z.0f} cm down{no_lower}. {further or SLID_UP}"
        )
    await body.still()
    if wide and await body.tells() == LOST:  # what is pressed out as it touches goes by and by
        raise await _gone(body, gone, back)
    stood, out = body.arm.at, matrix(turn)[:, 0]
    at = f"with the tool point at {v._numbers(stood)}"
    over = 0.0 if p.z is None else float(stood[2] - p.z)
    if lays is None and by is None and fits:
        stands = None if below is None else await asyncio.to_thread(below.stands, float(stood[2]))
        stands = height if stands is None else stands
        high = over if p.z is not None or stands is None else float(stood[2]) - stands
        if high > HIGH_M:
            than = named_z if p.z is not None else "where it stands by the looks so far"
            slants = " The hand leans, so a side of it may stand there."
            raise Short(
                f"Not let go: something stopped it from below {at}, {went:z.0f} cm down and still "
                f"{100 * high:z.0f} cm over {than}.{slants if body.level() is not None else ''} "
                f"{await asyncio.to_thread(_on_what, body, below, stands)} To let go of it as it "
                f"stands there, name z {stood[2]:.3f}."
            )
    early = f", {100 * over:z.0f} cm over {named_z}" if over >= OVER_M else ""
    if end == THERE:
        body.done.append(f"{went:z.1f} cm down it felt no touch, but stands by what was measured")
    else:
        body.done.append(f"it was stopped from below {at}, {went:z.1f} cm down{early}")
    where = ""
    if lays is not None and p.z is not None and over >= OVER_M:
        await lays(body, start, p.z)
        apart = float(np.linalg.norm(body.arm.at - stood)) >= OVER_M
        stood = body.arm.at
        where = f" at {v._numbers(stood)}" if apart else ""
    spun = multiply(turned(out, math.radians(p.turn)), turn)
    if p.turn:
        body.goes(stood, spun)  # both before the thing is let go of
    under_, along, first_m = None, out, 0.0
    if around is not None:  # under something it comes level out, and not back up into that
        under_ = await asyncio.to_thread(into.lets_go, around, body.arm.q, stood, spun, back)
    if under_ is not None:
        first_m, its = under_
        out, back = -its.out, its.far
    begins = stood - first_m * along
    back, short = await asyncio.to_thread(_gets_back, body, begins, spun, out, back)
    lets_go = body.arm
    await body.open()
    body.done.append(f"opened to {body.arm.gap_mm:z.0f} mm{where}")
    here, _, _ = body.arm.leaves()
    if p.turn:
        if await body.line(here, spun, speed=OUT_M_S) != THERE:
            raise Short("The open hand could not turn all the way.")
        body.done.append(f"turned {p.turn:g} degrees")
    draws, begins = _out(here, out, back), here - first_m * along
    if first_m:
        draws = [*_out(here, along, first_m), (begins - back * out, OUT_M_S)]
    for to, speed in draws:  # a wall may hold a finger up at first: the end counts
        end = await body.line(to, speed=speed)
    came = 100 * float((begins - body.arm.at) @ out)
    drew = f"drew back {came:z.0f} cm{short}"
    if under_ is not None:
        drew = f"drew back {100 * first_m:.0f} cm, " * bool(first_m)
        drew += f"came {came:z.0f} cm level out from under what hangs there{short}"
    said = v._capital(", ".join([*body.done, drew]))
    hung = await body.bears_kg()
    if hung or end != THERE:
        body.done.clear()
        left = f"and about {hung:.1f} kg still hangs on the hand" if hung else "and got no further"
        raise Short(f"{said}, {left}.")
    v._set_down(body.ctx, taken, lets_go)
    light = f"Nothing of {1000 * BEARS_KG:.0f} g or more hangs on the hand"
    look = "whether it stands" if lays is None else "how it lies"
    return f"{said}, took {body.took:.1f} s. {light}: look {look}."


set_down = movement(run)
