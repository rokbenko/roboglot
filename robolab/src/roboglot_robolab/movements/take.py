"""Take something: straight in, close, a little up, and say whether it hangs in the hand.

Fingers that have stopped say little. Some stop on nothing until the arm moves, and some slide up on
a thing that stays where it is, and the arm feels a weight as they do. So after the grip it lifts,
weighs, and goes a centimetre down again: what hangs goes along, and what does not pushes up.
What is heavy slides out all the while (`SLIDES` in `verbs.py`), and all but stops once the hand
leans, as `carry` has it lean. So it can lean the hand first, where the thing still stands, and lift
it then (`rolling`). Where nobody says whether to lean it weighs as it begins to lift. What is heavy
it lets down again at once, and leans under it from there if this grip bears that, by the looks
(`fits_lean`). Else it leaves it standing: what has once slipped out is seldom held at the next try.

Something in the way in is told, and a hand that it keeps from its point does not close (`EARLY_M`):
it goes back a little and says what it met. Of 4,393 closings on a thing that others recorded of
RoboLab's own hand 301 came after a push of 5 N and more with over 6 mm still to go, and 158 of them
held. Those policies saw what they did at each step, and ours goes by one look.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements import anew, bring, edges, grips, into, named, placed
from roboglot_robolab.movements.body import (
    FINGER_M,
    LOST,
    THERE,
    TOUCHED,
    Begin,
    Body,
    Gone,
    Lay,
    Short,
    call,
    leaning,
    lower_side,
    movement,
    rolling,
    straight,
    tilt,
    ways_of,
)
from roboglot_robolab.movements.grips import AFTER_M, HEAVY_KG, LEAN_DEG
from roboglot_robolab.movements.hangs import how_it_hangs, known
from roboglot_robolab.movements.held import HALF_M, NEAR_M, Held, between
from roboglot_robolab.movements.hop import CLOSE_M, EACH_CM, ready
from roboglot_robolab.movements.hop import Params as Hop
from roboglot_robolab.movements.over import ANYWAY, Between, Free, stands
from roboglot_robolab.movements.tip_over import lays_down

IN_M_S = 0.2
"""How fast the open hand goes in where nobody says. In our flights on RoboLab's own simulator the
arm was 2 mm short of its place as it stopped from about 0.2 m/s, in 86 stops, and 3.5 mm from about
0.1, in 23. Past it it went by 3 mm at the most in nine of ten."""
STANDS_STEPS = 1
"""For so long it stands there before it closes: a step later those 2 mm were 1. What the arm still
has to go reads as if something held the hand back, and a hand that closes gives way to that."""
LIFT_M_S = 0.1
LIFT_CM, LEANS_CM, MOST_CM = 3.0, 5.0, 20.0
"""How far up it goes where nobody says, straight and leaning. Of the latter up to 2.6 cm go to the
lower finger, which goes down as the hand leans. Less than the first tells nothing, and more than
the last is a way for `carry`: a number outside is taken for the nearest of the two. In a test and
in our practice flights 11 chains of calls were refused whole for one, and nothing of them went."""
BESIDE_M, WIDE_M = 0.005, 0.2
"""How far over what it stands on the lower side of a thing goes by that sticks out beside the hand
as that leans, and how wide at the most a thing goes out there: past that the looks have taken
something else with it."""
SOFT_M, SOFT_M_S = 0.015, 0.05
"""And what is so heavy is set back so softly from no higher than so far up."""
SHUTS_ON_MM = 3.0
"""Fingers that have shut on by so much on the lift stood still on nothing as it began, as some do
until the arm moves. In a test on RoboLab's own simulator they shut on so in 20 of 110 takes."""
AT_SPEED, EVEN_STEPS, GROWS_STEPS = 1, 3, 2
"""For how many steps a way has gone on evenly before the hand reads what it bears. On the first
lift it reads that from the first on, and once as heavy ends it: it is weighed again as it stands.
What was weighed as light has to read as heavy for so many steps running, later on."""
LIGHT_KG, ON_M_S = 0.25, 0.2
"""What is no heavier goes on up so fast where an end of it still stands (`body.OFF_M_S`)."""
NOD_M, STAYS_N = 0.01, 3.0
"""How far down it goes again after the lift, and what push up on the standing hand, before or
after, says that the thing does not come along. On our practice engine what hung, of 0.05
to 0.9 kg, left 0 to 1 N down on it. What stayed where it was had read as a weight of up to 1.8 kg
on the lift, and pushed up with 4 to 13 N: blocks of 1.5 to 4 kg, a fixed rim, a bar whose far end
was caught."""
FREE_N = 1.0
"""What hangs free leaves no more than so much there, either way. Between this and `STAYS_N` a take
counts as done, and its answer says what pushes. In our practice flights an end still stood in 30 of
250 told as done. 18 of these were lost before the hand opened, and 33 of the 220 others."""
SPARE_UP_M = 0.01
"""What still stands on one end as it is lifted turns about the line between the pads, and hangs
from them once they are as high as that end is away from them, and by so much more. In RoboLab's own
hand 39 things of up to 0.7 kg came up by over 6 cm and turned between the pads by 15 degrees and
more: 33 of them were held to the end. Of 29 that turned by less all were. Of what is heavier one
got so high, and it was lost. But on our practice engine 7 of 8 tools of 0.9 kg with a heavy head
were held that went on so by 5 to 16 cm, in a hand that leant by `LEAN_DEG`."""
LOW_M = 0.02
"""Where something hangs over the hand by less than so much it is not lifted, but drawn level out
from under that first: it comes up by a centimetre at the least, and goes that far down again. In
our practice flights two takes under a board went up into it, and were told as things whose end
still stood."""
HAS_M = 0.01
"""A hand that has closed on something so near to the point goes on from there: a `take` that names
a lean, after one that only weighed."""
TURNED = 0.5
"""Less than this share of the gap at the closing is left where what the pads hold by its wall has
turned until that lies along them. It was so in 5 of 11 such grips that did not hang free, in our
practice flights and on our practice engine, and in none of 23 others, which kept two thirds and
more."""
LEANT_DEG = 14.0
"""A hand that leans so far already lifts as it is, whatever lean is named: one of its fingers is
partly under the thing as it is, and further over it slides off the pads. None of 17 such takes
held, 12 of them in a test on RoboLab's own simulator."""
HALF = np.array([0.0, 1.0, 0.0, 0.0])
"""Half a turn round the fingers, which is the same grip with the two pads changed over."""
SPARE_M = 0.005
"""So much sooner than where the arm can go no higher it ends."""
DEEPER_M = 0.02
"""How much deeper the looks are asked for something where the pads had nothing between them."""
PALM_M, STANDS_M = v.PALM_CM / 100, 0.01
"""How far behind the tool point the palm is. It stands on what reaches as far back as that, give or
take so much: what goes on past it stands beside it."""
EARLY_M, BACK_M = 0.01, 0.01
"""A hand that something stops so far before its point, or further, does not close there, and draws
back by so much. In five rounds of our practice flights and a test on RoboLab's own simulator 296 of
531 takes that nothing had stopped brought something up, and 2 of 78 that were stopped so: the pads
had nothing between them there, or something that did not come along."""
EASES_M = 0.006
"""And how far it goes down again first. What hangs by then comes along, and what the pads only slid
up on pushes back (`STAYS_N`). What is heavy may have come down in the hand by some millimetres on
the way up, so this is less than all of that way."""
SEATED_M, PRESSES_M = 0.002, 0.015
"""So near to where it closed the hand has to be again on what it has set back, and so far under
that it is sent until it is. Something of 1 kg slides down by 2 cm between the pads while it is
weighed. So it stands 2 cm sooner, and the arm gives way to that by 1 mm to a newton: the hand then
leaned under a box from 7.5 cm over where that balances instead of 5.5, and lost 2 of 8."""
HOPS = (
    '`hop` {"x": .., "y": ..}, the tool point where it is to stand, '
    f"{EACH_CM:g} cm on at the most, and look. Onto, into or over something it goes in one, from "
    f'{100 * CLOSE_M:.0f} cm off or nearer: with "z", "each_cm" {100 * CLOSE_M:.0f} and "over_cm" '
    "3 more than a wall is high."
)
"""How something heavy is set over from where the hand is round it. Where to, the pilot knows."""
HALF_UP = 0.5
"""Fingers that point down by less than this are not sent further in to come lower."""
BEARS = 0.5
"""From what share on a grip is tried of such that bear something heavy in a hand that leans
(`grips.Marks.leans`): one that does not lets it down from 5 cm up at the most, and the answer says
why. Of 166 tries with things of 0.9 kg on our practice engine, each thing rated by what all others
had shown, 111 of 136 such held, 4 of 30 by less, and 46 of the same 166 in a level hand."""
DRAWS_M = (0.12, 0.08)
"""So far, or so far, something that is caught is drawn out along its own line in one go. In a test
on RoboLab's own simulator what lay under others came 15 and 8 cm on that way, with 4 to 12 N, and
no lift had brought it out."""
OVER_IT_M = 0.12
"""How far the open hand goes up from something that is to be tipped over, before a look: right over
it the hand would hide it."""
PUSHED_KG, TALL_M = 1.0, 0.2
PUSHES = (
    "`push` is surer where the ground on its way is free: open, go behind it with the closed hand, "
    "fingertips ahead (pitch 55), 2.5 cm up, and push through its middle, by_cm 8. Then look, and "
    "aim the next anew."
)
"""From what weight on, as it reads here: less than it is where the pads slid up on it. On our
practice engine things of 1.1 to 1.6 kg, 20 to 27 cm high, went 15 to 40 cm over a bare table. In
goes of 11 cm at the most, each aimed anew, 9 of 9 still stood at the end and 8 of them within 4 cm
of their place, turned by up to 76 degrees. In one go of 25 cm both that were tried turned by 50 and
fell. By hops from above, near their top, 2 of 7 got there. Of five as high and lighter all did."""
AGAIN_M, AGAIN_DEG = 0.03, 20.0
"""What counts as the same grip. In our practice flights the next `take` after one that failed went
that near to it in 26 of 70 cases and brought something up in 4 of them, and the others in 17 of
44."""


ENDS = (
    " But {:.0f} N still push up on it, as where an end of it stands on something: look how it "
    "hangs before it goes across."
)


Leant = tuple[np.ndarray, float, float, str]
"""How a hand leans as it lifts (`_leant`)."""


class Params(v._Params):
    grip: int | None = Field(None, ge=1)
    x: float | None = None
    y: float | None = None
    z: float | None = None
    lift_cm: float | None = Field(None, json_schema_extra={"minimum": LIFT_CM, "maximum": MOST_CM})
    speed: float = Field(IN_M_S, ge=v.SPEED_MIN_M_S, le=0.2)
    lean: float | None = Field(None, ge=0.0, le=45.0)
    anyway: bool = False


CARD = (
    "Take a thing by a grip that `measure` numbered: the hand goes there by itself over what is "
    "between, closes, and lifts by lift_cm (3 to 20), more only if an end still stands. Without "
    "grip: what is between the fingers at tool point x, y, z, as the hand is turned. Over 0.65 kg "
    "it leans by 30 as it lifts, or leaves it standing, hand closed, and says what fits; lean 0: "
    "no lean. Stopped or empty it draws back open. anyway: though a finger lacks room."
)


@dataclass
class _Grip:
    """What is known of a grip by its movement."""

    looks: Sequence[Any] = ()
    """The looks since which nothing was touched, the newest first."""
    closed: v.Arm | None = None
    """The arm as the hand had closed."""
    newtons: float = 0.0
    """What it weighed."""


async def run(body: Body, p: Params) -> str:
    grip = _Grip()
    try:
        said = await _takes(body, p, grip)
    except Gone as gone:
        raise await _anew(body, grip, gone.how) from None
    except Short as short:
        raise Short(f"{short}{_again(body, grip)}") from None
    memory, at = v._memory(body.ctx), body.arm.at if grip.closed is None else grip.closed.at
    if memory.left is None:  # and not where it only weighed something
        its, far = memory.missed, AFTER_M[1]
        memory.missed = tuple(one for one in its if np.linalg.norm(one[0] - at) > far)
    if draws := await asyncio.to_thread(edges.comes_out, body):
        return f"{said} {draws}"
    if not body.arm.holds or memory.left is not None:
        return said
    if (place := bring.next_place(memory)) is not None:
        said += f" {call('carry', place=place)} brings it there."
    elif out := await asyncio.to_thread(bring.way_out, body):
        said += f" Something hangs over it there: {out} brings it level out from under that."
    return said


def _again(body: Body, grip: _Grip) -> str:
    """That grips like this one have brought nothing up here before, if one has. It is said once."""
    if (closed := grip.closed) is None:
        return ""
    grip.closed, alike = None, 1
    memory, shuts = v._memory(body.ctx), matrix(closed.turn)[:, 1]
    for at, turn in memory.missed:
        near = float(np.linalg.norm(at - closed.at)) <= AGAIN_M
        turned = abs(float(matrix(turn)[:, 1] @ shuts)) < math.cos(math.radians(AGAIN_DEG))
        alike += near and not turned
    memory.missed += ((closed.at, closed.turn),)
    if alike == 1:
        return ""
    return (
        f" That makes {alike} grips here, within {100 * AGAIN_M:.0f} cm and turned alike, that "
        "brought nothing up."
    )


async def _takes(body: Body, p: Params, grip: _Grip) -> str:
    """The movement. What is known of the grip goes into `grip`."""
    memory = v._memory(body.ctx)
    if body.arm.closed and not body.arm.holds and not body.arm.asks:
        await _opens(body)
    if p.grip is not None:
        of_grip = await bring.to_grip(body, p.grip, (p.x, p.y, p.z), p.anyway)
        p = p.model_copy(update=dict(zip("xyz", map(float, of_grip), strict=True)))
    start, turn, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    off = float(np.linalg.norm(to - start))
    has = body.arm.holds and off <= HAS_M  # closed on it there already, as a `take` that weighed is
    if body.arm.closed and not has:
        raise Short("Not moved: the hand is closed on something. Set that down first.")
    looks = (memory.shown, *memory.looks) if v._as_shown(memory) else ()  # else it was touched
    if has and memory.grip is not None:  # which was the closing itself, and it stands as it did
        looks = (memory.shown,)
    grip.looks = looks
    if not has and not p.anyway and (no := await asyncio.to_thread(_no_room, looks, to, turn)):
        raise Short(no)
    if p.lean and abs(tilt(turn)) >= math.radians(LEANT_DEG):
        leaned = f"the hand leans {math.degrees(abs(tilt(turn))):.0f} degrees already"
        body.done.append(f"{leaned}, so lean was left out")
        p = p.model_copy(update={"lean": 0.0})
    lift_cm, high = LEANS_CM if p.lean else LIFT_CM, ""
    if p.lift_cm is not None:
        lift_cm = min(max(p.lift_cm, LIFT_CM), MOST_CM)
        high = "" if lift_cm == p.lift_cm else f", as it goes from {LIFT_CM:g} to {MOST_CM:g}"
        p = p.model_copy(update={"lift_cm": lift_cm})
    leant, out_m, beside = None, 0.0, ""
    if p.lean:
        leant, out_m, lift_cm, beside = await asyncio.to_thread(_leant, body, p, to, lift_cm, looks)
    elif not has:
        up_m = lift_cm / 100 + NOD_M
        try:
            half = await asyncio.to_thread(_goes_in, body, to, up_m, p.speed, looks)
        except v._No as no:
            goes = await asyncio.to_thread(_otherwise, body, p, to, up_m, looks)
            raise Short(f"Not moved: {no.wrong}.{goes}") from None
        if half is not None:
            if await body.way(*half(body.arm.leaves()), speed=p.speed) != THERE:
                raise Short("Not taken: something kept the hand from turning half round.")
            body.done.append("turned half round, as only so the arm gets there")
            turn = body.arm.leaves()[1]
    named = memory.angles or v.angles_of(turn)
    if off > v.ARRIVED_M and not has and await body.line(to, speed=p.speed) != THERE:
        if v._drifts(body.arm):  # with little hold to the side: it would close beside the thing
            body.turns_on = True
            raise Short(
                f"Not closed: the hand is not at the point, but at {v._numbers(body.arm.at)}."
            )
        body.done.append(await _stopped(body, start, to, turn, looks))
    elif off > v.ARRIVED_M and not has:
        await body.stand(STANDS_STEPS)
    at = body.arm.at
    await body.close()
    closed = grip.closed = body.arm
    memory.level = None
    if not closed.holds and not closed.asks:
        body.done.append(f"closed on nothing at {v._numbers(at)}")
        raise Gone("", "so it did not lift")
    wide = "something thin" if closed.thin else f"{closed.gap_mm:.0f} mm"
    body.done.append(f"closed {'on' if closed.holds else 'to'} {wide} at {v._numbers(at)}")
    room = math.inf if leant is not None else await asyncio.to_thread(_under, body)
    if room < LOW_M and closed.holds:
        low = f"by the looks so far something hangs {max(0.0, 100 * room):.0f} cm over the hand"
        return f"{v._capital(', '.join(body.done))}, not lifted: {low}. Took {body.took:.1f} s."
    weighs_first = p.lean is None and closed.holds and body.joint and not _leans(turn)
    rest = lift_cm / 100 + NOD_M
    gets = await asyncio.to_thread(_rises, body, rest, body.arm.leaves()) if leant is None else rest
    if gets < rest:
        rest, high = gets, ", as far as the arm gets up there"
        lift_cm = round(100 * (rest - NOD_M))
    if room < rest:
        rest, high = max(0.0, room), ", as far as it goes under what hangs over it"
        lift_cm = round(100 * (rest - NOD_M))
    if weighs_first:
        memory.weight = None  # of a hand that was closed on it before, which weighs it again
        free = room >= max(lift_cm, LEANS_CM) / 100 + NOD_M  # or it does not lean under that
        there = await _up(body, rest, looks, closed, lift_cm if free else None)
        if isinstance(there, str):
            memory.left_by = p.grip
            return there
        if isinstance(there, tuple):  # the thing stands again, and the hand leans from here
            (leant, out_m, lift_cm, beside), high = there, ""
            p = p.model_copy(update={"lean": LEAN_DEG})
            rest = lift_cm / 100 + NOD_M
            there = await body.lift(rest, speed=LIFT_M_S, turn=leant, out_m=out_m)
    else:
        there = await body.lift(rest, speed=LIFT_M_S, turn=leant, out_m=out_m)
    if leant is not None:
        memory.level = turn, named, leant
    grip.newtons = max(grip.newtons, _bears_n(body))
    rose = float(body.arm.at[2] - closed.at[2])
    up = f"{100 * rose:.0f} cm"
    if closed.holds and await body.tells() == LOST:  # they were still on their way as it got there
        raise body.ran_shut(rose, closed.thin)
    if why := _empty(body):
        raise Gone("", f"{why}, {up} further up")
    pushed, stays = await _pushes(body, closed) if there else (math.inf, True)
    light = _bears_n(body) < HEAVY_KG * v.G_M_S2 and (there or weighs_first)
    goes_on = light or (there and leant is not None)  # which bears nearly all of it by then
    goes_on &= not edges.is_in(body)  # that comes up with the hand turning, as `pull` does it
    if pushed > FREE_N and goes_on and body.joint and not beside:
        for metres in await asyncio.to_thread(_on_up, body, grip, light):
            if metres < SPARE_UP_M:
                continue
            high = f", as an end of it still stood {100 * rose:.0f} cm up"
            if weighs_first and leant is None:
                went = await _up(body, metres, looks, closed)
                if not isinstance(went, bool):
                    assert isinstance(went, str)
                    memory.left_by = p.grip
                    return went
                there = went
            else:
                there = await body.lift(metres, speed=LIFT_M_S)
            up = f"{100 * float(body.arm.at[2] - closed.at[2]):.0f} cm"
            if closed.holds and await body.tells() == LOST:
                raise body.ran_shut(float(body.arm.at[2] - closed.at[2]), closed.thin)
            if why := _empty(body):
                raise Gone("", f"{why}, {up} further up")
            pushed, stays = await _pushes(body, closed) if there else (math.inf, True)
            if pushed <= FREE_N or not there:
                break
        lift_cm = round(100 * float(body.arm.at[2] - closed.at[2]))
        grip.newtons = max(grip.newtons, _bears_n(body))
    if not there:
        what = f"It does not come along: the hand got no further than {up} up."
        if over := await asyncio.to_thread(_met_over, body):
            raise Short(f"{what} {over} Took {body.took:.1f} s.")
        raise Short(f"{what} {await _stays(body, grip)}")
    if stays:
        up = f"up to {pushed:.0f} N push up on the hand after the lift and 1 cm down again"
        if beside:
            took = f"Open here, clear that first, or lean it less. Took {body.took:.1f} s."
            raise Short(f"It does not hang free: {up}. By the looks so far {beside}. {took}")
        raise Short(f"It does not hang free: {up}. {await _stays(body, grip)}")
    if grip.newtons >= HEAVY_KG * v.G_M_S2:
        memory.kilos = closed.at, grip.newtons / v.G_M_S2
    weighs = body.bears() or ("weighs under 200 g" if body.joint else None)
    took = f"took {body.took:.1f} s"
    leans = f"leaning {p.lean:g} degrees {lower_side(leant)}" if leant is not None else None
    lifted, slid = f"lifted {lift_cm:g} cm{high}", v._slipped(closed, body.arm)
    said = [*body.done, lifted, leans, slid, weighs, took]
    ends = ENDS.format(pushed) if pushed > FREE_N else ""
    if placed.held(memory) is None and looks:  # nobody has measured it, but the looks show it
        await asyncio.to_thread(bring.know, memory, looks, body.arm.gap_mm / 1000)
    hangs = await how_it_hangs(body, await asyncio.to_thread(known, body))
    return v._capital(", ".join(filter(None, said))) + f".{hangs}{ends}"


def _under(body: Body) -> float:
    """How far up the hand gets from here with what it has closed on before it comes upon something
    that hangs over it by the looks, metres, or without end where they show nothing there."""
    if (free := Free.of(body) or Free.last(body)) is None:
        return math.inf
    here, turn, _ = body.arm.leaves()
    most = MOST_CM / 100 + NOD_M
    up = into.over_it(free, here, turn, most, body.arm)
    return math.inf if up >= most else up


async def _pushes(body: Body, closed: v.Arm) -> tuple[float, bool]:
    """How hard something pushes up on what the hand has lifted, newtons, as it stands and as it
    goes a little down again, and whether that says that it does not come along."""
    up = 100 * float(body.arm.at[2] - closed.at[2])
    stood = body.felt  # as the lift ended, unless the drives were told of a weight then
    pushed = float((stood if stood.any() else await body.still())[2])
    ends = await body.line(body.arm.leaves()[0] - [0.0, 0.0, NOD_M], speed=LIFT_M_S)
    pushed = max(pushed, float((await body.still() if ends == THERE else body.felt)[2]))
    if ends == LOST or (closed.holds and await body.tells() == LOST):  # it slides on for a while
        raise Gone("", f"it slipped out after the lift, {up:.0f} cm further up")
    return pushed, (ends != THERE and not v._drifts(body.arm)) or pushed > STAYS_N


def _met_over(body: Body) -> str:
    """What to say of a hand that something over it has stopped on its way up, by the looks: what
    that is, and the way level out from under it. Nothing where they show nothing there."""
    free, at, turn = Free.of(body) or Free.last(body), *body.arm.leaves()[:2]
    if free is None or into.over_it(free, at, turn, LOW_M) >= LOW_M:
        return ""
    said = "By the looks so far it has come upon what hangs over it there."
    out = bring.way_out(body, free)
    return f"{said} Level out from under that: {out}." if out else said


def _on_up(body: Body, grip: _Grip, light: bool) -> list[float]:
    """How much further straight up what still stands on one end is to go until it hangs free, and
    how far after that if it is light and does not: no higher than a lift goes, than the arm gets,
    and than where something hangs over it by the looks. Nothing where they show something that
    holds it down."""
    closed = grip.closed
    assert closed is not None
    here, turn, _ = begin = body.arm.leaves()
    rose = float(here[2] - closed.leaves()[0][2])
    most, needs = MOST_CM / 100 + NOD_M, math.inf
    held = between(grip.looks, closed.at, closed.turn, closed.gap_mm / 1000)
    if held is not None:
        if held.caught:
            return []
        off, its = np.asarray(held.thing.points) - closed.at, placed.held(v._memory(body.ctx))
        if its is not None:  # all of it, as it was measured, and not the part round the pads alone
            off = np.vstack((off, np.asarray(its.size.points) - its.at))
        shuts = matrix(closed.turn)[:, 1]
        far = float(np.linalg.norm(off - np.outer(off @ shuts, shuts), axis=1).max())
        needs = far - (float(closed.at[2]) - (held.thing.top - held.tall_m)) + SPARE_UP_M + NOD_M
    free, gets = Free.of(body) or Free.last(body), _rises(body, most - rose, begin)
    if free is not None:
        while gets >= SPARE_UP_M and free.meets([(here, turn), (here + gets * v._Z, turn)]):
            gets -= SPARE_UP_M
    first = min(needs - rose, gets)
    if not light:  # the pads slid on what still pushes as high up as its far end is away
        return [first] if held is not None else []
    return [first, gets - first] if first >= SPARE_UP_M else [gets]


async def _opens(body: Body) -> None:
    """Open a hand that is shut on nothing. That touches nothing, so what the looks have shown goes
    on counting. After 14 refusals for it the pilot opened the hand each time, and sent the same
    `take` again."""
    memory = v._memory(body.ctx)
    known = memory.looks, memory.older, memory.touched, memory.grip, memory.hopped
    await body.open()
    memory.looks, memory.older, memory.touched, memory.grip, memory.hopped = known
    body.done.append("opened the hand, which was shut on nothing")


def _no_room(looks: Sequence[Any], to: np.ndarray, turn: np.ndarray) -> str:
    """What to say, before it goes in, where the looks show that the hand would stand in something
    there, or nothing. Of 18 takes that went in all the same 17 brought nothing up, and they took 44
    seconds. Of 43 that brought something this would have kept back one. Where that is the palm, in
    the thing itself, the hand goes in until it touches it, and closes there (`_stopped`)."""
    if not (met := stands(looks, to, turn)):
        return ""
    held = between(looks, to, turn, v.OPEN_MM / 1000)
    if held is not None and met.startswith("the palm ") and held.palm_m() >= PALM_M - STANDS_M:
        return ""
    there = "" if held is None else held.measured(held.at)
    room = f" Which grips on it have room: {there}." if there else ""
    return f"Not moved: by the looks so far {met}. Of 18 such takes 17 failed.{room} {ANYWAY}"


def _goes_in(
    body: Body, to: np.ndarray, up_m: float, speed: float, looks: Sequence[Any]
) -> Lay | None:
    """Half a turn, where only turned half round the arm gets into a grip and up again, so far or at
    least as far as tells something, or None where it does as the hand is turned. Raises, before
    anything moves, where it does neither."""
    start, turn, _ = body.arm.leaves()
    fingers, back = matrix(turn)[:, 0], multiply(turn, HALF)
    ways: list[tuple[np.ndarray, list[Lay]]] = [(turn, [])]
    if (
        float(np.linalg.norm(to - start)) >= PALM_M + v.TIP_M + SPARE_M
    ):  # it is behind what it takes
        ways += [(back, [straight(start, back, side * fingers)]) for side in (1.0, -1.0)]
    refused: v._No | None = None
    for other, half in ways:
        try:
            up = _rises(body, up_m, body.goes_by([*half, straight(to, other)], speed))
            if up < min(up_m, LIFT_CM / 100 + NOD_M):
                raise v._No(f"the arm gets in there, but only {100 * up:.0f} cm up again")
        except v._No as no:
            refused = refused or no
            continue
        if not half:
            return None
        if not _sweeps(looks, start, turn, fingers):
            return half[0]
    assert refused is not None
    raise refused


def _otherwise(body: Body, p: Params, to: np.ndarray, up_m: float, looks: Sequence[Any]) -> str:
    """The calls that take it with the hand turned otherwise, by the turn nearest to how it is now
    from which the arm gets in and up again. Six takes that a joint's limit had kept out of a grip
    in our flights were gone through once more from the same poses. Three of these it kept out
    again, and two of the three went with the hand 15 degrees nearer to straight down."""
    start, turn, _ = body.arm.leaves()
    goal = v._Goal(to, turn, v._memory(body.ctx).angles or v.angles_of(turn), p.speed)
    names = "yaw", "pitch", "roll"
    for changes in v._other_turns(goal, held=False, loaded=False):
        named = {**dict(zip(names, goal.angles, strict=True)), **changes}
        other = v.rotation_of(**named)
        ways = straight(start, other), straight(to, other), straight(to + up_m * v._Z, other)
        with suppress(v._No):
            body.goes_by(ways, p.speed)
            if p.anyway or not _no_room(looks, to, other):
                turns = {"verb": "move_tool", "params": changes}
                takes = {"verb": "take", "params": p.model_dump(exclude_unset=True)}
                steps = [turns, takes, {"verb": "observe"}]
                return f" It goes with {v._named(changes)}: {call('robot_run_verbs', steps=steps)}."
    return ""


def _sweeps(looks: Sequence[Any], at: np.ndarray, turn: np.ndarray, about: np.ndarray) -> str:
    """What the open hand would stand in by the looks as it turns half round there, or nothing."""
    turns = (multiply(turned(about, math.radians(by)), turn) for by in range(30, 181, 30))
    return next(filter(None, (stands(looks, at, one) for one in turns)), "")


def _rises(body: Body, up_m: float, begin: Begin) -> float:
    """How far straight up the arm gets from there, up to so far."""
    at, turn, _ = begin
    up = straight(at + up_m * v._Z, turn)
    with suppress(v._No):
        body.goes_by([up], LIFT_M_S, begin)
        return up_m
    _, last = body.share((up, LIFT_M_S), begin)
    return min(up_m, max(0.0, float(last[2] - at[2]) - SPARE_M))


async def _anew(body: Body, grip: _Grip, how: str) -> Short:
    """What is said where nothing hangs in the hand: what the looks so far tell of that grip, and
    where the thing is by now, with the one call that measures it there. The hand opens and goes
    back along its fingers for that, so that the next look shows the thing and not the hand.

    In a test on RoboLab's own simulator 85 `take`s moved and brought nothing, 64 left the hand shut
    where the thing had been, and 20 of the next answers only cleared that up."""
    closed = grip.closed
    assert closed is not None
    at, turn, open_m = closed.at, closed.turn, v.OPEN_MM / 1000
    gap_m = closed.gap_mm / 1000 if closed.holds and not closed.thin else open_m
    was = await asyncio.to_thread(between, grip.looks, at, turn, gap_m)
    why = await asyncio.to_thread(_why, grip, closed, was, open_m)
    said = f"Nothing hangs in the hand: {', '.join([*body.done, how])}.{why}"
    body.done.clear()
    back = await anew.draws_back(body, at)
    count, seen = _again(body, grip), await anew.look(body)
    now = None
    if seen is not None:
        now = await asyncio.to_thread(anew.find, seen, was, at, turn, gap_m)
    memory = v._memory(body.ctx)
    if now is not None and memory.kilos is not None:
        was_at, kg = memory.kilos
        if np.linalg.norm(was_at - at) <= HAS_M:  # it has gone along to there
            memory.kilos = now.held.at, kg
    part = bool(count) or (was is not None and bool(_slides_off(was)))
    goes_on = await asyncio.to_thread(anew.goes_on, body, now, at, part)
    return Short(f"{said} {back}, took {body.took:.1f} s.{count} {goes_on}")


def _why(grip: _Grip, closed: v.Arm, was: Held | None, open_m: float) -> str:
    """What the looks so far, and the arm, tell of a grip that did not hold: no more than two
    reasons, with their numbers, or nothing where they know none."""
    if was is None:
        if not any(look is not None for look in grip.looks):
            return ""
        ahead = DEEPER_M * matrix(closed.turn)[:, 0]
        if (under := between(grip.looks, closed.at + ahead, closed.turn, open_m)) is not None:
            past = 1000 * (DEEPER_M - under.had_m)
            if past > 0:
                return f" By the looks so far it begins only {past:.0f} mm past that point."
        return " By the looks so far nothing stood between the pads there."
    why = []
    if bad := _slides_off(was):
        why.append(bad)
    if off := _off_balance(was):
        why.append(f"it balances {off}")
    if (had := 10 * v.SHALLOW_CM) > 1000 * was.had_m:
        why.append(
            f"it reached {1000 * max(0.0, was.had_m):.0f} mm back from the tool point there, and "
            f"under {had:.0f} it often slips out"
        )
    if grip.newtons >= HEAVY_KG * v.G_M_S2:
        low = ""
        if not off and was.beside is not None and was.beside[1] > NEAR_M:
            low = f" and balances {100 * was.beside[1]:.0f} cm lower than the pads had it"
        why.append(f"it weighs about {grip.newtons / v.G_M_S2:.1f} kg{low}")
    return f" By the looks so far {', and '.join(why[:2])}." if why else ""


def _slides_off(held: Held) -> str:
    """The worst about a grip by the looks, with its numbers, where such grips mostly fail, or
    nothing. How far beside it the thing balances is told with the way to there, and not here."""
    rated = held.rated()
    return "" if rated is None or rated.rate >= named.FAIR else named.why(rated, whole=False)


def _over(body: Body, newtons: float, held: Held | None) -> str:
    """How to set over something of so much weight from where the hand is round it."""
    hops = f"{_hops(body)}{_lies(body, held)}"
    if newtons < PUSHED_KG * v.G_M_S2 or (held is not None and held.tall_m < TALL_M):
        return hops
    if held is None:
        return f"{hops} If it stands over {100 * TALL_M:.0f} cm high, {PUSHES}"
    return f"{hops} It stands {100 * held.tall_m:.0f} cm high, so {PUSHES}"


def _hops(body: Body, place: int | None = None) -> str:
    """How what the hand has closed on is set over from here: the hops themselves where it has a
    place, this one or the next that `room` found for it, and else how they are written."""
    if (n := bring.next_place(v._memory(body.ctx)) if place is None else place) is not None:
        here, to = body.arm.leaves()[0], bring.unturned(body, n)
        if to is not None and np.linalg.norm((to - here)[:2]) >= v.ARRIVED_M:
            its = Hop.model_validate(dict(zip("xyz", map(float, to), strict=True)))
            return f"low hops to place {n}: {ready(here, its)}."
    return HOPS


def _lies(body: Body, held: Held | None) -> str:
    """The surer way over a wall for what stands so tall that from above the palm keeps the pads off
    its middle. A box of 1 kg, 18 cm high, came behind a wall in 7 of 12 tries that laid it down
    first, and in 1 of 12 by hops (`tip_over`). Of 4 hops over a wall in our practice flights and in
    a test none set one down standing. Along its shorter side it comes to lie too wide. A pilot who
    was told so without numbers made some up, and was refused three times for them."""
    if held is None or held.tall_m / 2 <= PALM_M + HALF_M or held.tall_m <= held.thing.length:
        return ""
    said = " Over a wall hardly anything so tall came by a hop."
    tips, why = lays_down(body, held.thing)
    if tips is None:
        no = f", but {why}" if why else ", and by the looks so far no call for that goes here"
        return f"{said} If it may lie there, it has to be tipped over first{no}."
    up = float(body.arm.leaves()[0][2]) + OVER_IT_M
    steps = [
        {"verb": "gripper", "params": {"action": "open"}},
        {"verb": "move_tool", "params": {"z": round(up, 3)}},
        {"verb": "observe"},
        {"verb": "tip_over", "params": tips},
        {"verb": "observe"},
    ]
    return (
        f"{said} If it may lie there, lay it down first, and take it by its middle then: "
        f"{call('robot_run_verbs', steps=steps)}."
    )


def _leans(turn: np.ndarray) -> bool:
    """Whether a hand turned like this leans over one of its fingers, so that what it holds lies on
    that one and does not slide out (`verbs.SLIDE_LEAN`)."""
    return abs(float(matrix(turn)[2, 1])) > v.SLIDE_LEAN


def _bears_n(body: Body) -> float:
    """What hangs in the hand, newtons, as far as the arm knows by now."""
    weight = v._memory(body.ctx).weight
    return (body.arm.load_n or 0.0) if weight is None else weight[1]


class _Ends(Exception):
    """Ends a way that nothing has stopped, so what is known of all that stands there still holds:
    what the hand lifts bears down on it as something heavy does, or is back where it was."""


async def _up(
    body: Body,
    metres: float,
    looks: Sequence[Any],
    closed: v.Arm,
    lift_cm: float | None = None,
) -> bool | str | Leant:
    """Straight up with what the hand has closed on, and whether it got there. What is so heavy that
    it would slide out of a hand that does not lean goes no further, and is set back at once: then
    how the hand is to lean under it as it lifts that by `lift_cm`, or what to say of it where no
    lean bears it. That may show only on a later lift, where the pads had not got it before, or its
    far end has come up as well.

    The lift ends with the arm standing where it was sent, its drives holding the weight up. So the
    thing comes down where it was, and the arm goes on without giving way. What hardly rose, since
    the pads slid up on it, reads as less than it weighs."""
    grows, began, memory = 0, closed.leaves()[0], v._memory(body.ctx)
    first = memory.weight is None
    even, many = (AT_SPEED, 1) if first else (EVEN_STEPS, GROWS_STEPS)
    fast = not first and _bears_n(body) <= LIGHT_KG * v.G_M_S2

    def heavy(body: Body) -> bool:
        nonlocal grows
        bears = (body.arm.load_n or 0.0) - float(body.felt[2])
        grows = grows + 1 if body.even >= even and bears >= HEAVY_KG * v.G_M_S2 else 0
        if grows >= many:
            raise _Ends
        return False

    to, end = body.arm.leaves()[0] + metres * v._Z, TOUCHED
    for until in (heavy, None):  # what it only seemed to bear on the way ends that once
        if until is None:
            here = body.arm.leaves()
            left = max(0.0, float(to[2] - here[0][2]))
            to = here[0] + await asyncio.to_thread(_rises, body, left, here) * v._Z
        hangs = math.inf
        with suppress(_Ends):
            end = await body.line(to, speed=ON_M_S if fast else LIFT_M_S, until=until)
            if end == LOST:
                last = body.arm.at if body.held_at is None else body.held_at
                raise body.ran_shut(float(last[2] - began[2]), closed.thin)
            hangs = -float((await body.still())[2])
        if hangs > v.LOAD_NEAR_N and body.arm.holds:
            memory.weight = None
            await body.lift(0.0, speed=LIFT_M_S, began=began)  # which tells the drives of it
        elif memory.weight is None and body.arm.holds:
            memory.weight = body.arm.t, (body.arm.load_n or 0.0) + hangs
            memory.weighed |= round(memory.weight[1] / v.G_M_S2, 1) >= 0.1
        if body.arm.holds and _bears_n(body) >= HEAVY_KG * v.G_M_S2:
            rose = 100 * float(body.arm.at[2] - began[2])
            if not first or rose > LIFT_CM:
                back = f"set it back from {rose:.0f} cm up"
                body.done.append(f"{back}, where it bore more than at first")
            return await _sets_back(body, looks, closed, lift_cm)
        if end != TOUCHED:
            break
    up_there = float(to[2] - body.arm.at[2]) <= v.ARRIVED_M
    return end == THERE or (up_there and v._drifts(body.arm) != 0.0)  # it turns there still


async def _sets_back(
    body: Body, looks: Sequence[Any], closed: v.Arm, lift_cm: float | None
) -> str | Leant:
    """Put what is too heavy down where it stood, the hand still closed on it, and what to say. Or
    how the hand leans as it lifts it from there, where it is to go up by `lift_cm` and such a hand
    bears it by this grip."""
    memory, (start, turn, _) = v._memory(body.ctx), closed.leaves()
    newtons, gap_mm = _bears_n(body), body.arm.gap_mm
    memory.kilos = closed.at, newtons / v.G_M_S2
    known = memory.looks, memory.touched, memory.grip, memory.hopped, memory.taken
    end = await body.line(body.arm.leaves()[0] - EASES_M * v._Z, speed=SOFT_M_S)
    stays = end != THERE and not v._drifts(body.arm)
    stays = stays or float((await body.still())[2]) > STAYS_N
    speed = SOFT_M_S if body.arm.at[2] - start[2] < SOFT_M else LIFT_M_S

    def seated(body: Body) -> bool:
        if body.arm.at[2] - start[2] <= SEATED_M:
            raise _Ends
        return False

    if end != LOST:
        with suppress(_Ends):
            end = await body.line(start - PRESSES_M * v._Z, speed=speed, until=seated)
        await body.still()  # fingers that have lost it run shut for some steps
    if end == LOST or await body.tells() == LOST:
        memory.weight = None
        raise Gone("", f"it slipped out as it was weighed, with about {newtons / v.G_M_S2:.1f} kg")
    # it came down where it had stood, which has moved nothing else
    memory.looks, memory.touched, memory.grip, memory.hopped, memory.taken = known
    if closed.gap_mm - gap_mm >= SHUTS_ON_MM:
        body.done.append(f"the fingers shut on to {gap_mm:.0f} mm as it rose")
    held = await asyncio.to_thread(between, looks, start, turn, gap_mm / 1000)
    if held is not None and held.caught:  # that is not its weight
        memory.kilos = None
    if lift_cm is not None and held is not None:
        leans = await asyncio.to_thread(_leans_under, body, looks, held, newtons, lift_cm)
        if leans is not None:
            body.done.append("heavy, so the hand leans")
            return leans
    if stays:  # so the pads slid on it
        memory.missed += ((closed.at, closed.turn),)
    memory.left = body.arm.leaves()[:2]
    what, do = await asyncio.to_thread(_fits, body, looks, held, newtons, stays)
    return (
        f"{v._capital(', '.join(body.done))}, not lifted: {what}. It is back where it was, in the "
        f"closed hand. {do} Took {body.took:.1f} s."
    )


def _fits(
    body: Body, looks: Sequence[Any], held: Held | None, newtons: float, stays: bool
) -> tuple[str, str]:
    """What the arm read of something too heavy for a hand that does not lean, which is closed on
    it, and what fits this grip on it. `stays`: it did not come along, but pushed back. A level hand
    whose pads slide on something heavy reads just so, and a hand that leans mostly has it: of 23
    such answers in our practice flights none had named that."""
    if (known := unfit(body, held, newtons)) is not None:
        return known
    kg = f"{newtons / v.G_M_S2:.1f} kg{'' if held is None else held.laden}"
    what = f"it weighs about {kg}, and on the way it would slide out of a hand that does not lean"
    if stays:
        why = "" if held is None else held.against
        why = f"it is caught, where {why}" if why else "something holds it that no look shows"
        what = f"it reads {kg}, but it did not come along: the pads slid on it, or {why}"
        if held is not None and (out := _out(body, held)):
            return what, out
    elif held is None or held.leans is None:
        what = f"it weighs about {kg}, if not more, or something holds it down"
    leans = v._memory(body.ctx).level is not None  # it has just tried that
    if held is not None and not leans and (lean := _bears(body, looks, held, newtons)):
        return what, lean
    if held is not None and (there := _better(body, held, newtons / v.G_M_S2) or _nearer(held)):
        return what, there
    over = f"From right here it can be set over by {_over(body, newtons, held)}"
    return what, over if stays else f"{over} With lean 0 `take` lifts it all the same."


def _off_balance(held: Held) -> str:
    """How far beside the pads it balances for sure, and which way, or nothing where that is no
    more than a level hand bears (`HALF_M`), or not known."""
    if held.beside is None or abs(far := held.beside[0]) <= HALF_M + held.unsure_m:
        return ""
    return f"{100 * abs(far):.0f} cm further {ways_of(far * held.level[:2])}"


def _nearer(held: Held) -> str:
    """The call that measures a part of a thing which is nearer to where it balances, if it does so
    far beside the pads and a look shows such a part."""
    if held.beside is None or not (off := _off_balance(held)):
        return ""
    other = held.other(abs(held.beside[0]))
    return f"It balances {off}, so take it there: {other}." if other else ""


def unfit(
    body: Body, held: Held | None, newtons: float, place: int | None = None
) -> tuple[str, str] | None:
    """What keeps a closed hand from bearing something so heavy, however it leans, as far as the
    looks show that, and what comes next: it is caught, or by its marks no such grip has borne that.
    `place`: where it is to go, if that is known.

    The advice was one for all of it once: `hop`, or a lean. In our practice flights an LLM named
    one in 69 of 331 takes, 30 degrees 41 times and 0 28 times, and one of these held: most of what
    it had there was round, or lay under something."""
    if held is None:
        return None
    kg = f"{newtons / v.G_M_S2:.1f} kg"
    if caught := held.caught:
        what = f"it reads {kg}, but that is not its weight: {caught}"
        return what, _out(body, held) or "What lies on it goes first."
    rated = held.rated(newtons / v.G_M_S2)
    if rated is None or rated.marks.holds >= BEARS:
        return None
    slides = "so heavy it slides out of such a grip though the hand leans"
    what = f"it weighs about {kg}{held.laden}, and {slides}: {named.why(rated)}"
    if there := _better(body, held, newtons / v.G_M_S2) or _nearer(held):
        return what, there
    if other := held.other():
        return what, f"Two flat, upright sides hold it, and it has such a part: {other}."
    no = "No look shows such a part of it with two upright sides."
    return what, f"{no} It can be set over by {_hops(body, place)}"


def _better(body: Body, held: Held, kg: float) -> str:
    """The calls that take a thing by another of the numbered grips on it, the best of those that
    bear what it weighs, or nothing: none that has failed already, and any near one that has is
    rated lower for it (`AFTER`). It stands where it was, so they hold as they were told."""
    points, mine, memory = np.asarray(held.thing.points), held.rated(kg), v._memory(body.ctx)
    some, best, goes = memory.grips, BEARS, None
    failed = [at for at, _ in memory.missed]
    here = [one.size for one in some if np.linalg.norm(one.at - held.at) <= HAS_M]
    for one in some:
        if any(float(np.linalg.norm(at - one.at)) <= HAS_M for at in failed):
            continue
        on_it = one.size is not None and any(one.size is its for its in here)  # all of it, as told
        on_it = on_it or float(np.linalg.norm(points - one.at, axis=1).min()) <= AGAIN_M
        now = replace(one.rated, marks=replace(one.rated.marks, kg=kg)).after(failed)
        its = held.study.leant(now)
        if not on_it or its is None or its.marks.holds < best:
            continue
        if mine is None or not grips.alike(its, mine):
            best, goes = its.marks.holds, one
    if goes is None:
        return ""
    steps = [
        {"verb": "gripper", "params": {"action": "open"}},
        {"verb": "take", "params": {"grip": goes.number}},
        {"verb": "observe"},
    ]
    return f"Grip {goes.number} should bear that: {call('robot_run_verbs', steps=steps)}."


def fits_lean(held: Held, newtons: float) -> bool:
    """Whether a hand that leans bears something so heavy by this grip, as far as the looks show
    that: near enough to where it balances, and by its marks such a grip does."""
    if (rated := held.rated(newtons / v.G_M_S2)) is None:
        return False
    its = held.study.leant(rated)
    upright = abs(tilt(held.turn)) < math.radians(LEANT_DEG)  # or it leans already
    return upright and its is not None and its.marks.holds >= BEARS


def _leans_under(
    body: Body, looks: Sequence[Any], held: Held, newtons: float, lift_cm: float
) -> Leant | None:
    """How the hand leans as it lifts what it is closed on, so that one finger is partly under that,
    or None where by the looks it would not bear it so, or has no way to."""
    if unfit(body, held, newtons) is not None or not fits_lean(held, newtons):
        return None
    lean, here = Params.model_validate({"lean": LEAN_DEG}), body.arm.leaves()[0]
    try:
        return _leant(body, lean, here, max(lift_cm, LEANS_CM), looks)
    except (Short, v._No):
        return None


def _bears(body: Body, looks: Sequence[Any], held: Held, newtons: float) -> str:
    """How a hand that leans bears what this one is closed on, from right here or from deeper, or
    nothing (`fits_lean`). And the arm has to get there."""
    under_m, fingers, deeper = held.over_m, matrix(held.turn)[:, 0], 0.0
    if under_m > grips.UNDER_M[1]:
        deeper = min(under_m / max(-float(fingers[2]), HALF_UP), PALM_M - held.palm_m())
    there = replace(held, at=held.at + deeper * fingers)
    if deeper < 0 or not fits_lean(there, newtons):
        return ""
    lean = Params.model_validate({"lean": LEAN_DEG})
    try:
        _leant(body, lean, body.arm.leaves()[0] + there.at - held.at, LEANS_CM, looks)
    except (Short, v._No):
        return ""
    under = "a finger partly under it holds it"
    if not deeper:
        here = "The pads have enough of it here, where it balances"
        return f"{here}, so {under}, from right here: {call('take', lean=round(LEAN_DEG))}."
    x, y, z = (round(float(a), 3) + 0.0 for a in there.at)
    steps = [
        {"verb": "gripper", "params": {"action": "open"}},
        {"verb": "take", "params": {"x": x, "y": y, "z": z, "lean": round(LEAN_DEG)}},
        {"verb": "observe"},
    ]
    return (
        f"It balances {100 * under_m:.0f} cm lower than the pads have it. From deeper {under}: "
        f"{call('robot_run_verbs', steps=steps)}."
    )


def _out(body: Body, held: Held) -> str:
    """The call that draws what is caught out along its own line, if the hand has an end of
    something long and the arm can go that way."""
    here, line = body.arm.leaves()[0], held.line
    if line is None or abs(float((here[:2] - held.thing.middle) @ held.way)) < HALF_M:
        return ""
    for by in DRAWS_M:
        with suppress(v._No):
            body.goes(here + by * line)
            x, y, z = (round(float(a), 3) + 0.0 for a in here + by * line)
            pull = call("pull", x=x, y=y, z=z, by_cm=round(100 * by))
            return f"Draw it out along its own line: {pull}."
    return ""


def _leant(body: Body, p: Params, to: np.ndarray, lift_cm: float, looks: Sequence[Any]) -> Leant:
    """The hand as it leans at the top, how far what it takes goes beside it on the side that goes
    down, how high it is lifted: as far as that needs where nobody says. And what the hand would
    stand in as it leans, where by the looks it has room to neither side. Raises `Short` where the
    arm cannot, before it moves."""
    turn, half_m = body.arm.leaves()[1], v.OPEN_MM / 2000
    if not body.arm.closed:
        half_m = body.arm.gap_mm / 2000
    its = Between(looks, to, turn, 2 * half_m)
    met = dict[float, str]()

    def out(tilt: float) -> tuple[float, float, float]:
        goes_m = its.goes[int(tilt > 0)]
        far = 0.0 if goes_m > WIDE_M else max(0.0, goes_m + BESIDE_M - FINGER_M)
        rolls = (max(half_m, far) + FINGER_M) * math.sin(abs(tilt))
        needs = 100 * (rolls - NOD_M)
        if p.lift_cm is not None and p.lift_cm < needs and far > half_m:
            raise v._No(
                f"what it closes on goes {100 * goes_m:.0f} cm beside the hand and down as that "
                f"leans, so it needs lift_cm {math.ceil(needs)}"
            )
        return far, max(lift_cm, needs) if p.lift_cm is None else lift_cm, rolls

    def lays(tilt: float) -> list[Lay]:
        far, high, _ = out(tilt)
        over = to + np.array([0.0, 0.0, high / 100 + NOD_M])
        up = rolling(over, leaning(turn, tilt), speed=LIFT_M_S, half_m=max(half_m, far))
        return [straight(to, turn), up]

    def meets(tilt: float, end: Begin) -> str:
        """Up there, and as it has just leaned."""
        at, leant, q = end
        rolled = np.array([*to[:2], min(at[2], to[2] + out(tilt)[2])])
        met[tilt] = its.meets(at, leant, q) or its.meets(rolled, leant)
        return met[tilt]

    try:
        side = body.leans_over(p.lean or 0.0, lays, p.speed, meets)
    except v._No as no:
        raise Short(f"Not moved: {no.wrong}. Lean it less, or not at all.") from None
    far, high, _ = out(side)
    return leaning(turn, side), far, high, met[side]


async def _stopped(
    body: Body, start: np.ndarray, to: np.ndarray, turn: np.ndarray, looks: Sequence[Any]
) -> str:
    """What is known of what stopped the open hand on its way in. It closes there if that was the
    palm on the thing itself, which is as high there by the looks: no hand gets deeper. Raises
    `Short` where it was something else so early that it does not close: it draws back from it."""
    at, way = body.arm.at, (to - start) / float(np.linalg.norm(to - start))
    early = float(np.linalg.norm(to - at))
    was = await asyncio.to_thread(between, looks, to, turn, v.OPEN_MM / 1000)
    if was is not None and abs(was.palm_m() - early - PALM_M) <= STANDS_M:
        return f"its palm came upon the thing {100 * early:.1f} cm before the point"
    met = await asyncio.to_thread(stands, looks, to, turn)
    if early < EARLY_M:
        said = f"something stopped it {100 * early:.1f} cm before the point"
        return f"{said}, where by the looks so far {met}" if met else said
    hard = f", with {-float(body.felt @ way):.0f} N" if body.joint else ""
    said = (
        f"Not closed: something stopped the open hand {100 * early:.1f} cm before the point, at "
        f"{v._numbers(at)}{hard}."
    )
    what = f"By the looks so far {met}." if met else "No look so far shows what stands there."
    back = await anew.draws_back(body, at)
    seen = await anew.look(body)
    now = None
    if seen is not None:
        now = await asyncio.to_thread(anew.find, seen, was, to, turn, v.OPEN_MM / 1000)
    goes_on = await asyncio.to_thread(anew.goes_on, body, now, to, True)
    v._memory(body.ctx).missed += ((to, turn),)
    raise Short(f"{said} {what} {back}, took {body.took:.1f} s. {goes_on}")


def _empty(body: Body) -> str:
    """Why nothing hangs in the hand, in half a sentence, or nothing where something seems to.
    Something may pull at a hand that has shut wholly, as what it leans on does, and that is nothing
    it has taken: something thin the wrist tells."""
    arm, pulls, apart = body.arm, body.bears(), f"its fingers are {body.arm.gap_mm:.0f} mm apart"
    if arm.holds:
        if pulls or arm.gap_mm <= v.OPEN_MM:
            return ""
        return f"{apart}, as wide as open, and nothing of 200 g or more hangs there"
    if pulls:
        thin = "" if arm.asks else ", the wrist reads nothing thin between them"
        return f"{apart}{thin}, and {pulls}"
    return apart if arm.asks else f"{apart}, and the wrist reads nothing thin between them"


async def _stays(body: Body, grip: _Grip) -> str:
    """What to do about something that does not come free however high the hand went with it, and
    what holds it down as far as that is known. Something of 0.9 kg that had tipped in 8 grips came
    by the named `hop` to within 3 cm of a place 15 cm on in 6 of them, and up by the same grip once
    more in none. Something hollow of 1.5 kg did not come there by it, in 2 tries."""
    closed, looks = grip.closed, grip.looks
    assert closed is not None
    count, took = _again(body, grip), f"Took {body.took:.1f} s."
    if draws := await asyncio.to_thread(edges.comes_out, body):
        return f"{took}{count} {draws}"
    was, now = closed.gap_mm, body.arm.gap_mm
    down = call("robot_run_verbs", steps=[{"verb": "set_down"}, {"verb": "observe"}])
    if now < TURNED * was:
        return (
            f"It seems to have turned until its wall lies along the pads, {was:.0f} mm apart as "
            f"they closed and {now:.0f} mm now, and its other side is still down. {took}{count} "
            f"So put it down and look, and take it by its wall, the hand leaning as that: {down}."
        )
    weight = v._memory(body.ctx).weight
    held = await asyncio.to_thread(between, looks, closed.at, closed.turn, was / 1000)
    if weight is not None and weight[1] >= HEAVY_KG * v.G_M_S2:
        what, do = await asyncio.to_thread(_fits, body, looks, held, weight[1], True)
        return f"{v._capital(what)}. {took}{count} {do}"
    if held is not None and held.caught:
        do = _out(body, held) or f"What lies on it goes first. Put it down and look: {down}."
        return f"{v._capital(held.caught)}. {took}{count} {do}"
    what = "An end or a side of it still stands, or it is fixed and the pads slid on it."
    if held is not None and (off := _off_balance(held)):
        what = f"It balances {off}, and that side of it still stands."
    return f"{what} {took}{count} So: {down}."


take = movement(run)
