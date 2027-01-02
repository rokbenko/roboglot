"""Take what the hand holds up and across, and stop where it first meets something.

In 1,200 episodes that others recorded of RoboLab's own arm 181 were lost, and 36 of those on the
way, most of them because what was carried met something. Between the first push that could be read
and the loss lay three steps and more in 124 of 149 cases, so an arm that stops at that push mostly
still holds what it carried. A plain move goes on to its end and says so afterwards.

What the pictures have shown on its way is no reason to find out by a touch: `over.in_the_way` looks
at that before it sets out, with what hangs from the hand, and says from which height on it goes.

What is heavy slides out of the pads while the hand moves. It all but stops where the hand leans
over one finger, which then lies partly under it (`SLIDE_LEAN` in `verbs.py` has the count). How far
to lean is the caller's to say. Where nobody does, it leans by itself under what is heavy, if the
grip bears that (`take.fits_lean`), and else does not set out. The arm's reach decides over which of
the two fingers. It leans to the end and beyond: levelled in the air, 0.9 kg slid by another 16 mm,
so `set_down` does that once the lower side stands."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    angle_between,
    base_for_point,
    matrix,
    pad_forward,
)
from roboglot_robolab.movements import bring, into, placed
from roboglot_robolab.movements.body import (
    BLOCKED,
    LOST,
    OFF_M,
    OFF_M_S,
    THERE,
    TOUCHED,
    Body,
    Lay,
    Short,
    call,
    half_round,
    leaning,
    lower_side,
    movement,
    shorter,
    straight,
    tilt,
    touch,
    turning,
    ways_of,
)
from roboglot_robolab.movements.grips import HEAVY_KG, LEAN_DEG
from roboglot_robolab.movements.hangs import how_it_hangs, known
from roboglot_robolab.movements.held import between
from roboglot_robolab.movements.hop import Params as Hop
from roboglot_robolab.movements.hop import ready
from roboglot_robolab.movements.over import (
    ANYWAY,
    Free,
    Pose,
    Stands,
    in_the_way,
    way_home,
)
from roboglot_robolab.movements.set_down import goes_in
from roboglot_robolab.movements.take import fits_lean, unfit

SPEED_M_S, LIGHT_M_S, MOST_M_S, DOWN_M_S = 0.2, 0.3, 0.5, 0.1
"""How fast it goes where nobody says, and with what weighs less than `HEAVY_KG` as far as the arm
knows, at the most, whatever is named, and on the way down at its end, where something may stand. In
our flights on RoboLab's own simulator what was lighter than that began to slip from between the
pads once in 180 s at about 0.2 m/s, in 62 grips, and never in 18 s at about 0.3, in 12. In our
practice flights 3 chains of calls were refused whole for a speed over the most, and nothing of them
went."""
TOUCHES_N = 2.0
"""From how much push against its way a carry has touched something. On our practice engine it met
26 things at 20 cm/s of which it had not been told, 24 of 0.05 to 1 kg and 2 thin boards. From 5 N
on it told 3 of them and from 2 N on 15, and of the 12 that weighed 0.25 to 0.6 kg it knocked over 5
and not 9. Of 1,044 carries that others recorded of RoboLab's own arm, with nothing within 1 cm of
what it held, 5 N would have stopped 5 and 2 N 11."""
EVEN_STEPS = 3
"""A push counts as a touch where the arm was sent on evenly for so many steps before. At a bend or
a change of speed the arm's own weight reads as much: in those recordings no bound under 30 N was
right there 49 times of 50. On even ways 5 N were read without a touch in 3 of 644 carries."""
STANDS_N = 1.5
"""What pushes level on the hand from here on, once it is at its place, stands there: where the arm
slows down no touch is told. On our practice engine that told all of 20 low walls that only the
thing had met, which pushed with 1.8 to 5.6 N, and none of 20 free ends. From 2.5 N on it would have
told 6. It has to push by so much more than the hand read in free air just before as well
(`Body.usual`): at calm ends of 61 carries that others recorded RoboLab's own arm read more than
this in 12, with nothing there, and in 1 of them by so much more than before. And not by that alone,
for some of what it read before is what the arm trails by, which is gone once it stands."""
LOOKS, LAST, QUIET_N = 6, 3, 0.5
"""How many looks it has for that and how many of the last have to read it, and under how little,
twice running, it needs no more. A hand that has just turned back from its lean still sways: with
0.6 to 1.4 kg in it, it read over 1.5 N at the first look in 6 of 25 free ends, 3.7 at the most, and
under that at the second. And at a wall the arm still comes on by then: at 5 of 18 it read under 1.5
N at the first look, and in another run at 2 at the second too, where 1.6 to 3.2 N stood in the
end."""
LESS_DEG, LOWER_M = 5.0, 0.05
"""Where the arm has no way, one with less of a lean and one less high are looked for in such steps,
only to say what would go."""
WAYS = 3
"""How many other ways a refusal names, at the most."""
STARTS_S, SLID_M = 1.0, 0.05
"""What a way takes over its length by its speed: seven with 0.8 kg and more in our practice flights
took 0.6 to 1.1 s more. And how far a thing may slide down in the hand and still get there: on our
strict engine it was 4.3 cm at the most in the 8 of 13 such ways that got there."""
HOPS = " Or stand it 5 to 10 cm beside that, and go over it in one `hop`."
"""What is heavy slides by the second, and one quick hop is over sooner than any way at this pace:
22 of 24 with 1 kg came over a wall of 19 cm that began 7 cm beside it (`hop`)."""
ANGLES = ("yaw", "pitch", "roll")
LEVEL_OUT, IN_FRONT, LEVEL_IN = "level out", "down in front", "level in"
"""What the parts of the way are called by which it comes out from under something, and goes to a
place that something hangs over (`into.py`)."""
ASLANT = "down aslant"
"""And the last one to a place that the arm does not get over as high as it goes before."""
HIGHER_M = 0.05
"""So much higher than before what the hand holds goes over something that the looks had it free of
and that it has met."""
LEVEL_PARTS = 3
"""At so many places of the level way in the arm behind the hand is held against the looks."""


class Params(v._Params):
    place: int | None = Field(None, ge=1)
    x: float | None = None
    y: float | None = None
    z: float | None = None
    yaw: float | None = Field(None, ge=-360, le=360)
    pitch: float | None = Field(None, ge=-90, le=180)
    roll: float | None = Field(None, ge=-180, le=180)
    speed: float = Field(LIGHT_M_S, ge=0.05, json_schema_extra={"maximum": MOST_M_S})
    lean: float | None = Field(None, ge=0.0, le=45.0)
    anyway: bool = False


CARD = (
    "Carry what the hand holds over a place that `room` numbered, turned as it goes there, so high"
    " that it clears what the looks show, or level in under a board. Without place: up to z, to x,"
    " y, turning to yaw, pitch, roll, a lower z last; what you leave out stays. It stops at a "
    "touch, but what is light gives way unfelt. If the looks show something in the way it stays, "
    "unless anyway. speed: 0.3, heavy 0.2. lean: as `take` did, or 30 over 0.65 kg."
)


class _Part(NamedTuple):
    """One part of the way: up, across, or down."""

    name: str
    at: np.ndarray
    turn: np.ndarray
    lay: Lay
    level: Lay
    """The same way for a hand that does not lean: to what it is levelled where it is stopped."""


class _Meets(touch):
    """The rule that ends a carry, and what it felt."""

    def __call__(self, body: Body) -> bool:
        return super().__call__(body) and body.even >= EVEN_STEPS

    def __str__(self) -> str:
        """`back with 12 N`: what the rule went by, and to which side the most of it pushes."""
        return _met(self.push, self.pushes)


def _goal(body: Body, p: Params) -> v._Goal:
    """The place and the turn that were asked for, as `move_tool` reads them. A hand that leans
    already goes by the turn that it is to have where it lets go."""
    (x, y, z), turn, _ = body.arm.leaves()
    to = [now if asked is None else asked for now, asked in ((x, p.x), (y, p.y), (z, p.z))]
    turn, named = body.level() or (turn, v._memory(body.ctx).angles)
    if p.yaw is None and p.pitch is None and p.roll is None:
        return v._Goal(np.array(to), turn, named or v.angles_of(turn), p.speed)
    place = dict(zip("xyz", to, strict=True))
    asked = v.MoveToolParams(**place, yaw=p.yaw, pitch=p.pitch, roll=p.roll)
    return v._goals(body.arm, [asked], named, turn)[0]


def _planned(body: Body, p: Params, bend: np.ndarray | None = None) -> list[_Part]:
    """The parts of the way, each as it will be flown, or what the kinematics say where the arm
    cannot go there. The hand leans over the finger that is lower already, if either is and the arm
    can, else over the other, and over the same one all the way. Half a turn goes the other way
    round where the arm cannot the shorter, as in `move_tool`. From `bend` on it comes down aslant,
    turned by then."""
    goal, (here, turn, _) = _goal(body, p), body.arm.leaves()
    to = goal.at if bend is None else bend
    over, upright = np.array([*here[:2], to[2]]), (body.level() or (turn, None))[0]
    unknown = body.arm.holds and v._memory(body.ctx).weight is None

    def parts(side: float, lean: float) -> list[_Part]:
        there, then = leaning(turn, lean), leaning(goal.turn, lean)
        up = turning(over, there, speed=p.speed, clear=OFF_M if unknown else 0.0)
        about = side * shorter(there, then)
        across = straight(to, then, about if half_round(there, then) else None)
        level = straight(to, goal.turn, about if half_round(upright, goal.turn) else None)
        down = straight(goal.at, then), straight(goal.at, goal.turn)
        return [
            _Part("up", over, there, up, straight(over, upright)),
            _Part("across", to, then, across, level),
            *([] if bend is None else [_Part(ASLANT, goal.at, then, *down)]),
        ]

    def lays(side: float, lean: float) -> list[Lay]:
        return [part.lay for part in parts(side, lean)]

    refused: v._No | None = None
    for side in (1.0, -1.0) if half_round(upright, goal.turn) else (1.0,):
        try:
            return parts(side, body.leans_over(p.lean or 0.0, partial(lays, side), p.speed))
        except v._No as no:
            refused = refused or no
    assert refused is not None
    raise refused


def _gets_down(body: Body, p: Params, z: float, way: bring.Goes, free: Free | None) -> list[Any]:
    """Raises `v._No` where the arm has no way to where the call takes the hand, or none straight
    down from there to so high, and back out: how it is folded by then decides that, and not the
    place alone. Of the first 7 numbered places that our practice flights reached, 1 could not be
    gone down to. On a level way in the arm is held against the looks as well: it comes in under
    something behind the hand. Returned are its joints on that, or else over the place."""
    begins = body if way.out is None else bring.stood_at(body, way.out)
    goal, speed = _goal(begins, p), min(p.speed, MOST_M_S)
    begin = begins.goes_by([part.lay for part in _planned(begins, p, way.bend)], speed)
    if way.front is None or way.inside is None:
        try:
            goes_in(body, begin, z, goal.turn)
        except v._No:
            low = f"over that place the arm does not get straight down to z {z:.2f}"
            raise v._No(f"{low} with the hand at pitch {round(goal.angles[1])}") from None
        return [begin[2]]
    stands, rows = np.array([*way.inside[:2], z]), []
    shares = np.linspace(0.0, 1.0, LEVEL_PARTS)[:, None]
    for at in (*(way.front + shares * (way.inside - way.front)), stands):
        try:
            begin = begins.goes_by([straight(at, goal.turn)], speed, begin)
        except v._No:
            raise v._No("the arm does not get level in there with the hand turned so") from None
        rows.append((0, begin[2]))
    if free is not None and begin[2] is not None and (met := free.arm_meets(rows)) is not None:
        raise v._No(f"on the level way in {met}")
    return [q for _, q in rows]


def gets_level(body: Body, at: np.ndarray, angles: v.Angles, way: into.Into) -> list[Any] | None:
    """The joints of the arm as it goes from where it stands in front of a place and by that way
    level in, and down to where the thing stands with the tool point `at` and the hand turned so.
    None where it does not get there."""
    front, here = way.front(at), body.arm.leaves()[0]
    asked = dict(zip("xyz", map(float, front), strict=True))
    asked |= dict(zip(("yaw", "pitch", "roll"), map(float, angles), strict=True))
    asked["z"] = max(asked["z"], float(here[2]))
    goes = bring.Goes(asked, None, front, way.inside(at))
    try:
        p = Params.model_validate({**asked, "lean": 0.0})
        return _gets_down(body, p, float(at[2]), goes, None)
    except v._No:
        return None


def _way(body: Body, parts: Sequence[_Part]) -> list[Pose]:
    """The poses of a way from where the hand is by all of these parts."""
    at, turn, _ = body.arm.leaves()
    way = [(at, turn)]
    for part in parts:
        if half_round(way[-1][1], part.turn):  # by the side on which it will be flown
            way.append(part.lay((*way[-1], None))[0](0.5))
        way.append((part.at, part.turn))
    return way


def _level(way: bring.Goes, last: _Part, goal: v._Goal) -> list[_Part]:
    """The parts in front of a place that something hangs over: down, and then level in."""
    some = (IN_FRONT, way.front), (LEVEL_IN, way.inside)
    return [
        _Part(name, at, last.turn, straight(at, last.turn), straight(at, goal.turn))
        for name, at in some
        if at is not None
    ]


async def _from_under(body: Body, p: Params, slides: float) -> tuple[_Part, list[_Part]] | None:
    """The same way from where the hand comes level out from under something, if it does and that
    way is free: the part out, and the others. In our practice flights a hand that had taken
    something under a board was refused two and three times running for that."""
    if (out := await asyncio.to_thread(bring.comes_out, body)) is None:
        return None
    with contextlib.suppress(v._No):
        begins = await asyncio.to_thread(bring.stood_at, body, out)
        parts = await asyncio.to_thread(_planned, begins, p)
        way = await asyncio.to_thread(_way, begins, parts)
        if not await asyncio.to_thread(in_the_way, body, way, slides=slides):
            return _comes_out(body, out), parts
    return None


def _up_into(body: Body, up: float) -> bool:
    """Whether the hand would go up into something by the last look, where nobody knows for sure any
    more what stands where: then no way is held against the looks. With something that it had taken
    under a board it went up into that so on our practice engine."""
    if up <= v.ARRIVED_M or Free.of(body) is not None or (free := Free.last(body)) is None:
        return False
    here, turn, _ = body.arm.leaves()
    return into.over_it(free, here, turn, up, body.arm) < up


def _comes_out(body: Body, out: np.ndarray) -> _Part:
    """The part level out from under what hangs over the hand."""
    turn = body.arm.leaves()[1]
    upright = (body.level() or (turn, None))[0]
    return _Part(LEVEL_OUT, out, turn, straight(out, turn), straight(out, upright))


def _slides(body: Body, way: Sequence[Pose], speed: float) -> float:
    """How far what the hand holds may have come down in it by the end of this way, if it is heavy.
    A hand that leans may hold it, but not for sure: of 0.9 kg one box came down by 1 mm and another
    by 4.5 cm, and the pictures had shown the wall that this one met."""
    weight = v._memory(body.ctx).weight
    if weight is None or weight[1] < HEAVY_KG * v.G_M_S2 or not body.arm.holds:
        return 0.0
    metres = sum(float(np.linalg.norm(b - a)) for (a, _), (b, _) in pairwise(way))
    return min(SLID_M, v._slides(weight[1]) * (metres / speed + STARTS_S))


def _met(push: np.ndarray, newtons: float) -> str:
    """The hand gives way to the side that it is pushed to."""
    return f"something pushed {ways_of(push)} with {newtons:.0f} N"


def _instead(body: Body, p: Params) -> str:
    """What to ask for where the arm cannot go as it was asked to, each laid out as it would be
    flown: leaning less, turning not at all or to another turn, not so high, or to a place near."""
    goal, z = _goal(body, p), float(body.arm.leaves()[0][2])
    less = np.arange(LESS_DEG * math.ceil((p.lean or 0.0) / LESS_DEG - 1), -1.0, -LESS_DEG)
    under = np.arange(goal.at[2] - LOWER_M, z, -LOWER_M)
    groups: tuple[Iterable[dict[str, Any]], ...] = (
        [{"lean": float(degrees)} for degrees in less],
        [dict.fromkeys(ANGLES)] if any(getattr(p, name) is not None for name in ANGLES) else [],
        v._other_turns(goal, held=_hold(body, [goal])[0], loaded=True),
        [{"z": round(float(height), 2)} for height in under],
        v._other_places(goal),
    )
    asks = [(kind, changes) for kind, group in enumerate(groups) for changes in group]
    asked = [p.model_copy(update=changes) for _, changes in asks]
    held = _hold(body, [_goal(body, ask) for ask in asked]) if asked else []
    ways: dict[int, str] = {}
    for (kind, changes), ask, ok in zip(asks, asked, held, strict=True):
        if ok and kind not in ways and len(ways) < WAYS:
            with contextlib.suppress(v._No):
                _planned(body, ask)
                out = None in changes.values()
                ways[kind] = "without yaw, pitch and roll" if out else f"with {v._named(changes)}"
    if not ways:
        return f"Nothing near it goes from here. {way_home(body, Free.of(body))[1]}"
    return f"It goes {', or '.join(ways.values())}."


def _hold(body: Body, goals: Sequence[v._Goal]) -> list[bool]:
    """Which of these the arm can hold, however it gets there, which is known at once."""
    ahead = pad_forward(body.arm.closure)
    mounts = np.array([base_for_point(goal.at, goal.turn, ahead) for goal in goals])
    turns = np.array([matrix(mount[3:]) for mount in mounts])
    return [bool(ok) for ok in kinematics._which_hold(turns, mounts[:, :3])]


def _heavy(body: Body, p: Params) -> float | str | None:
    """How far the hand is to lean under something that would slide out of an upright one on its
    way, where the grip on it bears that, and else what to do with it. None for what is lighter, or
    where the hand leans already. In our practice flights 27 of these ways were begun with 0.6 to
    1.4 kg: 22 lost it, 19 of them within 15 cm, and one LLM began the same one eight times
    running."""
    memory, (here, turn, _) = v._memory(body.ctx), body.arm.leaves()
    weight = memory.weight
    if weight is None or weight[1] < HEAVY_KG * v.G_M_S2 or not body.arm.holds:
        return None
    if body.level() is not None or abs(float(matrix(turn)[2, 1])) > v.SLIDE_LEAN:
        return None
    goes, hops = "With lean 0 it goes all the same.", ""
    if memory.grip is not None:  # it stands where the last look has it, and the hand closed on it
        held = between((memory.shown,), *memory.grip, body.arm.gap_mm / 1000)
        if (known := unfit(body, held, weight[1], p.place)) is not None:
            return f"Not moved: {known[0]}. {known[1]} {goes}"
        if held is not None and fits_lean(held, weight[1]):
            return LEAN_DEG
    x, y = (float(now if to is None else to) for now, to in zip(here, (p.x, p.y), strict=False))
    to = {"x": x, "y": y}
    if p.place is not None and (its := bring.unturned(body, p.place)) is not None:
        to = dict(zip("xyz", map(float, its), strict=True))
    if math.hypot(to["x"] - here[0], to["y"] - here[1]) > OFF_M:
        there = ready(here, Hop.model_validate(to))
        hops = f"Low hops lose less, once it stands and only as far as a wall: {there}. "
    return (
        f"Not moved: it weighs about {weight[1] / v.G_M_S2:.1f} kg, and in a hand that does not "
        "lean 22 of 27 such ways lost it in practice, most of them within 15 cm. "
        f"{hops}{goes}"
    )


def _leans(body: Body, p: Params) -> Params:
    """The same call with how far the hand is to lean on its way, where it does not say. Raises
    what to do with what is not carried so."""
    heavy = _heavy(body, p)
    if isinstance(heavy, str):
        raise Short(heavy)
    lean = 0.0 if body.level() is None else abs(tilt(body.arm.leaves()[1]))
    lean = math.degrees(lean) if heavy is None else heavy
    return p.model_copy(update={"lean": float(round(lean))})


def _asked_of(body: Body, p: Params) -> Callable[..., Any]:
    """What `bring` asks of every way to a place: whether the arm has it, down to where the thing
    stands."""

    def goes(way: bring.Goes, z: float, free: Free | None, body: Body = body) -> Any:
        return _gets_down(body, p.model_copy(update=way.asked), z, way, free)[-1]

    return goes


def _by_place(body: Body) -> Callable[..., Any]:
    """The same for a call that names a place and nothing else, and has not been sent."""
    p = Params.model_validate({"lean": 0.0})
    with contextlib.suppress(Short):  # what is too heavy to be carried so is told once it is sent
        p = _leans(body, Params.model_validate({}))
    return _asked_of(body, p)


def first_gets(
    body: Body, spots: Sequence[placed.Spot], its: placed.Held
) -> tuple[int | None, list[str]]:
    """The first of these places for which the hand sets out from here with what it holds, as `run`
    settles that before it moves, and what keeps it from those before."""
    return bring.first_gets(body, spots, its, _by_place(body))


def by_start(body: Body, number: int, its: placed.Held) -> str:
    """The calls that bring it to a numbered place by way of the start pose, if that goes."""
    return bring.by_start(body, number, its, _by_place(body))


async def run(body: Body, p: Params) -> str:
    here, memory = body.arm.leaves()[0], v._memory(body.ctx)
    again = p.model_dump(exclude_unset=True)
    light = memory.weight is not None and memory.weight[1] < HEAVY_KG * v.G_M_S2
    if "speed" not in p.model_fields_set and body.arm.holds and not light:
        p = p.model_copy(update={"speed": SPEED_M_S})
    if not (named := p.lean is not None):
        p = await asyncio.to_thread(_leans, body, p)
    place, goes = bring.Goes({}), _asked_of(body, p)
    if p.place is not None:
        place = await bring.over_place(body, p.place, goes)
        asked = place.asked
        p = p.model_copy(update=asked | p.model_dump(include={*asked}, exclude_none=True))
    p, quick = p.model_copy(update={"speed": min(p.speed, MOST_M_S)}), p.speed > MOST_M_S
    goal, lower = _goal(body, p), None
    if place.bend is None and goal.at[2] < here[2] - v.ARRIVED_M:
        # Across as high as it is, and down there. It was refused once, 27 times in a test and in
        # our practice flights, and the next call named the height that the hand had 24 times.
        lower, p = goal.at, p.model_copy(update={"z": float(here[2])})
        goal = _goal(body, p)
    if lower is None and place.inside is None and not _far(goal.at - here):
        raise Short("Not moved: the tool point is there already. `move_tool` turns the hand there.")
    try:  # in a thread, so that a heartbeat need not wait for the sums
        begins = body if place.out is None else bring.stood_at(body, place.out)
        parts = await asyncio.to_thread(_planned, begins, p, place.bend)
    except v._No as no:
        instead = await asyncio.to_thread(_instead, body, p)
        raise Short(f"Not moved: {no.wrong}. {instead}") from None
    way = _way(begins, parts)
    slides = _slides(body, way, p.speed)
    met = await asyncio.to_thread(in_the_way, body, way, slides=slides)
    out = None if place.out is None else _comes_out(body, place.out)
    up, asks = float(goal.at[2] - here[2]), not p.anyway and p.place is None
    asks = asks and (bool(met) or await asyncio.to_thread(_up_into, body, up))
    other = await _from_under(body, p, slides) if asks else None
    if other is not None:
        (out, parts), met = other, ""
    was = await asyncio.to_thread(known, body)
    if met and not p.anyway:
        hops = HOPS if slides and met.startswith("what stands") else ""
        raise Short(f"Not moved: {met}{hops} {ANYWAY}")
    body.shown = met
    first, last = (lower_side(part.turn) for part in (parts[0], parts[-1]))
    if lower is not None:
        down = straight(lower, parts[-1].turn), straight(lower, goal.turn)
        parts.append(_Part("down", lower, parts[-1].turn, *down))
    parts = [*([] if out is None else [out]), *parts, *_level(place, parts[-1], goal)]
    leans = f"leaning {p.lean:g} degrees {first}{'' if last == first else f' and then {last}'}"
    held, free = body.arm.holds, await asyncio.to_thread(Free.of, body)
    askew = " What the hand holds may sit askew in it now." if held else ""
    rises = f" Go straight up before anything else{', the lean named again' if named else ''}."
    on = partial(_higher, body, p, goal, None if p.place is None else (place, again), goes)
    began, _ = body.level() or (body.arm.leaves()[1], None)
    usual: np.ndarray = np.zeros(2)
    for name, at, turn, lay, level in parts:
        here, now, _ = body.arm.leaves()
        far, end = _far(at - here), THERE
        if not far and angle_between(now, turn) <= v.ARRIVED_RAD:
            continue
        if far and name == "up" and held and memory.weight is None:
            up = float(at[2] - here[2])
            if p.lean:  # at once, since until it leans what is heavy slides
                lifted = body.lift(up, speed=p.speed, turn=turn, clear=OFF_M)
            else:
                lifted = body.lift(min(OFF_M, up), speed=min(p.speed, OFF_M_S))
            end, lay = THERE if await lifted else BLOCKED, straight(at, turn)
        left = at - body.arm.leaves()[0]
        meets = _Meets(left, TOUCHES_N) if _far(left) else None
        where, metres, radians = lay(body.arm.leaves())
        if end == THERE:
            speed = min(p.speed, DOWN_M_S) if name == "down" else p.speed
            end = await body.way(where, metres, radians, speed=speed, until=meets)
            # where the last part only turns the hand it stays that of the one before, or none: the
            # least of the two counts, so it can only take back what the bound alone would tell
            usual = body.usual()[:2] if meets else usual
        # what is lost was last held firm there, and the hand went on until it was sure of that
        firm = body.held_at if end == LOST and body.held_at is not None else body.arm.at
        went = f"{100 * float(np.linalg.norm(firm - here)):.0f} cm {name}"
        went = went if far else "as the hand turned"
        if end == LOST:
            raise Short(f"What the hand held is gone, {went}.")
        if end == THERE:
            half = name == "across" and radians >= math.pi - v.HALF_TURN_RAD
            by = f" by way of {v._facing(where(0.5)[1], goal.angles)}" if half else ""
            if far:
                body.done += [went, f"the hand turned{by}"] if by else [went]
            elif name == "across":
                body.done.append(f"turned there{by}, where nothing is felt")
            began = level((here, began, None))[0](1.0)[1]
            continue
        if end == TOUCHED:
            why = f"Stopped at the first touch, {went}, at {v._numbers(body.arm.at)}: {meets}."
        else:
            newtons = body.against(at - here) if far else 0.0
            met = f": {_met(body.arm.at - at, newtons)}" if newtons >= STANDS_N else ""
            why = f"{body.stopped(went)}{met}."
        then = ""
        if name == LEVEL_IN:  # where straight up is no way out
            back = dict(zip("xyz", map(float, here), strict=True))
            askew = f" Something hangs over it there: {call('carry', **back)} brings it back."
        elif end == TOUCHED and name == "down" and held:
            askew = f" If that is what it is to stand on: {call('set_down')}."
        elif end == BLOCKED and body.turns_on and not met:  # nothing was touched
            askew = ""
        else:
            to = v._Goal(at, turn, v.angles_of(turn, goal.angles), p.speed)
            said, then = await _told(body, free, body.pressed or body.arm, to, on, rises)
            why += said
        if p.lean:
            gone, whole = (float(np.linalg.norm(to - here)) for to in (body.arm.at, at))
            if not far:  # the hand turned on the spot
                gone, whole = max(0.0, radians - angle_between(body.arm.leaves()[1], turn)), radians
            _, so_far = level((here, began, None))[0](gone / max(gone, whole))
            memory.level = so_far, v.angles_of(so_far, goal.angles), body.arm.leaves()[1]
            askew += f" The hand is leaning {p.lean:g} degrees {lower_side(body.arm.turn)}."
        raise Short(f"{why}{askew}{then}")
    turn, memory.level = parts[-1].turn, None
    memory.angles = v.angles_of(turn, goal.angles)  # by the name that was asked for
    if p.lean:
        memory.level = goal.turn, goal.angles, turn
    looks = list[float]()
    while len(looks) < LOOKS and (len(looks) < 2 or max(looks[-2:]) >= QUIET_N):
        push = (await body.still())[:2]
        pushed = float(np.linalg.norm([push, push - usual], axis=1).min())
        looks.append(0.0 if v._drifts(body.arm) else pushed)  # that it turns there reads as much
    newtons = min(looks[-LAST:])
    off = (body.arm.at - parts[-1].at)[:2]
    if held and await body.tells() == LOST:  # what is heavy slides on until it stands
        memory.weight = None
        raise Short("What the hand held is gone, as the arm came to a stand.")
    if newtons >= STANDS_N:
        pressed = body.arm
        await body.let_off()
        to = v._Goal(parts[-1].at, turn, v.angles_of(turn, goal.angles), p.speed)
        said, then = await _told(body, free, pressed, to, on, rises)
        why = f"It is at its place, but not free there: {_met(off, newtons)}."
        raise Short(f"{why}{said}{askew}{then}")
    if p.lean:
        body.done.append(f"{leans}, which `set_down` levels")
    empty = "" if held else f"the hand is {'closed on nothing' if body.arm.closed else 'open'}"
    felt = ["felt no touch"] if body.joint else []  # in `abs_ik` it would feel none
    fast = [f"at speed {MOST_M_S:g}, the most"] if quick else []
    said = ", ".join([*body.done, *fast, f"took {body.took:.1f} s", *felt])
    said = f"{'; '.join(filter(None, [v._capital(said), body.bears() or empty]))}."
    said += await how_it_hangs(body, was)
    if p.place is not None:
        said += f" {call('set_down', place=p.place)} sets it down there."
    return said


async def _told(
    body: Body,
    free: Free | None,
    pressed: v.Arm,
    to: v._Goal,
    on: Callable[[Free], str],
    rises: str,
) -> tuple[str, str]:
    """What the looks know of what has stopped it on its way `to` somewhere, and what to go on with:
    the look that shows what none has, or the call that goes past it (`on`). Where there is neither
    that is straight up (`rises`), but not where by the last look something hangs over the hand: of
    the hands that were told so under a board in practice flights four met it again."""
    work = to.angles, body.step_s, body.joint
    some = body.ctx, free, pressed, body.arm, to, work, to.speed
    stop = await asyncio.to_thread(partial(v._stop, *some, on=on))
    if stop.call:
        return stop.why, stop.call
    if not await asyncio.to_thread(_up_into, body, HIGHER_M):
        return stop.why, rises
    out = await asyncio.to_thread(bring.way_out, body)
    return stop.why, f" Level out from under what hangs over the hand it goes: {out}." * bool(out)


def _higher(
    body: Body,
    p: Params,
    goal: v._Goal,
    place: tuple[bring.Goes, dict[str, Any]] | None,
    goes: Any,
    free: Free,
) -> str:
    """The call that takes what the hand holds on to where it was to go, past what has stopped it,
    which the looks show: to a numbered `place` by the way that they have for that by now, if it is
    another than it went, with the call for it, or else higher than they ask for, since they had it
    free so high. Or nothing."""
    if place is not None:
        than, again = place
        if bring.goes_else(body, again["place"], goes, free, than, HIGHER_M):
            return call("carry", **again)
    here, turn, _ = body.arm.leaves()
    way = free.over([(here, turn), (goal.at, goal.turn)], stays=True)
    z = float(goal.at[2]) + HIGHER_M
    z = z if isinstance(way, Stands) else max(z, *(float(at[2]) for at, _ in way))
    numbers = dict(zip("xyz", (round(float(a), 3) for a in (*goal.at[:2], z)), strict=True))
    if angle_between(turn, goal.turn) > v.ARRIVED_RAD:
        numbers |= dict(zip(ANGLES, (round(a, 1) for a in goal.angles), strict=True))
    if p.lean:
        numbers["lean"] = p.lean
    asked = p.model_copy(update={"place": None, **numbers})
    with contextlib.suppress(v._No):
        parts = _planned(body, asked)
        q = body.goes_by([part.lay for part in parts], p.speed)[2]
        arm = None if q is None else free.arm_meets([(0, q)])
        if arm is None and free.meets(_way(body, parts)) is None:
            return call("carry", **numbers)
    return ""


def _far(way: np.ndarray) -> bool:
    return float(np.linalg.norm(way)) > v.ARRIVED_M


carry = movement(run)
