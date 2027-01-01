"""Set something heavy over, before it has slid out of the hand.

What is heavy slides out of the pads by the second and not by the metre, and at rest it hardly
does: in what others recorded of RoboLab's own arm a box of 1 kg was out of the hand after 1.3 to
2.4 s of moving. So a quick way loses less of it than a careful one, and a short one less than a
long one. This is one low hop: the hand closes, goes a few centimetres up, across and down until the
thing stands, and opens. It stands round it still, so a longer way is several hops in one
`robot_run_verbs`, and between two of them nothing slides. Who asks for such a way in one call gets
these calls for an answer, with a look at their end (`ready`). They go on from one to the next only
as long as the thing comes down as it stood (`FLUSH_M`).

On our practice engine, whose hand is as weak as in those recordings, it was begun from 24 places
in the practice scenes where a pilot's grip on something of 0.5 to 1.5 kg had failed. 18 stood
within 10 cm of a place 25 cm on, and 16 of them within 4. A hand that leans brought 1 of 26 there
(`take`, `carry`, `set_down`). Of 60 made things of 0.5 to 1.6 kg, 15 to 50 cm on, 41 stood within
4 cm of their place, and 28 by the hand that leans.

It goes on from a closed hand as well. Of 20 made things of 0.6 to 1.1 kg, 30 to 60 cm on, 17 stood
within 10 cm of their place where `take` had closed on them and `carry` had named the hop, 10 of
them within 4. From the open hand round them it was 18 and 13, and 3 by `take` and `carry` with lean
0 and `set_down`, which is what pilots did in our practice flights.

One call still made all the hops of a way in these counts. A chain of calls does as well: of 36 of
the made things, flown both ways, 24 stood within 4 cm of their place, and 23 by the one call.

Hops of 12 cm lose fewer of the flat things and more of the tall ones, which from above can only be
gripped near their top, and swing. And every centimetre up and down again is time in the air. In
one hop of 20 cm onto something 15 cm high 6 of 10 flat things from those places stood up there and
none of 16 that are tall or round. On the weaker hand that our practice flights have had since, one
hop brought 8 of 24 made things that lie flat up by 8 to 16 cm, and 11 of 16 that stand tall. A hand
that leans brought 19 of the 24, but of things only 2 to 3 cm thick 8 of 24, where hops brought 16
(`take`).

What is tall can be gripped from the side as well, nearly level, where it balances. It hung upright
there, but in 5 of 7 ways the hop ended with nothing under it, while it stood: see `BORNE_N`. Of the
same 7 made things, 15 to 25 cm tall and 0.6 to 1.1 kg, 3 stood within 4 cm of their place after one
chain by a touch alone, and 6 by what the hand bears. Of 6 that a touch alone had lost from above,
near their top, that brought 2 there. From the side is no better than from above by these counts: 3
of 11 were lost that way, the two heaviest among them, and for one more the arm had no way.

Into something it is easier, for there the thing may fall. A box of 1 kg came over a wall of 19 cm
in 22 of 24 single hops that began 7 cm beside it, and in 21 of 24 that let go behind it from up
there, standing or on its side. A hand that leans brought it over in 11 of 12 on its side, held
where it balances, and in none of 12 standing, held near its top (`tip_over`). A long tool of 0.9 kg
with a heavy end and things of 1.5 and 2.5 kg slip out before they are over a wall."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements import anew
from roboglot_robolab.movements.body import (
    LOST,
    THERE,
    TOUCH_N,
    TOUCHED,
    Begin,
    Body,
    Lay,
    Short,
    Where,
    call,
    movement,
    straight,
)
from roboglot_robolab.movements.held import between
from roboglot_robolab.movements.over import ANYWAY, Pose, in_the_way

UP_M_S, FALL_M_S = 0.5, 0.4
NEAR_M, DOWN_M_S, HELD_M = 0.006, 0.05, 0.003
"""So near over the height at which it is to stand it is quick, and from there on it goes slowly
until something bears it. What has slid down in the hand stands sooner: an arm that comes to rest by
so much over where it was sent is held up already."""
BORNE_N = 4.5
"""Or the pads have gone on down along it before the quick way was over, as they do where no palm
comes upon its top. That rubs evenly, and is no touch then. So the arm rests there, and where the
hand bears less than so much the thing stands. Of 0.6 to 1.3 kg that stood it bore 3.8 N at the most
in 77 of 78 rests on our practice engine, and the two things that hung there pulled with all they
weigh, 6.3 and 6.6 N. What is lighter hangs there with as little. So where it was weighed as that
the hand goes on down until something stops it. Where nobody weighed it, it falls the last 9 mm, and
from as high as z was named too high."""
UNDER_M, HIGH_M = 0.04, 0.05
"""So far under that height it still looks for what it is to stand on. And stopped from below by so
much over it, it stands on something else, and is not let go."""
FLUSH_M = 0.017
"""What comes down so much over it, or more, leans or stands on an edge. So does what the pads have
further apart by then, or nearer, than as they closed on it. That ends the hop as one that failed,
and with it the chain that it is in. In a test on RoboLab's own simulator and in our practice
flights, something of 1 kg stood after 17 of 18 hops that ended otherwise, and after 6 of 8 that
ended so it leaned by 14 degrees and more, or had fallen. Chains of hops that an answer had written
out were flown 8 times, and in 6 of them it was gone within three hops."""
EACH_CM, LONGEST_CM, MOST = 8.0, 50.0, 12
"""How far one hop goes where nobody says so, how far it may be told to go, and how many calls one
`robot_run_verbs` takes."""
SHORT_M = 0.01
"""A way may be so much longer than one hop goes, since the hop before it may have ended short of
its place: on our practice engine by 5 mm at the most, 54 times that a thing stood."""
EDGE_M, CLOSE_M = 0.02, 0.2
"""A hop goes 3 cm over the higher of its two places, so it comes over an edge of 2 cm that nobody
has named. Where the ground is higher or lower by more, the last way goes in one, from so near: the
longest that was counted up there (see above). So does one that ends in the air."""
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
    each_cm: float = Field(EACH_CM, ge=3.0, le=LONGEST_CM)
    over_cm: float = Field(3.0, ge=1.0, le=25.0)
    drop: bool = False
    speed: float = Field(v.SPEED_MAX_M_S, ge=0.2, le=v.SPEED_MAX_M_S)
    anyway: bool = False


CARD = (
    "Set over what is too heavy to carry, by two vertical sides, the hand round it, open or "
    "closed, in one hop to x, y: it closes, goes over_cm (3) over the higher place, across, down "
    "until it stands, and opens. One goes each_cm at most (8); for more, several in one chain, a "
    "look last: it ends where one comes down askew. z: the tool point there, as now if left out. "
    "drop lets go up there. If the looks show something in the way it stays, unless anyway."
)


def _to(start: np.ndarray, p: Params) -> np.ndarray:
    """Where the tool point is as the thing stands there: what is left out stays as it is."""
    return np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])


def ready(start: np.ndarray, p: Params) -> str:
    """The hops from there to the place of `p`, one after the other and a look at their end, as the
    words that send them. In between nobody has said how high the ground is, so there each looks for
    it from as high as it began."""
    to, each, last = _to(start, p), p.each_cm / 100, 0.0
    far = float(np.linalg.norm((to - start)[:2]))
    if p.drop or abs(float(to[2] - start[2])) > EDGE_M:
        last = max(each, CLOSE_M)
        last = far if far < min(last + EACH_CM / 200, LONGEST_CM / 100) else last
    many = math.ceil((far - last) / each - 0.01)  # so many of the same length
    shares = [n / many * (1 - last / far) for n in range(1, many + 1)] + [1.0] * bool(last)
    kept = p.model_dump(include={"each_cm", "over_cm", "speed", "anyway"}, exclude_defaults=True)
    steps: list[dict[str, Any]] = []
    for share in shares:
        x, y = (round(float(a), 3) + 0.0 for a in (start + share * (to - start))[:2])
        steps.append({"verb": "hop", "params": {"x": x, "y": y, **kept}})
    steps[-1]["params"] |= p.model_dump(include={"z", "drop"}, exclude_defaults=True)
    if last > each:
        steps[-1]["params"]["each_cm"] = round(100 * last)
    said = call("robot_run_verbs", steps=[*steps[: MOST - 1], {"verb": "observe"}])
    if len(steps) >= MOST:
        return f"{said}, and so on from there"
    before = last and len(steps) > 1
    return f"{said}, if the ground before the last of them is as high as here" if before else said


def _top(start: np.ndarray, to: np.ndarray, p: Params) -> float:
    return max(float(start[2]), float(to[2])) + p.over_cm / 100


def _way(to: np.ndarray, p: Params) -> Lay:
    """Up to `over_cm` over the higher of the two places, level until over the point, and down close
    to it unless the thing is to fall from up there, as the hand is turned."""

    def lay(begin: Begin) -> tuple[Where, float, float]:
        start, turn, _ = begin
        top = _top(start, to, p)
        corners = np.array([start, [*start[:2], top], [*to[:2], top], to + NEAR_M * v._Z])
        corners = corners[: 3 if p.drop else 4]
        metres = np.linalg.norm(np.diff(corners, axis=0), axis=1)
        ends = np.append(0.0, np.cumsum(metres / [UP_M_S, p.speed, FALL_M_S][: len(metres)]))

        def where(share: float) -> tuple[np.ndarray, np.ndarray]:
            now = share * ends[-1]
            return np.array([np.interp(now, ends, axis) for axis in corners.T]), turn

        return where, float(metres.sum()), float(ends[-1]) * v.TURN_RAD_S

    return lay


async def run(body: Body, p: Params) -> str:
    (start, turn, _), memory = body.arm.leaves(), v._memory(body.ctx)
    if (had := body.arm.closed) and await body.tells() == LOST:
        raise await _nothing(body, start, turn, "Not set over: the hand was closed on nothing.")
    light = had and memory.weight is not None and memory.weight[1] < BORNE_N
    to, leans = _to(start, p), body.level() if had and not p.drop else None
    far = float(np.linalg.norm((to - start)[:2]))
    if far < v.ARRIVED_M:
        raise Short("Not moved: name x, y, the tool point where the thing is to stand.")
    levels = [] if leans is None else [straight(start, leans[0])]
    # before it moves, or names the hops that go there
    await asyncio.to_thread(body.goes_by, [*levels, _way(to, p)], p.speed)
    if far > p.each_cm / 100 + SHORT_M:
        said = f"Not moved: that is {100 * far:.0f} cm, and one hop goes {p.each_cm:g} at most."
        if (calls := ready(start, p)).count('"hop"') == 1:
            raise Short(f"{said} To go there in one: {calls}.")
        said += f" In several: {calls}."
        if 100 * far <= LONGEST_CM:
            said += f" Or name each_cm {100 * far:.0f} to go there in one, which loses what is "
            said += "heavy more often."
        raise Short(said)
    if leans is not None:
        await _levels(body, *leans)
    if had and not p.drop:
        if memory.left is None or not _same(memory.left, (start, turn)):
            await _stands(body)
        start, turn, _ = body.arm.leaves()
        to[2] = start[2] if p.z is None else p.z
    no, top = "Not set over" if body.done else "Not moved", _top(start, to, p)
    known = memory.looks, memory.touched, memory.grip, memory.hopped, memory.taken
    older = memory.older
    if not had:
        await body.close()
    if not had and await body.tells() == LOST:
        looks = () if known[1] else (memory.shown, *known[0])
        said = f"Not set over: the hand closed on nothing at {v._numbers(start)}."
        raise await _nothing(body, start, turn, said, looks)
    if memory.grip is None and known[3] is not None and _same(known[3][1], (start, turn)):
        # only hops since then, so it hangs here as in the first of them, and all else stands as the
        # looks have it
        memory.grip = known[3][0]
        if memory.taken is not None:
            memory.taken = (*memory.taken[:-2], v._Taken(memory.grip))
    grip, taken = memory.grip, memory.taken if memory.touched else ()

    def over(z: float) -> str:
        cm = math.ceil(100 * (z - top) + p.over_cm)
        return f"with over_cm {cm}" if cm <= 25 else "with `carry`, lean 0"

    way = [start, np.array([*start[:2], top]), np.array([*to[:2], top]), to][: 3 if p.drop else 4]
    way_there = [(at, turn) for at in way]
    met = await asyncio.to_thread(in_the_way, body, way_there, over, low=True)
    if met and not p.anyway:
        if not had:  # what it had before may not be let go of
            await body.open()
            await body.line(start, turn, speed=OVER_M_S)  # the pads draw back as they open
            # it stands as before
            memory.looks, memory.touched, memory.grip, memory.hopped, memory.taken = known
            memory.older = older
        stand = "" if p.drop else " If it is to stand on that, name z for there."
        stand += "" if had else " It had closed on it, and opened again."
        raise Short(f"{no}: {met}{stand} {ANYWAY}")
    body.shown = met
    wide = "something thin" if body.arm.thin else f"{body.arm.gap_mm:.0f} mm"
    body.done.append(f"closed on {wide}")
    if p.drop:
        return await _drops(body, to, p, start)
    closed, stood = body.arm, await _hop(body, to, turn, p, start, light)
    over_m, slipped = float(stood.at[2] - to[2]), v._slipped(closed, stood)
    early = f", {1000 * over_m:.0f} mm over that height: it slid down so far, or stands higher"
    body.done += [
        f"{100 * float(np.linalg.norm((stood.at - start)[:2])):.0f} cm on",
        *([slipped] if slipped else []),
        "stood with the tool point at "
        f"{v._numbers(stood.at)}{early if over_m > v.ARRIVED_M else ''}",
        f"opened to {body.arm.gap_mm:.0f} mm",
        f"took {body.took:.1f} s",
    ]
    still, round_it = ("", "") if slipped else (" round it still", " round it")
    said = f"{v._capital(', '.join(body.done))}. The hand is open{still}"
    if (pushed := float(body.felt[2])) >= TOUCH_N:
        said += f", and was pushed up with {pushed:.0f} N as it went back down{round_it}"
    if slipped or over_m >= FLUSH_M:
        # By the gap it was so after 41 of the 112 hops of our practice flights that said that it
        # stood, and 22 of these times it leaned, or had stayed over 3 cm behind. After the other 71
        # it was so 5 times. Of the 14 that had stayed behind 5 were within 1 cm of where they had
        # stood, and 9 were 1.4 to 6.2 cm on.
        body.done.clear()
        by = "by that gap" if slipped else "so high"
        raise Short(f"{said}. Look before you go on: {by} it may lean, or have stayed behind.")
    v._set_down(body.ctx, taken, stood)
    if grip is not None:
        memory.hopped = grip, body.arm.leaves()[:2]
    return f"{said}: look whether it stands."


async def _nothing(
    body: Body, at: np.ndarray, turn: np.ndarray, said: str, looks: Sequence[Any] = ()
) -> Short:
    """What is said where the hand has shut on nothing: where the thing is by now, as `take` says
    it. Of 41 hops that one LLM flew in our practice flights and in a test 9 ended so, and the hand
    stayed shut there."""
    gap_m = v.OPEN_MM / 1000
    was = await asyncio.to_thread(between, looks, at, turn, gap_m)
    return Short(f"{said} {await anew.tells(body, was, at, turn, gap_m)}")


def _same(one: Pose, other: Pose) -> bool:
    near = float(np.linalg.norm(one[0] - other[0])) < v.ARRIVED_M
    return near and v.angle_between(one[1], other[1]) < v.ARRIVED_RAD


async def _levels(body: Body, turn: np.ndarray, named: v.Angles) -> None:
    """Level a hand that `take` or `carry` leaned, where it is, as `set_down` does: what is let go
    of aslant falls over. What `drop` lets fall may do that, and the lean holds it until then."""
    memory = v._memory(body.ctx)
    end = await body.line(body.arm.leaves()[0], turn, speed=OVER_M_S)
    if end == LOST:
        raise Short("What the hand held is gone, as the hand levelled before the hop.")
    if end != THERE:
        memory.level = turn, named, body.arm.leaves()[1]
        raise Short(
            "Not set over: something kept the hand from levelling, which it does before the hop. "
            "Go up and away from that with `carry` first."
        )
    memory.angles = named
    body.done.append("levelled the hand")


async def _stands(body: Body) -> None:
    """Lower what the hand holds until something bears it: a hop begins from the ground. Not what a
    `take` has left standing (`_Memory.left`), for the hand would only go down along it."""
    high = body.arm.leaves()[0]
    end = await body.seek(high - STANDS_M * v._Z, speed=STANDS_M_S, newtons=STANDS_N)
    down = 100 * float(high[2] - body.arm.at[2])
    if end == LOST or await body.tells() == LOST:
        raise Short(f"What the hand held is gone, {down:.0f} cm further down, before the hop.")
    if end == THERE:
        raise Short(
            f"Not set over: a hop begins where the thing stands, and {down:.0f} cm further down "
            "nothing bears it yet. `set_down` goes on down with it."
        )
    if down >= 1:
        body.done.append(f"lowered it {down:.0f} cm until it stood")


def _gone(body: Body, start: np.ndarray) -> Short:
    """What is lost falls from where the fingers begin to shut, or flies on a little from there, and
    the hand is up to 14 cm further by the time they are shut on nothing. In our practice flights
    this said 10 times that it fell over its place, since the hand was there, and 6 times it lay
    over 5 cm from there."""
    here, held = body.arm.at, body.held_at
    went = 100 * float(np.linalg.norm((here - start)[:2]))
    said = f"What the hand held is gone, {went:.0f} cm on"
    if held is None:
        return Short(f"{said} or sooner, so look from where the hop began to here.")
    on = 100 * float(np.linalg.norm((held - start)[:2]))
    if 100 * float(np.linalg.norm((here - held)[:2])) < 1:
        return Short(f"{said}, so look there.")
    x, y = (round(float(a), 2) + 0.0 for a in held[:2])
    return Short(
        f"{said}. Its fingers began to shut {on:.0f} cm on, at ({x:.2f}, {y:.2f}), so look from "
        "there to here."
    )


async def _drops(body: Body, to: np.ndarray, p: Params, start: np.ndarray) -> str:
    """Up, across, and open: over a wall there is often no room for the hand to go down with it."""
    end = await body.way(*_way(to, p)(body.arm.leaves()), speed=p.speed)
    here = body.arm.at
    if end == LOST or await body.tells() == LOST:
        raise _gone(body, start)
    went, beside = (float(np.linalg.norm((here - at)[:2])) for at in (start, to))
    if beside > BESIDE_M:
        raise Short(f"{body.stopped(f'{100 * went:.0f} cm on')}.")
    await body.open()
    body.done += [
        f"{100 * went:.0f} cm on",
        f"let go up there, with the tool point at {v._numbers(here)}",
        f"opened to {body.arm.gap_mm:.0f} mm",
        f"took {body.took:.1f} s",
    ]
    return f"{v._capital(', '.join(body.done))}. It fell from there: look where it lies."


async def _borne(body: Body) -> bool:
    """Whether something under it bears what the hand holds, by how little the hand bears as the arm
    rests: what pulls it down, and what its drives hold up of a weight that they were told of."""
    if not body.joint:  # nobody knows what it bears
        return False
    pull = -float((await body.still())[2])
    return (body.arm.load_n or 0.0) + pull < BORNE_N


async def _hop(
    body: Body, to: np.ndarray, turn: np.ndarray, p: Params, start: np.ndarray, light: bool
) -> v.Arm:
    """Over to its place with what the hand has closed on, and how the arm was as it stood. After it
    the hand is open round it, as low and turned as it is to close the next time."""
    end = await body.way(*_way(to, p)(body.arm.leaves()), speed=p.speed)
    here = body.arm.at
    went = f"{100 * float(np.linalg.norm((here - start)[:2])):.0f} cm on"
    if end == LOST:
        raise _gone(body, start)
    if float(np.linalg.norm((here - to)[:2])) > BESIDE_M:
        raise Short(f"{body.stopped(went)}.")
    if end == THERE or here[2] < to[2] + NEAR_M + HELD_M:
        if not light and await _borne(body):
            end = TOUCHED
        else:
            # Straight down from where it rests. Towards `to` it would go the last millimetres to
            # a side meanwhile, along what stands already, and hold it further off its balance.
            end = await body.seek(np.array([*body.arm.at[:2], to[2] - UNDER_M]), speed=DOWN_M_S)
            await body.still()
    if end == LOST or await body.tells() == LOST:
        raise _gone(body, start)
    stood = body.arm
    over_m, there = float(stood.at[2] - to[2]), f"with the tool point at {v._numbers(stood.at)}"
    if end == THERE:
        raise Short(f"Not let go: nothing stopped it from below, {there}. `set_down` goes on down.")
    if over_m > HIGH_M:
        raise Short(
            f"Not let go: something stopped it from below {there}, still {100 * over_m:.0f} cm "
            "over that height. Go up and past that, or, if that is its place, `set_down` there."
        )
    await body.open()
    # The pads draw back as they open. And the weight has bent the arm: left so, the hand would
    # lean a little more with every hop, until what is tall falls over.
    at, _, _ = body.arm.leaves()
    await body.line(np.array([*stood.at[:2], min(at[2], to[2])]), turn, speed=OVER_M_S)
    return stood


hop = movement(run)
