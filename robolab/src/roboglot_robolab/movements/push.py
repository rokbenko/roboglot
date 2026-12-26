"""Push something along: go until it is touched, and from there so far on.

A move to a point knows nothing of what it meets on the way. It ends short of its point by about a
millimetre for every newton it pushes with, and an arm that is pushed back gives way downwards too,
where it is stretched out: then the hand holds the thing down with what it rubs, and it jams. This
one counts its way from where it touched, by where the arm is and not by where it was sent, and
gives way up and down, so what is pushed goes as far as it was told, light or heavy.

What stands ahead of the thing goes along with it, and what comes over the end of the table falls.
The hand feels nothing of either, and the looks mostly show it before (`ahead.py`). To push one
thing against another is what a pilot may want, so of that the answer only tells. Where the thing
would come over the end by half, it stays put.

Of 58 pushes that pilots had called it refuses the two in which that would happen, and no other. Of
352 made-up ones it refuses 23 of the 36, and no other: most of those that it misses go over by less
than 3 cm. In the 58 it names something ahead 26 times of the 33 that something stood there, and 6
times of the 24 that nothing did.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import Callable

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements.ahead import Ahead
from roboglot_robolab.movements.body import BLOCKED, LOST, Body, Short, movement, touch

MET_N, MET_STEPS, EVEN = 1.0, 4, 0.9
"""It has touched something too where it feels so much more than before in so many steps running:
that is what a thing of 100 g needs to slide. In the first of them it did. That holds from where the
arm goes by so much of the speed that was named."""
RUBS_N, YIELDS, YIELDS_M = 2.0, 0.001 / 3, 0.02
"""What it feels up or down over so many newtons it gives way to, by how far in a step for each,
metres, a third of what the arm itself gives, and how far at the most. As far as it feels less, it
comes back by the same."""
OFF_M = 0.004
"""It does so to stay at its height: pushed back, the arm would go down, and press down what it
pushes. Once the hand is farther off its way than this, something carries it off, and to that it
gives way no more, unless it presses harder than the push itself may. What leans takes the
fingertips up with it, and so does what the hand stood on as it began, and from higher up what is
tall tips: of 44 that the fingertips pushed below four tenths of their depth none did, of 10 that
they pushed higher up 5. A hand that holds its height holds it down. Where it stood on something low
as it began, 5 of 36 tipped, and 2 do now."""
HARD_STEPS, KNOCK_N = 4, 70.0
"""It gives up where it has pushed harder than it may for so many steps running, or by so much
harder in one. As it meets something it knocks on it for a step or two, stretched out and at 6 cm a
second with up to 90 N on what weighs a kilogram."""
BEHIND_M = 0.04
"""How far beyond its point the way goes on, for an arm that is behind by what it pushes with."""
GONE_STEPS, GONE_N = 3, 0.5
"""A thing that goes along pushes back all the way, one of 100 g with 1.3 N and more. Where nothing
pushes by this much for so many steps running, it fell over, went ahead or was left behind, and to
go on would push it about where it lies. That counts from what the hand read in free air just before
it touched (`Body.usual`)."""
CLIMBS_M, RISES_M, TALL = 0.03, 0.01, 2.0
"""From how far above its way on the hand has climbed on what it pushes. What is higher than so many
times as deep, by the looks, tips sooner, so of that the answer tells from the second on."""
HOLDS = 0.5
"""From how much of its push on the hand presses down too that the answer says so where it gave up.
Near its base above all the arm turns what stands against the hand into that: in 27 of 29 pushes
that gave up on our practice engine it pressed down 0.5 to 2.1 times as hard as on, by the forces of
the contacts. Nine of them went on with no limit, and each thing leaned by 15 degrees and more. With
its fingertips ahead the hand pushed 10 of 10 made things along, pointing straight down 3 of 14."""
AHEAD = 0.4
"""From how much of the way on that the fingers point along they are ahead: at pitch 66 and less."""
ALONG = 0.7
"""From how much of the way on that lies along the line on which the fingers close the hand meets a
thing with its knuckles, which stand out to both sides and sit 6 cm and more above the tips."""
LEVEL, LEAST_M = 0.95, 0.01
"""Where so much of its way is level the looks are asked what the thing comes to, if it is to go so
far at the least."""
DROP_M = 0.05
"""The ground ends where it goes down by so much. Less is a step from one thing to the next."""
NEAR_CM = 1.0
"""So much before it comes to something, by the looks, it may have met that already."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    by_cm: float | None = Field(None, gt=0.0, le=80.0)
    speed: float = Field(0.06, ge=v.SPEED_MIN_M_S, le=0.2)
    most_n: float = Field(30.0, ge=5.0, le=80.0)
    anyway: bool = False


CARD = (
    "Push something: straight towards x, y, z (what you leave out stays) until it touches, then "
    "by_cm on, or to the point. Turn the hand first, its fingers closing across the way (yaw 0 for "
    "away or towards you, 90 left or right), or its knuckles tip it over. Push low, through the "
    "middle; what is tall 2.5 cm up, fingertips ahead (pitch 55). Light things go unfelt: name no "
    "point past their goal. Gives up at most_n (30). Not over an edge, unless anyway."
)
"""What is over 10 cm high leaned by 7 degrees and more, or fell, before a hand that points straight
down, and by 3 at the most before one with its fingertips ahead, pushed below 0.4 of its depth."""


def _ahead(
    body: Body, start: np.ndarray, way: np.ndarray, far: float, by: float | None
) -> tuple[str, str, float, bool]:
    """Why what it meets on its way would fall over the end of the ground, by the looks so far, or
    nothing. With what to end the answer, and from how many centimetres of pushing on. And whether
    what it meets is tall."""
    thing, level = None, float(np.linalg.norm(way[:2]))
    if level > LEVEL:
        way = way * [1.0, 1.0, 0.0] / level
        thing = Ahead.of(body, start, way, far, float(start[2]) - v.TIP_M)
    if thing is None:
        return "", "", math.inf, False
    near, front = thing.near(start, way), thing.near(start, -way)
    tall = thing.high > TALL * float((front - near) @ way)
    goes = far - max(0.0, float((near - start) @ way))
    goes = goes if by is None else min(goes, by / 100)
    if goes < LEAST_M:
        return "", "", math.inf, tall
    place, why = thing.strip(front, way, goes, drop=DROP_M), ""
    ends = math.inf if place.ends is None else place.ends
    if goes - float((front - near) @ way) / 2 > ends:
        why = f"it would push the thing {100 * goes:.0f} cm on, and {place.wrong}"
    said = f" By the looks before, {place.wrong}: look what became of it."
    return why, said, 100 * min(place.on, ends) - NEAR_CM, tall


def _touches(way: np.ndarray, speed: float) -> Callable[[Body], np.ndarray | None]:
    """Asked after every step: where the tool point was as it touched something, once it has."""
    hard, free, even = touch(way), deque([0.0] * 3, maxlen=3), False
    over: list[np.ndarray] = []

    def rule(body: Body) -> np.ndarray | None:
        nonlocal even
        against, goes = body.against(way), body.speed(way)
        before = body.arm.at - goes * body.step_s * way
        even = even or goes > EVEN * speed  # until then what it trails by reads as a push
        if hard(body):
            return over[0] if over else before
        if even and against - sorted(free)[1] > MET_N:
            over.append(before)
        else:
            free.append(against if even else 0.0)
            over.clear()
        return over[0] if len(over) == MET_STEPS else None

    return rule


def _pressed(felt: np.ndarray, way: np.ndarray, up: np.ndarray, fingers: np.ndarray) -> str:
    """What to say of a push that gave up, where the hand pressed down as well as on. It names no
    number: by what is read there that was up to about twice the true one."""
    on, down = -float(felt @ way), float(felt @ up)
    if on <= 0.0 or down < HOLDS * on:
        return ""
    said = (
        " The hand also pressed down hard, which holds a thing fast or tips it, and a higher "
        "most_n does not help."
    )
    if float(fingers @ way) < AHEAD:
        said += " With the fingertips ahead (pitch 55) it goes better."
    return said


async def run(body: Body, p: Params) -> str:
    start, turn, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Name a point beyond the thing.")
    way, touches = (to - start) / far, _touches((to - start) / far, p.speed)
    # in a thread, so that a heartbeat need not wait for the sums
    why, comes_to, after, tall = await asyncio.to_thread(_ahead, body, start, way, far, p.by_cm)
    if why and not p.anyway:
        raise Short(f"Not moved: {why}, so it would fall. With anyway true it goes there even so.")
    up = np.array([0.0, 0.0, 1.0]) - way[2] * way
    met: np.ndarray | None = None
    usual, pushes = 0.0, list[float]()
    gave_up = False

    def past(at: np.ndarray) -> float:
        return 0.0 if met is None else 100 * float((at - met) @ way)

    def enough(body: Body) -> bool:
        nonlocal met, usual, gave_up
        gone, push = False, -float(body.felt @ way)
        if met is None:
            if (met := touches(body)) is not None:
                usual = -float(body.usual() @ way)
        else:
            pushes.append(push - usual)
            gone = len(pushes) >= GONE_STEPS and max(pushes[-GONE_STEPS:]) < GONE_N
            gave_up = len(pushes) >= HARD_STEPS and min(pushes[-HARD_STEPS:]) > p.most_n
        rubs, off = float(body.felt @ up), float((body.arm.at - start) @ up)
        gives = float(body.aside @ up)
        if abs(off) < OFF_M or off * rubs < 0.0 or abs(rubs) > p.most_n:
            gives += YIELDS * rubs
        back = max(0.0, abs(gives) - YIELDS * RUBS_N)
        body.aside = math.copysign(min(back, YIELDS_M), gives) * up
        there = float((body.arm.at - start) @ way) >= far
        done = p.by_cm is not None and past(body.arm.at) >= p.by_cm
        return gave_up or gone or there or done

    hard = p.most_n + KNOCK_N
    end = await body.past(to, speed=p.speed, until=enough, most_n=hard, by=BEHIND_M)
    took = f"took {body.took:.1f} s"
    if end == LOST:
        raise Short(f"What the hand held is gone, {took}.")
    ended = "Stopped, it goes no further: " if end == BLOCKED else ""
    if gave_up or (ended and float(np.linalg.norm(body.felt)) > p.most_n):
        ended = "Stopped at most_n: "
    rose, climbed = float((body.arm.at - start) @ up), ""
    if rose > CLIMBS_M:
        climbed = f" The hand rose {100 * rose:.0f} cm: it climbed on the thing, or tipped it up."
    elif tall and rose > RISES_M:
        climbed = (
            f" The hand rose {100 * rose:.0f} cm, and what is tall tips where it is pushed higher "
            "up: go back and down again before you push on."
        )
    if ended.startswith("Stopped at most_n"):
        climbed += _pressed(body.felt, way, up, matrix(turn)[:, 0])
    if met is None:
        went = 100 * float((body.arm.at - start) @ way)
        said = f"{ended}felt no touch on {went:z.0f} cm, {took}.{climbed}"
        if ended or body.joint:
            raise Short(_upper(said))
        return f"{_upper(said)} This arm does not feel what it pushes."
    said = f"{ended}touched at {v._numbers(met)}, went {past(body.arm.at):z.1f} cm on from there"
    if pushes:
        said += f" with {round(np.median(pushes))} N, up to {round(max(pushes))}"
    said = f"{_upper(said)}, {took}.{climbed}"
    if abs(float(matrix(turn)[:, 1] @ way)) > ALONG:
        said += " The fingers close along this way: what reaches the knuckles meets them first."
    if past(body.arm.at) > after:
        said += comes_to
    if ended:
        raise Short(said)
    if pushes and pushes[-1] < GONE_N:
        why = "nothing pushes back any more, so it fell over, went ahead or was left behind"
        raise Short(f"Look: {why}. {said}")
    if p.by_cm is not None and (short := p.by_cm - past(body.arm.at)) > 100 * v.ARRIVED_M:
        said += f" It ended at the point, {short:z.0f} cm short of by_cm."
    return said


def _upper(said: str) -> str:
    return said[0].upper() + said[1:]


push = movement(run)
