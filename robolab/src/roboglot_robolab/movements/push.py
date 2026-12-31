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

Of 58 pushes that pilots had called it refused the two in which that would happen, and no other. Of
352 made-up ones it refused 23 of the 36, and no other: most of those that it missed go over by less
than 3 cm. In the 58 it named something ahead 26 times of the 33 that something stood there, and 6
times of the 24 that nothing did. That was before it counted something open with its far side.

Nor does it set out where by the looks the fingertips would pass over the thing, or where nothing
stands on their way. Of 60 recorded pushes 29 moved nothing: 10 of these it refuses now, and of the
31 others one, which its pilot had sent with `anyway`.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import base_for_point, matrix, pad_forward
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.ahead import LINE_M, LOW_M, ROUND_M, Ahead, _frame, _level
from roboglot_robolab.movements.body import BLOCKED, LOST, Body, Short, call, movement, touch
from roboglot_robolab.movements.over import _together

MET_N, MET_STEPS, EVEN = 1.0, 4, 0.9
"""It has touched something too where it feels so much more than before in so many steps running:
that is what a thing of 100 g needs to slide. In the first of them it did. That holds from where the
arm goes by so much of the speed that was named."""
RUBS_N, YIELDS, YIELDS_M = 2.0, 0.001 / 3, 0.02
"""From how much on it gives way up or down to what it feels there, how far in a step for a newton,
metres, a third of what the arm itself gives, and how far at the most. It gives way to what lifts
the hand too, and does not come back down. One that held its height against that tipped 2 of 36 tall
things and not 5, where the hand stood on something low as it began. But what it held down it could
not push: up onto a board of 8 or 12 mm it gave up in 8 of 18 pushes, and in two of a practice
flight's, 3 beginnings each, in all 6. This one gave up in none of the 24."""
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
"""From how far above its way on the hand has climbed on what it pushes. What slides along lifts it
by up to 2 cm, for so much it gives way to it. What is higher than so many times as deep, by the
looks, tips sooner once it is pushed higher up: of 44 things that the fingertips pushed below four
tenths of their depth none did, of 10 that they pushed above that 5. So of that the answer tells
from the second on, by how far the hand is off the way it began on."""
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
OWN_M, OVER = 0.012, 0.25
"""What stands so near to the thing's points is more of it. And of its depth so much may stand out
over the end of the ground in the call that is named instead."""
PASSES_M, BEHIND_IT_M, TIPS_M = 0.005, 0.03, (0.008, 0.025)
"""Fingertips no lower than this under its top pass over it. Beside it, so far off its near side,
there is room to go down, to half its height, but no lower and no higher than these over the
ground."""
THIN_M, BESIDE_M = 0.006, 0.08
"""What is higher than this over the ground may be pushed, and a hand meets it so far beside its way
at the most, with its knuckles or its open fingers."""
STAYS_M, FIRM_KG_N = 0.01, 9.81 * 1.25
"""What has gone no farther than this has not moved. And for each kilogram it takes no more than so
many newtons to slide it, on ground that rubs hard."""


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
    "by_cm on, or to the point. Turn the hand first, fingers closing across the way (yaw 0 for "
    "away or towards you, 90 left or right), or its knuckles tip it. Push low, through the middle; "
    "what is tall 2.5 cm up, fingertips ahead (pitch 55): higher, or straight down, tips it. Light "
    "things go unfelt. Gives up at most_n (30). Not against the looks, unless anyway."
)
"""What is over 10 cm high leaned by 7 degrees and more, or fell, before a hand that points straight
down, and by 3 at the most before one with its fingertips ahead, pushed below 0.4 of its depth."""


@dataclass(frozen=True)
class _Shown:
    """What the looks so far tell of a push before anything moves."""

    why: str = ""
    """What speaks against it, or nothing."""
    right: str = ""
    """And the call that is right, in words of its own, where one is known."""
    told: str = ""
    """With what to end the answer, from so many centimetres of pushing on."""
    after: float = math.inf
    tall: bool = False
    """Whether what it meets is."""


def _asked(body: Body, p: Params, start: np.ndarray, way: np.ndarray, far: float) -> _Shown:
    """What the looks tell of this way, if it is level and they still hold."""
    memory, level = v._memory(body.ctx), float(np.linalg.norm(way[:2]))
    if level <= LEVEL or not memory.shown or (memory.touched and memory.grip is None):
        return _Shown()
    turn = body.arm.leaves()[1]
    tips = start + v.TIP_M * matrix(turn)[:, 0]
    rises, way = way[2] / level, way * [1.0, 1.0, 0.0] / level
    thing = Ahead.of(body, start, way, far, float(tips[2]))
    if thing is None:
        return _Shown(_nothing(body, start, way, far, float(tips[2])))
    near, front = thing.near(start, way), thing.near(start, -way)
    comes, whole = max(0.0, float((near - start) @ way)), far_side(thing, near, front, way)
    top, over = _top(thing, near, whole, way), float(tips[2]) + comes * rises
    high = top - thing.ground
    if over > top - PASSES_M:
        why = f"the fingertips would pass over it, at z {over:.3f}, and its top is at {top:.3f}"
        if comes < BEHIND_IT_M:
            return _Shown(why, f" Begin lower, beside its near side at {v._numbers(near)}.")
        low = thing.ground + float(np.clip(high / 2, *TIPS_M)) + float(start[2] - tips[2])
        return _Shown(why, f" First down: {call('move_tool', z=round(low, 3))}, then push level.")
    tall = high > TALL * float((front - near) @ way)
    goes = far - comes if p.by_cm is None else min(far - comes, p.by_cm / 100)
    if goes < LEAST_M:
        return _Shown(tall=tall)
    deep, place = float((whole - near) @ way), thing.strip(whole, way, goes, drop=DROP_M)
    ends, why, right = math.inf if place.ends is None else place.ends, "", ""
    if goes - deep / 2 > ends:
        why = f"it would push the thing {100 * goes:.0f} cm on, and {place.wrong}, so it would fall"
        if (stays := math.floor(100 * (ends + OVER * deep))) >= 1:
            asked = p.model_dump(exclude_unset=True) | {"by_cm": stays}
            right = f" This keeps it on: {call('push', **asked)}."
    said = f" By the looks before, {place.wrong}: look what became of it."
    return _Shown(why, right, said, 100 * min(place.on, ends) - NEAR_CM, tall)


def far_side(thing: Ahead, near: np.ndarray, front: np.ndarray, way: np.ndarray) -> np.ndarray:
    """The foot of the far side of all that stands together with what a look shows of a thing: of
    something open that is only its nearest wall."""
    points = thing.space.points[thing.space.points[:, 2] > thing.ground + LOW_M]
    its = s.near_any(points, np.column_stack((thing.own, np.full(len(thing.own), OWN_M))))
    flat = points[:, :2] - near[:2]
    if not its.any() or (found := _together(flat, its, 0)) is None:
        return front
    on = float(np.percentile(flat[found[0]] @ way[:2], 98))
    return np.asarray(near + max(on, float((front - near) @ way)) * way)


def _top(thing: Ahead, near: np.ndarray, front: np.ndarray, way: np.ndarray) -> float:
    """How high it goes from its near side to its far one, on that line, and not what stands behind
    it there."""
    on, left = _frame(thing.space.points, near, way)
    its = (on > -OWN_M) & (on < float((front - near) @ way) + OWN_M) & (np.abs(left) < LINE_M)
    top = float(thing.space.points[its, 2].max(initial=thing.ground))
    return min(top, thing.ground + thing.high)


def _nothing(body: Body, start: np.ndarray, way: np.ndarray, far: float, tips: float) -> str:
    """That a hand meets nothing on its way, by the looks, and what stands nearest to that, or
    nothing where something may be there all the same."""
    memory, (at, turn, q), arm = v._memory(body.ctx), body.arm.leaves(), body.arm
    looks = [one for one in (memory.shown, *memory.looks) if one and one.state.readable]
    mount = base_for_point(at, turn, pad_forward(arm.closure))
    space = s.Space.seen(looks, s.body_of(q, mount, arm.closure, s.lens_of(looks[0])))
    (on, left), z = _frame(space.points, start, way), space.points[:, 2]
    round_ = (on > 0.0) & (on < far + ROUND_M) & (np.abs(left) < ROUND_M)
    if not round_.any():
        return ""
    stands = np.flatnonzero(round_ & (z > _level(z[round_], tips) + THIN_M) & (z < tips + ROUND_M))
    if len(stands) == 0:
        return "nothing stands on that way or beside it"
    nearest = stands[np.argmin(np.abs(left[stands]))]
    if abs(aside := float(left[nearest])) < BESIDE_M:
        return ""
    return (
        f"nothing stands on that way, and the nearest thing is {100 * abs(aside):.0f} cm to its "
        f"{'left' if aside > 0 else 'right'}, at {v._numbers(space.points[nearest])}"
    )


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


def _firm(went_cm: float, p: Params) -> str:
    """What to say of a thing that has not moved at that push."""
    if went_cm > 100 * STAYS_M:
        return ""
    said = f" It does not move at {p.most_n:g} N"
    if (kilos := math.floor(p.most_n / FIRM_KG_N)) < 1:
        return f"{said}, which is little: a higher most_n may do it."
    return f"{said}, so it weighs over {kilos} kg or is fixed."


async def run(body: Body, p: Params) -> str:
    start, turn, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Name a point beyond the thing.")
    way, touches = (to - start) / far, _touches((to - start) / far, p.speed)
    # in a thread, so that a heartbeat need not wait for the sums
    shown = await asyncio.to_thread(_asked, body, p, start, way, far)
    if shown.why and not p.anyway:
        raise Short(
            f"Not moved: by the looks {shown.why}.{shown.right} With anyway true it goes as you "
            "named it."
        )
    body.shown = shown.why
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
        if abs(rubs := float(body.felt @ up)) > RUBS_N:
            gives = float(body.aside @ up) + YIELDS * rubs
            body.aside = float(np.clip(gives, -YIELDS_M, YIELDS_M)) * up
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
    if (since := float((body.arm.at - (start if met is None else met)) @ up)) > CLIMBS_M:
        climbed = f" The hand rose {100 * since:.0f} cm: it climbed on the thing, or tipped it up."
    elif shown.tall and rose > RISES_M:
        climbed = (
            f" The hand rose {100 * rose:.0f} cm, and what is tall tips where it is pushed higher "
            "up: go back and down again before you push on."
        )
    if ended.startswith("Stopped at most_n"):
        climbed += _pressed(body.felt, way, up, matrix(turn)[:, 0]) or _firm(past(body.arm.at), p)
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
    if past(body.arm.at) > shown.after:
        said += shown.told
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
