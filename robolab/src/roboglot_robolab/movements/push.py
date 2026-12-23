"""Push something along: go until it is touched, and from there so far on.

A move to a point knows nothing of what it meets on the way. It ends short of its point by about a
millimetre for every newton it pushes with, and an arm that is pushed back gives way downwards too,
where it is stretched out: then the hand holds the thing down with what it rubs, and it jams. This
one counts its way from where it touched, by where the arm is and not by where it was sent, and
gives way up and down, so what is pushed goes as far as it was told, light or heavy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements.body import BLOCKED, LOST, Body, Short, movement, touch

MET_N, MET_STEPS, EVEN = 1.0, 4, 0.9
"""It has touched something too where it feels so much more than before in so many steps running:
that is what a thing of 100 g needs to slide. In the first of them it did. That holds from where the
arm goes by so much of the speed that was named."""
RUBS_N, YIELDS, YIELDS_M = 2.0, 0.001 / 3, 0.02
"""From how much on it gives way up or down to what it feels there, how far in a step for a newton,
metres, a third of what the arm itself gives, and how far at the most."""
HARD_STEPS, KNOCK_N = 4, 70.0
"""It gives up where it has pushed harder than it may for so many steps running, or by so much
harder in one. As it meets something it knocks on it for a step or two, stretched out and at 6 cm a
second with up to 90 N on what weighs a kilogram."""
BEHIND_M = 0.04
"""How far beyond its point the way goes on, for an arm that is behind by what it pushes with."""
GONE_STEPS, GONE_N, FREE_STEPS = 3, 0.5, 8
"""A thing that goes along pushes back all the way, one of 100 g with 1.3 N and more. Where nothing
pushes by this much for so many steps running, it fell over, went ahead or was left behind, and to
go on would push it about where it lies. That counts from what the hand read in free air, in the
last so many steps before it touched: in what others recorded of RoboLab's own arm a shut hand read
between 1.6 N too little and 1 too much there in 98 steps of 100. What it touches sooner than that
counts from nothing: while the arm gathers speed a light touch is not told yet, so what it reads by
then may be the thing."""
ALONG = 0.7
"""From how much of the way on that lies along the line on which the fingers close the hand meets a
thing with its knuckles, which stand out to both sides and sit 6 cm and more above the tips."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    by_cm: float | None = Field(None, gt=0.0, le=80.0)
    speed: float = Field(0.06, ge=v.SPEED_MIN_M_S, le=0.2)
    most_n: float = Field(30.0, ge=5.0, le=80.0)


CARD = (
    "Push something along: straight towards x, y, z (what you leave out stays) until it touches, "
    "then by_cm further, or to the point. Turn the hand first so that its fingers close across the "
    "way (pointing down: yaw 0 to push away or towards you, 90 to push left or right), or its "
    "knuckles tip the thing over. Push low, through the middle. What is light it may not feel: "
    "name no point beyond where the thing may go. Gives up at most_n, 30 if left out."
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


async def run(body: Body, p: Params) -> str:
    start, turn, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    far = float(np.linalg.norm(to - start))
    if far < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Name a point beyond the thing.")
    way, touches = (to - start) / far, _touches((to - start) / far, p.speed)
    up = np.array([0.0, 0.0, 1.0]) - way[2] * way
    met: np.ndarray | None = None
    free, usual = deque[float](maxlen=FREE_STEPS), 0.0
    pushes: list[float] = []
    gave_up = False

    def past(at: np.ndarray) -> float:
        return 0.0 if met is None else 100 * float((at - met) @ way)

    def enough(body: Body) -> bool:
        nonlocal met, usual, gave_up
        gone, push = False, -float(body.felt @ way)
        if met is None:
            met = touches(body)
            if met is None and body.speed(way) > EVEN * p.speed:
                free.append(push)
            elif met is not None and len(free) == FREE_STEPS:  # in the last of them it touched
                usual = float(np.median(list(free)[: 1 - MET_STEPS]))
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
    if met is None:
        said = (
            f"{ended}touched nothing on {100 * float((body.arm.at - start) @ way):z.0f} cm, {took}."
        )
        if ended or body.joint:
            raise Short(_upper(said))
        return f"{_upper(said)} This arm does not feel what it pushes."
    said = f"{ended}touched at {v._numbers(met)}, went {past(body.arm.at):z.1f} cm on from there"
    if pushes:
        said += f" with {round(np.median(pushes))} N, up to {round(max(pushes))}"
    said = f"{_upper(said)}, {took}."
    if abs(float(matrix(turn)[:, 1] @ way)) > ALONG:
        said += " The fingers close along this way: what reaches the knuckles meets them first."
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
