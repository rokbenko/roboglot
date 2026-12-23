"""Take what the hand holds up and across, and stop where it first meets something.

In 1,200 episodes that others recorded of RoboLab's own arm 181 were lost, and 36 of those on the
way, most of them because what was carried met something. Between the first push that could be read
and the loss lay three steps and more in 124 of 149 cases, so an arm that stops at that push mostly
still holds what it carried. A plain move goes on to its end and says so afterwards."""

from __future__ import annotations

from collections import deque

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import (
    BLOCKED,
    LOST,
    THERE,
    Body,
    Short,
    movement,
    touch,
)

SPEED_M_S = 0.2
EVEN_STEPS = 3
"""A push counts as a touch where the arm was sent on evenly for so many steps before. At a bend or
a change of speed the arm's own weight reads as much: in those recordings no bound under 30 N was
right there 49 times of 50. On even ways 5 N were read without a touch in 3 of 644 carries."""
OFF_M = 0.03
"""How far a thing whose weight is not known yet is lifted first, as a plain move does it: it comes
off what it stands on, which pushes too, and the arm takes its weight up."""


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    speed: float = Field(SPEED_M_S, ge=0.05, le=0.5)


CARD = (
    "Carry what the hand holds: straight up to height z, then level to x, y, turned as it is. It "
    "stops at the first touch, before what is met pulls it out of the hand; a plain move goes on. "
    "x, y, z: the tool point; what you leave out stays. Choose z so that the lowest part of the "
    "thing clears all on the way. speed: 0.05 to 0.5, 0.2 if left out. It says where it touched, "
    "how hard and which way it was pushed. What is light gives way unfelt."
)


class _Meets:
    """The rule that ends a carry, and what it felt."""

    def __init__(self, way: np.ndarray) -> None:
        self.way, self.rule = way, touch(way)
        self.felt = deque[np.ndarray](maxlen=4)
        """In every step what pushed against the way, and then along x, y and z, newtons."""

    def __call__(self, body: Body) -> bool:
        self.felt.append(np.append(body.against(self.way), body.felt))
        return self.rule(body) and body.even >= EVEN_STEPS

    def __str__(self) -> str:
        """`back with 12 N`: what the last step feels more than the ones before it, and to which
        side the most of that goes."""
        *before, now = self.felt
        against, *push = now - np.median(before, axis=0)
        most = max(abs(n) for n in push)
        ways = [way[int(n < 0)] for n, way in zip(push, v._WAYS, strict=True) if abs(n) > most / 2]
        return f"{' and '.join(ways)} with {against:.0f} N"


async def run(body: Body, p: Params) -> str:
    start, _, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    if to[2] < start[2] - v.ARRIVED_M:
        raise Short("Not moved: z is under the tool point, and this goes up and across.")
    over = np.array([start[0], start[1], to[2]])
    ways = [(name, at) for name, at in (("up", over), ("across", to)) if _far(at - start)]
    if not ways:
        raise Short("Not moved: the tool point is there already.")
    await body.goes_by([at for _, at in ways])
    for name, at in ways:
        here, _, _ = body.arm.leaves()
        meets, end = _Meets(at - here), THERE
        new = name == "up" and body.arm.holds and v._memory(body.ctx).weight is None
        if new and not await body.lift(min(OFF_M, float(at[2] - here[2])), speed=p.speed):
            end = BLOCKED
        if end == THERE and _far(at - body.arm.leaves()[0]):
            end = await body.line(at, speed=p.speed, until=meets)
        went = f"{100 * float(np.linalg.norm(body.arm.at - here)):.0f} cm {name}"
        if end == LOST:
            raise Short(f"What the hand held is gone, {went}.")
        if end == BLOCKED:
            raise Short(f"The arm got no further, {went}, and holds there.")
        if end != THERE:
            raise Short(
                f"Stopped at the first touch, {went}, at {v._numbers(body.arm.at)}: something "
                f"pushed {meets}. What the hand holds may sit askew in it now. Go straight up "
                "before anything else."
            )
        body.done.append(went)
    bears = body.bears()
    said = ", ".join([*body.done, f"took {body.took:.1f} s", "felt no touch"])
    return f"{v._capital(said)}{'' if bears is None else f'; {bears}'}."


def _far(way: np.ndarray) -> bool:
    return float(np.linalg.norm(way)) > v.ARRIVED_M


carry = movement(run)
