"""Hold out what the hand holds until somebody takes hold of it, and only then let it go.

A hand that opens after a while drops it where nobody has it yet, and one that stays shut is drawn
at. Whoever takes a thing pulls at it, pushes it or bears its weight, and an arm on springs feels
each of these as a push that was not there before.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import LOST, TOUCHED, Body, Short, movement

STAYS_STEPS = 8
"""Somebody has it where the push is another one for so many steps running, half a second. A knock
is over by then, and so is what 2 kg push to one side that swing on 35 cm of thread."""


class Params(v._Params):
    newtons: float = Field(4.0, ge=2.0, le=30.0)
    seconds: float = Field(20.0, ge=1.0, le=60.0)


CARD = (
    "Give somebody what the hand holds: it holds it out still, where it is, until somebody takes "
    "hold of it, and then opens. It feels that by the push on the hand, which has to change by "
    "newtons, 4 if left out, to any side, for half a second: a knock does not open it. After "
    "seconds, 20 if left out, nobody has taken it, and it is still held. Bring it within their "
    "reach first. Whether they have it, look."
)


class _Takes:
    """The rule that ends the wait, and by how much the push on the hand has changed by then."""

    def __init__(self, newtons: float, usual: np.ndarray) -> None:
        """`usual` is what pushes on the hand with nobody there, until more of that is felt."""
        self.newtons, self.felt = newtons, [usual] * STAYS_STEPS
        self.other = np.zeros(3)

    def __call__(self, body: Body) -> bool:
        self.felt.append(body.felt)
        news, before = np.array(self.felt[-STAYS_STEPS:]), self.felt[:-STAYS_STEPS]
        news -= np.median(before, axis=0)
        self.other = news.mean(axis=0)
        far = float(np.linalg.norm(self.other))
        return far > self.newtons and float((news @ self.other).min()) > self.newtons * far

    def __str__(self) -> str:
        """`6 N left and up`: the sides it goes to with half of its most and more."""
        most = max(abs(self.other))
        ways = zip(self.other, v._WAYS, strict=True)
        said = [way[int(push < 0)] for push, way in ways if abs(push) >= most / 2]
        return f"{np.linalg.norm(self.other):.0f} N {' and '.join(said)}"


async def run(body: Body, p: Params) -> str:
    if body.arm.closed and not body.arm.holds:
        raise Short("Not moved: the hand is closed on nothing.")
    pushes = await body.still()
    at, turn, _ = body.arm.leaves()
    # The drives bear a weight that is known. What pushes then is somebody who has it already.
    knows = v._memory(body.ctx).weight is not None
    takes = _Takes(p.newtons, np.zeros(3) if knows else pushes)
    end = await body.way(
        lambda _: (at, turn), p.seconds, 0.0, speed=1.0, until=takes, most_n=math.inf
    )
    if end == LOST:
        raise Short(f"What the hand held is gone after {body.took:.1f} s: drawn out, or it slid.")
    if end != TOUCHED:
        blind = "" if body.joint else " Nothing here tells what pushes on the hand."
        raise Short(f"Nobody took it within {p.seconds:g} s: the hand is as it was.{blind}")
    body.done.append(f"the push on the hand changed by {takes} after {body.took:.1f} s")
    await body.open()
    return f"{v._capital(body.done[0])}, and the hand is open to {body.arm.gap_mm:.0f} mm."


give = movement(run)
