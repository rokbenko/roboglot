"""Go towards a point until something is touched, and say where and how hard."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.movements.body import (
    BLOCKED,
    LOST,
    THERE,
    TOUCH_N,
    Body,
    Short,
    movement,
)


class Params(v._Params):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    speed: float = Field(0.06, ge=v.SPEED_MIN_M_S, le=0.2)
    newtons: float = Field(TOUCH_N, ge=2.0, le=30.0)


CARD = (
    "Go straight towards x, y, z with the hand as it is and stop at the first touch: to find a "
    "surface, an edge or a wall without a picture, or to put the hand on something. What you leave "
    "out stays. speed: 0.02 to 0.2, 0.06 if left out; slower is gentler. newtons: how hard a push "
    "is a touch, 5 if left out, 2 for what is light. It says where the tool point stopped, how far "
    f"it went and how hard it touched. The fingertips are {v.TIPS_PAST} past it."
)


async def run(body: Body, p: Params) -> str:
    start, _, _ = body.arm.leaves()
    to = np.array([a if b is None else b for a, b in zip(start, (p.x, p.y, p.z), strict=True)])
    if float(np.linalg.norm(to - start)) < v.ARRIVED_M:
        raise Short("Not moved: the tool point is there already. Say how far to feel.")
    end = await body.seek(to, speed=p.speed, newtons=p.newtons)
    went = 100 * float(np.linalg.norm(body.arm.at - start))
    if end == LOST:
        raise Short(f"What the hand held is gone, after {went:z.0f} cm.")
    if end == THERE:
        what = f"Felt no push of {p.newtons:g} N on {went:z.0f} cm"
        raise Short(f"{what}, took {body.took:.1f} s.")
    way = (to - start) / float(np.linalg.norm(to - start))
    hard = f"with {-float(body.felt @ way):z.0f} N, " if end != BLOCKED else ""
    how = f"after {went:z.1f} cm, {hard}took {body.took:.1f} s"
    return f"{'Stopped' if end == BLOCKED else 'Touched'} at {v._numbers(body.arm.at)} {how}."


feel = movement(run)
