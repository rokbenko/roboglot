"""Set down what the hand holds, or what hangs on it, and draw back from it.

Down until it stands, still, open, out: each of the four is where plain moves go wrong. In 1,268
releases that others recorded of RoboLab's own arm, 60 of 70 things that stood within 5 mm of their
place and leaned under 5 degrees stayed as they were let go. Of those let go while the hand still
moved it was 23 of 119, and of those pressed on as the hand opened 1 of 7. A finger that stands in
a thing or through it takes it along: with a turn of 45 degrees and more on the spot it came free in
25 of 45 such cases, with less in 26 of 172. What is as wide as the open hand no turn is known to
free, and on our practice engine it jams what has corners.

A hand that leans for what is heavy (`take`, `carry`) comes down as it leans, and is levelled once
the lower side stands, so that the thing never hangs in a level hand that moves."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix, multiply, turned
from roboglot_robolab.movements.body import (
    BEARS_KG,
    BLOCKED,
    LOST,
    THERE,
    TOUCH_N,
    TOUCHED,
    Body,
    Short,
    movement,
    straight,
    touch,
)

DOWN_M_S = 0.05
NEAR_M, NEAR_M_S = 0.03, 0.2
"""Where the height is known at which it will stand, the hand is this quick until so far over it."""
UNDER_M, OVER_M, HIGH_M = 0.04, 0.01, 0.05
"""So far under that height the hand still looks for what it is to stand on. From so far over it on
the answer says that something touched too early, and from `HIGH_M` on it is not let go: it met
something else, such as the rim of what it is to go into. On our practice engine what came to stand
was stopped at most 2 cm over that height, and what weighs over 600 g slides down by up to 5 cm in
the hand on its way."""
LOWER_M = 0.05
"""By so much more over the height that is given a leaning hand has to expect the lower side of what
it holds: what is 14 cm wide stands 3 cm earlier so than level, at 30 degrees."""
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
CLEAR_M, CLEAR_M_S, OUT_M_S = 0.03, 0.08, 0.25
"""The fingers leave what stands between them slowly for so far, so as not to draw it along."""


class Params(v._Params):
    z: float | None = None
    down_cm: float = Field(10.0, ge=0.5, le=40.0)
    back_cm: float = Field(8.0, ge=1.0, le=30.0)
    turn: float = Field(0.0, ge=-90.0, le=90.0)


CARD = (
    "Set down what the hand holds: down until something stops it, then still, open, and back along "
    "the fingers by back_cm, 8 if left out. z: the tool point's height when it stands: quickly to "
    "3 cm over it, slowly to 4 cm under it; over 5 cm above it, or in the air, not let go. "
    "Without z slowly, at most down_cm, 10 if left out. It levels a hand that `take` or `carry` "
    "leaned. turn: only where a finger stands in the thing: 45 to 90, the open hand turns."
)


Lays = Callable[[Body, np.ndarray, float], Awaitable[None]]
"""Brings the rest of something down, once an end of it has touched: from where the hand came from,
and to which height."""


async def run(body: Body, p: Params) -> str:
    return await put(body, p)


async def _levelled(body: Body, at: np.ndarray, turn: np.ndarray, named: v.Angles, end: str) -> str:
    """Down with the hand as it leans until something stops it, and then level, on the way to where
    it is to stand. `THERE` where nothing bears the thing by then, `TOUCHED` where it stands."""
    if end == THERE:
        end = await body.seek(at, speed=DOWN_M_S)
    here, leans, _ = body.arm.leaves()
    if end == LOST or here[2] - at[2] > LOWER_M + HIGH_M:
        return end
    # What has slid down in the hand stands so much sooner; the rest of it is the lower side's.
    lean, half_m = v.angle_between(leans, turn), body.arm.gap_mm / 2000
    slid = max(0.0, (here[2] - at[2] - half_m * math.sin(lean)) / math.cos(lean))
    to, across = at + np.array([0.0, 0.0, slid]), matrix(turn)[:, 1]

    def along(body: Body) -> bool:
        push = float(body.felt @ across)
        more = math.copysign(max(0.0, abs(push) - GIVES_N), push)
        body.aside = body.aside + GIVES * float(body.yields(more * across) @ across) * across
        return False

    where, metres, radians = straight(to, turn)(body.arm.leaves())
    end = await body.way(
        where, metres, TURNS * radians, speed=NEAR_M_S, until=along, most_n=LEVELS_N
    )
    level = v.angle_between(body.arm.leaves()[1], turn) <= LEVEL_RAD
    if end == BLOCKED and not level:  # it stands higher than that: the rest from a little over it
        free = body.arm.leaves()[0] + np.array([0.0, 0.0, OVER_M])
        end = await body.way(*straight(free, turn)(body.arm.leaves()), speed=NEAR_M_S)
    v._memory(body.ctx).angles = named
    if end == LOST:
        return LOST
    stands = (end == BLOCKED and level) or (await body.still())[2] >= TOUCH_N
    return TOUCHED if stands else THERE


async def put(
    body: Body, p: Params, lays: Lays | None = None, *, by: Callable[[Body], bool] | None = None
) -> str:
    """Down until something stops it, and let go of it there, or once `lays` has laid it down.
    `by`: the rule that tells it on the slow part of the way, where it is not a touch."""
    if body.arm.closed and not body.arm.holds:
        raise Short("Not moved: the hand is closed on nothing.")
    wide = body.arm.holds and not body.arm.thin
    (start, turn, _), leans = body.arm.leaves(), body.level()
    lowest = start[2] - p.down_cm / 100 if p.z is None else p.z - UNDER_M
    if lowest >= start[2]:
        raise Short("Not moved: the tool point is more than 4 cm under this z.")
    end = THERE
    if leans is not None:
        turn, named = leans
        if p.z is None or lays is not None:  # where it will stand nobody says
            end = await body.way(*straight(start, turn)(body.arm.leaves()), speed=NEAR_M_S)
            v._memory(body.ctx).angles, leans = named, None
    near_m = NEAR_M if leans is None else NEAR_M + LOWER_M
    if end == THERE and p.z is not None and start[2] > p.z + near_m:
        near = np.array([*start[:2], p.z + near_m])
        end = await body.line(near, speed=NEAR_M_S, until=touch(near - start))
    if leans is not None and p.z is not None and end != LOST:
        end = await _levelled(body, np.array([*start[:2], p.z]), turn, named, end)
    if end == THERE:
        here, _, _ = body.arm.leaves()
        end = await body.seek(np.array([*here[:2], lowest]), speed=DOWN_M_S, by=by)
    went = max(0.0, 100 * float(start[2] - body.arm.at[2]))
    if end == LOST:
        raise Short(f"What the hand held is gone, {went:z.0f} cm further down.")
    if end == THERE:
        raise Short(
            f"Not let go: it touched nothing on {went:z.0f} cm down. Something thin may have slid "
            "up between the fingers, so look where its lower end is."
        )
    await body.still()
    if wide and not body.arm.holds:  # what is pressed out as it touches goes by and by
        raise Short(f"What the hand held is gone, {went:z.0f} cm further down.")
    stood, out, back = body.arm.at, matrix(turn)[:, 0], p.back_cm / 100
    at = f"with the tool point at {v._numbers(stood)}"
    over = 0.0 if p.z is None else float(stood[2] - p.z)
    if over > HIGH_M and lays is None:
        slants = "" if body.level() is None else " The hand leans, so a side of it may stand there."
        raise Short(
            f"Not let go: something stopped it from below {at}, {went:z.0f} cm down and still "
            f"{100 * over:z.0f} cm over that z.{slants} Go up and past that; or `lay_down`, if an "
            "end of it hangs; or leave z out, if it is to stand there."
        )
    early = f", {100 * over:z.0f} cm over that z" if over >= OVER_M else ""
    body.done.append(f"it was stopped from below {at}, {went:z.1f} cm down{early}")
    if lays is not None and p.z is not None and over >= OVER_M:
        await lays(body, start, p.z)
        stood = body.arm.at
    spun = multiply(turned(out, math.radians(p.turn)), turn)
    body.goes(stood, spun)  # both before the thing is let go of
    body.goes(stood - back * out, spun)
    await body.open()
    body.done.append(f"opened to {body.arm.gap_mm:z.0f} mm")
    here, _, _ = body.arm.leaves()
    if p.turn:
        if await body.line(here, spun, speed=OUT_M_S) != THERE:
            raise Short("The open hand could not turn all the way.")
        body.done.append(f"turned {p.turn:g} degrees")
    ways = ((min(CLEAR_M, back), CLEAR_M_S), (back, OUT_M_S))
    for far, speed in ways:  # a wall beside may hold a finger up at first: the end counts
        end = await body.line(here - far * out, speed=speed)
    came = 100 * float((here - body.arm.at) @ out)
    said = v._capital(", ".join([*body.done, f"drew back {came:z.0f} cm"]))
    hung = await body.bears_kg()
    if hung or end != THERE:
        body.done.clear()
        left = f"and about {hung:.1f} kg still hangs on the hand" if hung else "and got no further"
        raise Short(f"{said}, {left}.")
    light = f"Nothing of {1000 * BEARS_KG:.0f} g or more hangs on the hand"
    now = "whether it stands" if lays is None else "how it lies"
    return f"{said}, took {body.took:.1f} s. {light}: look {now}."


set_down = movement(run)
