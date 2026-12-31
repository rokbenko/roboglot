"""Where a thing is by now that a grip did not bring up, by a look at the end of that movement.

A pilot goes on by the numbers that it has. In our practice flights an LLM that read "measure anew
what is there now" did so after 6 of 26 such answers, and a call that an answer wrote out with its
numbers was its next one in 10 of 11. After 187 of 188 `take`s that had failed the same chain ended
with a look, so the pilot gets the pictures with the answer, and what it lacks is where to point. So
the movement looks too, once its hand is out of the way. That costs the arm no time, and nothing has
moved until the look of the chain, so a pixel that is named by the one is right in the other."""

from __future__ import annotations

import asyncio
import math
from contextlib import suppress
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from roboglot.transport.base import TransportError
from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Body, Short, call, ways_of
from roboglot_robolab.movements.held import SEEN_M, Held, pixel
from roboglot_robolab.movements.look_at import Params as LookAt
from roboglot_robolab.movements.look_at import _hands_camera, _ways
from roboglot_robolab.movements.measure import Thing, grow
from roboglot_robolab.movements.over import Over, _ground
from roboglot_robolab.movements.own import Own

NEAR_M, HERE_M, ABOVE_M, AWAY_M, MOST = 0.1, 0.04, 0.01, 0.015, 3
"""How far from the grip it is looked for, how near to that it is taken for what was meant whatever
its size, how high over the ground it goes at the least, how near to a thing that was asked for its
own points are, and how many are asked for at the most, the nearest first."""
ALIKE_M, ALIKE = 0.025, 0.3
"""By how much its length, its width and its height may be off, the three in order of size, for it
to be the same thing: it may have fallen over since, and another side of it is seen then."""
BACK_TO_M, BACK_M_S = 0.1, 0.25
"""How far from where it closed the open hand is at the least where nothing came of it, for the
camera on it to see what lies there, and how fast it goes back so far."""
LOOKS_DEG = (80, 60)
"""How steeply that camera looks down where no look shows the thing any more."""
MOVED_M, SAME = 0.015, 0.75
"""It still is where it was if its middle is within this, or if so much of what one of the two looks
shows of it is that near to what the other shows: from another side other parts of it are seen."""


@dataclass(frozen=True)
class Now:
    """The thing as it is now."""

    held: Held
    """With where the hand had closed on it, which has gone along, and the cameras of this look."""
    moved: np.ndarray | None
    """How far it is from where the thing was that the looks before had between the pads, along x
    and y, or None where they had none there, or none of its size."""
    stays: bool = False
    """Whether it still is where that was."""


async def picture(body: Body) -> Any | None:
    """What the cameras show now, or None where no picture comes."""
    transport: Any = body.ctx.transport
    with suppress(TransportError):
        seen = await transport.look()
        return seen if seen.state.readable else None
    return None


def counts(body: Body, seen: Any) -> None:
    """This look counts as the last one from here on, so a pixel that the answer names goes by it
    even where no `observe` ends the chain. One that does brings its pictures all the same: the
    pilot has not seen these (`whole`)."""
    memory = v._memory(body.ctx)
    memory.shown, memory.whole, memory.touched, memory.met = seen, False, False, None


async def look(body: Body) -> Any | None:
    """What the cameras show now, which counts from here on, or None where no picture comes."""
    if (seen := await picture(body)) is not None:
        counts(body, seen)
    return seen


def find(seen: Any, was: Held | None, at: np.ndarray, turn: np.ndarray, gap_m: float) -> Now | None:
    """What a grip there was at, as this look shows it now: the nearest thing of the size that the
    looks before had between its pads, or whatever is right there."""
    points, own = Over([seen]).points, Own.of(seen)
    cameras = {name: one for name, one in seen.cameras.items() if v._placed(one)}
    near = points[np.linalg.norm(points[:, :2] - at[:2], axis=1) < NEAR_M]
    if not len(near):
        return None
    ground = _ground(points, at[None]) if was is None else was.thing.stands
    ground = float(near[:, 2].min()) if ground is None else ground
    near, there = near[near[:, 2] > ground + ABOVE_M], None
    for _ in range(MOST):
        if not len(near):
            break
        place = near[np.linalg.norm(near - at, axis=1).argmin()]
        here, thing = float(np.linalg.norm(place - at)) < HERE_M, None
        if was is None and not here:
            break
        if (shown := pixel(cameras, place[None], 2 * SEEN_M)) is not None:
            with np.errstate(all="ignore"):
                thing = grow(cameras, *shown, own)
        if isinstance(thing, Thing):
            if was is not None and _alike(was.thing, thing):
                moved = np.asarray(thing.middle - was.thing.middle)[:2]
                if far(moved) < NEAR_M:
                    held = Held(thing, at + np.array([*moved, 0.0]), turn, gap_m, cameras)
                    return Now(held, moved, _stays(was.thing.points, thing.points, moved))
            if there is None and here:
                there = Now(Held(thing, at, turn, gap_m, cameras), None)
                if was is None:
                    break
        its = place[None] if not isinstance(thing, Thing) else np.vstack((place, thing.points))
        near = near[~_close(near, its)]
    return there


def _close(points: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Which of the points are at one of the others."""
    others = s._thinned(others)
    return s.near_any(points, np.column_stack((others, np.full(len(others), AWAY_M))))


def _stays(was: np.ndarray, now: np.ndarray, moved: np.ndarray) -> bool:
    """Whether the points that two looks show of a thing are of one that has not moved."""
    was, now = s._thinned(was), s._thinned(now)
    return far(moved) < MOVED_M or max(_close(was, now).mean(), _close(now, was).mean()) >= SAME


def _alike(one: Any, other: Any) -> bool:
    """Whether two things are as long, as wide and as high, in whatever order."""

    def sizes(thing: Any) -> list[float]:
        foot = thing.low if thing.stands is None else thing.stands
        return sorted(map(float, (thing.length, thing.width, thing.top - foot)))

    pairs = zip(sizes(one), sizes(other), strict=True)
    return all(abs(a - b) <= max(ALIKE_M, ALIKE * max(a, b)) for a, b in pairs)


async def tells(
    body: Body,
    was: Held | None,
    at: np.ndarray,
    turn: np.ndarray,
    gap_m: float,
    *,
    part: bool = False,
    count: str = "",
    stopped: np.ndarray | None = None,
) -> str:
    """The end of an answer that has brought nothing: the hand opens and goes back from there, or
    from where it was `stopped`, and a look says where the thing is by now, with the call that
    measures it, or another `part` of it."""
    back = await draws_back(body, at if stopped is None else stopped)
    seen, now = await look(body), None
    if seen is not None:
        now = await asyncio.to_thread(find, seen, was, at, turn, gap_m)
    goes = await asyncio.to_thread(goes_on, body, now, at, part)
    return f"{back}, took {body.took:.1f} s.{count} {goes}"


async def draws_back(body: Body, at: np.ndarray) -> str:
    """The hand opens, if it is shut, and goes back along its fingers until it is far enough from
    where it closed. What an answer says of that."""
    if body.arm.closed:
        await body.open()
    here, turn, _ = body.arm.leaves()
    goes_m = BACK_TO_M - float(np.linalg.norm(here - at))
    for by in (goes_m, goes_m / 2) if goes_m > v.ARRIVED_M else ():
        with suppress(v._No):
            await body.line(here - by * matrix(turn)[:, 0], speed=BACK_M_S)
            break
    return f"The hand is open and {100 * float(np.linalg.norm(body.arm.at - at)):.0f} cm from there"


def goes_on(body: Body, now: Now | None, at: np.ndarray, part: bool) -> str:
    """Where the thing is by now, and the call that measures it there: another `part` of it with two
    upright sides, if that is better and it has one, and else where it balances."""
    if now is None:
        return f"Look what is there now: {_looks_at(body, at)}."
    held, its = now.held, now.held.thing
    where = f"at ({its.middle[0]:.3f}, {its.middle[1]:.3f}), its top at z {its.top:.3f}"
    if now.moved is None:
        said = f"The nearest thing there now is {where}"
    elif now.stays:
        said = f"It still is {where}"
    else:
        went = f"{100 * far(now.moved):.0f} cm {ways_of(now.moved)} of there"
        said = f"It is no longer seen there. The nearest thing of its size is {went}, {where}"
    if part and (other := held.other()):
        return f"{said}, and has another part with two upright sides: {other}."
    middle = its.middle if held.balances is None else held.balances[:2]
    measured = held.measured(np.array([*middle, its.top]))
    return f"{said}: {measured or _looks_at(body, at)}."


def _looks_at(body: Body, at: np.ndarray) -> str:
    """The calls that look at a place from above with the camera on the hand, if the arm can, and
    else the plain look."""
    x, y, z = (round(float(a), 3) + 0.0 for a in at)
    yaw = v.angles_of(body.arm.leaves()[1])[0]
    with suppress(Short, v._No):
        _, on_hand = _hands_camera(v._memory(body.ctx).shown)
        for pitch, by in product(LOOKS_DEG, (0, 90)):
            its = {"x": x, "y": y, "z": z, "yaw": round(v._wrapped(math.radians(yaw + by)))}
            ask = LookAt.model_validate(its | {"pitch": pitch})
            for view in _ways(body, ask, on_hand)[:1]:
                with suppress(v._No):
                    body.goes(view.at, view.turn)
                    looks = [{"verb": "look_at", "params": its | {"pitch": pitch}}]
                    return call("robot_run_verbs", steps=[*looks, {"verb": "observe"}])
    return call("robot_observe")


def far(way: np.ndarray) -> float:
    return math.hypot(float(way[0]), float(way[1]))
