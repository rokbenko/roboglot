"""The hand on its way to a grip or a place that was given a number.

`measure` numbers the grips of a thing and `room` the places where it goes. A pilot that sends such
a number to `take`, `carry` or `set_down` leaves the way there to the harness, which has all of it
measured: where the hand comes in from, how high it has to go over what stands between, how it is
turned there for the thing to lie as it goes, and how high it is as that stands. Which way goes is
worked out before anything moves. Each is one fixed way, and none is tried by moving."""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import compress, islice, product
from types import SimpleNamespace
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    DOWN,
    angle_between,
    base_for_point,
    matrix,
    pad_forward,
)
from roboglot_robolab.movements import earlier, into, named, placed
from roboglot_robolab.movements.body import Body, Short, call, straight
from roboglot_robolab.movements.held import between, pixel
from roboglot_robolab.movements.level import Level
from roboglot_robolab.movements.over import (
    WAY_M,
    Free,
    Grip,
    Over,
    Pose,
    Stands,
    each_stands,
    go_by,
    way_to,
)

BACKS_M = (named.BEGINS_M, 0.06)
"""How far back along its fingers from the grip the hand begins to come straight in: nearer only
where from farther off nothing goes."""
ON_IT_M, ON_IT_RAD = 0.006, math.radians(4.0)
"""A hand so near to that way in, and turned no farther off, is on it already."""
CLOSED_M = 0.01
"""And one that has closed on something so near to the grip has closed there."""
MOVED_M = 0.03
"""What the hand has taken so near to a grip is what that grip was on."""
OVER_M = 0.05
"""So far over its place what the hand holds goes at the least on the way there."""
BESIDE_M, ASKEW_DEG = 0.025, 12.0
"""What the hand holds is over its place if it is no farther beside that, and turned no farther
off."""
SO_M = 0.03
"""And it has the thing by a grip that is no farther than this from where it closed."""
CLEARS_M = 0.03
"""So much farther than it has to the hand comes level out from under something, if it can: it goes
off to a side from there, past the edges of what is beside it."""
ARM_UP_M = 0.4
"""What hangs no higher than this over the tool point may be met by the arm behind the hand, where
the hand itself has room under it: it goes up by 0.33 m behind one that points straight down."""
OTHERS = 4
"""Where what the hand holds does not go to a place, so many others of the same answer are worked
out to name one of them, without those that the arm cannot hold the hand over."""
SLANTS, SLANT_M = (0.75, 0.5, 0.25), 0.03
"""Where the arm does not get over a place as high as it has to go on the way, the hand comes down
aslant to there from so far along that way on, the farthest first, if it is to come down by so much
at the least."""
LIFTS_M, DRAWS_M = 0.03, 0.08
"""So far up `take` lifts what the hand has closed on, at the least, and so far the open hand draws
back once `set_down` has let go."""


# ── to a grip ────────────────────────────────────────────────────────────────────────────────


async def to_grip(
    body: Body,
    number: int,
    given: Sequence[float | None],
    anyway: bool = False,
    either: bool = True,
) -> np.ndarray:
    """Take the open hand to where it comes in to a grip, and say where that is. `given` are the
    coordinates that the pilot names besides, which go before those of the grip. `anyway`: though
    by the looks something stands there. `either`: with its fingers changed over as well, if that is
    less of a turn."""
    memory = v._memory(body.ctx)
    one = named.find(memory, number)
    if isinstance(one, str):
        raise Short(f"Not moved: {one}.")
    at = np.array([a if b is None else b for a, b in zip(one.at, given, strict=True)])
    here = body.arm.leaves()[0]
    if body.arm.closed and np.linalg.norm(here - at) <= CLOSED_M:
        return at
    # as a `take` that only weighed has left it, where something had stopped it before that
    left = memory.left if memory.left_by == number and given == (None, None, None) else None
    if body.arm.closed and left is not None and np.linalg.norm(here - left[0]) <= CLOSED_M:
        return here
    if body.arm.closed:
        raise Short("Not moved: the hand is closed on something. Set that down first.")
    if await asyncio.to_thread(_is_gone, memory, one):
        raise Short(
            f"Not moved: what grip {number} was on is no longer there. `measure` it where it is "
            "now."
        )
    free = await asyncio.to_thread(Free.of, body)
    so, only = any(its.under and its.grip == number for its in memory.places), not either
    its = at, one.angles, anyway, so, only
    ways, no = await asyncio.to_thread(_ways_in, body, free, *its)
    if ways is None:
        others = [its for its in memory.grips if its.size is one.size and its.number != number]
        for its in sorted(others, key=lambda its: -its.share):
            if (await asyncio.to_thread(_ways_in, body, free, its.at, its.angles))[0] is not None:
                no += f". Grip {its.number} goes: {call('take', grip=its.number)}"
                break
        else:
            if (new := await asyncio.to_thread(_other, body, free, one)) is not None:
                how = f"at pitch {round(new.angles[1])} and yaw {round(new.angles[0])}"
                how = f"{how}, {named.called(new.share)}, is new and goes"
                no += f". Grip {new.number}, {how}: {call('take', grip=new.number)}"
        raise Short(f"Not moved: {no}.")
    for n, way in enumerate(ways):
        to = f"grip {number}" if n + 1 == len(ways) else "the start pose"
        if (stopped := await go_by(body, way)) is not None:
            shows = "No look had shown anything there."
            if free is not None:  # which may show it after all, right beside the way
                shows = (await asyncio.to_thread(free.stopped, stopped)).said
            raise Short(
                f"Not taken: something stopped the hand on the way to {to}, at "
                f"{v._numbers(stopped.at)}. {shows} {call('observe')} shows how it is now."
            )
        body.done.append(f"went to {to}{way.how}")
    return at


def _other(body: Body, free: Free | None, one: named.Named) -> named.Named | None:
    """A grip on the same thing to which the hand gets from where it is, where it does by none that
    was named: that of a hand that leans that holds best, with a number from then on."""
    memory = v._memory(body.ctx)
    if memory.shown is None or not isinstance(one.size, placed.Size):
        return None
    looks = (memory.shown, *memory.looks)
    ways = Level(Over(looks), v.angles_of(body.arm.leaves()[1], memory.angles))
    if (found := ways.other(looks, one.size, lambda to: gets_to(body, free, to))) is None:
        return None
    return named.keep(memory, *found, float(memory.shown.state.t), one.size.foot, one.size)


def _is_gone(memory: Any, one: named.Named) -> bool:
    """Whether what a grip was on is no longer there, by what the hand has taken since or by what a
    camera has seen since."""
    # a look since then shows what there is, such as what lay under that
    for taken in (memory.taken or ()) if memory.touched else ():
        if taken.grip is None or taken.empty or taken.gap_m is None:
            continue
        if np.linalg.norm(taken.grip[0] - one.at) < MOVED_M:
            stands = taken.stands
            if stands is None or np.linalg.norm(stands[0] - taken.grip[0]) > CLOSED_M:
                return True
    if one.size is None or memory.shown is None or memory.shown.state.t <= one.t:
        return False
    off = np.abs((one.size.points - one.at) @ named.hand_of(one.angles))
    its = one.size.points[(off < [0.02, v.OPEN_MM / 2000, 0.02]).all(axis=1)]
    cameras = [eye for eye in memory.shown.cameras.values() if v._placed(eye)]
    return any(earlier.sees_through(camera, its) for camera in cameras)


def _ways_in(
    body: Body,
    free: Free | None,
    at: np.ndarray,
    angles: v.Angles,
    anyway: bool = False,
    so: bool = False,
    only: bool = False,
    over: Over | None = None,
) -> tuple[list[v._Way] | None, str]:
    """The first way there that goes, in one part or by the start pose in two, and from its end
    straight in, or None and what keeps the hand from there. `so`: the way round that the grip has
    goes before the other, for a place under something, where the wrist has turn left for the one
    alone. `only`: no other. `over`: the map of the looks, where there is one already."""
    memory, one = v._memory(body.ctx), Grip(at, angles, float(at[2]))
    both = [one] if only else [one, one.half_round()]
    met = [""] * len(both)
    if not (anyway or memory.touched):  # a touch may have moved what the looks show
        met = each_stands((memory.shown, *memory.looks), both, over)
    if all(met):
        return None, f"by the looks so far {met[0]}"
    here, turn, _ = body.arm.leaves()
    turns = [v.rotation_of(*its.angles) for its, no in zip(both, met, strict=True) if not no]
    if not so:
        turns.sort(key=lambda its: angle_between(turn, its))
    for its in turns:
        ahead = matrix(its)[:, 0]
        back = float((at - here) @ ahead)
        beside = float(np.linalg.norm(at - back * ahead - here))
        on_it = beside < ON_IT_M and 0 <= back <= BACKS_M[0] + ON_IT_M
        if on_it and angle_between(turn, its) < ON_IT_RAD:
            with contextlib.suppress(v._No):
                stood_at(body, at)
                return [], ""
    why, froms = "", list(_froms(body, free)) if so else _froms(body, free)
    for some in [[its] for its in turns] if so else [turns]:
        for there, before in froms:
            for back, its in ((back, its) for back in BACKS_M for its in some):
                begins = at - back * matrix(its)[:, 0]
                try:
                    way = way_to(there, free, (begins, its), v.SPEED_M_S, anyway=anyway)
                    stood_at(_at_end(there, way), at)  # and straight in from there
                    return [*before, way], ""
                except v._InTheWay as no:
                    why = why or no.no
                except v._No as no:
                    why = why or no.wrong
    return None, why


def gets_to(body: Body, free: Free | None, to: Grip) -> bool:
    """Whether the open hand gets to a grip from where it is now, as `take` takes it there."""
    return _ways_in(body, free, to.at, to.angles)[0] is not None


def _at_end(body: Body, way: v._Way) -> Body:
    """The arm at the end of a way, for what is laid out from there."""
    leg = way.legs[-1]
    return _stands(body, leg.goal.at, leg.goal.turn, leg.q)


def _stands(body: Body, at: np.ndarray, turn: np.ndarray, q: Any) -> Body:
    arm = replace(body.arm, at=at, turn=turn, sent_at=at, sent_turn=turn)
    return replace(body, arm=arm if q is None else replace(arm, q=q, q_sent=q))


def has_taken(body: Body, free: Free | None, to: Grip, over: Over | None = None) -> Body | None:
    """The arm once the hand has closed on a grip and lifted that, as `take` does it from where it
    is now and the same way round, or None where it does not get there. How it is folded by then is
    what the way on from there begins with."""
    if (ways := _ways_in(body, free, to.at, to.angles, only=True, over=over)[0]) is None:
        return None
    with contextlib.suppress(v._No):
        there = stood_at(_at_end(body, ways[-1]) if ways else body, to.at)
        return stood_at(there, to.at + LIFTS_M * v._Z)
    return None


def has_put_back(body: Body, its: placed.Held) -> Body | None:
    """The arm once it has stood what it holds back where it was taken, and the open hand has drawn
    back from that, or None where it does not get there."""
    back = its.at - DRAWS_M * matrix(its.turn)[:, 0]
    with contextlib.suppress(v._No):
        ways = [straight(at, its.turn) for at in (its.at, back)]
        stood = _stands(body, *body.goes_by(ways, v.SPEED_M_S))
        return replace(stood, arm=replace(stood.arm, closure=0.0, closed=False))
    return None


def _froms(body: Body, free: Free | None) -> Iterator[tuple[Body, list[v._Way]]]:
    """The arm as it stands, and then as it would stand in the start pose, with the way there."""
    yield body, []
    try:
        way = way_to(body, free, (v.START_AT, DOWN), v.SPEED_M_S)
    except (v._InTheWay, v._No):
        return
    yield _at_end(body, way), [way]  # folded as it is by then, and not as it began


# ── to a place ───────────────────────────────────────────────────────────────────────────────


def held(body: Body) -> placed.Held | None:
    """What the hand holds, as it was measured before the hand closed on it, or else as the last
    look before that shows it, if there was none since."""
    memory = v._memory(body.ctx)
    if (its := placed.held(memory)) is not None or memory.closed is None or memory.grip is None:
        return its
    return know(memory, (memory.shown, *memory.looks), body.arm.gap_mm / 1000)


def know(memory: Any, looks: Sequence[Any], gap_m: float) -> placed.Held | None:
    """Remember what the hand has closed on as these looks show it, all of them from before that,
    where nobody has measured it."""
    if memory.closed is None:
        return None
    at, turn, _ = memory.closed
    if (found := between(looks, at, turn, gap_m)) is not None:
        size = placed.remember(memory, found.thing, float(looks[0].state.t))
        return placed.Held(size, at, turn)
    return None


def _spot(memory: Any, number: int) -> placed.Spot:
    spot = placed.find(memory, number)
    if isinstance(spot, str):
        raise Short(f"Not moved: {spot}.")
    return spot


async def _both(body: Body, number: int) -> tuple[placed.Spot, placed.Held]:
    spot = _spot(v._memory(body.ctx), number)
    if not body.arm.holds:
        raise Short("Not moved: the hand holds nothing.")
    if (its := await asyncio.to_thread(held, body)) is None:
        raise Short(
            "Not moved: no look shows how what the hand holds sits in it, so nobody knows where "
            f"the hand has to be for that to stand in place {number}. Name x, y and z instead."
        )
    return spot, its


def _turned(body: Body) -> tuple[np.ndarray, np.ndarray, v.Angles]:
    """Where the tool point is, and how the hand is turned or, if it leans for what is heavy, how
    it is to be turned where it lets go."""
    here, turn, _ = body.arm.leaves()
    turn, angles = body.level() or (turn, v._memory(body.ctx).angles)
    return here, turn, angles or v.angles_of(turn)


@dataclass(frozen=True)
class Goes:
    """How `carry` takes the hand to a place."""

    asked: dict[str, float]
    """Where it comes over, how high, and how it is turned there."""
    out: np.ndarray | None = None
    """Where it comes level out to first, from under what hangs over it as it is."""
    front: np.ndarray | None = None
    """How far it comes down there, in front of a place that something hangs over."""
    inside: np.ndarray | None = None
    """And where it goes in level to from that."""
    bend: np.ndarray | None = None
    """Where on its way across it begins to come down aslant to over the place, if it does."""

    @property
    def top(self) -> float:
        """How high it goes."""
        return self.asked["z"] if self.bend is None else float(self.bend[2])


def comes_out(body: Body, free: Free | None = None) -> np.ndarray | None:
    """Where the hand comes level out to from under what the looks show over it, or None where
    nothing hangs over it, where nobody knows, and where no level way out is free."""
    if (free := free or Free.of(body) or Free.last(body)) is None:
        return None
    here, turn, _ = body.arm.leaves()
    if into.over_it(free, here, turn) >= into.OVER_M:
        return None
    if (one := into.from_here(free, here, turn)) is None or not one.far:
        return None
    clear = one.front(here) + CLEARS_M * one.out
    with contextlib.suppress(v._No):
        if free.stands_in((clear, turn)) is None:
            return stood_at(body, clear).arm.at
    return one.front(here)


def way_out(body: Body, free: Free | None = None) -> str:
    """The call that brings the hand level out from under what hangs over it as it is, or nothing
    where nothing does, and where it has no such way."""
    if (out := comes_out(body, free)) is None:
        return ""
    x, y, z = (round(float(a), 3) + 0.0 for a in out)
    return call("carry", x=x, y=y, z=z)


def stood_at(body: Body, at: np.ndarray) -> Body:
    """The arm once it has gone straight there with the hand turned as it is, for ways that are laid
    out from there. Raises what the kinematics say where it does not get there."""
    turn = body.arm.leaves()[1]
    return _stands(body, at, turn, body.goes_by([straight(at, turn)], v.SPEED_M_S)[2])


async def over_place(body: Body, number: int, goes: Any) -> Goes:
    """Where `carry` takes the hand for what it holds to hang over a place, turned as it is to
    stand there, and so high that it passes over all that the looks show in between. Or in front of
    the place and then level in, where something hangs low over that, or so that the arm behind the
    hand would meet it up there. `goes` works out the arm's way there, down to where the thing
    stands and out again, gives its joints over the place, and raises where it has none."""
    memory, (spot, its) = v._memory(body.ctx), await _both(body, number)
    free = await asyncio.to_thread(Free.of, body)
    last = None if free is not None else await asyncio.to_thread(Free.last, body)
    over = partial(_over_it, body, free, last=last)
    found, why = await asyncio.to_thread(over, spot, its, goes)
    if found is not None:
        return found
    if start := await asyncio.to_thread(_by_start, body, free or last, spot, its, goes):
        raise Short(f"Not moved: {why}. {start}.")
    others = [one for one in memory.places if one.t == spot.t and one.number != number]
    if blind := spot.under and free is None and last is None:  # the answer names a look by now
        others = []
    others = [one for one in others if not one.used and one.of is spot.of]
    held_there = partial(_holds_over, body, its)
    for other in islice((one for one in others if held_there(one)), OTHERS):
        if (await asyncio.to_thread(over, other, its, goes))[0] is not None:
            why += f". Place {other.number} goes: {call('carry', place=other.number)}"
            break
    else:
        if spot.under and not blind:
            why += await asyncio.to_thread(_anew, body, spot, its)
        elif not spot.under and (out := await asyncio.to_thread(way_out, body, free or last)):
            why += f". Level out from under what hangs over the hand it goes: {out}"
        elif not spot.under:
            why += await asyncio.to_thread(_anew, body, spot, its)
    raise Short(f"Not moved: {why}.")


def first_gets(
    body: Body, spots: Sequence[placed.Spot], its: placed.Held, goes: Any
) -> tuple[int | None, list[str]]:
    """The first of these places over which the hand gets with what it holds (`over_place`), or None
    where it gets over none, and what keeps it from each that was asked after before. Where nothing
    hangs over a place the last looks settle that: `_over_it` goes by them where it has no way over
    what older ones have shown too."""
    free, kept = Free.of(body), list[str]()
    last = None if free is not None else Free.last(body)
    with kinematics.only_asked():
        for i, spot in enumerate(spots):
            over = _over_it if spot.under else _over
            found, why = over(body, free, spot, its, goes, last=last)
            if found is not None:
                return i, kept
            kept.append(why)
    return None, kept


def by_start(body: Body, number: int, its: placed.Held, goes: Any) -> str:
    """The calls that bring what the hand holds to a numbered place by way of the start pose, or
    nothing where that does not go either."""
    spot = placed.find(v._memory(body.ctx), number)
    if isinstance(spot, str):
        return ""
    return _by_start(body, Free.of(body) or Free.last(body), spot, its, goes)


def _by_start(body: Body, free: Free | None, spot: placed.Spot, its: placed.Held, goes: Any) -> str:
    """The calls that bring what the hand holds to a place by way of the start pose, where that
    goes. A look leaves the hand wherever its camera had to be, and the arm may have no way on from
    there: `room` then named the `carry` that was refused, and that named `room`."""
    here, turn, _ = body.arm.leaves()
    if free is None:
        return ""
    way = free.over([(here, turn), (v.START_AT, DOWN)], stays=True)
    if isinstance(way, Stands):
        return ""
    home = v.START | {"z": round(max(float(at[2]) for at, _ in way), 3)}
    to = np.array([home[name] for name in "xyz"])
    with contextlib.suppress(v._No):
        there = _stands(body, *body.goes_by([straight(to, DOWN)], v.HOLDING_M_S))
        if _over_it(there, free, spot, its, partial(goes, body=there))[0] is not None:
            brings = [(verb, {"place": spot.number}) for verb in ("carry", "set_down")]
            steps: list[dict[str, Any]] = [
                {"verb": verb, "params": params} for verb, params in [("carry", home), *brings]
            ]
            steps.append({"verb": "observe"})
            return f"By way of the start pose it goes: {call('robot_run_verbs', steps=steps)}"
    return ""


def _holds_over(body: Body, its: placed.Held, spot: placed.Spot) -> bool:
    """Whether the arm can hold the hand over a place at all, one way round or the other, as low as
    it has to go there. That is known at once, and the way there only after a second or more."""
    _, _, like = _turned(body)
    return any(not _out_of_reach(body, *goal) for goal in placed.goals(its, spot, like))


def _out_of_reach(body: Body, at: np.ndarray, angles: v.Angles) -> str:
    """What the kinematics say where the arm does not hold the hand turned so with the tool point
    there, or nothing where it does."""
    mount = base_for_point(at, v.rotation_of(*angles), pad_forward(body.arm.closure))
    near = kinematics.START_RAD if body.arm.q is None else body.arm.q
    held = kinematics.inverse(mount, near)
    return v._No(held.why).wrong if isinstance(held, kinematics.Unreachable) else ""


def _over_it(
    body: Body,
    free: Free | None,
    spot: placed.Spot,
    its: placed.Held,
    goes: Any,
    *,
    last: Free | None = None,
) -> tuple[Goes | None, str]:
    """As `_over` has it, first over all that older looks have shown too. Where the arm does not get
    over that it goes by the last ones, but not in to a place that something hangs over: that they
    may not show, and a hand would come down on it."""
    if (known := free or last) is not None and known.more is not None:
        found, why = _over(body, known.more, spot, its, goes)
        if found is not None or spot.under:
            return found, why
    return _over(body, free, spot, its, goes, last=last)


def _over(
    body: Body,
    free: Free | None,
    spot: placed.Spot,
    its: placed.Held,
    goes: Any,
    *,
    last: Free | None = None,
) -> tuple[Goes | None, str]:
    """The same for one place, or None and what keeps the hand from there: for each way round that
    the thing goes there, first that for which the hand turns least. `last`: what the last look
    showed where something has been met since. That keeps it from nowhere, but it goes over it."""
    here, turn, like = _turned(body)
    why, fits, known = "", "", free or last  # what keeps it from there turned so that it fits
    if spot.under and known is None:
        look = [{"verb": "observe"}, {"verb": "carry", "params": {"place": spot.number}}]
        return None, (
            "something hangs low over that place, and since something was touched nobody knows "
            f"what stands where: {call('robot_run_verbs', steps=look)}"
        )
    asked = into.OVER_M if spot.under else 0.0, spot.under  # and whether that is known by now
    todo = [(*goal, *asked) for goal in placed.goals(its, spot, like)]
    high: Goes | None = None
    hung = False
    while todo:
        at, angles, under, sure = todo.pop(0)
        ends = v.rotation_of(*angles)
        to = np.array([*at[:2], max(float(here[2]), float(at[2]) + OVER_M)])
        low = np.array([*at[:2], float(at[2]) + OVER_M])
        out = front = inside = None
        if not under and (no := _out_of_reach(body, low, angles)):
            fits = fits or no  # and from any higher it would come down through there
            continue
        if under and known is not None:
            if (level := into.to_place(known, at, ends, (here, turn), under)) is None:
                why = why or (
                    "something hangs low over that place, and as the hand holds the thing, at "
                    f"pitch {round(angles[1])}, it does not get in under that by the looks so far"
                )
                continue
            if level.far:
                to = front = level.front(at)
                inside = level.inside(at)
        if known is not None:
            way = known.over([(here, turn), (to, ends)], stays=front is None)
            up = isinstance(way, Stands) and not way.leg  # something is over it as it is
            if up and (out := comes_out(body, known)) is not None:
                way = known.over([(out, turn), (to, ends)], stays=front is None)
            if not isinstance(way, Stands):
                to = np.array([*to[:2], max(float(pose[0][2]) for pose in way)])
                rise = float(to[2] - at[2])
                if not sure and into.over_it(known, at, ends, rise, now=(here, turn)) < rise:
                    # it would come down on what nobody had seen when that place got its number
                    hung = True
                    todo[:0] = [(at, angles, over, True) for over in (rise + ARM_UP_M, 0.0)]
                    continue
            elif free is not None:
                fits = fits or f"{way}"
                continue
        goal = dict(zip(("x", "y", "z"), map(float, to), strict=True))
        goal |= dict(zip(("yaw", "pitch", "roll"), map(float, angles), strict=True))
        found = Goes(goal, out, front, inside)
        try:
            q = goes(found, float(at[2]), known)
        except v._No as no:
            bent = None
            if known is not None and front is None and not isinstance(way, Stands):
                begin = (here if out is None else out), turn
                down = float(low[2]), float(at[2])
                bent = _aslant(body, known, begin, (to, ends), down, found, goes)
            if bent is None:
                fits = fits or no.wrong
                if hung and front is not None:
                    by = f"level in under it {no.wrong}"
                    why = why or f"something hangs low over that place, and {by}"
                continue
            found, q = bent
        arm = None if q is None or known is None or front is not None else known.arm_meets([(0, q)])
        if arm is None:
            return found, ""
        # up there something hangs that the arm behind the hand would meet: level in under it, then
        fits, high = fits or f"over that place {arm}", high or found
        if not sure:
            todo.insert(0, (at, angles, float(to[2] - at[2]) + ARM_UP_M, True))
    if free is None and high is not None:
        return high, ""
    return None, (hung and why) or fits or why


def _aslant(
    body: Body, free: Free, begin: Pose, end: Pose, down: tuple[float, float], way: Goes, goes: Any
) -> tuple[Goes, Any] | None:
    """The same way up and across, but down aslant to over the place as soon as the looks have
    nothing under that, and the arm's joints at its end: what hangs far down from the hand has to go
    higher over other things than the arm gets that far out. None where that does not go either.
    `down`: to what height it has to come over the place at the least, and then to set it down."""
    (at, turn), (to, ends), (low, z) = begin, end, down
    if to[2] - low < SLANT_M:
        return None
    up = np.array([*at[:2], to[2]])
    bends = [np.array([*(at[:2] + one * (to[:2] - at[:2])), to[2]]) for one in SLANTS]
    lows = [np.array([*to[:2], high]) for high in (low, (low + float(to[2])) / 2)]
    held = _held(body, [*bends, *lows], ends)  # known at once, and the rest is not
    for bend, over in product(compress(bends, held), [*compress(lows, held[len(bends) :])]):
        if free.meets([(at, turn), (up, turn), (bend, ends), (over, ends)], WAY_M) is not None:
            continue
        bent = replace(way, asked=way.asked | {"z": float(over[2])}, bend=bend)
        with contextlib.suppress(v._No):
            return bent, goes(bent, z, free)
    return None


def _held(body: Body, ats: Sequence[np.ndarray], turn: np.ndarray) -> list[bool]:
    """At which of these places the arm can hold the hand turned so, with some room about it."""
    bases = np.array([base_for_point(at, turn, pad_forward(body.arm.closure)) for at in ats])
    turns = np.array([matrix(base[3:]) for base in bases])
    return [bool(one) for one in kinematics._which_hold(turns, bases[:, :3])]


def goes_else(body: Body, number: int, goes: Any, free: Free, than: Goes, higher: float) -> bool:
    """Whether by these looks the hand goes to a numbered place by another way than the one on which
    something has stopped it: level in, or higher by so much at the least."""
    spot = placed.find(v._memory(body.ctx), number)
    if isinstance(spot, str) or (its := held(body)) is None:
        return False
    way, _ = _over_it(body, None, spot, its, goes, last=free)
    if way is None or than.front is not None:
        return False
    return way.front is not None or way.top >= than.top + higher


def _anew(body: Body, spot: placed.Spot, its: placed.Held) -> str:
    """What to send where the hand does not get in under what hangs over a place as it holds the
    thing: the calls that take it anew by a grip that does, or `room`, which finds one."""
    memory = v._memory(body.ctx)
    if spot.grip and not _has_it_so(memory, spot, its):
        steps = [*puts_back(body, its), ("take", {"grip": spot.grip})]
        steps += [(verb, {"place": spot.number}) for verb in ("carry", "set_down")]
        chain: list[dict[str, Any]] = [{"verb": verb, "params": params} for verb, params in steps]
        chain.append({"verb": "observe"})
        return f". By grip {spot.grip} it does: {call('robot_run_verbs', steps=chain)}"
    cameras = {} if memory.shown is None else memory.shown.cameras
    cameras = {name: one for name, one in cameras.items() if v._placed(one)}
    shows = pixel(cameras, np.array([[*spot.middle, spot.height]]), BESIDE_M)
    if shows is None:
        return ""
    here = dict(zip(("camera", "u", "v"), shows, strict=True))
    return f". Ask how it does: {call('room', **here)}"


def _has_it_so(memory: Any, spot: placed.Spot, its: placed.Held) -> bool:
    """Whether the hand has a thing by the grip by which that gets in to a place under something."""
    if isinstance(one := named.find(memory, spot.grip), str):
        return False
    askew = math.degrees(angle_between(v.rotation_of(*one.angles), its.turn))
    return askew < ASKEW_DEG and float(np.linalg.norm(one.at - its.at)) < SO_M


def puts_back(body: Body, its: placed.Held) -> list[tuple[str, dict[str, Any]]]:
    """The calls that stand what the hand holds where it stood as it was taken, for it to be taken
    anew by another grip: that place gets a number."""
    memory, size = v._memory(body.ctx), its.size
    here, turn, _ = body.arm.leaves()
    yaw = round(size.yaw)
    where = SimpleNamespace(middle=size.middle, yaw=yaw, turns=(yaw, yaw))
    number = placed.keep(memory, [where], size.foot, True, body.arm.t)[0]
    over = float(np.hypot(*(here - its.at)[:2])) < ON_IT_M
    there = over and angle_between(turn, its.turn) < ON_IT_RAD
    back = [] if there else [("carry", {"place": number})]
    return [*back, ("set_down", {"place": number})]


def unturned(body: Body, number: int) -> np.ndarray | None:
    """Where the tool point is once what the hand holds stands in a place, turned as it is now, or
    None where nobody knows."""
    spot = placed.find(v._memory(body.ctx), number)
    if isinstance(spot, str) or (its := held(body)) is None:
        return None
    _, turn, _ = _turned(body)
    any_ = placed.goals(its, replace(spot, yaw=None), v.angles_of(turn))
    return min(any_, key=lambda one: angle_between(turn, v.rotation_of(*one[1])))[0]


async def on_place(body: Body, number: int) -> tuple[float, bool]:
    """How high the tool point is where what the hand holds stands in a place, and whether it fits
    there. Raises where the hand is not over that place."""
    spot, its = await _both(body, number)
    here, turn, like = _turned(body)

    def off(goal: tuple[np.ndarray, v.Angles]) -> tuple[float, float]:
        askew = math.degrees(angle_between(turn, v.rotation_of(*goal[1])))
        return float(np.hypot(*(goal[0] - here)[:2])), askew

    goal = min(placed.goals(its, spot, like), key=lambda one: off(one)[0] + off(one)[1] / 1000)
    beside, askew = off(goal)
    if beside > BESIDE_M or askew > ASKEW_DEG:
        by = f"{100 * beside:.0f} cm beside it"
        by = by if beside > BESIDE_M else f"turned {askew:.0f} degrees off"
        raise Short(
            f"Not let go: for place {number} the hand is {by}: {call('carry', place=number)} first."
        )
    return float(goal[0][2]), spot.fits


def use(memory: Any, number: int) -> None:
    """Something stands in a place now."""
    memory.places = tuple(
        replace(one, used=True) if one.number == number else one for one in memory.places
    )


def next_place(memory: Any) -> int | None:
    """The place that what the hand holds is to go to, if one was asked for it that is still
    free, and under nothing but where the hand has it by the grip for that: the first of the last
    answer that gave any."""
    if (its := placed.held(memory)) is None:
        return None
    some = [one for one in memory.places if one.of is its.size and not one.used]
    some = [one for one in some if not one.under or _has_it_so(memory, one, its)]
    last = max((one.t for one in some), default=0.0)
    return min((one.number for one in some if one.t == last), default=None)
