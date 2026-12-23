"""Whether all of the hand has room where its fingers have, and how it could come instead.

`measure` looks beside a thing for the fingers that go down there. What comes after them is wider:
their own links, the palm, the wrist with what rides on it, and the arm. So beside something tall,
or under a roof, both fingers have room and the hand never gets there. Here it is asked of the map
of `space.py`, which has all that was seen since something was last touched."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import base_for_point, matrix, pad_forward
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.own import Own

IN_M, TIPS_IN_M, ARM_IN_M = 0.004, 0.006, 0.012
"""The hand has no room where it would stand in something by more than this, and its fingertips and
the arm behind it by more than these: the thing between the tips may be as wide as they are open,
and the arm's spheres are larger than it is. Counted with a strict engine, see the protocol."""
BACK_M, STEP_M = 0.06, 0.02
"""So far back along its fingers it needs room too, since it comes in straight, and this often that
is looked at."""
UNDER_M, SHORT_M = 0.02, 0.01
"""A grip from above has room if it has it so far under the top of the thing, which is as deep as
the pilot goes of itself, or so little before its end: there the hand closes as well."""
LEANS_DEG = (15, 30, 45, 60, 75, 90)
PAD_M, LOW_M, HOLD_M = 0.011, 0.003, 0.01
"""How far a fingertip reaches to both sides along the thing, how far over what that stands on the
lowest of a leaning hand stays, and how much of the thing it has to have between its tips there."""
COLUMN_M = 0.03
"""Points no farther than this beside another are of the same thing, for how high that goes."""


@dataclass(frozen=True)
class Grip:
    """The tool point of an open hand that is about to close, its yaw, pitch and roll, and how high
    what it closes on goes."""

    at: np.ndarray
    angles: v.Angles
    top: float

    def half_round(self) -> Grip:
        """With the two pads changed over: the same grip, and the hand's other side goes first."""
        yaw, pitch, roll = self.angles
        if pitch == 90:
            return replace(self, angles=((yaw + 360.0) % 360.0 - 180.0, pitch, roll))
        return replace(self, angles=(yaw, pitch, (roll + 360.0) % 360.0 - 180.0))


@dataclass(frozen=True)
class Meets:
    """What the hand or the arm would stand in."""

    part: str
    at: np.ndarray
    top: float


def arm_in(points: np.ndarray, q: np.ndarray) -> tuple[float, int]:
    """By how much the arm at these joints stands in these points at the most, and in which."""
    if not len(points):
        return -math.inf, 0
    skin = s.skin(q)
    far, which = s.nearest(points, skin[:, :3], 0.1)
    into = skin[:, 3] - far
    worst = int(into.argmax())
    return float(into[worst]), int(which[worst])


class Over:
    """The map, and the open hand that is held against it."""

    def __init__(self, looks: Sequence[Any]) -> None:
        now = looks[0].state
        own = s.body_of(now.q, now.tool, float(now.gripper), s.lens_of(looks[0]))
        self.points, self.q = s.Space.seen(looks, own).points, now.q
        self.hand = s.Hand.of(0.0)  # a camera on it touches nothing in the robot's own file
        tips = [i % len(s._FINGER) >= s._SWINGS for i in range(2 * len(s._FINGER))]
        tips += [False] * (len(self.hand.parts) - len(tips))
        self.least = np.where(tips, -TIPS_IN_M, -IN_M)

    def meets(self, grips: Sequence[Grip]) -> list[Meets | None]:
        """What the hand meets at each of these grips, or on its last way there."""
        if not len(grips) or not len(self.points):
            return [None] * len(grips)
        back = np.arange(0.0, BACK_M + 1e-9, STEP_M)
        turns = np.array([matrix(v.rotation_of(*grip.angles)) for grip in grips])
        at = np.array([g.at - back[:, None] * r[:, 0] for g, r in zip(grips, turns, strict=True)])
        spheres = self.hand.stands(at.reshape(-1, 3), np.repeat(turns, len(back), axis=0))
        far, which = s.nearest(self.points, spheres.reshape(-1, 3), 0.1)
        spare = far.reshape(len(grips), -1, len(self.least)) - self.hand.radii - self.least
        which = which.reshape(spare.shape)
        out: list[Meets | None] = []
        for own, near in zip(spare, which, strict=True):
            i, j = np.unravel_index(int(own.argmin()), own.shape)
            out.append(None if own[i, j] >= 0 else self._told(self.hand.parts[j], near[i, j]))
        return out

    def arm_meets(self, grip: Grip) -> Meets | str | None:
        """What the arm behind the hand meets there, or why it cannot hold the hand so."""
        ahead = pad_forward(0.0)
        mount = base_for_point(grip.at, v.rotation_of(*grip.angles), ahead)
        held = kinematics.inverse(mount, kinematics.START_RAD if self.q is None else self.q)
        if isinstance(held, kinematics.Unreachable):
            return held.why
        into, point = arm_in(self.points, held.q)
        return None if into <= ARM_IN_M else self._told("arm", point)

    def _told(self, part: str, point: Any) -> Meets:
        at = self.points[point]
        beside = np.linalg.norm(self.points[:, :2] - at[:2], axis=1) < COLUMN_M
        return Meets(part, at, float(self.points[beside, 2].max()))

    def leaning(self, grip: Grip, ground: float) -> Iterator[Grip]:
        """The same grip from above with the hand leant to both sides, round the line on which its
        pads close: the least first. None on what is so low that it would lie under them."""
        yaw, pitch, _ = grip.angles
        for lean in LEANS_DEG if pitch == 90 and grip.top - ground >= LOW_M + HOLD_M else ():
            a = math.radians(90 - lean)
            low = ground + v.TIP_M * math.sin(a) + PAD_M * math.cos(a) + LOW_M
            at = np.array([*grip.at[:2], max(float(grip.at[2]), low)])
            for turned in (0.0, 180.0):
                facing = (yaw + turned + 180.0) % 360.0 - 180.0
                yield replace(grip, at=at, angles=(facing, 90.0 - lean, 0.0))


def whole_hand(looks: Sequence[Any], thing: Any) -> list[str]:
    """Hold the grips that `measure` found on a thing against these looks, the newest first. One
    that has room for all of the hand only with that turned half round is turned so, in `thing`,
    and one that has none either way comes after the others there. What comes back is what there is
    to say of it all: nothing where there is room anyway, nor while the hand holds something."""
    looks = [seen for seen in looks if seen.state.readable]
    own = Own.of(looks[0]) if looks else None
    if own is None or own.holds or not any(True for _ in _grips(thing)):
        return []
    over, out = Over(looks), []
    stuck: list[Grip] = []
    last: set[tuple[int, int]] = set()
    goes = False
    for grips, i, grip in _grips(thing):
        other = grip.half_round()
        first, second = (_stands(over, one) for one in (grip, other))
        if not isinstance(first, Meets):
            goes = True
        elif second is None:
            goes, grips[i] = True, _turned(grips[i], other)
            out.append(f"Turned by 180 degrees, {_named(grip)}, {_words(grip, first)}.")
        else:
            stuck.append(grip)
            last.add((id(grips), i))
            out.append(f"But {_named(grip)} {_words(grip, first)}, and turned by 180 degrees too.")
    for grips in _lists(thing) if goes else ():
        grips[:] = [
            grips[i] for i in sorted(range(len(grips)), key=lambda i: (id(grips), i) in last)
        ]
    if goes or not stuck:
        return out
    ground = thing.low if thing.stands is None else thing.stands
    leans = [one for grip in stuck for one in over.leaning(grip, ground)]
    return [*out, _otherwise(over, leans)] if leans else out


def stands(looks: Sequence[Any], at: np.ndarray, turn: np.ndarray) -> str:
    """What all of the hand, or the arm behind it, would stand in at a grip by these looks, for a
    hand that something has stopped on its way there; nothing where they show nothing."""
    grip = Grip(at, v.angles_of(turn), float(at[2]))
    looks = [seen for seen in looks if seen is not None and seen.state.readable]
    meets = _stands(Over(looks), grip) if looks else None
    return _words(grip, meets) if isinstance(meets, Meets) else ""


def _stands(over: Over, grip: Grip) -> Meets | str | None:
    """What the hand meets there, or the arm behind it, or why the arm cannot hold it so."""
    low, grips = float(grip.at[2]), [grip]
    if grip.angles[1] == 90:
        high = max(low + SHORT_M, grip.top - UNDER_M)
        for z in np.arange(low + SHORT_M, high + 0.001, SHORT_M):
            grips.append(replace(grip, at=np.array([*grip.at[:2], z])))
    first, *more = [
        met or over.arm_meets(one) for met, one in zip(over.meets(grips), grips, strict=True)
    ]
    return None if None in more else first


def _otherwise(over: Over, grips: list[Grip]) -> str:
    """The first of these at which all of the hand has room, the least leaning one."""
    grips.sort(key=lambda one: -one.angles[1])
    for grip, meets in zip(grips, over.meets(grips), strict=True):
        if meets is None and over.arm_meets(grip) is None:
            fingers = matrix(v.rotation_of(*grip.angles))[:, 0]
            return (
                f"All of the hand has room {_named(grip)}, straight in from "
                f"{v._numbers(grip.at - BACK_M * fingers)} to {v._numbers(grip.at)}."
            )
    return "Nor has it room when it leans to one side or the other over the same grip."


def _lists(thing: Any) -> list[list[Any]]:
    """The grips from above that `measure` found on a thing, the one that leans along its rim,
    and those of a part of it."""
    return [thing.grips, thing.along, thing.part.holds if thing.part is not None else []]


def _grips(thing: Any) -> Iterator[tuple[list[Any], int, Grip]]:
    """Every grip of a thing for which the fingers have room, or nobody sees that they have not,
    with the list that it is in and its place there."""
    for grips in _lists(thing):
        for i, one in enumerate(grips):
            if hasattr(one, "angles") and one.grip.free < 2:
                top = thing.top if grips is thing.along else thing.part.top
                yield grips, i, Grip(np.asarray(one.at), one.angles, top)
            elif not hasattr(one, "angles") and one.free < 2:
                at = np.array([*one.at, one.z])
                yield grips, i, Grip(at, (math.degrees(one.yaw), 90.0, 0.0), thing.top)


def _turned(grip: Any, by: Grip) -> Any:
    """`measure`'s own grip or hold with the hand turned as `by` says, half round."""
    if hasattr(grip, "angles"):  # what is to its left and right goes by its yaw
        sides = grip.sides[::-1] if by.angles[1] == 90 else grip.sides
        return replace(grip, angles=by.angles, sides=sides)
    left, right, also = grip.right, grip.left, grip.also[::-1]
    return replace(grip, yaw=math.radians(by.angles[0]), left=left, right=right, also=also)


def _named(grip: Grip) -> str:
    yaw, pitch, roll = (round(a) + 0 for a in grip.angles)
    return f"at {f'pitch {pitch}, ' * (pitch != 90)}yaw {yaw}{f', roll {roll}' * bool(roll)}"


def _words(grip: Grip, meets: Meets) -> str:
    """What stands there, as seen from between the fingers."""
    yaw, off = math.radians(grip.angles[0]), meets.at[:2] - grip.at[:2]
    ahead = float(off @ [math.cos(yaw), math.sin(yaw)])
    left = float(off @ [-math.sin(yaw), math.cos(yaw)])
    what = "the arm behind the hand" if meets.part == "arm" else f"the {meets.part}"
    side = ("to its left", "to its right") if abs(left) >= abs(ahead) else ("ahead", "behind it")
    by = left if abs(left) >= abs(ahead) else ahead
    where = f"{100 * abs(by):.0f} cm {side[by < 0]}" if abs(by) >= 0.02 else "right over it"
    x, y = (round(float(a), 3) + 0.0 for a in meets.at[:2])
    return f"{what} would stand in what is {where}, at ({x:.3f}, {y:.3f}), up to z {meets.top:.3f}"
