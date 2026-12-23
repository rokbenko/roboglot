"""Whether all of the hand has room where its fingers have, and how it could come instead.

`measure` looks beside a thing for the fingers that go down there. What comes after them is wider:
their own links, the palm, the wrist with what rides on it, and the arm. So beside something tall,
or under a roof, both fingers have room and the hand never gets there. Here it is asked of the map
of `space.py`, which has all that was seen since something was last touched."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import base_for_point, matrix, pad_forward
from roboglot_robolab.movements import space as s

IN_M, TIPS_IN_M, ARM_IN_M = 0.004, 0.006, 0.03
"""The hand has no room where it would stand in something by more than this, and its fingertips and
the arm behind it by more than these: the thing between the tips may be as wide as they are open,
and the arm's spheres are up to 3 cm too large."""
BACK_M, STEP_M = 0.06, 0.02
"""So far back along its fingers it needs room too, since it comes in straight, and this often that
is looked at."""
LEANS_DEG = (15, 30, 45, 60, 75, 90)
PAD_M, LOW_M = 0.011, 0.003
"""How far a fingertip reaches to both sides along the thing, and how far over what that stands on
the lowest of a leaning hand stays."""
COLUMN_M = 0.03
"""Points no farther than this beside another are of the same thing, for how high that goes."""


@dataclass(frozen=True)
class Grip:
    """The tool point of an open hand that is about to close, and its yaw, pitch and roll."""

    at: np.ndarray
    angles: v.Angles


@dataclass(frozen=True)
class Meets:
    """What the hand or the arm would stand in."""

    part: str
    at: np.ndarray
    top: float


class Over:
    """The map, and the open hand that is held against it."""

    def __init__(self, looks: Sequence[Any]) -> None:
        now = looks[0].state
        lens, self.q = s.lens_of(looks[0]), now.q
        own = s.body_of(now.q, now.tool, float(now.gripper), lens)
        self.points, self.hand = s.Space.seen(looks, own).points, s.Hand.of(0.0, lens)
        tips = [i % len(s._FINGER) >= s._SWINGS for i in range(2 * len(s._FINGER))]
        tips += [False] * (len(self.hand.parts) - len(tips))
        self.least = np.where(tips, -TIPS_IN_M, -IN_M)

    def meets(self, grips: Sequence[Grip]) -> list[Meets | None]:
        """What the hand meets at each of these grips, or on its last way there."""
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
        held = kinematics.inverse(mount, self.q)
        if isinstance(held, kinematics.Unreachable):
            return held.why
        skin = s.skin(held.q)
        far, which = s.nearest(self.points, skin[:, :3], 0.1)
        gap = far - skin[:, 3]
        worst = int(gap.argmin())
        return None if gap[worst] >= -ARM_IN_M else self._told("arm", which[worst])

    def _told(self, part: str, point: Any) -> Meets:
        at = self.points[point]
        beside = np.linalg.norm(self.points[:, :2] - at[:2], axis=1) < COLUMN_M
        return Meets(part, at, float(self.points[beside, 2].max()))

    def leaning(self, grip: Grip, ground: float) -> Iterator[Grip]:
        """The same grip with the hand leant to both sides, round the line on which its pads close:
        the least first."""
        yaw, pitch, _ = grip.angles
        for lean in LEANS_DEG if pitch == 90 else ():
            a = math.radians(90 - lean)
            low = ground + v.TIP_M * math.sin(a) + PAD_M * math.cos(a) + LOW_M
            at = np.array([*grip.at[:2], max(float(grip.at[2]), low)])
            for turned in (0.0, 180.0):
                yield Grip(at, ((yaw + turned + 180.0) % 360.0 - 180.0, 90.0 - lean, 0.0))


def said(looks: Sequence[Any], grips: Sequence[Grip], ground: float) -> list[str]:
    """What `measure` has to add to the grips that it names: for each that the whole hand does not
    get to what stands there, and where that is so for all of them the nearest lean that goes."""
    if not grips:
        return []
    over = Over(looks)
    if not len(over.points):
        return []
    out, goes = [], False
    for grip, meets in zip(grips, over.meets(grips), strict=True):
        if meets is None and isinstance(there := over.arm_meets(grip), Meets):
            meets = there
        goes = goes or meets is None
        if meets is not None:
            out.append(f"But {_named(grip)} {_words(grip, meets)}.")
    if goes:
        return out
    others = [one for grip in grips for one in over.leaning(grip, ground)]
    others.sort(key=lambda one: -one.angles[1])
    for one, meets in zip(others, over.meets(others) if others else [], strict=True):
        if meets is None and over.arm_meets(one) is None:
            room = "All of the hand has room, and comes in straight along its fingers, with it at"
            return [*out, f"{room} {_named(one)[3:]} and the tool point at {v._numbers(one.at)}."]
    return [*out, "Nor has it room when it leans to one side or the other over the same grip."]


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
    return f"{what} would stand in what is {where} and goes up to z {meets.top:.3f}"
