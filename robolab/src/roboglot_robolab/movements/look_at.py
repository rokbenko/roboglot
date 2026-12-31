"""Put the hand where the camera on it looks at a point, from a side and a distance."""

from __future__ import annotations

import asyncio
import contextlib
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from pydantic import Field

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    DOWN,
    angle_between,
    base_for_point,
    matrix,
    pad_forward,
    pixel_of,
    point_ahead,
    pose_from_matrix,
    pose_matrix,
)
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements.body import Body, Short, call, movement
from roboglot_robolab.movements.over import ANYWAY, Free, go_by, way_to

ON_HAND_M = 0.15
"""A camera farther than this from the hand's mount does not ride on it."""
NEAREST_M, FARTHEST_M = 0.15, 0.6
TRIED, APART = 8, 12.0
"""So many other views are tried for one that goes, since one that does not takes half a second to
work out, and up to 3. And none is tried that is so near to one that did not: by degrees between the
ways they look, where a centimetre of distance counts as one."""


class Params(v._Params):
    x: float
    y: float
    z: float
    yaw: float = Field(ge=-360, le=360)
    pitch: float = Field(ge=-90, le=90)
    distance: float = Field(0.25, ge=NEAREST_M, le=FARTHEST_M)
    speed: float | None = Field(None, ge=v.SPEED_MIN_M_S, le=v.SPEED_MAX_M_S)
    anyway: bool = False


CARD = (
    "Put the hand where the camera on it looks at x, y, z, so that the next observe has that in "
    "the middle: to see a hidden side, or what is small. yaw: which way it looks, seen from above; "
    "180 shows the side away from the robot. pitch: 90 straight down, 30 low from the side. "
    "distance: lens to point, 0.25 m if left out; the fingertips come 15 cm nearer. It goes in a "
    "straight line, or over what the looks show there, or stays; anyway true goes even so."
)


@dataclass(frozen=True)
class View:
    """A place of the hand from which its camera looks as it was asked to."""

    at: np.ndarray
    """The tool point."""
    turn: np.ndarray
    upright: bool


def _looks(p: Params) -> np.ndarray:
    """The way that the camera is to look."""
    yaw, pitch = math.radians(p.yaw), math.radians(p.pitch)
    level = math.cos(pitch)
    return np.array([math.cos(yaw) * level, math.sin(yaw) * level, -math.sin(pitch)])


def views(p: Params, on_hand: np.ndarray, closure: float) -> list[View]:
    """The two there are with a level picture: the right way up, and turned by half a turn."""
    yaw, looks = math.radians(p.yaw), _looks(p)
    right, out = np.array([math.sin(yaw), -math.cos(yaw), 0.0]), []
    for across in (right, -right):
        camera = np.eye(4)
        camera[:3, :3] = np.column_stack((across, np.cross(looks, across), looks))
        camera[:3, 3] = np.array([p.x, p.y, p.z]) - p.distance * looks
        hand = pose_from_matrix(camera @ np.linalg.inv(on_hand))
        out.append(View(point_ahead(hand, pad_forward(closure)), hand[3:], across is right))
    return out


async def run(body: Body, p: Params) -> str:
    camera, on_hand = _hands_camera(v._memory(body.ctx).shown)
    speed = p.speed or (v.HOLDING_M_S if body.arm.holds else v.SPEED_M_S)
    free = await asyncio.to_thread(Free.of, body)
    stands, wrong = "", []
    for view in _ways(body, p, on_hand):
        try:
            pose = view.at, view.turn
            way = await asyncio.to_thread(way_to, body, free, pose, speed, anyway=p.anyway)
            break
        except v._InTheWay as no:
            stands = stands or no.no
        except v._No as no:  # which it says before anything moves
            wrong.append(no.wrong.replace("the point is", "the hand would be"))
    else:
        instead = await asyncio.to_thread(_instead, body, free, p, on_hand, stands=bool(stands))
        why = next((one for one in wrong if "along the straight line" in one), (*wrong, "")[0])
        raise Short(f"Not moved: {stands or why}. {instead}{f' {ANYWAY}' * bool(stands)}")
    stopped = await go_by(body, way)
    arm = body.arm
    hand = pose_matrix(base_for_point(arm.at, arm.turn, pad_forward(arm.closure)))
    u, w, _ = pixel_of(replace(camera, pose=hand @ on_hand), np.array([p.x, p.y, p.z]))
    height, width = camera.depth.shape
    falls = f"at [{u:.0f}, {w:.0f}]" if 0 <= u < width and 0 <= w < height else "outside"
    upright = "the right way up" if view.upright else "turned by 180 degrees"
    said = f"In the next picture of {camera.name}, {upright}, the point is {falls}."
    if stopped is not None:
        short = 100 * float(np.linalg.norm(arm.at - view.at))
        ends = f"Stopped {short:.0f} cm short of there{way.how}"
        raise Short(f"{ends}: the arm goes no further. {said}")
    return f"Reached, took {body.took:.1f} s{way.how}. {said}"


look_at = movement(run)


def _hands_camera(seen: Any) -> tuple[Camera, np.ndarray]:
    """The camera that rides on the hand, and where on it, 4 by 4: in the last look the one that is
    nearest to the hand's mount."""
    if seen is None:
        raise Short(f"Not moved. {v.NO_PICTURE}")
    if seen.state.readable:
        hand = pose_matrix(seen.state.tool)
        placed = [camera for camera in seen.cameras.values() if v._placed(camera)]
        off = [float(np.linalg.norm(camera.pose[:3, 3] - hand[:3, 3])) for camera in placed]
        if off and min(off) <= ON_HAND_M:
            camera = placed[int(np.argmin(off))]
            return camera, np.linalg.inv(hand) @ camera.pose
    raise Short("Not moved: in the last look no camera is known to ride on the hand.")


def _ways(body: Body, p: Params, on_hand: np.ndarray) -> list[View]:
    """Both ways to look so, the one first that turns the hand less."""
    _, turn, _ = body.arm.leaves()
    both = views(p, on_hand, body.arm.closure)
    return sorted(both, key=lambda view: angle_between(view.turn, turn))


def _instead(body: Body, free: Free | None, p: Params, on_hand: np.ndarray, *, stands: bool) -> str:
    """What to ask for instead of a view that the hand does not get to: the nearest one that goes
    from here, with one number changed, as a call ready to send. And where it is the arm that does
    not go there, and nothing that `stands` in its way, the same view from the start pose, if only
    the way there is closed to it."""
    asks = [("pitch", x) for by in range(5, 180, 5) for x in (p.pitch + by, p.pitch - by)]
    asks = [(name, x) for name, x in asks if -90 <= x <= 90]
    round_it = [p.yaw + by * way for by in range(15, 181, 15) for way in (1, -1)]
    asks += [("yaw", v._wrapped(math.radians(x))) for x in round_it]
    distances = [p.distance + by / 100 for by in (*range(5, 46, 5), -5, -10)]
    asks += [("distance", x) for x in distances if NEAREST_M <= x <= FARTHEST_M]
    others = [p.model_copy(update={name: round(x, 2)}) for name, x in asks]
    seen = [(n, view) for n, other in enumerate(others) for view in _ways(body, other, on_hand)]
    # which of them the arm can hold, however it gets there, is known at once
    ahead = pad_forward(body.arm.closure)
    hands = np.array([base_for_point(view.at, view.turn, ahead) for _, view in seen])
    turns = np.array([matrix(hand[3:]) for hand in hands])
    held = zip(seen, kinematics._which_hold(turns, hands[:, :3]), strict=True)
    views = [one for one, ok in held if ok]

    def goes(view: View, body: Body = body) -> bool:
        with contextlib.suppress(v._No, v._InTheWay):
            way_to(body, free, (view.at, view.turn), v.SPEED_M_S)
            return True
        return False

    said, failed = "", list[Params]()
    for n, other in sorted(enumerate(others), key=lambda one: _apart(p, one[1])):
        if any(_apart(other, one) < APART for one in failed):
            continue
        its = [view for i, view in views if i == n]
        if free is not None:
            its = [view for view in its if free.stands_in((view.at, view.turn)) is None]
        if any(map(goes, its)):
            asked = other.model_dump(exclude_unset=True, exclude={"anyway"})
            said = f"{call('look_at', **asked)} goes"
            break
        failed += [other] * bool(its)
        if len(failed) == TRIED:
            break
    home = kinematics.inverse(base_for_point(v.START_AT, DOWN, ahead), kinematics.START_RAD)
    if not stands and isinstance(home, kinematics.Solved):
        arm = replace(body.arm, at=v.START_AT, turn=DOWN, q=home.q)
        there = replace(body, arm=replace(arm, sent_at=arm.at, sent_turn=arm.turn, q_sent=arm.q))
        if any(goes(view, there) for view in _ways(body, p, on_hand)):
            way = f"from the start pose: go to {v._named(v.START)}, then ask for this again"
            said = f"{said}, or {way}" if said else f"It goes {way}"
    if not said:
        return f"Nothing near it goes from here. The start pose always does: {v._named(v.START)}."
    return f"{said}."


def _apart(one: Params, other: Params) -> float:
    """How far apart two views of a point are, by degrees between the ways they look, where a
    centimetre of distance counts as one."""
    between = min(1.0, float(_looks(one) @ _looks(other)))
    return math.degrees(math.acos(between)) + 100 * abs(one.distance - other.distance)
