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
    slerp,
)
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements.body import Body, Short, movement

ON_HAND_M = 0.15
"""A camera farther than this from the hand's mount does not ride on it."""
LINES = 5
"""How many lines are tried for each thing that may be asked for instead. One that does not go takes
half a second to work out, and up to 3."""


class Params(v._Params):
    x: float
    y: float
    z: float
    yaw: float = Field(ge=-360, le=360)
    pitch: float = Field(ge=-90, le=90)
    distance: float = Field(0.25, ge=0.15, le=0.6)
    speed: float | None = Field(None, ge=v.SPEED_MIN_M_S, le=v.SPEED_MAX_M_S)


CARD = (
    "Put the hand where the camera on it looks at x, y, z, so that the next observe has that in "
    "the middle: to see a hidden side, or what is small. yaw: which way it looks, seen from above; "
    "180 shows the side away from the robot. pitch: 90 straight down, 30 low from the side. "
    "distance: lens to point, 0.25 m if left out; the fingertips come 15 cm nearer. It goes in a "
    "straight line and turns the hand. The picture may be turned by half: the answer says."
)


@dataclass(frozen=True)
class View:
    """A place of the hand from which its camera looks as it was asked to."""

    at: np.ndarray
    """The tool point."""
    turn: np.ndarray
    upright: bool


def views(p: Params, on_hand: np.ndarray, closure: float) -> list[View]:
    """The two there are with a level picture: the right way up, and turned by half a turn."""
    yaw, pitch = math.radians(p.yaw), math.radians(p.pitch)
    level = math.cos(pitch)
    looks = np.array([math.cos(yaw) * level, math.sin(yaw) * level, -math.sin(pitch)])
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
    there, wrong = False, []
    for view in _ways(body, p, on_hand):
        try:
            there = await _to(body, view, speed)
            break
        except v._No as no:  # which it says before anything moves
            wrong.append(no.wrong.replace("the point is", "the hand would be"))
    else:
        instead = await asyncio.to_thread(_instead, body, p, on_hand)
        why = next((one for one in wrong if "along the straight line" in one), wrong[0])
        raise Short(f"Not moved: {why}. {instead}")
    arm = body.arm
    hand = pose_matrix(base_for_point(arm.at, arm.turn, pad_forward(arm.closure)))
    u, w, _ = pixel_of(replace(camera, pose=hand @ on_hand), np.array([p.x, p.y, p.z]))
    height, width = camera.depth.shape
    falls = f"at [{u:.0f}, {w:.0f}]" if 0 <= u < width and 0 <= w < height else "outside"
    stands = "the right way up" if view.upright else "turned by 180 degrees"
    said = f"In the next picture of {camera.name}, {stands}, the point is {falls}."
    if not there:
        short = 100 * float(np.linalg.norm(arm.at - view.at))
        raise Short(f"Stopped {short:.0f} cm short of there: the arm goes no further. {said}")
    return f"Reached, took {body.took:.1f} s. {said}"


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


async def _to(body: Body, view: View, speed: float) -> bool:
    """Take the hand to a view as `move_tool` takes it anywhere, with the weight of what it holds:
    whether it got there. Where the arm cannot go straight there it raises that, and nothing
    moves."""
    start, turn, _ = body.arm.leaves()

    def where(share: float) -> tuple[np.ndarray, np.ndarray]:
        return start + share * (view.at - start), slerp(turn, view.turn, share)

    far, askew = float(np.linalg.norm(view.at - start)), angle_between(view.turn, turn)
    leg = await asyncio.to_thread(body._laid, where, far, askew, speed)
    memory = v._memory(body.ctx)
    memory.angles = v.angles_of(view.turn, memory.angles)
    try:
        body.arm, there = await v._go(body.ctx, body.arm, leg)
    except v._Lost:
        memory.weight = None
        await body.let_off()
        raise Short("Stopped on the way: what the hand held is gone.") from None
    if not there:
        await body.let_off()
    return there


def _instead(body: Body, p: Params, on_hand: np.ndarray) -> str:
    """What to ask for instead of a view that the arm cannot get to: the nearest pitch and yaw that
    go from here, and the same from the start pose, if only the way there is closed."""
    ahead = pad_forward(body.arm.closure)
    near = [p.pitch + by * way for by in range(5, 180, 5) for way in (1, -1)]
    asks: list[tuple[str, float]] = [("pitch", x) for x in near if -90 <= x <= 90]
    round_it = [p.yaw + by * way for by in range(15, 181, 15) for way in (1, -1)]
    asks += [("yaw", v._wrapped(math.radians(x))) for x in round_it]
    asked = [("", 0.0, view) for view in _ways(body, p, on_hand)]
    for name, x in asks:
        there = _ways(body, p.model_copy(update={name: x}), on_hand)
        asked += [(name, x, view) for view in there]
    # which of them the arm can hold, however it gets there, is known at once
    hands = [base_for_point(view.at, view.turn, ahead) for _, _, view in asked]
    turns, ats = np.array([matrix(hand[3:]) for hand in hands]), np.array(hands)[:, :3]
    held = [one for one, ok in zip(asked, kinematics._which_hold(turns, ats), strict=True) if ok]

    def goes(name: str, body: Body = body) -> float | None:
        """The nearest of them to which a straight line leads."""
        for _, x, view in [one for one in held if one[0] == name][:LINES]:
            with contextlib.suppress(v._No):
                body.goes(view.at, view.turn)
                return x
        return None

    ways = [] if (pitch := goes("pitch")) is None else [f"with pitch {pitch:.0f}"]
    home = kinematics.inverse(base_for_point(v.START_AT, DOWN, ahead), kinematics.START_RAD)
    if isinstance(home, kinematics.Solved):
        arm = replace(body.arm, at=v.START_AT, turn=DOWN, q=home.q)
        arm = replace(arm, sent_at=arm.at, sent_turn=arm.turn, q_sent=arm.q)
        if goes("", replace(body, arm=arm)) is not None:
            ways.append(f"from the start pose: go to {v._named(v.START)}, then ask for this again")
    if len(ways) < 2 and (yaw := goes("yaw")) is not None:
        ways.append(f"with yaw {yaw:.0f}")
    if not ways:
        return f"Nothing near it goes from here. The start pose always does: {v._named(v.START)}."
    return f"It goes {', or '.join(ways)}."
