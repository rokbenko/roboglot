"""Put the hand where the camera on it looks at a point, from a side and a distance."""

from __future__ import annotations

import asyncio
import contextlib
import math
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np
from pydantic import Field

from roboglot.verbs.registry import VerbContext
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
from roboglot_robolab.movements import space as s
from roboglot_robolab.movements.body import Body, Short, call, movement
from roboglot_robolab.movements.over import ANYWAY, Free, go_by, way_home, way_to

ON_HAND_M = 0.15
"""A camera farther than this from the hand's mount does not ride on it."""
NEAREST_M, FARTHEST_M = 0.15, 0.6
TRIED, APART = 8, 12.0
"""So many other views are tried for one that goes, since one that does not takes half a second to
work out, and up to 3. And none is tried that is so near to one that did not: by degrees between the
ways they look, where a centimetre of distance counts as one."""
SHOWN = 24
"""And so many views of a place that no look has shown (`shows`), nearest to the hand first. Under
something low the nearest ones are those that the arm cannot take up, for the ground or for a
joint's limit, and each is known for one of these in about a tenth of a second."""

FROM = (0, 45, -45, 90, -90, 180), (30, 0, 60, -30, -60), (0.3, 0.45, 0.6), (0.0, 0.1, 0.2)
"""From where a place is looked at that no look has shown (`shows`): so many degrees round from the
way that leads out to it from the base, so many down, and so far off from a point so far under it,
since a hand that cannot rise there has it in the upper part of its picture."""
INTO = (0, 45, -45, 90, -90, 180), (90, 70), (0.3, 0.45, 0.6), (0.0,)
"""And from where something is looked into that may be open: from straight above, if that goes,
before any that is slanted, which a wall of it may hide the inside from."""
OVER = FROM[0], (-60, -30, 0), FROM[2], FROM[3]
"""And from where the space over a place is looked at: from below, if that goes, before any that is
level, since a board shows such a camera no more than its front edge."""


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
    camera: np.ndarray
    """The camera's pose there, 4 by 4."""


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
        at = point_ahead(hand, pad_forward(closure))
        out.append(View(at, hand[3:], across is right, camera))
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
    pressed = await go_by(body, way)
    arm = body.arm
    hand = pose_matrix(base_for_point(arm.at, arm.turn, pad_forward(arm.closure)))
    u, w, _ = pixel_of(replace(camera, pose=hand @ on_hand), np.array([p.x, p.y, p.z]))
    height, width = camera.depth.shape
    falls = f"at [{u:.0f}, {w:.0f}]" if 0 <= u < width and 0 <= w < height else "outside"
    upright = "the right way up" if view.upright else "turned by 180 degrees"
    said = f"In the next picture of {camera.name}, {upright}, the point is {falls}."
    if pressed is not None:
        short, goal = 100 * float(np.linalg.norm(arm.at - view.at)), way.goals[-1]
        work = (goal.angles, body.step_s, body.joint)
        stop = await asyncio.to_thread(v._stop, body.ctx, free, pressed, arm, goal, work, speed)
        ends = f"Stopped {short:.0f} cm short of there{way.how}: the arm goes no further."
        raise Short(f"{ends}{stop.why} {said}{stop.call}")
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
    to_start, told = way_home(body, free)
    if not stands and to_start and isinstance(home, kinematics.Solved):
        arm = replace(body.arm, at=v.START_AT, turn=DOWN, q=home.q)
        there = replace(body, arm=replace(arm, sent_at=arm.at, sent_turn=arm.turn, q_sent=arm.q))
        if any(goes(view, there) for view in _ways(body, p, on_hand)):
            way = f"from the start pose: {to_start}, then ask for this again"
            said = f"{said}, or {way}" if said else f"It goes {way}"
    if not said:
        return f"Nothing near it goes from here. {told}"
    return f"{said}."


async def standing(ctx: VerbContext) -> Body | None:
    """The arm as it stands, for a tool that sends it nothing, or None where it tells nothing."""
    try:
        arm = await v._read(ctx)
    except v._Cut:
        return None
    transport: Any = ctx.transport
    joint = (await transport.get_state()).extras.get("action_space") == "joint"
    return Body(ctx, arm, arm, arm.q is not None and joint)


def showing(body: Body, place: np.ndarray, by: Any = FROM) -> tuple[str, dict[str, Any]] | None:
    """What `shows` names for a place where nothing has stopped the hand, by these views of it."""
    free = Free.of(body) or Free.last(body)
    return None if free is None else _view(body, free, place, np.zeros(3), by)


def shows(body: Body, free: Free, place: np.ndarray, push: np.ndarray) -> str:
    """A call ready to send that shows a place which no look has: a look from here, if the camera on
    the hand sees it now, or else the nearest view of it to which the hand gets straight from here,
    and not on into what it was to be `push`ed through. Or nothing."""
    found = _view(body, free, place, push, FROM)
    return "" if found is None else call(found[0], **found[1])


def rides(seen: Any) -> str:
    """The name of the camera that rides on the hand, or nothing where none is known to."""
    with contextlib.suppress(Short):
        return _hands_camera(seen)[0].name
    return ""


def _view(
    body: Body, free: Free, place: np.ndarray, push: np.ndarray, by: Any
) -> tuple[str, dict[str, Any]] | None:
    """The call of `shows`, by its verb and what goes with that."""
    try:
        camera, on_hand = _hands_camera(v._memory(body.ctx).shown)
    except Short:
        return None
    arm, ahead = body.arm, pad_forward(body.arm.closure)
    high, wide = camera.depth.shape

    def sees(pose: np.ndarray) -> bool:
        u, w, deep = pixel_of(replace(camera, pose=pose), place)
        inside = deep > 0 and 0.1 < u / wide < 0.9 and 0.1 < w / high < 0.9
        # the place itself may be on something
        return inside and not free.between(np.linspace(pose[:3, 3], place, 40)[2:-4])

    now = pose_matrix(base_for_point(arm.at, arm.turn, ahead)) @ on_hand
    hand, line = s.Hand.of(arm.closure), np.linspace(now[:3, 3], place, 40)[2:]
    own = np.column_stack((hand.stands(arm.at[None], matrix(arm.turn)[None])[0], hand.radii))
    if by is not INTO and sees(now) and not s.near_any(line, own).any():
        return "observe", {}
    out, asks = math.degrees(math.atan2(place[1], place[0])), list[Params]()
    for round_, pitch, far, under in product(*by):
        aim = dict(zip("xyz", (round(float(a), 2) for a in place - under * v._Z), strict=True))
        yaw = round(v._wrapped(math.radians(out + round_)))
        asks.append(Params.model_validate({**aim, "yaw": yaw, "pitch": pitch, "distance": far}))
    seen = [(asked, view) for asked in asks for view in views(asked, on_hand, arm.closure)]
    seen = [one for one in seen if float((one[1].at - arm.at) @ push) <= 0.0]
    if not seen:
        return None
    hands = np.array([base_for_point(view.at, view.turn, ahead) for _, view in seen])
    holds = kinematics._which_hold(np.array([matrix(hand[3:]) for hand in hands]), hands[:, :3])
    some = [one for one, ok in zip(seen, holds, strict=True) if ok]

    def first(one: tuple[Params, View]) -> tuple[float, float]:
        pitch = one[0].pitch
        sort = -pitch if by is INTO else float(pitch >= 0) if by is OVER else 0.0
        return sort, float(np.linalg.norm(one[1].at - arm.at))

    tried = 0
    for asked, view in sorted(some, key=first):
        if free.stands_in((view.at, view.turn)) is not None or not sees(view.camera):
            continue
        with contextlib.suppress(v._No, v._InTheWay):
            if not way_to(body, free, (view.at, view.turn), v.SPEED_M_S).how:
                return "look_at", asked.model_dump(exclude={"anyway", "speed"})
        tried += 1
        if tried == SHOWN:
            break
    return None


def _apart(one: Params, other: Params) -> float:
    """How far apart two views of a point are, by degrees between the ways they look, where a
    centimetre of distance counts as one."""
    between = min(1.0, float(_looks(one) @ _looks(other)))
    return math.degrees(math.acos(between)) + 100 * abs(one.distance - other.distance)
