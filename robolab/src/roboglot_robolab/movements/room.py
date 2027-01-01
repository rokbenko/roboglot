"""Say where a thing of a given size can be put down on the level surface under one pixel, out of
the depth of the last look. It moves nothing.

Geometry alone, as in `measure`. The surface is cut into cells. One is free where a camera sees the
surface itself, nothing stands or hangs over it up to the height asked for, and it hangs together
with the pixel, so that the floor of a box does not go on outside its walls. A place is free where
every cell under the thing and round it is. What no camera sees is never offered. Of what hangs over
a place only the sides are known that a camera sees.

The size need not be told: it is that of what the hand holds or of what was measured. A pixel on a
wall or a rim stands for the floor inside that, and one on nothing level for the surface beside it.
An open LLM asked for a place 252 times in 99 flights, our practice and a test on RoboLab's own
simulator. In 57 its pixel was on nothing level, and in 71 nothing within 30 cm of it had room.

What hangs higher over a place than the thing goes leaves room for that, and none, it may be, for
the arm: behind a hand that points straight down this goes up by 33 cm over the tool point. So each
place is held against all that the looks so far show as well, with the hand and the arm as they put
the thing down there (`Hand.hangs`). Where something hangs too low for a hand from above it says
to which side the place is open and by which grip the thing gets in there level (`level.py`)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import takewhile
from typing import Any

import numpy as np
from pydantic import Field

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    DOWN,
    Window,
    as_pose,
    base_for_point,
    matrix,
    pad_forward,
    pixel_of,
    point_ahead,
    point_at,
)
from roboglot_robolab.farend.kinematics import link_points
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import edges, level, look_at, measure, named, placed
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements import into as level_in
from roboglot_robolab.movements.body import Body, call
from roboglot_robolab.movements.bring import OVER_M as ABOVE_M
from roboglot_robolab.movements.bring import has_put_back, has_taken, puts_back
from roboglot_robolab.movements.carry import by_start, first_gets, gets_level
from roboglot_robolab.movements.held import pixel
from roboglot_robolab.movements.over import (
    ARM_IN_M,
    IN_M,
    UNDER_M,
    Free,
    Grip,
    Meets,
    Over,
    _stands,
    loaded,
)
from roboglot_robolab.movements.own import ARM_M, Own

CELL_M, TURN_DEG = 0.004, 5
"""How fine the surface is cut, and the turns of the thing that are tried."""
REACH_M, WHOLE_M, OUT_M, FAR_M = 0.3, 0.8, 0.8, 0.1
"""How far from the pixel's point a place is looked for, how far where there is none so near, how
far from the robot's base at the most, which is where the arm still holds a hand that points
straight down, and how far beyond a thing in it what ends its room."""
LEVEL_M = 0.003
"""What is no more than so far off the height of the surface is a part of it."""
TOLD, MANY, NEARER_M = 3, 8, 0.02
"""So many places where nobody says how many are needed, and at the most. One where the open hand
has no room is worth a word beside others if it is nearer to the pixel by so much."""
AIRY_M, ASIDE_M, HERE_M = (0.02, 0.015, 0.01), 0.04, 0.015
"""A place is taken with so much free round it, or else with the next of these, where one is so near
to the nearest that goes, or so near to the pixel where the thing goes right there. What hangs in
the hand is some millimetres beside where it should be, and many a wall leans in below what a look
shows. In our practice flights 4 of 22 things that had less than 1 cm there met something on the way
down, and of 20 that had more none did."""
OPEN_M, FINGER_M, THICK_M = 0.085, 0.0425, 0.03
"""The open hand from above: how far its pads are apart, how far each finger reaches outwards beyond
that, and how thick it is the other way. Its tips are taken to come within `OVER_M` of the surface,
and `UP_M` of it above the thing to need room as well."""
OVER_M, UP_M = 0.01, 0.1
HAND_M = 0.12
"""What is so near to the middle of the hand is that or what it holds, and not in the way. Nor is
the arm, which is as thick as `own.ARM_M` has it."""
FLAT_M = 0.02
"""A camera no higher than this over a surface does not tell what lies on it."""
LOOKS_PX, PATCH_M = 4, 0.02
"""Where the pixel shows nothing level the nearest surface that is gets taken, out of every such
pixel of the picture each way. It has to be level for so far round there, so that it is no ledge."""
LEDGE_CELLS, WITHIN_M, LOWER_M, LARGE = 7, 0.01, 0.005, 0.5
"""A level surface on which no square of so many cells each way has room is the top of a wall or a
rim. The floor inside of what that belongs to lies so far within its outline and so much lower than
its top, and of several levels in there those count that are so large beside the largest: the floor,
and not what lies on it."""
SIDES, ROUND_IT, OF_IT = 8, 6, 400
"""And by so many of its points it goes up on so many of the sides of a place that is inside."""
BEYOND_M, GOES_ON_M2, FLOORS = 0.02, 0.0006, 3
"""A level that goes on so far outside of its outline, and with so much there, is what it stands on
and no floor in it. So many levels in there are tried, the largest first. In the first flights that
asked for it, 3 of 3 answers told the table round something hollow as the floor inside: a picture
from the side shows a wall of it, and none of its floor."""
HOLLOW_M, DEEP_M, LID = 0.08, 0.03, 0.6
"""What is so large each way and so high may be open and have a floor inside, unless something is
seen over its middle so far up between its foot and its top."""
WALLS, WALL, ENDS_M, WALL_M = 3, 0.6, 0.015, 0.01
"""From so many sides on with a wall it is the inside of something. A side has one where from so
near before its end, up to `FAR_M` beyond, something at least so high stands along so much of it."""
ASKED, LESS, OVER, TOO_LARGE = range(4)
SPARE_M = 0.003
"""How a thing goes to a place: with as much free round it as was asked for; with less, where so
much too little is no more than how finely the surface is cut; sticking out over the edge of what
it is to stand on, and of nothing else; or not at all."""
ARM_UP_M, STEP_M, HIDDEN_M, ROUND_DEG = 0.33, 0.01, 0.05, 45
"""So far over the tool point the arm goes up behind a hand that points straight down, and this
finely the looks tell what is over a place. Where so much and more of that height is in no picture
the answer says so. What is behind something in a picture does not count: that is mostly the arm.
And where a thing goes with any turn, a hand is tried this often round it."""
AGAIN_M = 0.15
"""A look at what is over a place goes before any place is named there, but not twice so near to
each other."""
FREE, HIGH, EDGE, UNSEEN, APART = range(5)
"""What a cell is: free; under something; where the surface has ended; what no camera sees; or as
high and free, but not hanging together with the pixel."""


@dataclass
class Ground:
    """A level surface round a point, cut into cells."""

    height: float
    point: np.ndarray
    steps: np.ndarray
    """The cells' middles from the point on, along x and along y."""
    kind: np.ndarray
    top: np.ndarray
    """How high what stands or hangs over each cell goes, none being minus infinity."""
    stood: np.ndarray
    """And how high what is no higher than was asked for: a lip may have a board right over it."""
    closed: np.ndarray
    """Where an open finger has no room, or nobody sees whether it has."""
    cell: float = CELL_M
    """How large the cells are."""

    def far(self) -> np.ndarray:
        """How far each cell is from the pixel's point."""
        return np.hypot(self.steps[:, None], self.steps)


@dataclass
class Shape:
    """A thing from above: a box, or a disc where `width` is None."""

    length: float
    width: float | None

    @property
    def across(self) -> float:
        return self.length if self.width is None else self.width

    @property
    def half(self) -> float:
        return self.length / 2 if self.width is None else math.hypot(self.length, self.width) / 2

    def under(self, off: np.ndarray, yaw: float) -> np.ndarray:
        """Over which of these places, so far from its middle, it stands. What reaches in over its
        edge by less than the looks tell (`STEP_M`) is beside it."""
        along, across = (size / 2 - min(STEP_M, size / 4) for size in (self.length, self.across))
        if self.width is None:
            return np.asarray(np.hypot(off[:, 0], off[:, 1]) <= along)
        cos, sin = math.cos(yaw), math.sin(yaw)
        its = (np.abs(off @ [cos, sin]) <= along) & (np.abs(off @ [-sin, cos]) <= across)
        return np.asarray(its)

    def faces(self, yaw: float, way: float) -> float:
        """How wide it is for who comes along a way, by yaw in degrees, where its length runs by
        another."""
        off = math.radians(yaw - way)
        return abs(self.length * math.sin(off)) + abs(self.across * math.cos(off))


@dataclass
class Place:
    middle: np.ndarray
    yaw: int
    """Which way its length runs, and how the hand is turned that closes across it, degrees."""
    turns: tuple[int, int] | None
    """From which yaw to which it can lie there, or None where all that were tried go."""
    rooms: list[tuple[float, int, float]]
    """How far it is free ahead of the thing, along its yaw, behind it, left and right, less than
    nothing where the thing itself has no room, then what ends that, and how high that goes."""
    hand: bool | None
    """Whether the open hand has room, or None where the thing is too wide for it."""
    number: int = 0
    """By which `carry` and `set_down` find it."""
    grips: tuple[int, ...] = ()
    """By which grips on the thing the hand has room there."""
    over: str = ""
    """What hangs over it, and how a hand gets in under that, in words (`Hand.hangs`)."""
    low: float = math.inf
    """From how high on something hangs over it."""
    under: bool = False
    """Whether that is too low for the arm over a hand that comes down there: it goes in level."""
    opens: float | None = None
    """Towards which yaw it is open then, if it is."""
    by: str = ""
    """How it has to hold the thing for that, in words, where a grip was found for it."""
    unseen: np.ndarray | None = None
    """The upper end of the height over it that is outside of all pictures."""
    seen_to: float = math.inf
    """And from how high on it is."""

    @property
    def faces(self) -> float | None:
        """Which way a hand points that goes in there level."""
        return None if self.opens is None else self.opens + 180.0

    first_look: bool = False
    """Whether the answer ends in the look at that, and not in the calls that bring it there."""
    sticks: bool = False
    """Whether the thing goes in there by one end alone, the other out at the side that is open."""
    stays: str = ""
    """What keeps `carry` from it with what the hand holds, from where the arm stands."""


@dataclass
class Found:
    ground: Ground
    places: list[Place]
    how: int
    """How the thing goes there. If not as it was asked for there is one place, where the least is
    missing."""
    since: str
    """Which surface it is, where the pixel was not on it."""
    yaw: float | None
    """Which way the length was to run, or None where any would do."""
    hidden: np.ndarray | None = None
    """Where it might go if the surface goes on where no camera sees: the corners round it."""
    aside: np.ndarray | None = None
    """The middle of what the pixel is on, near its foot, where that may be open and no picture
    shows a floor inside: the surface is the one beside it then."""
    all_: Outline | None = None
    """How large the surface is, and where its middle, if the looks show how it ends all round."""

    @property
    def goes(self) -> bool:
        return self.how != TOO_LARGE


def survey(
    cameras: Mapping[str, Camera],
    clouds: Mapping[str, np.ndarray],
    point: np.ndarray,
    high: float,
    half: float,
    own: np.ndarray | None,
    cell: float = CELL_M,
) -> Ground | str:
    """The level surface at a point, so far to each side, or why none is free there. `clouds` are
    the points that each camera shows. `high` is how much has to be free over it. `own` are the
    points the arm runs through, up to its tool point."""
    height = float(point[2])
    n = math.ceil(half / cell)
    steps = cell * np.arange(-n, n + 1)
    cells = np.full((len(steps), len(steps), 3), height)
    cells[..., 0], cells[..., 1] = point[0] + steps[:, None], point[1] + steps
    level, below, low, closed = (np.zeros(cells.shape[:2], dtype=bool) for _ in range(4))
    top, stood = (np.full(level.shape, -math.inf) for _ in range(2))
    for one, camera in cameras.items():
        cloud = clouds[one]
        if camera.pose[2, 3] > height + FLAT_M:
            u, w, _ = measure._pixels(camera, cells)
            wide, tall = camera.depth.shape[1], camera.depth.shape[0]
            with np.errstate(invalid="ignore"):
                inside = (u >= 0) & (w >= 0) & (u <= wide - 1) & (w <= tall - 1)
            r, c = (np.rint(np.where(inside, x, 0)).astype(int) for x in (w, u))
            with np.errstate(invalid="ignore"):
                level |= inside & (np.abs(cloud[r, c, 2] - height) <= LEVEL_M)
                below |= inside & ~(cloud[r, c, 2] >= height - LEVEL_M)
        with np.errstate(invalid="ignore"):
            over = cloud[cloud[..., 2] > height + LEVEL_M]
        i, j = (np.rint((over[:, a] - point[a]) / cell).astype(int) + n for a in (0, 1))
        ok = (i >= 0) & (j >= 0) & (i < len(steps)) & (j < len(steps))
        ok[ok] = ~_is_own(over[ok], own)
        i, j, z = i[ok], j[ok], over[ok, 2]
        np.maximum.at(top, (i, j), z)
        some = z <= height + high
        low[i[some], j[some]] = True
        np.maximum.at(stood, (i[some], j[some]), z[some])
        some = (z > height + OVER_M) & (z <= height + high + UP_M)
        closed[i[some], j[some]] = True
    free = level & ~low
    every = np.ones(free.shape, dtype=bool)
    label = measure._patches(free, every, every)
    off = np.where(free, np.hypot(steps[:, None], steps), math.inf)
    at = np.unravel_index(int(np.argmin(off)), off.shape)
    if off[at] > 0.02:
        return f"something stands or hangs over it there, up to z {float(top[n, n]):.3f}"
    ours = label == label[at]
    kind = np.select([low, ours, level, below], [HIGH, FREE, APART, EDGE], UNSEEN)
    return Ground(height, point[:2], steps, kind, top, stood, closed | (kind == UNSEEN), cell)


def surface(
    cameras: Mapping[str, Camera],
    clouds: Mapping[str, np.ndarray],
    name: str,
    column: int,
    row: int,
    own: np.ndarray | None,
    arm: Own | None,
) -> tuple[np.ndarray, str, np.ndarray | None] | str:
    """The level surface that a pixel is on, as a point of it: or the floor inside of what the
    pixel is on, or else the nearest that is level, and then which that is, in words, and
    `Found.aside`. Or why there is none."""
    camera, cloud, aside = cameras[name], clouds[name], None
    point, since = cloud[row, column].astype(float), ""
    level = _level(camera, cloud, column, row)
    if level is not None:
        point[2] = level
    if level is None or _is_ledge(cameras, clouds, point, own):
        its, aside = _inside(cameras, clouds, name, column, row, own, arm)
        if its is not None and (level is None or its[2] < level - LOWER_M):
            point, since = its, "The pixel is on a wall or a rim: this is the floor inside. "
        elif level is None:
            if (its := _beside(camera, cloud, point, _flat(camera, cloud, own))) is None:
                most = 100 * REACH_M
                return f"nothing is level there or within {most:.0f} cm of it in this picture"
            far = 100 * float(np.linalg.norm(its - point))
            on = "nothing level" if aside is None else "the side of something"
            since = f"The pixel is on {on}: this is the surface {far:.0f} cm beside it. "
            point = its
    if camera.pose[2, 3] <= point[2] + FLAT_M:
        return "the surface there is as high as this camera, which does not see it from above"
    return point, since, aside


def _round(camera: Camera, cloud: np.ndarray, column: int, row: int, far: float) -> np.ndarray:
    """How high the points are that a pixel's neighbours show so near to its own."""
    near = math.ceil(far * float(camera.k[0, 0]) / float(camera.depth[row, column]))
    window = cloud[max(0, row - near) : row + near + 1, max(0, column - near) : column + near + 1]
    with np.errstate(invalid="ignore"):
        return np.asarray(window[np.linalg.norm(window - cloud[row, column], axis=-1) < far, 2])


def _level(camera: Camera, cloud: np.ndarray, column: int, row: int) -> float | None:
    """How high the surface at a pixel is, or None where it is not level."""
    z = _round(camera, cloud, column, row, 0.01)
    height = float(np.median(z))
    return height if (np.abs(z - height) < 0.0008).mean() >= 0.6 else None


def _is_ledge(
    cameras: Mapping[str, Camera],
    clouds: Mapping[str, np.ndarray],
    point: np.ndarray,
    own: np.ndarray | None,
) -> bool:
    """Whether the level surface at a point is as narrow there as a wall or a rim."""
    ground = survey(cameras, clouds, point, OVER_M, LEDGE_CELLS * CELL_M, own)
    if isinstance(ground, str):
        return False
    squares = np.lib.stride_tricks.sliding_window_view(
        ground.kind == FREE, (LEDGE_CELLS, LEDGE_CELLS)
    )
    return not squares.all(axis=(2, 3)).any()


def _flat(camera: Camera, cloud: np.ndarray, own: np.ndarray | None) -> np.ndarray:
    """Which of every few pixels of a picture may show something level from above, by what is seen
    a centimetre further down in it."""
    some = cloud[::LOOKS_PX, ::LOOKS_PX]
    down = max(
        1, round(0.01 * float(camera.k[0, 0]) / float(np.nanmedian(camera.depth)) / LOOKS_PX)
    )
    with np.errstate(invalid="ignore"):
        slopes = np.abs(some - np.roll(some, down, axis=0))[..., 2] > LEVEL_M
        low = some[..., 2] < camera.pose[2, 3] - FLAT_M
    return np.asarray(low & ~slopes & ~_is_own(some.reshape(-1, 3), own).reshape(low.shape))


def _beside(
    camera: Camera, cloud: np.ndarray, point: np.ndarray, flat: np.ndarray
) -> np.ndarray | None:
    """The nearest point to one that is on something level, of those that may be."""
    some = cloud[::LOOKS_PX, ::LOOKS_PX]
    off = np.where(flat, np.linalg.norm(np.nan_to_num(some, nan=math.inf) - point, axis=-1), np.inf)
    for k in np.argsort(off, axis=None):
        i, j = np.unravel_index(int(k), off.shape)
        if off[i, j] > REACH_M:
            break
        column, row = LOOKS_PX * int(j), LOOKS_PX * int(i)
        if (height := _level(camera, cloud, column, row)) is None:
            continue
        if (np.abs(_round(camera, cloud, column, row, PATCH_M) - height) < LEVEL_M).mean() > 0.9:
            return np.array([*map(float, some[i, j, :2]), height])
    return None


def _inside(
    cameras: Mapping[str, Camera],
    clouds: Mapping[str, np.ndarray],
    name: str,
    column: int,
    row: int,
    own: np.ndarray | None,
    arm: Own | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The point of the floor inside of what a pixel is on that is nearest to the pixel, if any
    picture shows one, that with the pixel before the others. Or else `Found.aside`."""
    with np.errstate(all="ignore"):
        thing = measure.grow(cameras, name, column, row, arm)
    if not isinstance(thing, measure.Thing):
        return None, None
    at = clouds[name][row, column].astype(float)
    for one in sorted(cameras, key=lambda one: one != name):
        if (point := _floor(cameras, clouds, one, thing, at, own)) is not None:
            return point, None
    foot = thing.low if thing.stands is None else thing.stands
    high = thing.top - foot
    if min(thing.length, thing.width) < HOLLOW_M or high < DEEP_M:
        return None, None
    c, s = math.cos(thing.yaw), math.sin(thing.yaw)
    lid = thing.points[thing.points[:, 2] > foot + LID * high, :2] - thing.middle
    over = np.abs(lid @ np.array([[c, -s], [s, c]])) < np.array([thing.length, thing.width]) / 4
    if over.all(axis=1).any():
        return None, None
    return None, np.array([*thing.middle, foot + OVER_M])


def _floor(
    cameras: Mapping[str, Camera],
    clouds: Mapping[str, np.ndarray],
    name: str,
    thing: measure.Thing,
    at: np.ndarray,
    own: np.ndarray | None,
) -> np.ndarray | None:
    """The point of the floor inside of a thing that is nearest to another one, by what this camera
    shows: of all levels inside its outline a large one that does not go on outside of that."""
    camera, cloud = cameras[name], clouds[name]
    some, flat = cloud[::LOOKS_PX, ::LOOKS_PX], _flat(camera, cloud, own)
    c, s = math.cos(thing.yaw), math.sin(thing.yaw)
    off = some[..., :2] - thing.middle
    with np.errstate(invalid="ignore"):
        its = flat & (some[..., 2] < thing.top - LOWER_M)
        its &= np.abs(off @ [c, s]) < thing.length / 2 - WITHIN_M
        its &= np.abs(off @ [-s, c]) < thing.width / 2 - WITHIN_M
    walls = thing.points[:: len(thing.points) // OF_IT + 1]
    off = walls[:, :2] - some[its][:, None, :2]
    ways = np.floor(np.arctan2(off[..., 1], off[..., 0]) * SIDES / math.tau).astype(int) % SIDES
    up = walls[:, 2] > some[its][:, None, 2] + LOWER_M
    its[its] = sum(((ways == k) & up).any(axis=1) for k in range(SIDES)) >= ROUND_IT
    if not its.any():
        return None
    # how much of a level surface a pixel shows: more the farther it is, and the flatter it is seen
    sees = some - camera.pose[:3, 3]
    far = np.linalg.norm(sees, axis=-1)
    size = far**3 / np.abs(sees[..., 2])
    levels = np.rint(np.where(its, some[..., 2], 0.0) / LEVEL_M).astype(int)
    levels -= levels[its].min()
    for _ in range(FLOORS):
        # with those beside it, for one that lies between two levels
        much = np.convolve(np.bincount(levels[its], weights=size[its]), np.ones(3), mode="same")
        large = its.copy()
        large[its] = much[levels[its]] >= LARGE * much.max()
        if (point := _beside(camera, cloud, at, large)) is None:
            return None
        if not _goes_on(cameras, clouds, point, thing, own):
            return point
        its &= np.abs(some[..., 2] - point[2]) > LEVEL_M
        if not its.any():
            return None
    return None


def _goes_on(
    cameras: Mapping[str, Camera],
    clouds: Mapping[str, np.ndarray],
    point: np.ndarray,
    thing: measure.Thing,
    own: np.ndarray | None,
) -> bool:
    """Whether the level surface at a point goes on outside of a thing's outline."""
    half = math.hypot(thing.length, thing.width) + BEYOND_M
    high = max(OVER_M, thing.top - float(point[2]))
    ground = survey(cameras, clouds, point, high, half, own, 2 * CELL_M)
    if isinstance(ground, str):
        return False
    i, j = np.nonzero(ground.kind == FREE)
    off = np.column_stack((ground.steps[i], ground.steps[j])) + point[:2] - thing.middle
    c, s = math.cos(thing.yaw), math.sin(thing.yaw)
    out = np.abs(off @ [c, s]) > thing.length / 2 + BEYOND_M
    out |= np.abs(off @ [-s, c]) > thing.width / 2 + BEYOND_M
    return bool(out.sum() * ground.cell**2 > GOES_ON_M2)


def _cloud(camera: Camera) -> np.ndarray:
    """What each pixel shows as a point in the robot's frame, not a number where that is nothing."""
    k, (height, width) = camera.k, camera.depth.shape
    deep = np.where(np.isfinite(camera.depth) & (camera.depth > 0), camera.depth, np.nan)
    x = ((np.arange(width) - k[0, 2] + 0.5) / k[0, 0]).astype(np.float32) * deep
    y = ((np.arange(height) - k[1, 2] + 0.5) / k[1, 1]).astype(np.float32)[:, None] * deep
    turn, at = (some.astype(np.float32) for some in (camera.pose[:3, :3], camera.pose[:3, 3]))
    return np.asarray(np.stack((x, y, deep), axis=-1) @ turn.T + at)


def _is_own(points: np.ndarray, own: np.ndarray | None) -> np.ndarray:
    """Which points are the arm's or the hand's own, or of what it holds. The last stretch of `own`
    is the hand."""
    out = np.zeros(len(points), dtype=bool)
    own = np.empty((0, 3)) if own is None else own.astype(np.float32)
    thick = [ARM_M] * (len(own) - 2) + [HAND_M]
    for a, way, far in zip(own[:-1], np.diff(own, axis=0), thick, strict=False):
        share = np.clip((points - a) @ way / max(float(way @ way), 1e-9), 0.0, 1.0)
        out |= ((points - a - share[:, None] * way) ** 2).sum(axis=1) < far**2
    return out


class Search:
    """Where a shape goes on a surface, for all its places and turns at once: under a shape that is
    centred on a cell lie so many bad ones, which is one product of two spectra."""

    def __init__(
        self, ground: Ground, shape: Shape, yaws: Sequence[int], reach: float = REACH_M
    ) -> None:
        self.ground, self.shape, self.yaws = ground, shape, yaws
        x, y = (ground.point[a] + ground.steps for a in (0, 1))
        self.near = (ground.far() <= reach) & (np.hypot(x[:, None], y) <= OUT_M)
        self.size = next(n for n in range(len(ground.steps), 2000) if 2**20 * 3**12 * 5**8 % n == 0)
        """So many cells each way are transformed, a number with small factors, which is fast."""
        self.taken, self.closed = self._waves(ground.kind != FREE), self._waves(ground.closed)

    def _waves(self, cells: np.ndarray) -> np.ndarray:
        return np.fft.rfft2(cells.astype(np.float32), s=(self.size, self.size))

    def _goes(self, bad: np.ndarray, under: np.ndarray) -> np.ndarray:
        many, n = np.fft.irfft2(bad * self._waves(under), s=(self.size, self.size)), len(under)
        many = np.roll(many, (-(n // 2), -(n // 2)), axis=(0, 1))[:n, :n]
        return np.asarray(self.near & (many < 0.5))

    def _turned(self, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """The cells along and across a thing that lies on the middle one."""
        c, s, a = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), self.ground.steps
        return a[:, None] * c + a * s, a * c - a[:, None] * s

    def things(self, more: float, of: np.ndarray | None = None) -> np.ndarray:
        """For each turn the cells where the thing goes with so much round it, or for each of
        these turns alone."""
        if self.shape.width is None:
            radius = max(0.0, self.shape.length / 2 + more)
            one = self._goes(self.taken, self.ground.far() <= radius)
            return np.repeat(one[None], len(self.yaws), axis=0)
        out = np.zeros((len(self.yaws), *self.near.shape), dtype=bool)
        sizes = self.shape.length, self.shape.width
        long, wide = (max(self.ground.cell / 2, size / 2 + more) for size in sizes)
        for k, yaw in enumerate(self.yaws):
            if of is None or of[k]:
                along, across = self._turned(yaw)
                under = (np.abs(along) <= long) & (np.abs(across) <= wide)
                out[k] = self._goes(self.taken, under)
        return out

    def hands(self) -> np.ndarray:
        """And those where the open hand has room that closes across it."""
        out = []
        for yaw in self.yaws:
            along, across = self._turned(yaw)
            under = np.abs(across) <= OPEN_M / 2 + FINGER_M
            out.append(self._goes(self.closed, under & (np.abs(along) <= THICK_M / 2)))
        return np.stack(out)


def _yaws(yaw: float | None) -> Sequence[int]:
    return range(-90 + TURN_DEG, 91, TURN_DEG) if yaw is None else [round(yaw)]


def nearly(ground: Ground, shape: Shape, yaw: float | None, clear: float) -> list[Place]:
    """Where the least is missing for a thing that goes nowhere with so much round it: one place,
    or none where nothing of it is within the arm's reach."""
    search, cell = Search(ground, shape, _yaws(yaw)), ground.cell
    # by how much it is too large, in cells: the best place is where that is least
    fits, not_ = -math.ceil(shape.length / 2 / cell), math.ceil(clear / cell)
    best = search.things(fits * cell)
    while not_ - fits > 1 and best.any():
        # what goes with more round it goes with less, turned the same way
        its = np.asarray(best.any(axis=(1, 2)))
        some = search.things(cell * (middle := (fits + not_) // 2), its)
        fits, not_, best = (middle, not_, some) if some.any() else (fits, middle, best)
    if not best.any():
        return []
    # which few cells go last is a matter of how they are cut, so those count that go nearly as well
    best = search.things(cell * (fits - 1), np.asarray(best.any(axis=(1, 2))))
    return [_place(search, best, ground.far(), cell * (fits - 1), None, tight=True)]


def places(
    ground: Ground,
    shape: Shape,
    yaw: float | None,
    clear: float,
    many: int = TOLD,
    reach: float = REACH_M,
    need: int | None = None,
) -> list[Place]:
    """Up to so many places with so much free round each, those first where the open hand has room,
    and of these the nearest; the last is one without that if it is nearer. `need`: how many were
    asked for, where more are looked for."""
    search = Search(ground, shape, yaws := _yaws(yaw), reach)
    if not (goes := search.things(clear)).any():
        return []
    airy = [
        (more, search.things(more, np.asarray(goes.any(axis=(1, 2)))))
        for more in AIRY_M
        if more > clear
    ]
    need = many if need is None else need
    if shape.across > OPEN_M:
        return _apart(search, goes, airy, clear, None, many, need)
    hands = search.hands()
    out = _apart(search, goes & hands, airy, clear, True, many, need)
    others = _apart(search, goes, airy, clear, False, many, need)
    if len(out) == many or len(out) >= len(others):
        far = [float(np.hypot(*(one.middle - ground.point))) for one in (out[0], others[0])]
        others = others[:1] if far[1] < far[0] - NEARER_M else []
        return [*out[: many - len(others)], *others]
    # more go there if they need no room for the hand, and all of these go there together
    for one in others:
        i, j = (
            int(np.abs(ground.steps + ground.point[a] - one.middle[a]).argmin()) for a in (0, 1)
        )
        one.hand = bool(hands[list(yaws).index(one.yaw), i, j])
    return sorted(others, key=lambda one: not one.hand)


def _nearest(
    search: Search,
    goes: np.ndarray,
    airy: Sequence[tuple[float, np.ndarray]],
    clear: float,
    hand: bool | None,
    many: int,
    apart: float | None = None,
) -> list[Place]:
    """The nearest places, so far `apart`, or else so that things on all of them would not touch,
    whichever way they lie. `airy`: where the thing goes with more free round it, the most first."""
    ground, out = search.ground, list[Place]()
    apart = 2 * search.shape.half + clear if apart is None else apart
    left = np.where(goes.any(axis=0), ground.far(), math.inf)

    def off(one: Place) -> np.ndarray:
        x, y = (ground.steps + ground.point[a] - one.middle[a] for a in (0, 1))
        return np.hypot(x[:, None], y)

    while len(out) < many and np.isfinite(left).any():
        one = _place(search, goes, left, clear, hand)
        here = float(np.hypot(*(one.middle - ground.point))) <= ground.cell
        near = np.where(off(one) <= (HERE_M if here else ASIDE_M), left, math.inf)
        for more, its in airy:
            if np.isfinite(near[(its & goes).any(axis=0)]).any():
                one = _place(search, its & goes, near, more, hand)
                break
        out.append(one)
        left[off(one) < apart] = math.inf
    return out


def _apart(
    search: Search,
    goes: np.ndarray,
    airy: Sequence[tuple[float, np.ndarray]],
    clear: float,
    hand: bool | None,
    many: int,
    need: int,
) -> list[Place]:
    """The nearest places (`_nearest`), with more free round them than was asked for if as many go
    so, or as were needed. If fewer go than are needed: all the same way, side by side."""
    out = _nearest(search, goes, (), clear, hand, many)
    roomy = _nearest(search, goes, airy, clear, hand, many) if airy else []
    if len(roomy) >= min(need, len(out)):
        out = roomy or out
    if not out or len(out) == many or search.shape.width is None:
        return out
    turns = [(one.yaw + quarter + 89) % 180 - 89 for one in out[:1] for quarter in (0, 90)]
    rows = [_rows(search, goes, clear, hand, many, yaw) for yaw in turns if yaw in search.yaws]
    best = max(rows, key=len, default=[])
    return best if len(best) > len(out) else out


def _rows(
    search: Search, goes: np.ndarray, clear: float, hand: bool | None, many: int, yaw: int
) -> list[Place]:
    """Places for things that all lie one way, row by row, the nearest of them first."""
    ground, shape, k = search.ground, search.shape, list(search.yaws).index(yaw)
    assert shape.width is not None
    along, across = search._turned(yaw)
    out, left = list[Place](), goes[k].copy()
    # the cells of a row are as far across as the first of it, but for how finely they are cut
    order = np.rint(across / ground.cell) * 10**4 + along / ground.cell
    while left.any() and len(out) < MANY:
        i, j = np.unravel_index(int(np.argmin(np.where(left, order, math.inf))), left.shape)
        where = ground.point + ground.steps[[i, j]]
        rooms = _rooms(ground, shape, where, yaw, clear)
        out.append(Place(where, yaw, (yaw, yaw), rooms, hand))
        a, b = np.abs(along - along[i, j]), np.abs(across - across[i, j])
        left &= (a >= shape.length + clear) | (b >= shape.width + clear)
    out.sort(key=lambda one: float(np.hypot(*(one.middle - ground.point))))
    return out[:many]


def _place(
    search: Search,
    goes: np.ndarray,
    far: np.ndarray,
    more: float,
    hand: bool | None,
    tight: bool = False,
) -> Place:
    """The nearest place, turned as in the middle of the turns that go there. `tight`: where the
    least is missing, and of all that hang together there the middle one."""
    ground, all_ = search.ground, np.asarray(goes.any(axis=0))
    if tight:
        all_ = np.asarray(goes[int(np.argmax(goes.sum(axis=(1, 2))))])
    i, j = np.unravel_index(int(np.argmin(np.where(all_, far, math.inf))), far.shape)
    where = ground.point + ground.steps[[i, j]]
    if tight:
        every = np.ones(all_.shape, dtype=bool)
        label = measure._patches(all_, every, every)
        a, b = np.nonzero(all_ & (label == label[i, j]))
        middle = np.array([ground.steps[a].mean(), ground.steps[b].mean()])
        off = np.hypot(ground.steps[a] - middle[0], ground.steps[b] - middle[1])
        i, j = a[n := int(np.argmin(off))], b[n]
        where = ground.point + (middle if off[n] < ground.cell else ground.steps[[i, j]])
    some, yaws, turns = goes[:, i, j], search.yaws, None
    yaw = yaws[0] if len(yaws) == 1 else 0
    if not some.all():
        # the longest run of turns that go, round the circle
        starts = [int(k) for k in np.flatnonzero(some) if not some[k - 1]]
        many, first = max((int(np.argmin(np.roll(some, -k))), k) for k in starts)
        yaw = yaws[(first + (many - 1) // 2) % len(yaws)]
        low = yaw - TURN_DEG * ((many - 1) // 2)
        turns = low, low + TURN_DEG * (many - 1)
    return Place(where, yaw, turns, _rooms(ground, search.shape, where, yaw, more), hand)


def _rooms(
    ground: Ground, shape: Shape, where: np.ndarray, yaw: float, more: float
) -> list[tuple[float, int, float]]:
    """How far it is free beyond each side of a thing (`Place.rooms`)."""
    x, y = (ground.point[a] + ground.steps - where[a] for a in (0, 1))
    out, off = [], np.hypot(x[:, None], y)
    for turn, reach, wide in (
        (0, shape.length, shape.across),
        (180, shape.length, shape.across),
        (90, shape.across, shape.length),
        (-90, shape.across, shape.length),
    ):
        c, s = math.cos(math.radians(yaw + turn)), math.sin(math.radians(yaw + turn))
        along, across = x[:, None] * c + y * s, y * c - x[:, None] * s
        lane = (along > 0) & (np.abs(across) <= max(ground.cell, wide / 2 + min(more, 0.0)))
        if shape.width is None:
            along, lane = off, along >= off * math.sqrt(0.5)
        lane &= along <= reach / 2 + FAR_M
        ends = np.where(lane & (ground.kind != FREE), along, math.inf)
        first = float(ends.min())
        if not math.isfinite(first):
            out.append((FAR_M, FREE, 0.0))
            continue
        there = ends <= first + 0.02  # a low thing has a shade in front of it
        kinds = set(ground.kind[there].tolist())
        kind = next(one for one in (HIGH, EDGE, UNSEEN, APART) if one in kinds)
        top = float(ground.top[there & (ground.kind == HIGH)].max()) if kind == HIGH else 0.0
        out.append((first - ground.cell / 2 - reach / 2, kind, top))
    return out


@dataclass
class Outline:
    """A box, from above, round all of a surface that ends on its sides."""

    length: float
    width: float
    yaw: int
    """Which way its length runs, degrees."""
    middle: np.ndarray

    def over(self, point: np.ndarray) -> bool:
        """Whether a point is within it, from above."""
        c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        x, y = point[:2] - self.middle
        return bool(abs(c * x + s * y) < self.length / 2 and abs(c * y - s * x) < self.width / 2)


@dataclass
class Inside(Outline):
    """The inside of something with walls."""

    top: float
    """How high its walls go."""
    opens: int | None
    """Towards which yaw it is open, if to one side it is."""


class Sides:
    """The smallest box round what is free of a surface, and what lies beyond its four sides."""

    WAYS = ((0, 0, 1), (180, 0, -1), (90, 1, 1), (-90, 1, -1))
    """The sides: by so much turned from the first, along which of the two axes, and which way."""

    def __init__(self, ground: Ground) -> None:
        self.ground, boxes = ground, []
        for yaw in range(0, 90, TURN_DEG):
            low, up = np.percentile(self.cells(ground.kind == FREE, yaw), [1, 99], axis=0)
            boxes.append((float(np.prod(up - low)), yaw, low, up))
        _, self.yaw, self.low, self.up = min(boxes, key=lambda one: one[0])

    def cells(self, some: np.ndarray, yaw: int | None = None) -> np.ndarray:
        """Where these cells are, from the pixel's point on, along the box and across it."""
        turn = math.radians(self.yaw if yaw is None else yaw)
        c, s = math.cos(turn), math.sin(turn)
        i, j = np.nonzero(some)
        at = np.column_stack((self.ground.steps[i], self.ground.steps[j]))
        return np.asarray(at @ np.array([[c, -s], [s, c]]))

    def along(self, its: np.ndarray, side: tuple[int, int, int], far: float) -> np.ndarray | None:
        """How far beyond a side each of these places is, not a number for those farther than so
        much, or beside it. Or None where they do not go along so much of that side as `WALL`."""
        _, axis, sign = side
        other, end = 1 - axis, self.up if sign > 0 else self.low
        beyond = sign * (its[:, axis] - end[axis])
        by = (beyond > -ENDS_M) & (beyond < far)
        by &= (its[:, other] > self.low[other]) & (its[:, other] < self.up[other])
        cells = np.unique(np.rint(its[by, other] / self.ground.cell))
        if len(cells) * self.ground.cell <= WALL * (self.up[other] - self.low[other]):
            return None
        return np.where(by, beyond, math.nan)

    def outline(self, low: np.ndarray, up: np.ndarray) -> tuple[float, float, int, np.ndarray]:
        """What `Outline` is made of, by a box that goes from there to there."""
        c, s = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        sizes, middle = up - low + self.ground.cell, (up + low) / 2 @ np.array([[c, s], [-s, c]])
        yaw = self.yaw + (0 if sizes[0] >= sizes[1] else 90)
        middle = np.asarray(self.ground.point + middle)
        return float(sizes.max()), float(sizes.min()), (yaw + 89) % 180 - 89, middle


def inside(ground: Ground) -> Inside | None:
    """The box round the surface, if on three sides of that and more walls end it."""
    box, some = Sides(ground), (ground.kind == HIGH) & (ground.stood > ground.height + WALL_M)
    high, tops, walls = box.cells(some), ground.top[some], dict[int, float]()
    low, up = box.low.copy(), box.up.copy()
    for turn, axis, sign in box.WAYS:
        if (beyond := box.along(high, (turn, axis, sign), FAR_M)) is None:
            continue
        walls[turn] = float(np.percentile(tops[~np.isnan(beyond)], 90))
        # a camera sees less of its foot: what is between the floor that is seen and the wall is
        # hidden by a wall, or it is under something: it is inside as well
        more = max(0.0, float(np.nanpercentile(beyond, 10)) - ground.cell)
        (up if sign > 0 else low)[axis] += sign * more
    if len(walls) < WALLS:
        return None
    opens = next((turn for turn, *_ in box.WAYS if turn not in walls), None)
    if opens is not None:
        opens = (box.yaw + opens + 179) % 360 - 179
    return Inside(*box.outline(low, up), max(walls.values()), opens)


def dense(
    ground: Ground, shape: Shape, yaw: float | None, its: Outline | None, clear: float
) -> list[Place]:
    """The places on a surface, far more of them than go there together, the nearest first, and in
    something that is open to one side those by one end as well: what stands in front may be in the
    way of some."""
    search = Search(ground, shape, _yaws(yaw), WHOLE_M)
    goes = search.things(clear)
    out = _nearest(search, goes, (), clear, None, DENSE, BESIDE_M) if goes.any() else []
    return [*out, *(sticks_out(ground, shape, its, clear) if isinstance(its, Inside) else ())]


def sticks_out(ground: Ground, shape: Shape, its: Inside, clear: float) -> list[Place]:
    """And those for something that is longer than that is deep: it goes in by one end, square to
    the side to which it is open, and sticks out there."""
    if its.opens is None or shape.width is None:
        return []
    deep = its.length if abs((its.opens - its.yaw + 90) % 180 - 90) < 45 else its.width
    if shape.length + clear < deep:
        return []
    x, y = (ground.point[a] + ground.steps - its.middle[a] for a in (0, 1))
    way = math.radians(its.opens)
    beyond = x[:, None] * math.cos(way) + y * math.sin(way) - deep / 2
    front = (beyond > -ground.cell) & (ground.kind != HIGH)
    lip = (ground.kind == HIGH) & (ground.stood < ground.height + LIP_M) & (beyond > -LIP_M)
    may = replace(ground, kind=np.where(front | lip, FREE, ground.kind))
    search = Search(may, shape, [yaw := (its.opens + 89) % 180 - 89], WHOLE_M)
    goes = search.things(clear) & (beyond <= (STICKS - 0.5) * shape.length)
    if not goes.any():
        return []
    out = _nearest(search, goes, (), clear, None, DENSE, BESIDE_M)
    for one in out:
        one.turns, one.sticks = (yaw, yaw), True
        one.rooms = _rooms(ground, shape, one.middle, yaw, clear)
    return out


def outline(ground: Ground) -> Outline | None:
    """The box round the surface, if a camera sees on each side of that how it ends."""
    box = Sides(ground)
    edge = box.cells(ground.kind == EDGE)
    if any(box.along(edge, side, 2 * ENDS_M) is None for side in box.WAYS):
        return None
    return Outline(*box.outline(box.low, box.up))


# ── the verb ─────────────────────────────────────────────────────────────────────────────────


class Params(v._Params):
    camera: str
    u: float
    v: float
    grip: int | None = Field(None, ge=1)
    length_cm: float | None = Field(None, gt=0, le=60)
    width_cm: float | None = Field(None, gt=0, le=60)
    height_cm: float | None = Field(None, gt=0, le=60)
    yaw: float | None = Field(None, ge=-360, le=360)
    clear_cm: float = Field(1.0, ge=0, le=10)
    many: int = Field(TOLD, ge=1, le=MANY)


CARD = (
    "Where on the level surface under one pixel, or inside what it is on, a thing goes: places "
    "with numbers for `carry` and `set_down`, nearest first, with room for the hand before others;"
    " under a board with a grip that gets in. Takes no time. The thing: what the hand holds, or "
    "that of a grip, or what was measured last; or length_cm, width_cm (left out: round), "
    "height_cm (15). yaw: its length, else any. clear_cm (1): free all round. many (3): up to 8."
)
HIGH_CM, ALIKE_M = 15.0, 0.01
"""How much has to be free over a place where nobody knows how high the thing is. And a size no
farther off than this from that of something measured is taken for a name of that."""
ANEW, TAKEN = 12, 24
"""For so many places at the most another grip is looked for, and for so many grips it is worked out
for all of them how the arm gets to one and is folded then: each takes up to a second, and the
answer is waited for."""
SETS_OUT = 4
"""And of so many places it asks whether `carry` sets out for them with what the hand holds already:
each takes a second or two. In our practice flights 10 of 18 such calls that an answer had ready
were refused."""
LEANS = 0.3
"""Where it has no room, so much of its length may be missing on a side for the answer to bring it
there all the same: it lies on a rim then, or on what is there already."""
BESIDE_M, DENSE, RING_M = 0.02, 64, 0.2
"""Under something what stands in front may be in the way of the places nearest to the pixel. So
then it is for as many as these, so near to each other, that it is asked which way is out and how
well a hand gets in there. Of those into which it gets as well those come first that are nearer to
the pixel, and those farther off than half of this only after all that are not. And where the thing
has to lie across the way in, wider than the hand opens, comes last."""
STICKS, LIP_M = 0.4, 0.02
"""And so much of its length may stick out at the open side of something that is less deep than it
is long: its middle stands inside, by more than the looks are off. It may lie over a lip there that
is no higher than this, and no farther in."""


@dataclass
class Thing:
    """What is to be put down."""

    shape: Shape
    high: float
    said: str
    """Which one that is, in words."""
    ways: dict[int, placed.Held] = field(default_factory=dict)
    """How the hand would have it by each grip on it, by their numbers and the best first, or how
    it has it now, which is number 0."""
    size: placed.Size | None = None
    """The same as it was measured, if it was."""
    sure: tuple[int, ...] = ()
    """The numbers of the `ways` that need no look from above before (`named.Named.look`)."""
    drawn: dict[int, int] = field(default_factory=dict)
    """By how many centimetres it is drawn up over what it leans in, after each grip over its edge
    (`edges.Edge`), by their numbers."""
    back: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    """The calls that stand what the hand holds back where it was, for a grip to take it anew."""
    blind: bool = False
    """Whether the hand holds it and has touched more since the last look than anybody can tell:
    then `carry` goes in under nothing before the next."""


def meant(memory: Any, p: Params, point: np.ndarray) -> Thing | str:
    """What the call is about: that of the grip that it names, or what the hand holds, or what was
    measured last and is not what the pixel is on. Where it names a size, these count if they are
    of that size. Or what to say where nobody knows."""
    told = None
    if p.length_cm is not None:
        told = Shape(p.length_cm / 100, None if p.width_cm is None else p.width_cm / 100)
    size, own, some = None, placed.held(memory), list[named.Named]()
    ways = dict[int, placed.Held]()
    if p.grip is not None:
        if isinstance(one := named.find(memory, p.grip), str):
            return one
        size, some = one.size, [one]
    elif own is not None and _is_so_large(own.size, told):
        size, ways = own.size, {0: own}
    elif told is None and memory.closed is not None and not memory.bare:
        return "what the hand holds was not measured before: name length_cm and width_cm"
    else:
        its = (one for one in memory.measured if not one.over(point) and _is_so_large(one, told))
        size = next(its, None)
        some = [one for one in memory.grips if one.size is size]
    ways |= _ways(size, some)
    if size is None:
        if told is None:
            return "name length_cm and width_cm, or `measure` first what is to go there"
        high = HIGH_CM if p.height_cm is None else p.height_cm
        return Thing(told, high / 100, _size(told))
    drawn = {one.number: cm for one in some if (cm := edges.by_cm(one.rated))}
    lying = next((edges.lying(one.rated) for one in some if one.number in drawn), None)
    shape = told or Shape(*(lying or (size.length, None if size.round_ else size.width)))
    high = size.high if p.height_cm is None else p.height_cm / 100
    x, y = (f"{round(float(a), 3) + 0.0:.3f}" for a in size.middle)
    which = "what the hand holds" if 0 in ways else f"what is at ({x}, {y})"
    said = f"{which}, {_size(shape)}{' once it lies' if lying and not told else ''} and "
    said += f"{100 * high:.0f} high"
    seen = {one.number for one in some if not one.look} | {0}
    return Thing(shape, high, said, ways, size, tuple(n for n in ways if n in seen), drawn)


def _is_so_large(size: placed.Size, told: Shape | None) -> bool:
    if told is None:
        return True
    sides = sorted((told.length, told.across), reverse=True)
    return bool(np.abs(np.subtract(sides, (size.length, size.width))).max() < ALIKE_M)


def _ways(size: placed.Size | None, grips: Sequence[named.Named]) -> dict[int, placed.Held]:
    if size is None:
        return {}
    best = sorted(grips, key=lambda one: -one.share)
    return {one.number: placed.Held(size, one.at, v.rotation_of(*one.angles)) for one in best}


def _size(shape: Shape) -> str:
    if shape.width is None:
        return f"{round(100 * shape.length, 1):g} cm round"
    return f"{round(100 * shape.length, 1):g} by {round(100 * shape.width, 1):g} cm"


class Hand:
    """The open hand and the arm as they will be over a thing in its place, held against the
    looks."""

    def __init__(
        self,
        looks: Sequence[Any],
        ways: dict[int, placed.Held],
        like: v.Angles,
        body: Body | None = None,
        gives: Callable[[g.Rated, Grip], int] | None = None,
    ) -> None:
        """`gives`: what gives a grip that is found here its number, and a place in the `ways`."""
        self.over, self.ways, self.like = Over(looks), ways, like
        self.all_ = copy(self.over)
        """The same map, but with all that hangs from the hand, as `take` has it."""
        self.looks, self.gives, self.blind = looks, gives, False
        self.cameras = [one for look in looks for one in look.cameras.values() if v._placed(one)]
        if body is not None and body.arm.holds:  # what hangs from the hand goes along with it
            points, state, load = self.over.points, looks[0].state, loaded(body)
            tip = point_ahead(as_pose(state.tool), pad_forward(state.gripper))
            points = points[np.linalg.norm(points - tip, axis=1) > HAND_M]
            self.over.points = points if load is None else load.others
            self.blind = load is None and Free.last(body) is None
        self.level = level.Level(self.over, like)
        self.sure = 2
        """How surely it has to get in somewhere level: 2 with room to spare for the arm."""
        self.body = self.begins = body
        """The arm as it is, and as it is for the next `take`: with the hand open."""
        self.free = None if body is None or body.arm.closed else Free.of(body)
        if body is not None and body.arm.closed:
            opened = replace(body, arm=replace(body.arm, closure=0.0, closed=False))
            self.begins = has_put_back(body, ways[0]) if 0 in ways else opened
        self.took = dict[bytes, Body | None]()
        """The arm once it has the thing by a grip, for each that was asked for."""
        self.flown = dict[tuple[bytes, bytes, str], list[Any] | None]()
        """And its joints on the whole way, for each grip and place."""
        self.got = dict[tuple[int, bytes, int], int]()
        """How surely the thing gets level in by a grip that is known, for each and each place."""

    def _flies(
        self, to: Grip | None, at: np.ndarray, angles: v.Angles, way: level_in.Into
    ) -> list[Any] | None:
        """The joints of the arm as it goes level in to a place, as `carry` does, from where it has
        the thing: to that grip it goes first, as `take` does and the same way round, if it does not
        hold it already. None where it does not get all of that way. How it is folded once it has
        the thing decides that, and not the place alone."""
        if self.body is None:
            return []
        grip = b"" if to is None else to.at.tobytes() + str(to.angles).encode()
        if (key := (grip, at.tobytes(), str(angles))) not in self.flown:
            if to is not None and grip not in self.took and len(self.took) >= TAKEN:
                return None
            with kinematics.only_asked():
                if to is not None and grip not in self.took:
                    begins = self.begins
                    took = None if begins is None else has_taken(begins, self.free, to, self.all_)
                    self.took[grip] = took
                then = self.body if to is None else self.took[grip]
                joints = None if then is None else gets_level(then, at, angles, way)
            self.flown[key] = joints
        return self.flown[key]

    def looks_up(self, one: Place, thing: Thing, height: float) -> None:
        """See from how high on something hangs over a place, and to which side it is open where
        that is too low for the arm behind a hand from above."""
        up, points, turn = height + thing.high, self.over.points, math.radians(one.yaw)
        its = thing.shape.under(points[:, :2] - one.middle, turn) & (points[:, 2] > up)
        one.low = float(points[its, 2].min(initial=math.inf))
        one.under = one.low < max(up - UNDER_M, height + OVER_M) + ARM_UP_M + ABOVE_M
        if one.under:
            half = np.arange(0.0, thing.shape.half + STEP_M, STEP_M)
            some = np.append(-half[:0:-1], half)
            cells = np.stack(np.meshgrid(some, some, indexing="ij"), axis=-1).reshape(-1, 2)
            foot = cells[thing.shape.under(cells, turn)]
            one.opens = level_in.opens(points, foot, one.middle, height, up, one.low)

    def _spot(self, one: Place, height: float, any_: bool) -> placed.Spot:
        yaw = None if any_ and one.turns is None else float(one.yaw)
        return placed.Spot(0, one.middle, height, yaw, 0.0, faces=one.faces)

    def passes(self, one: Place, thing: Thing, height: float) -> int:
        """How well an open hand gets level in to a place, 0 where it does not."""
        if one.opens is None:
            return 0
        return self.level.passes(one.middle, height, thing.high, one.opens)

    def anew(self, some: Sequence[Place], thing: Thing, height: float, any_: bool) -> Place | None:
        """The first of these places for which a fair grip was found by which the thing gets in
        there with room to spare, under what hangs over it, where it does by none that is known: it
        is the one for that place from then on. Or else that of them which has the best."""
        if thing.size is None or self.gives is None:
            return None
        best: tuple[Place, g.Rated, Grip] | None = None
        most = 0.0
        for one in some[:ANEW]:
            if len(self.took) >= TAKEN:
                break
            if one.opens is None:
                continue
            spot = self._spot(one, height, any_)
            found = self.level.anew(self.looks, thing.size, spot, self._flies, most)
            if found is None:
                continue
            most, rated, to = found
            best = one, rated, to
            if most >= named.FAIR:
                break
        if best is None:
            return None
        one, rated, to = best
        one.hand, one.grips = True, (self.gives(rated, to),)
        yaw, pitch, _ = (round(angle) + 0 for angle in to.angles)
        had = "as the hand holds it it" if 0 in self.ways else "by the grips named so far it"
        one.by = (
            f"Not by one from above, so {had} does not get in: grip {one.grips[0]} is new, at "
            f"pitch {pitch} and yaw {yaw}, {named.called(rated.rate)}, and does."
        )
        return one

    def has_room(self, one: Place, height: float, any_: bool) -> tuple[int, ...] | None:
        """By which grips both have room there, or None where the arm gets there by none."""
        spot, out, gets = self._spot(one, height, any_), list[int](), False
        if one.under:
            some = self.ways.items() if one.opens is not None else ()
            for number, held in some:
                key = number, one.middle.tobytes(), one.yaw
                if key not in self.got:
                    self.got[key] = self._goes_level(number, held, spot)
                if self.got[key] >= self.sure:
                    out.append(number)
            return tuple(out)
        for number, held in self.ways.items():
            for at, angles in placed.goals(held, spot, self.like):
                way = Grip(at, angles, float(at[2]))
                behind = self.over.arm_meets(way)
                gets = gets or not isinstance(behind, str)
                if behind is None and self.over.meets([way])[0] is None:
                    out.append(number)
                    break
        return tuple(out) if gets else None

    def first_gets(
        self, some: Sequence[Place], height: float, given: bool, fits: bool
    ) -> list[Place]:
        """These places, and first of them one for which `carry` sets out with what the hand holds,
        where it does for any of the first few: the answer names the calls for the first. Of each
        that it was asked of before it is said what keeps the hand from there. Where a look goes
        first, since nobody knows what stands where, it is not asked."""
        with_it = (one for one in some if 0 in one.grips)
        asks = [*takewhile(lambda one: not (one.under and self.blind), with_it)][:SETS_OUT]
        if self.body is None or not self.body.arm.holds or not asks:
            return [*some]
        spots = [placed.as_spot(one, height, given, fits=fits) for one in asks]
        first, kept = first_gets(self.body, spots, self.ways[0])
        for one, why in zip(asks, kept, strict=False):
            one.stays = why
        front = [] if first is None else [asks[first]]
        return [*front, *(one for one in some if all(one is not its for its in front))]

    def _goes_level(self, number: int, held: placed.Held, spot: placed.Spot) -> int:
        """How surely the thing goes level in to a place by a grip, to which the hand gets now."""
        to = Grip(held.at, v.angles_of(held.turn, self.like), float(held.at[2])) if number else None
        if to is not None and self.level.in_it(held.size, to):
            return 0
        return self.level.gets_in(held, spot, partial(self._flies, to))

    def hangs(self, one: Place, thing: Thing, height: float, any_: bool) -> None:
        """Say of a place what the looks show over it, or that they do not. And how a hand gets in
        there that has the thing by its upper end, where none is known to by a grip on it: nothing,
        where one that points straight down has room and nothing hangs over it. A hand that leans
        there has to lean as much where it grips."""
        up, low = height + thing.high, one.low
        tool = max(up - UNDER_M, height + OVER_M)
        said, heights = list[str](), np.arange(up, min(low, tool + ARM_UP_M + ABOVE_M), STEP_M)
        if math.isfinite(low):
            said.append(f"Something hangs over it from z {low:.2f} on.")
        if one.under and one.opens is not None:
            yaw = round(level_in.off(one.opens, 0.0))
            said = [f"{said[0][:-1]}, and it is open towards yaw {yaw}: the hand goes in level."]
            said += [one.by] if one.by else []
        column = np.column_stack((np.tile(one.middle, (len(heights), 1)), heights))
        out = column[~self.over.known(column) & self._outside(column)]
        if len(out) * STEP_M >= HIDDEN_M:
            one.unseen, one.seen_to = out[-1], float(out[0, 2])
            said.append(f"No look shows what is over z {one.seen_to:.2f} there.")
        if not one.grips and one.under and thing.size is not None and self.gives is not None:
            said.append("No grip was found by which it gets in there.")
        elif not one.grips:
            down = Grip(np.array([*one.middle, tool]), (float(one.yaw), 90.0, 0.0), up)
            said.append(self._gets(down, height, any_, math.isfinite(low), one.unseen is None))
        one.over = " ".join(filter(None, said))

    def _outside(self, places: np.ndarray) -> np.ndarray:
        """Which of these places are in no picture, behind something or not."""
        out = np.ones(len(places), dtype=bool)
        for camera in self.cameras:
            high, wide = camera.depth.shape
            for i, place in enumerate(places):
                u, w, deep = pixel_of(camera, place)
                out[i] &= not (deep > 0 and 0 <= u < wide and 0 <= w < high)
        return out

    def _gets(self, down: Grip, height: float, any_: bool, hangs: bool, seen: bool) -> str:
        """Whether a hand that points straight down gets in there, and which one does if not: none
        is named where the looks have not `seen` what is over that."""
        points, stood = self.over.points, f"Straight down, the tool point at z {down.at[2]:.2f},"
        self.over.points = points[points[:, 2] > down.top]  # of what is lower the answer tells
        ways = [_stands(self.over, down), _stands(self.over, down.half_round())]
        self.over.points = points
        to = gets_in(self.over, down, height, any_) if seen and None not in ways else None
        if None in ways:
            return f"{stood} the hand has room under that." if hangs else ""
        meets = next((one for one in ways if isinstance(one, Meets)), None)
        why = f"the arm does not hold the hand: {str(ways[0]).split(': ')[0]}"
        if meets is not None:
            why = f"its {meets.part} would stand in what is at {v._numbers(meets.at)}"
            why = f"the hand has no room: {why}"
        if to is None:
            return f"{stood} {why}.{' Nor was one that leans found to get in.' * seen}"
        yaw, pitch, _ = (round(angle) for angle in to.angles)
        return f"{stood} {why}. Gripped at pitch {pitch} and set down at yaw {yaw} it gets in."


def gets_in(over: Over, down: Grip, height: float, any_: bool) -> Grip | None:
    """The hand that gets in where the one that points straight down does not, over a surface so
    high: turned otherwise, if the thing may be (`any_`), or else leaning the least. It comes in
    along its own fingers, and has room so for the last `over.BACK_M`. One that nothing touches by
    the looks goes before one that may only just get in: of 27 that were named without that, for
    places in recorded flights, 5 were 2 to 16 mm in something by the true shapes."""
    yaws = {down.angles[0]}
    if any_:
        yaws |= {(down.angles[0] + by + 90.0) % 180.0 - 90.0 for by in range(0, 180, ROUND_DEG)}
    turned = [replace(down, angles=(yaw, 90.0, 0.0)) for yaw in sorted(yaws)]
    ways = [*turned, *(one for grip in turned for one in over.leaning(grip, height))]
    ways.sort(key=lambda one: (-one.angles[1], abs(one.angles[0] - down.angles[0])))
    ways = [one for one, meets in zip(ways, over.meets(ways), strict=True) if meets is None]
    just = None
    for one, close in zip(ways, over.meets(ways, IN_M), strict=True):
        if over.arm_meets(one) is not None or not over.goes_in(one):
            continue
        if one.angles[1] < 90 and over.goes_under(one):
            continue
        if close is None and over.arm_meets(one, ARM_IN_M) is None:
            return one
        just = just or one
    return just


async def room(ctx: VerbContext, p: Params) -> VerbResult:
    transport: Any = ctx.transport
    pictured = v._pictured(ctx, p.camera)
    if isinstance(pictured, VerbResult):
        return pictured
    seen, camera, window = pictured
    here, (wide, high) = f"[{p.u:g}, {p.v:g}]", v._size(camera, window)
    if not (0 <= p.u < wide and 0 <= p.v < high):
        return VerbResult.fail(f"{here} is outside the picture, which is {wide} by {high}.")
    a, b = window.source(p.u, p.v) if window is not None else (p.u, p.v)
    height, width = camera.depth.shape
    column, row = min(max(round(a), 0), width - 1), min(max(round(b), 0), height - 1)
    if not (np.isfinite(camera.depth[row, column]) and camera.depth[row, column] > 0):
        return VerbResult.fail(f"{here}: nothing within the camera's range.")
    cameras = {name: one for name, one in seen.cameras.items() if v._placed(one)}
    memory, own, hand, body = v._memory(ctx), None, None, None
    thing = meant(memory, p, point_at(camera, column, row, float(camera.depth[row, column])))
    if isinstance(thing, str):
        return VerbResult.fail(f"{v._capital(thing)}.")
    if seen.state.readable:
        tool = as_pose(seen.state.tool)
        tip = point_ahead(tool, pad_forward(seen.state.gripper))
        own = np.vstack((link_points(seen.state.q), tip))
        like = v.angles_of(tool[3:], memory.angles)
        body = await look_at.standing(ctx)
        gives = partial(_gives, memory, thing, float(seen.state.t))
        hand = partial(Hand, (seen, *memory.looks), thing.ways, like, body, gives)
    of = (cameras, camera.name, column, row, p, thing)
    found = await asyncio.to_thread(find, *of, own, Own.of(seen), hand)
    if isinstance(found, Found):
        its = found.places, found.ground.height, found.yaw is not None, float(seen.state.t)
        numbers = placed.keep(memory, *its, of=thing.size, fits=found.goes)
        for one, number in zip(found.places, numbers, strict=True):
            one.number = number
        if body is not None and 0 in thing.ways and any(any(one.grips) for one in found.places):
            thing.back = puts_back(body, thing.ways[0])
    state = await transport.get_state()
    look = above = into = middle = ""
    if isinstance(found, Found) and found.all_ is not None:
        middle = _pixel(camera, window, np.array([*found.all_.middle, found.ground.height]))
    if isinstance(found, Found) and found.hidden is not None and seen.state.readable:
        look = named.look_down((seen, *memory.looks), found.hidden)
    places = found.places if isinstance(found, Found) else ()
    if isinstance(found, Found) and body is not None and found.aside is not None:
        # before what is over the floor in there, which is another place
        inside = await asyncio.to_thread(look_at.showing, body, found.aside, look_at.INTO)
        into = "" if inside is None else call(inside[0], **inside[1])
    elif (
        isinstance(found, Found)
        and body is not None
        and places
        and (unseen := (one := places[0]).unseen) is not None
    ):
        view = await asyncio.to_thread(look_at.showing, body, unseen, look_at.OVER)
        empty = not body.arm.closed or body.arm.bare
        anew = all(np.hypot(*(one.middle - at)) > AGAIN_M for at in memory.overs)
        if view is not None and empty and anew:
            memory.overs = (*memory.overs, one.middle)
            asks = p, (camera.name, a, b), look_at.rides(seen)
            said = f"{here}: {_looks_first(thing, found.ground.height, one, view, cameras, *asks)}"
            return VerbResult.fail(f"{said} {v._capital(v._left(state))}.")
        if view is not None:
            one.first_look, go = True, call(view[0], **view[1])
            above = f"{go} shows what is over place {one.number}. Then ask again."
    if not above and not into and body is not None and places and places[0].stays:
        its_ = body, places[0].number, thing.ways[0]
        start = await asyncio.to_thread(by_start, *its_)
        above = f"{start}." if start else ""
    lines = [f"{here}: {words(p, thing, found, look, into, middle)}", *([above] if above else [])]
    lines.append(f"{v._capital(v._left(state))}.")
    if (age := state.t - seen.state.t) > v._step_s(ctx) / 2:
        lines.insert(0, f"The picture is {age:.1f} s old: what moved since is no longer there.")
    goes = isinstance(found, Found) and found.goes
    return VerbResult(ok=goes, summary="\n".join(lines))


def _looks_first(
    thing: Thing,
    height: float,
    one: Place,
    view: tuple[str, dict[str, Any]],
    cameras: Mapping[str, Camera],
    p: Params,
    at: tuple[str, float, float],
    hand: str,
) -> str:
    """What to send before any place is named where the arm behind the hand would go up into what no
    look shows. Such places were named with that said of each and the look below them all. The pilot
    went to one of them, and in more than one practice flight the arm met a board up there. `at` is
    the pixel in the picture of a camera, and that of the `hand` shows something else after the
    look."""
    name, u, w = at
    if name == hand:
        others = {name: camera for name, camera in cameras.items() if name != hand}
        name, u, w = pixel(others, np.array([[*one.middle, height]])) or ("", 0, 0)
    asked = p.model_dump(exclude_unset=True) | {"camera": name, "u": round(u), "v": round(w)}
    steps: list[dict[str, Any]] = [{"verb": view[0], "params": view[1]}] if view[1] else []
    steps += [{"verb": "observe"}, *([{"verb": "room", "params": asked}] if name else [])]
    return (
        f"there is room for {thing.said}, on what is level at z {height:.3f}. But no look shows "
        f"what is over z {one.seen_to:.2f} there, and behind the hand the arm goes up higher: a "
        "board would stop it. Look there before a place is named, and ask again: "
        f"{call('robot_run_verbs', steps=steps)}."
    )


def _gives(memory: Any, thing: Thing, t: float, one: g.Rated, to: Grip) -> int:
    """Give a grip that was found for a place its number."""
    assert thing.size is not None
    its = named.keep(memory, one, to, t, thing.size.foot, thing.size)
    thing.ways[its.number] = placed.Held(thing.size, its.at, v.rotation_of(*its.angles))
    thing.sure = (*thing.sure, its.number)
    return its.number


def find(
    cameras: Mapping[str, Camera],
    name: str,
    column: int,
    row: int,
    p: Params,
    thing: Thing,
    own: np.ndarray | None = None,
    arm: Own | None = None,
    hand: Callable[[], Hand] | None = None,
) -> Found | str:
    """Where that thing goes, or why there is no surface to ask of. It is looked for near the pixel
    first, and on all of the surface only where it does not go there. Where it does not go turned
    as was asked for, it is asked how it does turned otherwise."""
    clouds = {one: _cloud(camera) for one, camera in cameras.items()}
    at = surface(cameras, clouds, name, column, row, own, arm)
    if isinstance(at, str):
        return at
    (point, since, aside), shape, clear = at, thing.shape, p.clear_cm / 100
    beside = max(shape.half + clear * math.sqrt(2), OPEN_M / 2 + FINGER_M + THICK_M)
    grounds: list[Ground] = []
    for reach, cell in ((REACH_M, CELL_M), (WHOLE_M, 2 * CELL_M)):
        box = thing.high + clear, reach + beside + cell, own, cell
        if isinstance(ground := survey(cameras, clouds, point, *box), str):
            if grounds:
                break
            return f"{since}{v._capital(ground)}" if since else ground
        grounds.append(ground)
    best: Found | None = None
    for yaw in dict.fromkeys((p.yaw, None)):
        for ground, reach in zip(grounds, (REACH_M, WHOLE_M), strict=False):
            most = MANY if hand and thing.ways else p.many
            some = places(ground, shape, yaw, clear, most, reach, p.many)
            if some:
                best = Found(ground, some, ASKED, since, yaw)
                break
        else:
            some = nearly(grounds[0], shape, yaw, clear)
            its = Found(grounds[0], some, _how(some), since, yaw)
            best = its if best is None or its.how < best.how else best
        if best.how <= LESS:
            break
    assert best is not None
    all_ = next(filter(None, (its(one) for one in grounds for its in (inside, outline))), None)
    if hand is not None and (best.places or isinstance(all_, Inside)):
        by, any_ = hand(), best.yaw is None
        thing.blind = by.blind
        for one in best.places if best.goes else ():
            by.looks_up(one, thing, float(point[2]))
        if thing.ways or thing.size is not None:
            many = max(p.many, SETS_OUT) if 0 in thing.ways else p.many
            _placed(best, all_, clear, thing, by, float(point[2]), any_, many)
            some = by.first_gets(best.places, float(point[2]), not any_, best.goes)
            best.places = some[: p.many]
        for one in best.places if best.goes else ():
            by.hangs(one, thing, float(point[2]), any_ and one.turns is None)
    if best.how == TOO_LARGE:
        # where nothing of what is seen is in reach it may still go on nearer to the arm
        ground, reach = (grounds[0], REACH_M) if best.places else (grounds[-1], WHOLE_M)
        hidden = _hidden(ground, shape, p.yaw, clear, reach)
        if hidden is not None and (all_ is None or all_.over(hidden.mean(axis=0))):
            best.hidden = hidden
    best.aside, best.all_ = aside, all_
    return best


def _placed(
    best: Found,
    all_: Outline | None,
    clear: float,
    thing: Thing,
    hand: Hand,
    height: float,
    any_: bool,
    many: int,
) -> None:
    """As many of the places as were asked for, those first where the hand has room as it holds the
    thing or by a grip that is known. Where it has room at none and something hangs over them, all
    that are there are looked at (`dense`), and for those into which a hand gets the best another
    grip is looked for (`Hand.anew`)."""
    its = thing, hand, height, any_, many
    best.places = _handed(best.places, *its)
    narrow = isinstance(all_, Inside) and all_.opens is not None
    if any(one.grips for one in best.places) or not (
        narrow or any(one.under for one in best.places)
    ):
        return
    goes = list[tuple[tuple[bool, bool, int, int], Place]]()
    for one in dense(best.ground, thing.shape, best.yaw, all_, clear):
        hand.looks_up(one, thing, height)
        if (gets := hand.passes(one, thing, height)) and one.opens is not None:
            far = float(np.hypot(*(one.middle - best.ground.point)))
            wide = thing.shape.faces(one.yaw, one.opens) > v.OPEN_MM / 1000
            wide &= not any_ or one.turns is not None  # or it is turned as the hand has it
            goes.append(((wide, one.sticks, round(far / RING_M), -gets), one))
    some = [one for _, one in sorted(goes, key=lambda its: its[0])][:ANEW]

    def tight() -> list[Place]:
        """By what is known it may still go, if with nothing to spare."""
        hand.sure, sure = 1, hand.sure
        out = _handed([*best.places, *some], *its)
        hand.sure = sure
        return out

    found = _handed(some, *its)
    if not any(one.grips for one in found) and 0 in hand.ways:
        found = tight()  # rather than that it is put back for another grip
    if not any(one.grips for one in found):
        new = hand.anew(some, thing, height, any_)
        found = tight() if new is None else [new, *(one for one in some if one is not new)][:many]
    if any(one.grips for one in found):
        its_ = any(found[0] is one for one in best.places)
        best.places, best.how = found, best.how if its_ else ASKED


def _how(some: Sequence[Place]) -> int:
    """How a thing goes to the one place where the least is missing."""
    if not some:
        return TOO_LARGE
    short = [kind for free, kind, _ in some[0].rooms if free < -SPARE_M]
    return LESS if not short else OVER if set(short) == {EDGE} else TOO_LARGE


def _hidden(
    near: Ground, shape: Shape, yaw: float | None, clear: float, reach: float
) -> np.ndarray | None:
    """Where a thing might go if the surface goes on where no camera sees: a wall hides the floor
    behind it, and nobody sees what is out of the pictures. Nowhere if the arm does not hold the
    hand down there."""
    may = replace(near, kind=np.where(near.kind == UNSEEN, FREE, near.kind))
    search = Search(may, shape, _yaws(yaw), reach)
    if not (goes := search.things(clear)).any():
        return None
    middle = _place(search, goes, may.far(), clear, None).middle
    down = base_for_point(np.array([*middle, near.height + OVER_M]), DOWN, pad_forward(0.0))
    if not kinematics._which_hold(matrix(down[3:])[None], down[None, :3])[0]:
        return None
    around = shape.half * np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)])
    return np.column_stack((middle + around, np.full(4, near.height)))


def _handed(
    some: Sequence[Place], thing: Thing, hand: Hand, height: float, any_: bool, many: int
) -> list[Place]:
    """As many of these places as were asked for, those first where the hand has room as it holds
    the thing, and those last where the arm does not get it to."""
    have, others = list[Place](), list[Place]()
    for one in some:
        by = hand.has_room(one, height, any_)
        one.hand, one.grips = bool(by) if by is not None else None, by or ()
        (have if by else others).append(one)
        if len(have) == many:
            break
    others.sort(key=lambda one: one.hand is None)
    return [*have, *others][:many]


def _pixel(camera: Camera, window: Window | None, point: np.ndarray) -> str:
    """The pixel that shows a point in the picture in question, in words, or nothing where it is
    out of that or something hides it."""
    (a, b, deep), (wide, high) = pixel_of(camera, point), v._size(camera, window)
    u, w = (a, b) if window is None else window.shown(a, b)
    if not (deep > 0 and 0 <= u <= wide - 1 and 0 <= w <= high - 1):
        return ""
    there = float(camera.depth[round(b), round(a)])
    return f", [{u:.0f}, {w:.0f}]" if abs(there - deep) < WITHIN_M else ""


def words(
    p: Params, thing: Thing, found: Found | str, look: str = "", into: str = "", here: str = ""
) -> str:
    """Places in a few lines: metres for places, centimetres for what is free, degrees for turns.
    `look` is the call that looks at where it might go besides (`Found.hidden`), and `into` that
    which looks into what the pixel is on (`Found.aside`). `here`: the pixel of its middle."""
    if isinstance(found, str):
        return f"{found}."
    lines = [f"{found.since}Level at z {round(found.ground.height, 3) + 0.0:.3f}."]
    if not found.since:
        lines[0] = lines[0].replace("Level", "level")
    if (its := found.all_) is not None:
        which = "All of it"
        if isinstance(its, Inside):
            opens = "" if its.opens is None else f", open towards yaw {its.opens}"
            which = f"Inside walls up to z {its.top:.3f}{opens}"
        x, y = (f"{round(float(a), 3) + 0.0:.3f}" for a in its.middle)
        lines[0] += (
            f" {which}: {100 * its.length:.0f} by {100 * its.width:.0f} cm, its length along yaw "
            f"{its.yaw}, its middle at ({x}, {y}){here}."
        )
    if not found.places:
        of = "" if found.hidden is None else "what is seen of "
        lines[0] += f" Nothing of {of}it is within the arm's reach."
    else:
        if found.yaw != p.yaw:
            lines[0] += f" Not with yaw {p.yaw:g}, but turned otherwise."
        free_for = f" Free for {thing.said}, with {p.clear_cm:g} cm round it"
        if found.places[0].sticks:
            free_for = f"{free_for}, by one end, the other out at the open side"
        lines[0] += {
            ASKED: f"{free_for}:",
            LESS: f" Free for {thing.said}, but with less than {p.clear_cm:g} cm round it:",
            OVER: f" There {thing.said}, sticks out over the edge, ahead being along yaw:",
            TOO_LARGE: f" It has no room for {thing.said}, with {p.clear_cm:g} cm round it. "
            "The best place, ahead being along yaw:",
        }[found.how]
    for one in found.places:
        x, y = (f"{round(float(a), 3) + 0.0:.3f}" for a in one.middle)
        turn = f"yaw {one.yaw}"
        if found.how <= LESS and found.yaw is None and one.turns is None:
            turn = "any yaw"
        elif found.how <= LESS and one.turns is not None and one.turns[0] != one.turns[1]:
            turn += f" ({one.turns[0]} to {one.turns[1]} go)"
        if found.how <= LESS:
            free, kind, top = min(one.rooms, key=lambda room: room[0])
            all_ = " free all round" * (kind == FREE)
            ends = f"{_reach(max(free, 0.0), kind, top)}{all_}"
            ends = f"{-100 * free:.0f} cm of it out there" if one.sticks else ends
        else:
            sides = zip(("ahead", "behind", "left", "right"), one.rooms, strict=True)
            ends = "free beyond it: " + ", ".join(f"{side} {_reach(*room)}" for side, room in sides)
        line = f"Place {one.number}: x {x}, y {y}, {turn}, {ends}"
        whose = " by its grips" if any(thing.ways) else ""
        if any(one.grips):
            line += f", for grip {' or '.join(map(str, one.grips))}"
        elif one.hand is False:
            line += f". No room for the open hand{whose}"
        elif one.hand is None and thing.ways:
            line += f". The arm does not get there{whose or ' as it holds it'}"
        line = f"{line}.{one.over and ' '}{one.over}"
        stays = f" From here `carry` does not set out for it: {one.stays}." if one.stays else ""
        lines.append(f"{line}{stays}")
    if found.aside is not None:
        lines.append(
            "What the pixel is on may be open, and no picture shows a floor in it. If it is to go "
            f"in there, look into it and ask again there{into and ': '}{into}."
        )
    elif found.hidden is not None:
        x, y = (f"{round(float(a), 3) + 0.0:.3f}" for a in found.hidden.mean(axis=0)[:2])
        again = f" Look there from above, and ask again: {look}." if look else ""
        lines.append(f"It may go round ({x}, {y}), where no camera has seen the surface.{again}")
    elif found.places and (brings := _brings(thing, found.places[0])):
        lines.append(f"{brings} brings it there.")
    return "\n".join(lines)


def _brings(thing: Thing, one: Place) -> str:
    """The calls that bring the thing to a place, if the hand has room there by a grip that it can
    go to at once, the thing does not lie too far beyond it, and no look goes first."""
    by = next((number for number in one.grips if number in thing.sure), None)
    if (
        by is None
        or one.first_look
        or one.stays
        or (not one.sticks and min(free for free, *_ in one.rooms) < -LEANS * thing.shape.length)
    ):
        return ""
    steps = [*thing.back, ("take", {"grip": by})] if by else []
    steps += [("pull", {"by_cm": thing.drawn[by]})] if by in thing.drawn else []
    steps += [(verb, {"place": one.number}) for verb in ("carry", "set_down")]
    chain: list[dict[str, Any]] = [{"verb": verb, "params": params} for verb, params in steps]
    look = [{"verb": "observe"}]
    return call("robot_run_verbs", steps=[*look * (one.under and thing.blind), *chain, *look])


def _reach(free: float, kind: int, top: float) -> str:
    if kind == FREE:
        return f"{100 * free:.0f} cm and more"
    ends = {
        HIGH: f"something up to z {round(top, 3) + 0.0:.3f}",
        EDGE: "the edge",
        UNSEEN: "what nobody sees",
        APART: "another surface",
    }[kind]
    if free < 0 and kind == EDGE:
        return f"{-100 * free:.1f} cm out over the edge"
    if free < 0:
        return f"{-100 * free:.1f} cm too little, to {ends}"
    return f"{100 * free:.1f} cm to {ends}"
