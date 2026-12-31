"""Say where a thing of a given size can be put down on the level surface under one pixel, out of
the depth of the last look. It moves nothing.

Geometry alone, as in `measure`. The surface is cut into cells. One is free where a camera sees the
surface itself, nothing stands or hangs over it up to the height asked for, and it hangs together
with the pixel, so that the floor of a box does not go on outside its walls. A place is free where
every cell under the thing and round it is. What no camera sees is never offered. Of what hangs over
a place only the sides are known that a camera sees."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import Field

from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import as_pose, pad_forward, point_ahead
from roboglot_robolab.farend.kinematics import link_points
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import measure, placed
from roboglot_robolab.movements.own import ARM_M

CELL_M, TURN_DEG = 0.004, 5
"""How fine the surface is cut, and the turns of the thing that are tried."""
REACH_M, FAR_M = 0.3, 0.1
"""How far from the pixel's point a place is looked for, and how far beyond a thing in it what ends
its room."""
LEVEL_M = 0.003
"""What is no more than so far off the height of the surface is a part of it."""
MANY, NEARER_M, TIGHT_M = 3, 0.02, 0.01
"""So many places at the most. One where the open hand has no room is worth a word beside others if
it is nearer to the pixel by so much. And so near to each other are the cells of which the best is
the middle where the thing goes nowhere."""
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
"""Where the pixel shows nothing level the nearest surface that is gets named, out of every such
pixel of the picture each way. It has to be level for so far round there, so that it is no ledge."""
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
    closed: np.ndarray
    """Where an open finger has no room, or nobody sees whether it has."""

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


@dataclass
class Found:
    ground: Ground
    places: list[Place]
    goes: bool
    """Whether the thing goes there with as much round it as was asked for. If not, the one place
    is where the least is missing."""


def survey(
    cameras: Mapping[str, Camera],
    name: str,
    column: int,
    row: int,
    high: float,
    half: float,
    own: np.ndarray | None,
) -> Ground | str:
    """The surface at a pixel of a camera, so far to each side, or why there is none. `high` is how
    much has to be free over it. `own` are the points the arm runs through, up to its tool
    point."""
    clouds = {one: _cloud(camera) for one, camera in cameras.items()}
    camera, cloud = cameras[name], clouds[name]
    point = cloud[row, column].astype(float)
    if (height := _level(camera, cloud, column, row)) is None:
        return f"the surface there is not level, {_beside(name, camera, cloud, point, own)}"
    if camera.pose[2, 3] <= height + FLAT_M:
        return "the surface there is as high as this camera, which does not see it from above"
    n = math.ceil(half / CELL_M)
    steps = CELL_M * np.arange(-n, n + 1)
    cells = np.full((len(steps), len(steps), 3), height)
    cells[..., 0], cells[..., 1] = point[0] + steps[:, None], point[1] + steps
    level, below, low, closed = (np.zeros(cells.shape[:2], dtype=bool) for _ in range(4))
    top = np.full(level.shape, -math.inf)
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
        i, j = (np.rint((over[:, a] - point[a]) / CELL_M).astype(int) + n for a in (0, 1))
        ok = (i >= 0) & (j >= 0) & (i < len(steps)) & (j < len(steps))
        ok[ok] = ~_is_own(over[ok], own)
        i, j, z = i[ok], j[ok], over[ok, 2]
        np.maximum.at(top, (i, j), z)
        some = z <= height + high
        low[i[some], j[some]] = True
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
    return Ground(height, point[:2], steps, kind, top, closed | (kind == UNSEEN))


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


def _beside(
    name: str, camera: Camera, cloud: np.ndarray, point: np.ndarray, own: np.ndarray | None
) -> str:
    """Where in the same picture the nearest surface is that is level, in words."""
    some = cloud[::LOOKS_PX, ::LOOKS_PX]
    off = np.linalg.norm(np.nan_to_num(some, nan=math.inf) - point, axis=-1)
    # what slopes is left out at once, by what is seen a centimetre further down the picture
    down = max(
        1, round(0.01 * float(camera.k[0, 0]) / float(np.nanmedian(camera.depth)) / LOOKS_PX)
    )
    with np.errstate(invalid="ignore"):
        slopes = np.abs(some - np.roll(some, down, axis=0))[..., 2] > LEVEL_M
    with np.errstate(invalid="ignore"):
        high = ~(some[..., 2] < camera.pose[2, 3] - FLAT_M)
    off[slopes | high | _is_own(some.reshape(-1, 3), own).reshape(off.shape)] = math.inf
    for k in np.argsort(off, axis=None):
        i, j = np.unravel_index(int(k), off.shape)
        if off[i, j] > REACH_M:
            break
        column, row = LOOKS_PX * int(j), LOOKS_PX * int(i)
        if (height := _level(camera, cloud, column, row)) is None:
            continue
        if (np.abs(_round(camera, cloud, column, row, PATCH_M) - height) < LEVEL_M).mean() > 0.9:
            at = f"[{column}, {row}] of {name}"
            return f"but {100 * off[i, j]:.0f} cm from it one is, at {at}, z {height + 0.0:.3f}"
    return f"nor is any within {100 * REACH_M:.0f} cm of it in this picture"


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

    def __init__(self, ground: Ground, shape: Shape, yaws: Sequence[int]) -> None:
        self.ground, self.shape, self.yaws = ground, shape, yaws
        self.near = ground.far() <= REACH_M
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

    def things(self, more: float) -> np.ndarray:
        """For each turn the cells where the thing goes with so much round it."""
        if self.shape.width is None:
            radius = max(0.0, self.shape.length / 2 + more)
            one = self._goes(self.taken, self.ground.far() <= radius)
            return np.repeat(one[None], len(self.yaws), axis=0)
        out, sizes = [], (self.shape.length, self.shape.width)
        long, wide = (max(CELL_M / 2, size / 2 + more) for size in sizes)
        for yaw in self.yaws:
            along, across = self._turned(yaw)
            out.append(self._goes(self.taken, (np.abs(along) <= long) & (np.abs(across) <= wide)))
        return np.stack(out)

    def hands(self) -> np.ndarray:
        """And those where the open hand has room that closes across it."""
        out = []
        for yaw in self.yaws:
            along, across = self._turned(yaw)
            under = np.abs(across) <= OPEN_M / 2 + FINGER_M
            out.append(self._goes(self.closed, under & (np.abs(along) <= THICK_M / 2)))
        return np.stack(out)


def places(
    ground: Ground, shape: Shape, yaw: float | None, clear: float
) -> tuple[list[Place], float]:
    """Up to `MANY` places, those first where the open hand has room, and of these the nearest; the
    last is one without that if it is nearer. And how much is free round each: if that is less than
    was asked for there is one place, the best."""
    yaws = range(-90 + TURN_DEG, 91, TURN_DEG) if yaw is None else [round(yaw)]
    search, off = Search(ground, shape, yaws), ground.far()
    goes = search.things(clear)
    if not goes.any():
        # by how much it is too large, in cells: the best place is where that is least
        fits, not_ = -math.ceil(shape.length / 2 / CELL_M), math.ceil(clear / CELL_M)
        best = search.things(fits * CELL_M)
        while not_ - fits > 1:
            some = search.things(CELL_M * (middle := (fits + not_) // 2))
            fits, not_, best = (middle, not_, some) if some.any() else (fits, middle, best)
        return [_place(search, best, off, fits * CELL_M, None, tight=True)], fits * CELL_M
    if shape.across > OPEN_M:
        return _apart(search, goes, clear, None), clear
    out = _apart(search, goes & search.hands(), clear, True)
    others = _apart(search, goes, clear, False)
    if out:
        far = [float(np.hypot(*(one.middle - ground.point))) for one in (out[0], others[0])]
        others = others[:1] if far[1] < far[0] - NEARER_M else []
    return [*out[: MANY - len(others)], *others], clear


def _apart(search: Search, goes: np.ndarray, clear: float, hand: bool | None) -> list[Place]:
    """The nearest places, so far apart that things on all of them would not touch."""
    ground = search.ground
    out: list[Place] = []
    left = np.where(goes.any(axis=0), ground.far(), math.inf)
    while len(out) < MANY and np.isfinite(left).any():
        out.append(one := _place(search, goes, left, clear, hand))
        x, y = (ground.steps + ground.point[a] - one.middle[a] for a in (0, 1))
        left[np.hypot(x[:, None], y) < 2 * search.shape.half + clear] = math.inf
    return out


def _place(
    search: Search,
    goes: np.ndarray,
    far: np.ndarray,
    more: float,
    hand: bool | None,
    tight: bool = False,
) -> Place:
    """The nearest place, turned as in the middle of the turns that go there."""
    ground, all_ = search.ground, goes.any(axis=0)
    i, j = np.unravel_index(int(np.argmin(np.where(all_, far, math.inf))), far.shape)
    where = ground.point + ground.steps[[i, j]]
    if tight:  # the middle of those that go as well right beside it
        x, y = (ground.steps - ground.steps[k] for k in (i, j))
        a, b = np.nonzero(all_ & (np.hypot(x[:, None], y) <= TIGHT_M))
        where = ground.point + np.array([ground.steps[a].mean(), ground.steps[b].mean()])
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
        lane = (along > 0) & (np.abs(across) <= max(CELL_M, wide / 2 + min(more, 0.0)))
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
        out.append((first - CELL_M / 2 - reach / 2, kind, top))
    return out


def unseen(ground: Ground) -> tuple[float, np.ndarray]:
    """How much beside the surface that is seen no camera sees, m2, and the middle of the largest
    piece of it."""
    hidden = (ground.kind == UNSEEN) & ~np.isfinite(ground.top) & (ground.far() <= REACH_M)
    every = np.ones(hidden.shape, dtype=bool)
    label, free = measure._patches(hidden, every, every), ground.kind == FREE
    beside = np.zeros(hidden.shape, dtype=bool)
    beside[1:] |= free[:-1]
    beside[:-1] |= free[1:]
    beside[:, 1:] |= free[:, :-1]
    beside[:, :-1] |= free[:, 1:]
    many = np.bincount(label[hidden & beside], minlength=1)
    size = np.bincount(label[hidden], minlength=len(many))[: len(many)] * (many > 0)
    if not size.any():
        return 0.0, ground.point
    i, j = np.nonzero(label == int(np.argmax(size)))
    middle = ground.point + np.array([ground.steps[i].mean(), ground.steps[j].mean()])
    return float(size.sum()) * CELL_M**2, middle


# ── the verb ─────────────────────────────────────────────────────────────────────────────────


class Params(v._Params):
    camera: str
    u: float
    v: float
    length_cm: float = Field(gt=0, le=60)
    width_cm: float | None = Field(None, gt=0, le=60)
    height_cm: float = Field(15.0, gt=0, le=60)
    yaw: float | None = Field(None, ge=-360, le=360)
    clear_cm: float = Field(1.0, ge=0, le=10)


CARD = (
    "Where a thing of length_cm by width_cm (left out: round) can be put down on the level surface "
    "under one pixel of the last look, inside walls too: up to three places near it, first those "
    "with room for the open hand, how far each is free on all sides, or what is missing. Takes no "
    "time. x, y: its middle. yaw: its length and the hand that closes across it, any unless given. "
    "height_cm (15): what hangs lower is in the way. clear_cm (1): free all round."
)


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
    own = None
    if seen.state.readable:
        tip = point_ahead(as_pose(seen.state.tool), pad_forward(seen.state.gripper))
        own = np.vstack((link_points(seen.state.q), tip))
    found = await asyncio.to_thread(find, cameras, camera.name, column, row, p, own)
    if isinstance(found, Found):
        its = found.places, found.ground.height, p.yaw is not None, float(seen.state.t)
        for one, number in zip(found.places, placed.keep(v._memory(ctx), *its), strict=True):
            one.number = number
    state = await transport.get_state()
    said = [f"{here}: {words(p, found)}", f"{v._capital(v._left(state))}."]
    if (age := state.t - seen.state.t) > v._step_s(ctx) / 2:
        said.insert(0, f"The picture is {age:.1f} s old: what moved since is no longer there.")
    return VerbResult(ok=not isinstance(found, str) and found.goes, summary="\n".join(said))


def find(
    cameras: Mapping[str, Camera],
    name: str,
    column: int,
    row: int,
    p: Params,
    own: np.ndarray | None = None,
) -> Found | str:
    """What a call asks for, or why there is no surface to ask of."""
    shape = Shape(p.length_cm / 100, None if p.width_cm is None else p.width_cm / 100)
    clear = p.clear_cm / 100
    beside = max(shape.half + clear * math.sqrt(2), OPEN_M / 2 + FINGER_M + THICK_M)
    half = REACH_M + beside + CELL_M
    ground = survey(cameras, name, column, row, p.height_cm / 100 + clear, half, own)
    if isinstance(ground, str):
        return ground
    some, free = places(ground, shape, p.yaw, clear)
    return Found(ground, some, free >= clear)


def words(p: Params, found: Found | str) -> str:
    """Places in a few lines: metres for places, centimetres for what is free, degrees for turns."""
    if isinstance(found, str):
        return f"{found}."
    size = f"{p.length_cm:g} cm round"
    if p.width_cm is not None:
        size = f"{p.length_cm:g} by {p.width_cm:g} cm"
    lines = [f"level at z {round(found.ground.height, 3) + 0.0:.3f}. "]
    if found.goes:
        lines[0] += (
            f"Free for {size} with {p.clear_cm:g} cm round it, best first. Ahead is along yaw."
        )
    else:
        lines[0] += (
            f"Nowhere within {100 * REACH_M:.0f} cm of it is there room for {size} with "
            f"{p.clear_cm:g} cm round it. The best place, ahead being along yaw:"
        )
    for one in found.places:
        x, y = (f"{round(float(a), 3) + 0.0:.3f}" for a in one.middle)
        turn = f"yaw {one.yaw}"
        if found.goes and p.yaw is None and one.turns is None:
            turn += " or any other"
        elif found.goes and one.turns is not None and one.turns[0] != one.turns[1]:
            turn += f" ({one.turns[0]} to {one.turns[1]} go)"
        beyond = [
            f"{side} {_reach(*room)}"
            for side, room in zip(("ahead", "behind", "left", "right"), one.rooms, strict=True)
        ]
        line = f"x {x}, y {y}, {turn}. Free beyond it: {', '.join(beyond)}."
        if one.hand is False:
            line += " No room for the open hand across it."
        lines.append(f"Place {one.number}: {line}")
    much, middle = unseen(found.ground)
    if much >= p.length_cm * (p.width_cm or p.length_cm) / 10000:  # it could go there
        lines.append(
            f"No camera sees {10000 * much:.0f} cm2 beside that, most of it round "
            f"({float(middle[0]):.3f}, {float(middle[1]):.3f})."
        )
    return "\n".join(lines)


def _reach(free: float, kind: int, top: float) -> str:
    if kind == FREE:
        return f"{100 * free:.0f} cm and more"
    ends = {
        HIGH: f"something up to z {round(top, 3) + 0.0:.3f}",
        EDGE: "the edge",
        UNSEEN: "what nobody sees",
        APART: "another surface",
    }[kind]
    if free < 0:
        return f"{-100 * free:.1f} cm too little, to {ends}"
    return f"{100 * free:.1f} cm to {ends}"
