"""A surface of many small pieces side by side is one, as the keys on a board are or a tray's slats.

A picture is cut into patches where the depth has a step or a crease, and from close by every groove
between two such pieces is one. So `measure` took a single key for the thing, or a block of them,
and named grips on that. Here the grooves are found round the pixel that is pointed at, and filled
in every picture up to what is beside them, before any of these is cut.

Two blocks side by side stay two, since they are neither narrow nor many. So do pens that lie side
by side on a table, where that shows in the gaps between them: it goes on all round them."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from roboglot_robolab.farend.wirecodec import Camera

GROOVE_M, DIPS_M = 0.005, 0.0007
"""How wide a groove is at the most, and from how far under what is beside it on a pixel is in
one."""
ROUND_IT_M, SOME = 0.03, 0.05
"""So much of what is no farther than the first to either side is in grooves, or there is no need
to look any further: between keys it is a fifth and more."""
NARROW_M, MANY, FEW, LEAST = 0.025, 6, 3, 3
"""How wide a piece is at the most. And how many there are at the least, or at the least where the
bottom of the grooves shows that one thing has them all, each of so many pixels."""
EVEN_M, SHARE, SLAB_M = 0.004, 0.8, 0.008
"""So much of their faces is no farther than the first off one plane. And what is filled is no
farther off that than the last: a near picture tells it for a part of the thing, and some go on for
20 cm from there."""
DEEP_M, AS_DEEP, SHOWS = 0.01, 0.0007, 0.3
"""A groove is no deeper than the first. Its bottom shows where so large a share of what is seen in
the grooves is as deep as the rest of that, within the second."""
ROUND_M, GOES_ON = (0.025, 0.05), 0.3
"""Where so large a share of what shows round the pieces, from so far to so far beside them, is as
low as that bottom, they stand on it, each by itself."""
FAR_M = 0.45
"""As far from there grooves are filled."""
SPARE_M = 0.0015
"""A level surface that is no farther than this under the bottom of the grooves is that bottom."""


@dataclass(frozen=True)
class Relief:
    """The plane in which the upper faces of such pieces lie."""

    at: np.ndarray
    """Their middle."""
    normal: np.ndarray
    """Square to it, to either side."""
    deep: float
    """How deep the grooves between them go, by what is seen of these."""

    def filled(self, camera: Camera) -> Camera:
        """A picture with the grooves of this surface filled up to what is beside them."""
        k, axes, eye = camera.k, camera.pose[:3, :3], camera.pose[:3, 3]
        x, y, deep = (self.at - eye) @ axes
        if deep < FAR_M / 10:
            return camera
        focal = float(k[0, 0])
        half, depth = FAR_M * focal / deep, np.array(camera.depth)
        rows, columns = (
            slice(max(0, int(middle - half)), max(0, int(middle + half)))
            for middle in (k[1, 2] + y / deep * k[1, 1], k[0, 2] + x / deep * focal)
        )
        part = depth[rows, columns]  # a view: what is filled here is in the picture
        if min(part.shape) < 2:
            return camera
        _, up, groove = _grooves(part, int(GROOVE_M * focal / deep) + 2)
        r, c = np.nonzero(groove)
        far = 1.0 / up[r, c]
        rays = np.stack(
            (
                (c + columns.start - k[0, 2] + 0.5) / focal,
                (r + rows.start - k[1, 2] + 0.5) / k[1, 1],
                np.ones(len(r)),
            )
        )
        off = (axes @ (rays * far)).T + eye - self.at
        on = np.abs(off @ self.normal) < SLAB_M
        part[r[on], c[on]] = far[on]
        return replace(camera, depth=depth)

    def bottoms(self, height: float) -> bool:
        """Whether a level surface at that height is the bottom of these grooves, or the face of
        some lower piece: then nothing stands on that."""
        return 0.0 < float(self.at[2]) - height < self.deep + SPARE_M


def _grooves(depth: np.ndarray, wide: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One over the depth of each pixel, 0 where nothing is seen. The same with all filled up that
    is narrower than so many pixels and farther off than both of its sides. And which pixels those
    are."""
    seen = np.isfinite(depth) & (depth > 0)
    near = np.where(seen, 1.0 / np.where(seen, depth, 1.0), 0.0)  # linear over a plane
    up = near
    for axis in (0, 1):
        up = _run(up, wide, axis, np.maximum)
    for axis in (0, 1):
        up = np.flip(_run(np.flip(up, axis), wide, axis, np.minimum), axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return near, up, (up > 0) & (1.0 / near - 1.0 / up > DIPS_M)


def _run(near: np.ndarray, wide: int, axis: int, most: Any) -> np.ndarray:
    """The most, or the least, of each pixel and those after it along an axis, so many in all."""
    some = np.moveaxis(near, axis, 0)
    out = some.copy()
    for step in range(1, min(wide, len(some))):
        out[:-step] = most(out[:-step], some[step:])
    return np.moveaxis(out, 0, axis)


def at(part: Any, pixel: tuple[int, int]) -> Relief | None:
    """The surface with relief that a pixel of a near picture is on (`measure.Part`), or None where
    it is on none."""
    from roboglot_robolab.movements.measure import _patches  # which asks this

    if part.empty:
        return None
    _, up, groove = _grooves(part.far, int(GROOVE_M / part.pitch) + 2)
    row, column = pixel
    far = math.ceil(ROUND_IT_M / part.pitch)
    beside = groove[max(0, row - far) : row + far, max(0, column - far) : column + far]
    if beside.mean() < SOME:
        return None
    pieces = part.seen & ~groove & ~part.creases(GROOVE_M)
    pieces = _patches(pieces, part.on, part.below)
    count, sizes = _sizes(pieces, part.at)
    narrow = (count >= LEAST) & (sizes[:, 1] < NARROW_M)
    if narrow.sum() < FEW:
        return None
    is_piece = (pieces >= 0) & np.append(narrow, False)[pieces]
    groove &= part.seen
    flush = part.goes_on(up, is_piece | groove)
    here = _patches(is_piece | groove, *flush)
    tops = is_piece & (here == here[pixel])
    if here[pixel] < 0 or not tops.any():
        return None
    its = part.at[tops].astype(float)
    flat = np.ones(len(its), dtype=bool)
    for _ in range(3):
        middle = its[flat].mean(axis=0)
        axes = np.linalg.eigh((its[flat] - middle).T @ (its[flat] - middle))[1]
        flat = np.abs((its - middle) @ axes[:, 0]) < EVEN_M
        if flat.mean() < SHARE:
            return None
    many, off = len(np.unique(pieces[tops][flat])), (part.at - middle) @ axes
    beside = np.full(part.seen.shape, -np.inf)  # how far off all of them, along the plane
    for k in (1, 2):
        ends = (its[flat] - middle) @ axes[:, k]
        beside = np.fmax(beside, np.fmax(ends.min() - off[..., k], off[..., k] - ends.max()))
    dips = np.abs(off[groove & (here == here[pixel]) & (beside < 0), 0])
    if not len(dips):
        return None
    deep = float(np.percentile(dips, 85))
    shows = float((np.abs(dips - deep) < AS_DEEP).mean()) > SHOWS
    if deep > DEEP_M or many < (FEW if shows else MANY):
        return None
    round_it = part.seen & (beside > ROUND_M[0]) & (beside < ROUND_M[1])
    as_low = np.abs(np.abs(off[round_it, 0]) - deep) < EVEN_M / 2
    if round_it.any() and as_low.mean() > GOES_ON:
        return None
    return Relief(middle, axes[:, 0], deep)


def _sizes(label: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How many pixels each patch has, and how thick, wide and long it is, as evenly spread points
    would be."""
    ours = label >= 0
    number, points = label[ours], at[ours].astype(float)
    most = int(label.max(initial=-1)) + 1
    count = np.bincount(number, minlength=most)
    each = np.maximum(count, 1)
    middle = np.stack([np.bincount(number, points[:, i], most) for i in range(3)], axis=1)
    off = points - (middle / each[:, None])[number]
    spread = np.empty((most, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            its = np.bincount(number, off[:, i] * off[:, j], most) / each
            spread[:, i, j] = spread[:, j, i] = its
    return count, np.sqrt(12.0 * np.clip(np.linalg.eigvalsh(spread), 0.0, None))
