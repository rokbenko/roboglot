"""Where the wall of something hollow ends in the air, by a picture whose every pixel is known."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.movements import opening

PITCH_M, HIGH_M, END = 0.001, 0.1, 30
"""How far one pixel is from the next, how high the wall is, and at which column it ends."""


def seen(heights: np.ndarray) -> Any:
    """A part of a picture from straight above, 40 pixels wide, by how high it is at each column."""
    n = len(heights)
    x, y = np.meshgrid(np.arange(n) * PITCH_M, np.arange(n) * PITCH_M)
    at = np.stack((x, y, np.broadcast_to(heights, (n, n))), axis=-1)
    pose = np.eye(4)
    pose[:3, 3] = 0.02, 0.02, 0.6
    joined = np.abs(np.diff(heights, append=heights[-1])) < 0.01
    return SimpleNamespace(
        at=at,
        on=np.broadcast_to(joined, (n, n)),
        below=np.ones((n, n), dtype=bool),
        far=np.linalg.norm(at - pose[:3, 3], axis=-1),
        pitch=PITCH_M,
        camera=SimpleNamespace(pose=pose),
    )


def edge(heights: np.ndarray, lip: float, its: int = 40) -> np.ndarray:
    """Where it ends, if so many columns of it count as the thing."""
    part = seen(heights)
    mask = (part.at[..., 2] > 0.01) & (np.arange(len(heights)) < its)
    return opening._edge(part, mask, 0.05, lip)


def wall(lip: int) -> np.ndarray:
    """A level wall that ends over the ground, so many pixels of a lip at its end: that falls away
    at 70 degrees."""
    heights = np.zeros(40)
    heights[:END] = HIGH_M
    falls = np.arange(1, lip + 1) * PITCH_M * math.tan(math.radians(70))
    heights[END - lip : END] -= falls
    return heights


@pytest.mark.parametrize(("lip", "plain"), [(0, True), (2, False)])
def test_a_rim_whose_lip_falls_away_ends_in_the_air_all_the_same(lip: int, plain: bool) -> None:
    assert bool(len(edge(wall(lip), 0.0))) == plain
    points = edge(wall(lip), opening.LIP_M)
    assert len(points) >= 30 and points[:, 0] == pytest.approx((END - 1) * PITCH_M)


def test_a_rim_beyond_the_fold_where_the_wall_ends_by_the_looks_is_its_edge() -> None:
    """It stands up from the wall by 5 mm, and the looks take it for something else beside that."""
    heights = wall(0)
    heights[END - 5 : END] += 0.005
    assert not len(edge(heights, 0.0, its=END - 5))
    points = edge(heights, opening.LIP_M, its=END - 5)
    assert len(points) >= 30 and points[:, 0] == pytest.approx((END - 1) * PITCH_M)


@pytest.mark.parametrize("radius", [0.025, 0.04])
def test_the_outline_of_a_round_is_no_edge_with_a_lip_reckoned_in(radius: float) -> None:
    off = np.arange(40) * PITCH_M + radius - (END - 0.5) * PITCH_M
    heights = np.where(off < radius, np.sqrt(np.maximum(radius**2 - off**2, 0.0)) + 0.06, 0.0)
    assert not len(edge(heights, opening.LIP_M))
