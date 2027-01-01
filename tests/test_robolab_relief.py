"""Narrow grooves between many small pieces are filled, so that `measure` takes a board with keys or
slats for one thing: on boards whose pieces are drawn box by box, as two cameras see them."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import measure, relief
from tests.test_robolab_measure import Box, scene, under
from tests.test_robolab_verbs import _loops_closed, pixel

__all__ = ["_loops_closed"]

NEAR = ((0.45, -0.1, 0.42), (0.5, 0.02, 0.0)), ((0.48, -0.06, 0.3), (0.5, 0.0, 0.02))
"""Two cameras so near that they see every groove."""
LONG, WIDE, THICK = 0.18, 0.09, 0.012
"""A board without what stands on it."""


def ways(yaw: float, lean: float) -> np.ndarray:
    """Along a board, across it and square to it, as rows."""
    a, b = math.radians(yaw), math.radians(lean)
    along = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)])
    across = np.array([-math.sin(a), math.cos(a), 0.0])
    return np.stack((along, across, np.cross(along, across)))


def board(
    long: float, wide: float, gap: float, *, high: float = 0.004, yaw: float = 20.0, lean: float = 0
) -> tuple[list[Box], np.ndarray]:
    """A board on a table, covered with pieces of that size and so far apart, and where the middle
    of each of their upper faces is."""
    axes, size = ways(yaw, lean), (LONG, WIDE, THICK)
    foot = np.array([0.5, 0.0, LONG / 2 * math.sin(math.radians(lean))])
    middle = foot + THICK / 2 * axes[2]
    n, k = (int((room - 0.012 + gap) / (one + gap)) for room, one in ((LONG, long), (WIDE, wide)))
    s, t = np.meshgrid(np.arange(n) - (n - 1) / 2, np.arange(k) - (k - 1) / 2)
    at = np.outer(s.ravel() * (long + gap), axes[0]) + np.outer(t.ravel() * (wide + gap), axes[1])
    at = at + middle + THICK / 2 * axes[2]
    pieces = [(tuple(one + high / 2 * axes[2]), (long, wide, high), yaw, lean) for one in at]
    return [(tuple(middle), size, yaw, lean), *pieces], at + high * axes[2]


def sizes(thing: measure.Thing) -> tuple[float, float]:
    return max(thing.length, thing.width), min(thing.length, thing.width)


@pytest.mark.parametrize("lean", [0.0, 30.0])
@pytest.mark.parametrize("piece", [(0.016, 0.016, 0.003), (0.018, 0.076, 0.004)])
def test_a_board_with_keys_or_slats_is_one_thing_wherever_it_is_pointed_at(
    piece: tuple[float, float, float], lean: float
) -> None:
    things, tops = board(*piece, lean=lean)
    cameras = scene(*things, eyes=NEAR)
    for which in (0, len(tops) // 2 + 1, len(tops) - 2):
        thing = under(cameras, tops[which])
        long, wide = sizes(thing)
        # the margin round the pieces may be left out
        assert LONG * math.cos(math.radians(lean)) - 0.03 < long < LONG + 0.02
        assert WIDE - 0.03 < wide < WIDE + 0.03
        assert thing.stands == pytest.approx(0.0, abs=0.001)  # and not on the bottom of a groove


def test_without_that_each_key_was_a_thing_by_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    things, tops = board(0.016, 0.016, 0.003)
    monkeypatch.setattr(measure, "_relief", lambda *its: None)
    assert sizes(under(scene(*things, eyes=NEAR[:1]), tops[3]))[0] < 0.03


def blocks(many: int, size: tuple[float, float, float], gap: float) -> tuple[list[Box], Any]:
    """Boxes side by side on a table, and where the middle of each upper face is."""
    across = ways(20.0, 0.0)[1]
    at = [(k - (many - 1) / 2) * (size[1] + gap) * across + [0.5, 0.0, 0.0] for k in range(many)]
    foot = np.array([0.0, 0.0, size[2]])
    return [(tuple(one + foot / 2), size, 20.0) for one in at], [one + foot for one in at]


@pytest.mark.parametrize("gap", [0.003, 0.005])
@pytest.mark.parametrize("many, size", [(2, (0.04, 0.04, 0.04)), (4, (0.14, 0.012, 0.012))])
def test_what_stands_side_by_side_on_a_table_stays_as_many_things_as_it_is(
    many: int, size: tuple[float, float, float], gap: float
) -> None:
    things, tops = blocks(many, size, gap)
    cameras = scene(*things, eyes=NEAR)
    for top in tops:
        assert sizes(under(cameras, top)) == pytest.approx(size[:2], abs=0.006)
        column, row = pixel(cameras["eye0"], top)
        deep = float(cameras["eye0"].depth[row, column])
        assert measure._relief(cameras["eye0"], column, row, deep) is None


def test_a_picture_is_filled_in_the_grooves_of_that_surface_alone() -> None:
    """Something else beside it keeps its own."""
    things, tops = board(0.016, 0.016, 0.003)
    other, _ = blocks(2, (0.05, 0.05, 0.05), 0.004)
    camera = scene(*things, eyes=NEAR[:1])["eye0"]
    column, row = pixel(camera, tops[10])
    found = measure._relief(camera, column, row, float(camera.depth[row, column]))
    assert found is not None and abs(found.normal[2]) > 0.999
    assert found.at[2] == pytest.approx(THICK + 0.004, abs=0.001)
    assert found.deep == pytest.approx(0.004, abs=0.0005)
    assert found.bottoms(THICK) and not found.bottoms(0.0) and not found.bottoms(0.03)
    full, was = found.filled(camera), camera.depth
    groove = (tops[10] + tops[11]) / 2
    column, row = pixel(camera, groove)
    flat = float((groove - camera.pose[:3, 3]) @ camera.pose[:3, 2])
    assert full.depth[row, column] == pytest.approx(flat, abs=0.001)
    assert full.depth[row, column] < was[row, column] - 0.002
    assert not (full.depth > was).any() and (full.depth != was).mean() < 0.1
    apart = [(tuple(np.add(at, (0.0, 0.16, 0.0))), *its) for at, *its in other]
    camera = scene(*apart, eyes=NEAR[:1])["eye0"]
    column, row = pixel(camera, np.array([0.5, 0.16, 0.05]))
    assert found.filled(camera).depth[row, column] == camera.depth[row, column]


def test_a_picture_from_behind_a_surface_or_far_beside_it_stays_as_it_is() -> None:
    camera = scene(eyes=NEAR[:1])["eye0"]
    found = relief.Relief(np.array([0.5, 0.0, 0.016]), np.array([0.0, 0.0, 1.0]), 0.004)
    turned = camera.pose.copy()
    turned[:3, 1:3] *= -1.0  # it looks up
    away: Camera = replace(camera, pose=turned)
    assert found.filled(away) is away
    aside = camera.pose.copy()
    aside[:3, 3] += [5.0, 0.0, 0.0]
    assert np.array_equal(found.filled(replace(camera, pose=aside)).depth, camera.depth)
