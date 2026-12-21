"""Gate 0's program: its reckoning on made-up pictures and paths, and all of it on the fake world.

What it measures on the real simulator decides which numbers of this package stand, so a mistake in
it would be believed. Each piece is held here to an answer worked out another way, and the program
is flown once over `robolab:mock`, whose lag and geometry are known.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from roboglot_robolab import gate0
from roboglot_robolab.farend import geometry as geo
from roboglot_robolab.farend.wirecodec import Camera

STEP = 1 / 15


def _looking_down(table: float, box: tuple[float, float, float] | None = None) -> Camera:
    """A camera 0.8 m above the middle of a flat table, with one 10 cm box on it whose top is
    `box[2]` above the table."""
    k = np.array([[300.0, 0, 200.0], [0, 300.0, 150.0], [0, 0, 1]])
    down = geo.camera_from_opengl(np.array([0.5, 0.0, table + 0.8]), np.array([1.0, 0, 0, 0]))
    v, u = np.mgrid[0:300, 0:400]
    x = 0.5 + (u - 200 + 0.5) / 300 * 0.8
    y = -(v - 150 + 0.5) / 300 * 0.8
    depth = np.full((300, 400), 0.8, dtype=np.float32)
    if box is not None:
        high = 0.8 - box[2]
        bx = 0.5 + (u - 200 + 0.5) / 300 * high
        by = -(v - 150 + 0.5) / 300 * high
        top = (np.abs(bx - box[0]) < 0.05) & (np.abs(by - box[1]) < 0.05)
        depth[top] = high
    assert x.shape == y.shape == depth.shape
    return Camera("over", np.zeros((300, 400, 3), np.uint8), depth, k, down)


def test_a_depth_picture_is_the_points_it_shows() -> None:
    points = gate0.cloud(_looking_down(0.03, (0.55, 0.1, 0.06)), every=2)
    tops = points[np.abs(points[:, 2] - 0.09) < 1e-6]
    rest = points[np.abs(points[:, 2] - 0.03) < 1e-6]
    assert len(tops) + len(rest) == len(points) and len(tops) > 100
    np.testing.assert_allclose(tops[:, :2].mean(axis=0), [0.55, 0.1], atol=0.003)


def test_the_table_is_the_height_most_points_share_whatever_stands_on_it() -> None:
    points = gate0.cloud(_looking_down(-0.012, (0.5, 0.0, 0.2)))
    assert gate0.table_height(points) == pytest.approx(-0.012, abs=1e-4)
    with pytest.raises(RuntimeError, match="in front of the arm"):
        gate0.table_height(points + np.array([5, 0, 0]))


def test_the_spot_to_touch_is_bare_and_the_clearest_there_is() -> None:
    points = gate0.cloud(_looking_down(0.0, (0.45, -0.05, 0.05)))
    spot = gate0.flat_spot(points, 0.0)
    assert spot is not None and spot[2] == pytest.approx(0, abs=1e-6)
    assert math.hypot(spot[0] - 0.45, spot[1] + 0.05) > 0.05 * math.sqrt(2) + 0.06
    rough = points.copy()
    rough[:, 2] += np.where(np.arange(len(rough)) % 2, 0.01, 0.0)
    assert gate0.flat_spot(rough, 0.0) is None


@pytest.mark.parametrize("behind", [0.0, 0.1, 0.2, 0.35])
def test_the_lag_is_how_far_the_arm_runs_behind(behind: float) -> None:
    at = np.arange(40) * STEP
    path = np.stack((0.3 * at, 0.1 * np.sin(3 * at), 0.2 - 0.05 * at), axis=1)
    late = np.maximum(at - behind, 0)
    seen = np.stack((0.3 * late, 0.1 * np.sin(3 * late), 0.2 - 0.05 * late), axis=1)
    assert gate0.lag(path, seen, STEP) == pytest.approx(behind, abs=0.012)
    assert math.isnan(gate0.lag(path[:5], seen[:5], STEP))


def test_settled_is_from_the_last_reading_that_was_not() -> None:
    errors = np.array([9, 6, 3, 6, 4, 2, 1]) / 1000
    assert gate0.settled_after(errors, 0.005, STEP) == pytest.approx(4 * STEP)
    assert gate0.settled_after(errors, 0.010, STEP) == 0
    assert math.isnan(gate0.settled_after(errors[:4], 0.005, STEP))


def test_a_report_says_which_numbers_to_look_at() -> None:
    report = gate0.Report()
    report.add("lag", 0.21, "s", "about 0.2", None)
    report.add("arrival", 12.0, "mm", "under 5", False, "it sags")
    lines = report.lines()
    assert lines[1].split() == ["lag", "0.21", "s", "about", "0.2"]
    assert lines[2].endswith("LOOK") and lines[3].strip() == "arrival: it sags"
