"""The poses, segments and pixels both sides of the wire reckon with, held to what they mean.

`farend/geometry.py` runs in the simulator's Python too, so these tests run there as well: with
numpy alone and the `roboglot_robolab` folder on the path (the first lines below).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

try:
    from roboglot_robolab.farend import geometry as geo
    from roboglot_robolab.farend.wirecodec import Camera
except ModuleNotFoundError:  # a simulator's Python, which has `farend` and no Roboglot
    from farend import geometry as geo  # type: ignore[no-redef]
    from farend.wirecodec import Camera  # type: ignore[assignment]

RNG = np.random.default_rng(7)


def _rotations(count: int = 50) -> list[np.ndarray]:
    return [geo.unit(q) for q in RNG.normal(size=(count, 4))]


def test_a_quaternion_and_its_matrix_are_the_same_rotation() -> None:
    """Round trips over random rotations, and the half turns where every formula that divides by
    one component breaks."""
    halves = [np.array(q, dtype=float) for q in ([0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1])]
    for q in [*_rotations(), *halves, geo.DOWN]:
        r = geo.matrix(q)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1)
        assert geo.angle_between(geo.from_matrix(r), q) == pytest.approx(0, abs=1e-7)


def test_a_product_is_the_product_of_the_matrices_and_a_conjugate_the_inverse() -> None:
    for a, b in zip(_rotations(), _rotations(), strict=True):
        np.testing.assert_allclose(
            geo.matrix(geo.multiply(a, b)), geo.matrix(a) @ geo.matrix(b), atol=1e-12
        )
        np.testing.assert_allclose(geo.matrix(geo.conjugate(a)), geo.matrix(a).T, atol=1e-12)


def test_a_turn_turns_the_right_way_about_its_axis() -> None:
    """A quarter turn about z takes x to y, in a right-handed frame."""
    np.testing.assert_allclose(
        geo.matrix(geo.turned([0, 0, 2], math.pi / 2)) @ [1, 0, 0], [0, 1, 0], atol=1e-12
    )
    assert geo.angle_between(geo.turned([1, 0, 0], 0.3), geo.turned([1, 0, 0], 1.0)) == (
        pytest.approx(0.7)
    )


def test_no_rotation_is_refused_rather_than_guessed() -> None:
    for q in ([0, 0, 0, 0], [math.nan, 0, 0, 1], [math.inf, 0, 0, 1]):
        with pytest.raises(ValueError):
            geo.unit(q)
    for pose in ([0, 0, 0, 1, 0, 0], [math.nan, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]):
        with pytest.raises(ValueError):
            geo.as_pose(pose)


def test_slerp_goes_the_short_way_at_an_even_pace() -> None:
    for a, b in zip(_rotations(), _rotations(), strict=True):
        whole = geo.angle_between(a, b)
        for share in (0.0, 0.25, 0.5, 1.0):
            at = geo.slerp(a, -b, share)  # -b is the same rotation as b
            assert geo.angle_between(a, at) == pytest.approx(share * whole, abs=1e-6)


def test_a_segment_ends_where_it_was_sent_in_equal_strides() -> None:
    start = np.array([0.3, 0.0, 0.5, *geo.DOWN])
    turned = geo.multiply(geo.turned([0, 0, 1], math.radians(40)), geo.DOWN)
    end = np.array([0.5, -0.2, 0.3, *turned])
    rows = geo.segment(start, end, 8)
    assert rows.shape == (8, 7)
    np.testing.assert_allclose(rows[-1, :3], end[:3])
    assert geo.angle_between(rows[-1, 3:], end[3:]) == pytest.approx(0, abs=1e-7)
    path = np.vstack((geo.as_pose(start), rows))
    np.testing.assert_allclose(
        np.diff(path[:, :3], axis=0), np.tile((end - start)[:3] / 8, (8, 1)), atol=1e-12
    )
    turns = [geo.angle_between(a[3:], b[3:]) for a, b in itertools.pairwise(path)]
    np.testing.assert_allclose(turns, math.radians(5), atol=1e-7)
    np.testing.assert_allclose(geo.segment(start, start, 3), np.tile(geo.as_pose(start), (3, 1)))
    with pytest.raises(ValueError):
        geo.segment(start, end, 0)


def test_a_pose_and_its_matrix_are_the_same_pose() -> None:
    for q in _rotations(10):
        pose = np.array([0.4, -0.1, 0.2, *q])
        np.testing.assert_allclose(geo.pose_from_matrix(geo.pose_matrix(pose)), pose, atol=1e-12)


def test_the_down_quaternion_points_the_fingers_at_the_table_and_parts_the_pads_along_y() -> None:
    r = geo.matrix(geo.DOWN)
    np.testing.assert_allclose(r[:, 0], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(r[:, 1], [0, 1, 0], atol=1e-12)


def test_the_pads_table_is_read_between_its_rows_and_held_at_its_ends() -> None:
    assert geo.pad_forward(0) == pytest.approx(0.13010) and geo.pad_gap(0) == pytest.approx(0.085)
    assert geo.pad_forward(1) == pytest.approx(0.14366) and geo.pad_gap(1) == pytest.approx(0.0018)
    assert geo.pad_gap(-0.1) == geo.pad_gap(0) and geo.pad_gap(1.2) == geo.pad_gap(1)
    gaps = [geo.pad_gap(c) for c in np.linspace(0, 1, 21)]
    assert gaps == sorted(gaps, reverse=True)
    reaches = [geo.pad_forward(c) for c in np.linspace(0, 1, 21)]
    assert reaches == sorted(reaches)


def test_the_base_that_puts_the_pads_on_a_point_puts_them_there() -> None:
    for q in _rotations(20):
        point = np.array([0.5, 0.1, 0.05])
        base = geo.base_for_point(point, q, 0.14)
        np.testing.assert_allclose(geo.point_ahead(base, 0.14), point, atol=1e-12)
    above = geo.base_for_point(np.array([0.5, 0.1, 0.05]), geo.DOWN, 0.14)
    np.testing.assert_allclose(above[:3], [0.5, 0.1, 0.19], atol=1e-12)


def _camera(pose: np.ndarray) -> Camera:
    k = np.array([[500.0, 0, 640.0], [0, 500.0, 360.0], [0, 0, 1]])
    empty = np.zeros((720, 1280, 3), dtype=np.uint8)
    return Camera("c", empty, np.ones((720, 1280), np.float32), k, pose)


def test_a_pixel_and_its_depth_are_a_point_and_back() -> None:
    for q in _rotations(20):
        camera = _camera(geo.camera_from_opengl(np.array([0.1, 0.5, 0.7]), q))
        for u, v, depth in ((0, 0, 0.4), (639.5, 359.5, 1.0), (1279, 719, 2.5)):
            point = geo.point_at(camera, u, v, depth)
            np.testing.assert_allclose(geo.pixel_of(camera, point), (u, v, depth), atol=1e-6)


def test_the_middle_of_the_picture_is_straight_ahead_of_the_camera() -> None:
    """An OpenGL camera of no rotation looks along -z with y up. On the wire the same camera looks
    along its own +z with y down, and what it shows is where it was."""
    camera = _camera(geo.camera_from_opengl(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0, 0, 0])))
    np.testing.assert_allclose(geo.point_at(camera, 639.5, 359.5, 1.0), [0, 0, 0], atol=1e-12)
    right, down = geo.point_at(camera, 739.5, 359.5, 1.0), geo.point_at(camera, 639.5, 459.5, 1.0)
    np.testing.assert_allclose(right, [0.2, 0, 0], atol=1e-12)
    np.testing.assert_allclose(down, [0, -0.2, 0], atol=1e-12)


def test_a_point_behind_the_camera_is_in_no_picture() -> None:
    camera = _camera(geo.camera_from_opengl(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0, 0, 0])))
    u, v, depth = geo.pixel_of(camera, np.array([0.0, 0.0, 2.0]))
    assert math.isnan(u) and math.isnan(v) and depth < 0


def test_the_robolab_shoulder_camera_looks_down_at_the_table_in_front_of_the_arm() -> None:
    """RoboLab's left shoulder camera, from its calibration (`robolab/robots/droid.py` and the
    camera presets at 364f1b88): 0.57 m to the arm's left and 0.66 m up. If the OpenGL conversion
    were wrong in any axis, its middle ray would miss the table in front of the arm."""
    pose = geo.camera_from_opengl(
        np.array([0.05, 0.57, 0.66]), np.array([-0.393, -0.195, 0.399, 0.805])
    )
    camera = _camera(pose)
    origin, ahead = pose[:3, 3], pose[:3, 2]
    assert ahead[2] < 0, "it looks up"
    hit = origin + ahead * (origin[2] / -ahead[2])
    assert 0.2 < hit[0] < 0.9 and -0.4 < hit[1] < 0.4, hit
    # up in the picture is up in the room
    _, v_low, _ = geo.pixel_of(camera, hit)
    _, v_high, _ = geo.pixel_of(camera, hit + np.array([0, 0, 0.1]))
    assert v_high < v_low


def test_a_close_up_shows_the_pixels_it_says_it_shows() -> None:
    window = geo.Window("c", left=100, top=50, width=40, height=30, scale=4)
    assert window.source(0, 0) == pytest.approx((99.625, 49.625))
    assert window.source(4 * 40 - 1, 4 * 30 - 1) == pytest.approx((139.375, 79.375))
    # the middle of the block an original pixel became is that pixel
    assert window.source(4 * 7 + 1.5, 4 * 3 + 1.5) == pytest.approx((107, 53))
