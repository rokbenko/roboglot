"""Gate 0's program: its reckoning on made-up pictures and paths, and all of it on the fake world.

What it measures on the real simulator decides which numbers of this package stand, so a mistake in
it would be believed. Each piece is held here to an answer worked out another way, and the program
is flown once over `robolab:mock`, whose lag and geometry are known.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from roboglot_robolab import gate0
from roboglot_robolab.farend import geometry as geo
from roboglot_robolab.farend import kinematics, play
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.verbs import GRIP_STILL_STEPS

STEP = 1 / 15
START = np.asarray(kinematics.START_RAD)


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


def test_a_spot_to_touch_has_room_for_the_hand_beside_what_stands_high() -> None:
    """Walls about a bare floor: low ones leave room for the hand between them, and high ones none,
    though nothing but the floor is seen within 8 cm of its middle either way."""
    grid = np.arange(0.2, 0.8, 0.005)
    x, y = (each.ravel() for each in np.meshgrid(grid, grid - 0.5))
    out = np.maximum(np.abs(x - 0.5), np.abs(y))
    for high, room in ((0.05, True), (0.12, False)):
        points = np.stack((x, y, np.where(out > 0.08, high, 0.0)), axis=1)
        spot = gate0.flat_spot(points, 0.0)
        assert (spot is not None) is room
        assert spot is None or np.allclose(spot, [0.5, 0, 0], atol=1e-6)
        arm = np.array([[0.5, 0.0, 0.3]])  # the hand itself, in the picture above the spot
        assert (gate0.flat_spot(np.concatenate((points, arm)), 0.0) is not None) is room


@pytest.mark.parametrize("behind", [0.0, 0.1, 0.2, 0.35])
def test_the_lag_is_how_far_the_arm_runs_behind(behind: float) -> None:
    at = np.arange(40) * STEP
    path = np.stack((0.3 * at, 0.1 * np.sin(3 * at), 0.2 - 0.05 * at), axis=1)
    late = np.maximum(at - behind, 0)
    seen = np.stack((0.3 * late, 0.1 * np.sin(3 * late), 0.2 - 0.05 * late), axis=1)
    assert gate0.lag(path, seen, STEP) == pytest.approx(behind, abs=0.012)
    assert math.isnan(gate0.lag(path[:5], seen[:5], STEP))


@pytest.mark.parametrize(
    "trails, reads", [(0.15, 0.11), (kinematics.LAG_S, gate0.LAG_READS_S), (0.25, 0.19)]
)
def test_drives_that_trail_their_rows_read_as_less(trails: float, reads: float) -> None:
    path, seen, at = np.zeros((12, 3)), np.zeros((12, 3)), 0.0
    path[:, 0] = 0.3 * (np.arange(12) + 1) / 12
    for row, (to, _, _) in enumerate(path):
        at += (1 - math.exp(-STEP / trails)) * (to - at)
        seen[row, 0] = at
    assert gate0.lag(path, seen, STEP) == pytest.approx(reads, abs=0.01)


@pytest.mark.parametrize(
    "trails, good",
    [(0.15, False), (0.18, True), (kinematics.LAG_S, True), (0.22, True), (0.28, False)],
)
async def test_a_lag_that_the_tools_lead_does_not_fit_is_one_to_look_at(
    trails: float, good: bool
) -> None:
    """The tools send the joints ahead by a number that was read. With drives that trail by less
    the hand runs past its points, and by more it comes late, and nothing else here shows it: held
    for a second, every one of these arms stands where it was sent."""
    down = np.array([0.45, 0.0, 0.35, *geo.DOWN])
    hand = SimpleNamespace(told=down, at=down)

    async def commanded() -> np.ndarray:
        return hand.told

    async def go(target: np.ndarray, *, steps: int, **_: Any) -> np.ndarray:
        rows = np.zeros((steps, 17))
        for row, pose in zip(rows, geo.segment(hand.told, target, steps), strict=True):
            hand.at = hand.at + (1 - math.exp(-STEP / trails)) * (pose - hand.at)
            row[2:9] = hand.at
        hand.told = target
        return rows

    async def nothing_more() -> None:
        pass

    report = gate0.Report()
    arm: Any = SimpleNamespace(commanded=commanded, go=go, steps_for=lambda *_: 12, step_s=STEP)
    targets = [down + np.array([0, y, 0, 0, 0, 0, 0]) for y in (0.3, 0.0, -0.3)]
    await gate0._poses(arm, report, targets, nothing_more)
    checks = {check.name: check for check in report.checks}
    assert checks["lag on the way"].ok is good, checks["lag on the way"]
    assert checks["arrival after a second, worst"].ok


@pytest.mark.parametrize(
    "shut, wide, good",
    [(1.0, 0.0, (True, True)), (0.993, 0.04, (True, True)), (0.985, 0.1, (False, False))],
)
async def test_an_empty_hand_that_reads_as_a_full_one_is_one_to_look_at(
    shut: float, wide: float, good: tuple[bool, bool]
) -> None:
    """The tools go by the gap alone: at 2.5 mm or less nothing is between the pads, and under
    80 mm something keeps them from opening. A hand that stops at 3 mm on nothing would be told as
    a grip each time it missed, and a path would go on with it."""

    async def grip(*, opened: bool, steps: int) -> np.ndarray:
        rows = np.zeros((steps, 17))
        rows[:, 16] = wide if opened else shut
        return rows

    report = gate0.Report()
    arm: Any = SimpleNamespace(grip=grip, step_s=STEP)
    await gate0._gripper(arm, report)
    said = {check.name: check.ok for check in report.checks}
    found = said["the gripper closes on nothing, gap"], said["the gripper opens on nothing, gap"]
    assert found == good, report.lines()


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
    assert report.verdict()[-2:] == ["  arrival: 12 mm, and under 5 was expected", "LOOK"]
    report.add("touch", math.nan, "", "", False, "no bare piece of table is seen")
    assert report.verdict()[-2:] == ["  touch: no bare piece of table is seen", "LOOK"]
    report.checks = report.checks[:1]
    assert report.verdict() == ["", "GOOD"]


def test_ctrl_c_ends_it_with_a_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def stopped(*_: Any, **__: Any) -> gate0.Report:
        raise KeyboardInterrupt

    monkeypatch.setattr(gate0, "with_engine", stopped)
    out = tmp_path / "ten"
    assert gate0.main(["--engine", "any", "--task", "any", "--out", str(out)]) == 130
    said = capsys.readouterr()
    assert said.err == "gate0: stopped before its end, so it says nothing\n" and not said.out
    assert not out.exists()


async def _wrists_checks(mount: np.ndarray) -> dict[str, gate0.Check]:
    """What Gate 0 says of a camera on that mount, in a picture of RoboLab's proportions and with
    its focal length. A third camera stands beside the table, and does not go with the hand."""
    rng, table = np.random.default_rng(3), 0.0
    standing = _looking_down(table)
    hand = SimpleNamespace(at=np.array([0.5, 0.0, 0.4, *geo.DOWN]))
    f = play.FOCAL[play.WRIST] / play.APERTURE[0] * 320
    k = np.array([[f, 0, 160.0], [0, f, 90.0], [0, 0, 1]])
    rgb, depth = np.zeros((180, 320, 3), np.uint8), np.full((180, 320), 0.5, np.float32)

    async def look() -> Any:
        on = Camera("on", rgb, depth, k, geo.pose_matrix(hand.at) @ mount)
        return SimpleNamespace(
            state=SimpleNamespace(tool=hand.at),
            cameras={"left": standing, "right": standing, "on": on},
        )

    async def commanded() -> np.ndarray:
        return hand.at

    async def go(target: np.ndarray, **_: Any) -> None:
        hand.at = target + np.append(rng.normal(0, 1e-3, 3), np.zeros(4))

    report = gate0.Report()
    arm: Any = SimpleNamespace(commanded=commanded, go=go, steps_for=lambda *_: 1)
    await gate0._wrist(SimpleNamespace(look=look), arm, report, table)
    return {check.name: check for check in report.checks}


async def test_the_wrists_camera_is_the_last_of_however_many_there_are() -> None:
    checks = await _wrists_checks(play.WRIST_POSE)
    moves = checks["the wrist camera moves on its mount"]
    assert moves.ok and moves.measured < 1e-6


@pytest.mark.parametrize(
    "aside, on_the_spot, with_the_hand, reads",
    [
        (0.0, 0.0, 0.0, (0, 0, 0)),
        (0.03, 0.0, 0.0, (30, 0, 151)),
        (0.0, 10.0, 0.0, (0, 10, 70)),
        # about the line on which the pads are, so that they alone would not show it
        (0.0, 0.0, 10.0, (14, 10, 0)),
    ],
)
async def test_a_wrist_camera_whose_pose_is_not_its_own_is_found(
    aside: float, on_the_spot: float, with_the_hand: float, reads: tuple[float, ...]
) -> None:
    """The pose that is told stands 3 cm to the side of the camera, or is turned about the way the
    fingers point. It goes with the hand as the right one does, and the table is as flat there, so
    neither of the other two checks sees it."""

    def about_the_fingers(degrees: float) -> np.ndarray:
        return geo.matrix(geo.turned([1, 0, 0], math.radians(degrees)))

    mount = play.WRIST_POSE.copy()
    mount[:3, :3] = about_the_fingers(on_the_spot) @ mount[:3, :3]
    mount[:3] = about_the_fingers(with_the_hand) @ mount[:3]
    mount[1, 3] += aside
    checks = await _wrists_checks(mount)
    names = "wrist camera's place on the hand", "wrist camera's turn on the hand"
    for name, off in zip((*names, "pads in the wrist picture"), reads, strict=True):
        check = checks[f"the {name}, off RoboLab's"]
        assert check.ok is (off == 0) and check.measured == pytest.approx(off, abs=4), name
    assert checks["the wrist camera moves on its mount"].ok


def _standing(*things: tuple[float, float, float, float, float, float]) -> np.ndarray:
    """The points of a bare table at -1 cm and of the tops of boxes on it: x, y, the two sides, how
    far each is turned, in degrees, and its height."""
    x, y = (g.ravel() for g in np.meshgrid(np.arange(0.2, 0.9, 0.002), np.arange(-0.5, 0.5, 0.002)))
    z = np.full(len(x), -0.01)
    for at_x, at_y, long, wide, turn, high in things:
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        along, across = c * (x - at_x) + s * (y - at_y), -s * (x - at_x) + c * (y - at_y)
        z[(np.abs(along) < long / 2) & (np.abs(across) < wide / 2)] = -0.01 + high
    return np.stack((x, y, z), axis=1)


def _parts(thing: gate0.Thing) -> np.ndarray:
    """Which way the pads part around it, in the robot's frame."""
    return geo.matrix(geo.multiply(geo.turned([0, 0, 1], thing.yaw), geo.DOWN))[:, 1]


@pytest.mark.parametrize("turn", [0, 35, 90, -60])
def test_a_thing_is_closed_on_across_its_narrow_side(turn: float) -> None:
    (thing,) = gate0.things(_standing((0.5, 0.1, 0.12, 0.04, turn, 0.06)), -0.01)
    np.testing.assert_allclose(thing.at, [0.5, 0.1, 0.05], atol=0.004)
    assert thing.wide == pytest.approx(0.04, abs=0.008)
    across = [-math.sin(math.radians(turn)), math.cos(math.radians(turn)), 0.0]
    assert abs(_parts(thing) @ across) > math.cos(math.radians(6))


def test_what_is_too_wide_too_low_or_too_near_another_is_left_alone() -> None:
    wide, low = (0.45, -0.2, 0.1, 0.09, 0, 0.06), (0.6, -0.2, 0.1, 0.03, 0, 0.02)
    pressed = [(0.45, y, 0.04, 0.04, 0, 0.06) for y in (0.20, 0.245)]
    assert gate0.things(_standing(wide, low, *pressed), -0.01) == []
    apart = [(0.45, y, 0.04, 0.04, 0, 0.06) for y in (0.20, 0.265)]
    found = gate0.things(_standing(wide, low, *apart, (0.6, 0.0, 0.04, 0.04, 0, 0.06)), -0.01)
    assert [round(thing.at[1], 2) for thing in found[:1]] == [0.0], "the one with the most room"
    assert len(found) == 3
    # no finger goes down between two that stand 25 mm apart
    assert all(abs(_parts(thing)[1]) < 0.5 for thing in found[1:])


def _to(end: float, start: float = 0.0, steps: int = 30) -> np.ndarray:
    """The fingers' way to a closure, from the reading before it on, at 0.14 a step as they were
    read to go."""
    return np.clip(start + 0.14 * np.arange(steps + 1), 0, end)


@pytest.mark.parametrize(
    "closing, moved, word, finished, moving",
    [
        (_to(0.55), [np.full(9, 0.55)] * 3, "held", 0.55, 4),
        # it stopped short of what it should have met, and closed on that once the arm moved
        (_to(0.1), [np.full(9, 0.1), _to(0.55, 0.1), np.full(9, 0.55)], "went on", 0.1, 1),
        (_to(0.55), [np.full(9, 0.55), _to(1.0, 0.55), np.full(9, 1.0)], "shut", 0.55, 4),
        # it looked finished, and went on by itself while the arm was still at rest
        (np.append(_to(0.4, steps=15), np.full(15, 0.55)), [np.full(9, 0.55)], "went on", 0.4, 3),
        # it never left the open hand, which the tool waits 0.4 s for, two steps more than for still
        (np.zeros(31), [_to(1.0)], "shut", 0.0, 2),
        (_to(0.55), [np.full(9, 0.55), np.full(9, 0.5)], "gave", 0.55, 4),
        (_to(1.0), [np.full(9, 1.0)] * 3, "on nothing", 1.0, 8),
    ],
)
def test_a_close_is_judged_by_what_the_closure_reads_after_the_arm_has_moved(
    closing: np.ndarray, moved: list[np.ndarray], word: str, finished: float, moving: int
) -> None:
    grip = gate0.gripped(closing, moved, STEP)
    assert grip.word == word
    assert grip.finished_mm == pytest.approx(1000 * geo.pad_gap(finished))
    assert grip.finished_s == pytest.approx((moving + GRIP_STILL_STEPS) * STEP)
    assert grip.rest_mm == pytest.approx(1000 * geo.pad_gap(closing[-1]))
    assert grip.moved_mm == [pytest.approx(1000 * geo.pad_gap(m[-1]), abs=0.01) for m in moved]


def test_only_a_hand_with_something_in_it_goes_down_to_put_it_back() -> None:
    held = gate0.gripped(_to(0.55), [np.full(9, 0.55)], STEP)
    shut = gate0.gripped(_to(0.55), [np.full(9, 1.0)], STEP)
    assert gate0._in_hand(held, True) and gate0._in_hand(held, None)
    assert not gate0._in_hand(held, False), "the reading stuck, and the thing was never lifted"
    assert not gate0._in_hand(shut, True) and not gate0._in_hand(shut, None)


def test_a_place_is_bare_when_the_camera_sees_past_what_stood_there() -> None:
    before, gone = _looking_down(0.0, (0.55, 0.1, 0.06)), _looking_down(0.0)
    top = np.array([0.55, 0.1, 0.06])
    assert gate0._bare(before, before, top) is False
    assert gate0._bare(before, gone, top) is True
    assert gate0._bare(gone, gone, top) is None, "it was not seen there before"
    hidden = _looking_down(0.0, (0.55, 0.1, 0.3))
    assert gate0._bare(before, hidden, top) is None, "something stands in front of the place"


# ── the first second, and the hold to the side ───────────────────────────────────────────────


def _begins(after: Camera, *, moved_m: float = 0.0, blind: bool = False) -> Any:
    """A robot whose shoulder sees `after` a second after the empty table with its box, and an arm
    that is that far from where it stood by then."""
    first = _looking_down(0.0, (0.5, 0.0, 0.06))
    nothing = np.full(first.depth.shape, np.inf, dtype=np.float32)
    wrist = Camera("wrist", first.rgb, nothing if blind else first.depth, first.k, first.pose)
    looks = iter([first, after])

    async def look() -> Any:
        return SimpleNamespace(cameras={"shoulder": next(looks), "wrist": wrist})

    async def stands() -> np.ndarray:
        return np.array([0.4, 0.0, 0.5, *geo.DOWN])

    async def go(target: np.ndarray, *, steps: int, **_: Any) -> np.ndarray:
        rows = np.zeros((steps, 17))
        rows[:, 2:9] = target
        rows[-1, 2] += moved_m
        return rows

    return SimpleNamespace(look=look), SimpleNamespace(
        tool=stands, commanded=stands, go=go, step_s=STEP
    )


@pytest.mark.parametrize(
    "box_at, moved_m, blind, wrong",
    [
        (0.0, 0.0, False, []),
        (0.0, 0.003, False, ["the arm, told to stay, moved"]),
        (0.03, 0.0, False, ["what else moved in that second"]),
        (0.0, 0.0, True, ["pictures with distances"]),
    ],
    ids=["at rest", "an arm that sags", "a thing that rolls", "a camera without distances"],
)
async def test_the_first_second_has_to_be_still_and_seen_by_every_camera(
    box_at: float, moved_m: float, blind: bool, wrong: list[str]
) -> None:
    after = _looking_down(0.0, (0.5, box_at, 0.06))
    robot, arm = _begins(after, moved_m=moved_m, blind=blind)
    report = gate0.Report()
    assert await gate0._first_second(robot, arm, report) is after
    assert [check.name for check in report.checks if check.ok is False] == wrong


def test_an_edge_that_flickers_is_nothing_that_moved() -> None:
    before = _looking_down(0.0, (0.5, 0.0, 0.06))
    depth = before.depth.copy()
    row, column = np.argwhere(depth < 0.79)[0]
    depth[:, column - 1] = depth[row - 1, :] = 0.74
    after = Camera(before.name, before.rgb, depth, before.k, before.pose)
    assert np.count_nonzero(depth != before.depth) > 400
    assert gate0.stirred(before, after) == 0
    assert gate0.stirred(before, _looking_down(0.0, (0.5, 0.03, 0.06))) > 0


def test_the_moves_beside_the_ring_stay_beside_it_and_the_others_end_in_it() -> None:
    """By the arm's chain alone, whatever a simulator makes of it. In its very middle nothing holds
    an arm like RoboLab's, so the ones that end in it end beside that."""
    rings = []
    for high in gate0.RING_HIGH_M:
        height = high + geo.pad_forward(0)
        rings.append(gate0.ring_at(height, START))
        middle = np.array([rings[-1], 0.0, height, *geo.DOWN])
        found = gate0.joint_2(middle, START)
        assert found is not None and abs(found) < 0.005
        found = gate0.joint_2(middle + np.eye(7)[0] * gate0.INSIDE_M, START)
        assert found is not None and 0.04 < abs(found) < gate0.RING_RAD
        end = middle + np.eye(7)[0] * gate0.BEYOND_M
        for side in (gate0.SIDEWAYS_M, -gate0.SIDEWAYS_M):
            start = end + np.array([0, side, 0, 0, 0, 0, 0])
            for pose in (start, *geo.segment(start, end, 8)):
                found = gate0.joint_2(pose, START)
                assert found is not None and found > gate0.RING_RAD
    assert rings == sorted(rings) and 0.4 < rings[0] < rings[-1] < 0.65


def test_the_plain_poses_keep_off_the_ring() -> None:
    """One that ends in it says how the arm swings there, and not whether it goes where it is
    sent. Of the poses in that box about one in five would."""
    for seed in range(3):
        for pose in gate0.draw_poses(10, seed, 0.0, START):
            found = gate0.joint_2(pose, START)
            assert found is not None and abs(found) > gate0.RING_RAD


class Loose:
    """An arm whose joints trail their targets as the simulator's do, but for joint 1 while joint 2
    is within `loose` of 0: that one turns on as it turned, whatever it is told."""

    step_s = STEP
    steps_for = gate0.Arm.steps_for

    def __init__(self, loose: float, weak: bool, space: str) -> None:
        self.loose = loose
        self.said = {"loose": weak, "action_space": space}
        self.q, self.sent = START.copy(), START.copy()
        self.told, self.turning = np.asarray(kinematics.forward(START)), 0.0

    async def commanded(self) -> np.ndarray:
        return self.told

    async def extras(self) -> dict[str, Any]:
        return {"q_sent": self.sent.tolist(), **self.said}

    async def go(self, target: np.ndarray, *, closed: bool, steps: int) -> np.ndarray:
        way = kinematics.follow(geo.segment(self.told, target, steps), self.sent)
        assert isinstance(way, np.ndarray), way
        rows = np.zeros((steps, 17))
        for row, sent in zip(rows, way, strict=True):
            was = self.q
            self.q = was + (1 - math.exp(-STEP / kinematics.LAG_S)) * (sent - was)
            if abs(was[1]) < self.loose:
                self.q[0] = was[0] + self.turning
            self.turning = self.q[0] - was[0]
            row[2:9], row[9:16] = kinematics.forward(self.q), self.q
        self.told, self.sent = target, way[-1]
        return rows


WEAK = "in the ring, taken for weak"


@pytest.mark.parametrize(
    "loose, weak, space, wrong",
    [
        (0.0, True, "joint", set()),
        (gate0.RING_RAD, True, "joint", {"in the ring"}),
        (0.4, True, "joint", {"in the ring", "5 cm further out"}),
        (0.0, False, "joint", {WEAK}),
        (gate0.RING_RAD, False, "abs_ik", set()),
    ],
    ids=[
        "held in the ring, where it is weak",
        "not held there",
        "nor beside it",
        "an arm that is not weak there",
        "where nobody can hold it",
    ],
)
async def test_an_arm_that_is_not_held_or_not_the_one_we_know_is_one_to_look_at(
    loose: float, weak: bool, space: str, wrong: set[str]
) -> None:
    report = gate0.Report()
    arm: Any = Loose(loose, weak, space)
    await gate0._sideways(arm, report, 0.0, START)
    lines = {check.name.removeprefix("sideways, "): check for check in report.checks}
    bad = [name for name, line in lines.items() if line.ok is False]
    # which of its two lines says so is the arm's own way of not being held
    assert {name if name == WEAK else name.rpartition(", ")[0] for name in bad} == wrong
    assert report.verdict()[-1] == ("LOOK" if wrong else "GOOD")
    if space == "abs_ik":
        assert WEAK not in lines
        assert lines[f"in the ring, off after {gate0.STAND_S:g} s"].measured > 50
    flown = report.raw["sideways"]
    assert len(flown) == 6 and {one["weak"] for one in flown} == {weak}
    if loose <= gate0.RING_RAD:
        assert all(abs(one["joint_2_rad"]) < gate0.RING_RAD for one in flown[:3]), flown
    assert any(abs(one["joint_1_off_rad"]) > 0.1 for one in flown[:3]) is (loose > 0), flown
