"""The small general movements, each through a real `Executor` over the arm of
`test_robolab_verbs.py`: seven joints on springs, that something may stand in the way of."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import (
    angle_between,
    matrix,
    multiply,
    turned,
)
from roboglot_robolab.movements import MOVEMENTS, pull, take, tip_over
from roboglot_robolab.movements.body import Body, Short, movement, straight
from tests.test_robolab_hop import ready
from tests.test_robolab_measure import scene
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import (
    THIN,
    WRIST,
    Loses,
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    holding,
    pixel,
    point_in,
    slides,
    watched,
)

__all__ = ["_loops_closed"]


def beside(y: float) -> Callable[[np.ndarray], np.ndarray]:
    """Something as high as the arm reaches, that ends the way to the right."""
    return lambda point: np.array([point[0], max(point[1], y), point[2]])


def test_a_card_is_short_and_a_name_is_nobody_elses() -> None:
    assert [one.name for one in MOVEMENTS if len(one.card) > 450] == []
    offered = list(verbs.robolab_verbs())
    assert len(offered) == len(set(offered)) and {one.name for one in MOVEMENTS} < set(offered)


def test_a_way_that_is_too_fast_however_slow_asks_for_no_more_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    why = "0.02 m along the line joint 5 would have to turn at 4.0 rad/s and its limit is 2.6"
    no = kinematics.Unreachable(f"{why}: take 1.25 times as long for the move", 1.25)
    monkeypatch.setattr(kinematics, "follow", lambda *_: no)
    said = Pilot(SolvedArm("joint")).no("feel", z=0.1)
    cure = "so turn the hand otherwise, or begin somewhere else"
    assert said.startswith(f"Not moved: {why}, even 2.0 times as slowly, {cure}. Tool"), said


# ── feel ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("to", "wall", "at"),
    [({"z": 0.02}, floor(0.1), [0.5, 0.1, 0.1]), ({"y": -0.3}, beside(-0.05), [0.5, -0.05, 0.25])],
)
@pytest.mark.parametrize("speed", [0.02, 0.03, 0.2])
def test_feeling_ends_at_what_is_in_the_way_and_presses_no_more(
    to: dict[str, float], wall: Any, at: list[float], speed: float
) -> None:
    fly = Pilot(SolvedArm("joint", wall=wall))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.25)
    said = fly.ok("feel", **to, speed=speed)
    assert said.startswith("Touched at (") and point_in(said) == pytest.approx(at, abs=0.002)
    assert "after 15.0 cm, with " in said
    fly.arm.wall = lambda point: point
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(at, abs=0.003), "it had gone on pressing"


def test_an_arm_whose_joints_nobody_knows_stops_where_it_goes_no_further() -> None:
    fly = Pilot(SolvedArm("abs_ik", wall=floor(0.1)))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.25)
    said = fly.ok("feel", z=0.02)
    assert said.startswith("Stopped at (0.500, 0.100, 0.100) after 15.0 cm, took ")


@pytest.mark.parametrize(("speed", "lag"), [(0.1, 0.2), (0.5, 0.2), (0.5, 0.155)])
def test_such_an_arm_goes_as_fast_as_it_is_told_and_still_stops_at_what_stands_there(
    speed: float, lag: float
) -> None:
    """The faster it goes the more it trails where it is sent, and that is not what holds it up. By
    how much is reckoned, and RoboLab's own drives trailed by the shorter one in recordings."""
    fly = Pilot(SolvedArm("abs_ik", lag=lag))
    fly.ok("move_tool", x=0.5, y=-0.25, z=0.25)
    said = fly.ok("carry", y=0.25, speed=speed)
    assert "50 cm across" in said and "touch" not in said, "it feels none, and nobody knows"
    fly.arm.wall = beside(0.0)
    said = fly.no("carry", y=-0.25, speed=speed)
    assert said.startswith("The arm got no further, 25 cm across, at (0.500, "), said
    assert fly.arm.point == pytest.approx([0.5, 0.0, 0.25], abs=0.002)


@pytest.mark.parametrize(
    ("kilos", "inertia", "lag"),
    [(0.0, 0.0, 0.2), (0.0, 1.0, 0.2), (1.5, 1.0, 0.2), (1.5, 1.0, 0.155)],
)
def test_the_arms_own_weight_and_what_it_carries_are_no_touch(
    kilos: float, inertia: float, lag: float
) -> None:
    arm: dict[str, float] = {"inertia": inertia, "lag": lag}
    fly = holding(kilos, **arm) if kilos else Pilot(SolvedArm("joint", **arm))
    fly.ok("move_tool", z=0.25)
    for x, y, z, speed in ((0.6, 0.2, 0.15, 0.2), (0.45, -0.2, 0.35, 0.1), (0.5, 0.1, 0.2, 0.05)):
        said = fly.no("feel", x=x, y=y, z=z, speed=speed)
        assert said.startswith("Felt no push of 5 N on "), said
        assert fly.arm.point == pytest.approx([x, y, z], abs=max(verbs.ARRIVED_M, speed / 15))


@pytest.mark.parametrize("kilos", [0.3, 2.3])
def test_what_the_hand_holds_touches_for_it(kilos: float) -> None:
    fly = holding(kilos)
    stood = fly.arm.point.copy()
    fly.ok("move_tool", z=0.25)
    fly.arm.wall = floor(float(stood[2]))
    said = fly.ok("feel", z=0.02)
    assert said.startswith("Touched at (") and "gripper closed at 36 mm" in said
    felt = re.search(r"after \S+ cm, with (\d+) N, ", said)
    assert felt and int(felt[1]) >= 5, f"as it was touched, and not as the hand stood then: {said}"
    assert fly.arm.point[2] == pytest.approx(stood[2], abs=0.004)


@pytest.mark.parametrize("newtons", [5, 10])
def test_a_slow_way_ends_with_little_more_than_the_push_that_was_named(newtons: float) -> None:
    """At 2 cm a second a push grows by about 1 N a step. Told by the three steps before alone it
    was no touch, and the arm went on until it was 2 cm behind."""
    fly = Pilot(SolvedArm("joint", wall=beside(-0.05)))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.25)
    said = fly.ok("feel", y=-0.3, speed=0.02, newtons=newtons)
    found = re.match(r"Touched at \(0\.500, -0\.050, 0\.250\) after 15\.0 cm, with (\d+) N, ", said)
    assert found and newtons <= int(found[1]) <= newtons + 3, said


@pytest.mark.parametrize("speed", [0.03, 0.1])
def test_joints_that_run_as_fast_as_they_can_are_no_touch(speed: float) -> None:
    """With the upper arm upright, joints 1 and 3 swing against each other on these 9 cm, faster
    than they can at the beginning of a step and not at its end."""
    fly = Pilot(SolvedArm("joint", q=np.radians([-43, -5, 53, -157, 19, 183, -9])))
    said = fly.no("feel", x=0.55, y=0.038, z=0.085, speed=speed)
    assert said.startswith("Felt no push of 5 N on 9 cm, "), said


def test_feeling_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.15)
    said = fly.no("feel", z=0.4)
    assert re.match(r"What the hand held is gone, after \d+ cm\. Tool point \(", said), said
    assert fly.arm.point[2] < 0.25, "it was gone at 0.2, and the hand had not shut before 0.23"


WAYS: list[tuple[str, dict[str, Any]]] = [
    ("carry", {"x": 0.5, "y": 0.1, "z": 0.3}),
    ("swing", {"x": 0.4, "y": -0.1, "z": 0.15, "yaw": 90, "degrees": -60}),
    ("feel", {"z": 0.3}),
]


@pytest.mark.parametrize(("verb", "asked"), WAYS)
@pytest.mark.parametrize("kilos", [0.0, 0.5])
def test_what_is_gone_and_had_shown_no_weight_may_never_have_been_held(
    verb: str, asked: dict[str, Any], kilos: float
) -> None:
    fly = holding(kilos, Loses)
    fly.ok("move_tool", z=0.15)
    said = fly.no(verb, **asked)
    assert "What the hand held is gone, " in said, said
    stuck = " It had shown no weight: the fingers may only have stuck, with nothing between them. T"
    assert (stuck in said) is (kilos == 0.0), said


@pytest.mark.parametrize(("verb", "asked"), WAYS)
def test_a_gap_that_changed_on_the_way_is_said_of_every_movement(
    verb: str, asked: dict[str, Any]
) -> None:
    """It slides, or turns in the hand, or something forces the fingers apart. In our practice
    flights that came up in 34 calls of seven movements, and no answer had a word of it."""
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.15)
    fly.arm.left = (0.5, 24.0)  # type: ignore[attr-defined]
    said = fly(verb, **asked).summary
    assert " On the way the gap went from 36 to 24 mm. Tool point (" in said, said
    assert "the gap went" not in fly(verb, **{**asked, "z": 0.25}).summary, "it said so before"


def test_a_way_that_cannot_be_gone_is_refused_before_anything_moves() -> None:
    fly = Pilot(SolvedArm("joint"))
    sent = len(fly.arm.sent)
    assert fly.no("feel", x=1.4).startswith("Not moved: ")
    assert fly.no("feel").startswith("Not moved: the tool point is there already.")
    assert len(fly.arm.sent) == sent


def test_joints_stand_as_a_drive_holds_them() -> None:
    """What a touch is reckoned by: RoboLab's own spring and damper."""
    assert kinematics.STIFFNESS_NM == 400 and pytest.approx(0.2) == kinematics.LAG_S


# ── what a movement moves with ───────────────────────────────────────────────────────────────


def test_a_hand_goes_along_a_wall_and_presses_on_it() -> None:
    """Sent 10 mm aside into a wall, on a way along it: it gets to the end, and feels the wall on
    the side where it is, about as hard as the arm's springs say."""
    fly = Pilot(SolvedArm("joint", wall=beside(-0.1)))
    fly.ok("move_tool", x=0.45, y=-0.1, z=0.25)
    felt: list[np.ndarray] = []

    async def run(body: Body, _: Any) -> str:
        def press(body: Body) -> bool:
            felt.append(body.felt)
            body.aside = np.array([0.0, max(body.aside[1] - 0.002, -0.01), 0.0])
            return False

        return await body.line(np.array([0.6, -0.1, 0.25]), speed=0.05, until=press, most_n=60)

    said = fly.run(movement(run)(fly.executor.context(), None))
    assert said.summary.startswith("there "), said.summary
    assert fly.arm.point == pytest.approx([0.6, -0.1, 0.25], abs=verbs.ARRIVED_M)
    pushes = np.array(felt[8:-4])
    assert np.all((pushes[:, 1] > 5) & (pushes[:, 1] < 12)), pushes[:, 1]
    assert np.all(pushes[:, 1] > np.abs(pushes[:, [0, 2]]).max(axis=1))


def test_a_way_that_begins_elsewhere_is_refused_and_nothing_moves() -> None:
    """It had begun with a jump: from 10 cm off the first step went at 0.85 m/s, asked for 0.1."""
    fly = Pilot(SolvedArm("joint"))
    sent = len(fly.arm.sent)

    async def run(body: Body, _: Any) -> str:
        at, turn, _q = body.arm.leaves()
        left = np.array([0.0, 0.1, 0.0])
        return await body.way(lambda s: (at + (1 + s) * left, turn), 0.1, 0.0, speed=0.1)

    said = fly.run(movement(run)(fly.executor.context(), None)).summary
    assert said.startswith("Not moved: its way begins 10.0 cm from where the hand is."), said
    assert len(fly.arm.sent) == sent


def test_every_way_begins_with_nothing_aside() -> None:
    """What the way before had pressed with was still there: the next ended as far off its point."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.25)

    async def run(body: Body, _: Any) -> str:
        def press(body: Body) -> bool:
            body.aside = np.array([0.0, 0.01, 0.0])
            return False

        first = await body.line(np.array([0.55, 0.1, 0.25]), speed=0.1, until=press)
        assert body.arm.at == pytest.approx([0.55, 0.11, 0.25], abs=0.003)
        return f"{first}, {await body.line(np.array([0.55, 0.1, 0.35]), speed=0.1)}"

    said = fly.run(movement(run)(fly.executor.context(), None)).summary
    assert said.startswith("there, there "), said
    assert fly.arm.point == pytest.approx([0.55, 0.1, 0.35], abs=0.003)


def test_what_a_hand_felt_is_forgotten_as_its_fingers_move_and_read_anew_as_it_stands() -> None:
    fly = Pilot(SolvedArm("joint", wall=floor(0.1)))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.15)

    async def run(body: Body, _: Any) -> str:
        await body.seek(np.array([0.5, 0.1, 0.05]), speed=0.1)
        assert body.felt[2] > 5 and body.against(np.zeros(3)) == 0.0
        await body.close()
        assert not body.felt.any()
        assert await body.still() == pytest.approx(body.felt)
        return "Done."

    assert fly.run(movement(run)(fly.executor.context(), None)).ok


@pytest.mark.parametrize("newtons", [5, 20, 40])
@pytest.mark.parametrize(("pitch", "yaw"), [(90, 0), (20, 40), (120, -30)])
def test_a_hand_that_stands_feels_what_pushes_on_it_however_far_it_gives_way(
    newtons: float, pitch: float, yaw: float
) -> None:
    """By how far the tool point was off, 40 N read as anything from 26 to 69."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.45, y=0.15, z=0.35, pitch=pitch, yaw=yaw)

    async def run(body: Body, _: Any) -> str:
        fly.arm.hung = newtons / 9.81  # type: ignore[attr-defined]
        assert await body.still() == pytest.approx([0, 0, -newtons], abs=0.02 * newtons)
        return "Done."

    assert fly.run(movement(run)(fly.executor.context(), None)).ok


# ── swing ────────────────────────────────────────────────────────────────────────────────────

LINE = {"x": 0.5, "y": 0.0, "z": 0.2}


def off_the_line(point: np.ndarray) -> np.ndarray:
    """From the level line at `LINE` that runs along x."""
    return np.asarray(point - [point[0], LINE["y"], LINE["z"]])


def rod(radius: float, y: float = LINE["y"], z: float = LINE["z"]) -> Any:
    """Something round that lies along x, which nothing goes into."""

    def wall(point: np.ndarray) -> np.ndarray:
        out = point - [point[0], y, z]
        far = float(np.linalg.norm(out))
        return point if far >= radius else np.array([point[0], y, z]) + out * radius / far

    return wall


def tips(arm: SolvedArm) -> np.ndarray:
    return np.asarray(arm.point + verbs.TIP_M * matrix(arm.tool[3:])[:, 0])


@pytest.mark.parametrize("degrees", [70, -40])
def test_going_round_keeps_its_distance_and_turns_the_hand_with_it(degrees: int) -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=-0.02, z=0.32)
    first, turn = fly.arm.point.copy(), fly.arm.tool[3:].copy()
    points = [first]
    fly.arm.wall = lambda point: points.append(point) or point  # type: ignore[func-returns-value]
    said = fly.ok("swing", **LINE, yaw=0, degrees=degrees)
    assert said.startswith(f"Went {degrees} degrees round, took ") and "felt nothing" in said
    far = [np.linalg.norm(off_the_line(point)) for point in points]
    assert far == pytest.approx([far[0]] * len(far), abs=0.004)
    spin = turned([1, 0, 0], np.radians(degrees))
    assert off_the_line(fly.arm.point) == pytest.approx(
        matrix(spin) @ off_the_line(first), abs=verbs.ARRIVED_M
    )
    assert np.degrees(angle_between(fly.arm.tool[3:], multiply(spin, turn))) < 3
    # what was above the line went to the right of the way it runs, which is towards minus y
    assert np.sign(first[1] - fly.arm.point[1]) == np.sign(degrees)


def test_an_upright_line_and_a_hand_that_keeps_its_angles() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.3, pitch=60, yaw=0)
    turn, first = fly.arm.tool[3:].copy(), tips(fly.arm)
    fly.ok("swing", x=0.4, y=0.0, z=0.1, degrees=60, turn_hand=False)
    assert np.degrees(angle_between(fly.arm.tool[3:], turn)) < 3
    far = first - [0.4, 0, 0]
    to = [0.4 + far[0] / 2, far[0] * np.sin(np.pi / 3), far[2]]
    assert tips(fly.arm) == pytest.approx(to, abs=verbs.ARRIVED_M), "to the left, over 0"


@pytest.mark.parametrize("beside", [(0.0, 0.0), (0.006, 0.0), (0.0, -0.006), (-0.005, 0.005)])
@pytest.mark.parametrize("press_n", [4, 10])
def test_it_presses_as_hard_as_it_was_told_though_the_line_is_somewhat_beside(
    beside: tuple[float, float], press_n: float
) -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.3)
    fly.arm.wall = rod(0.096, *np.add((LINE["y"], LINE["z"]), beside))
    said = fly.ok("swing", **LINE, yaw=0, degrees=60, press_n=press_n)
    found = re.search(r"pressed with up to (\d+) N, and (\d+) N at the end", said)
    assert found is not None, said
    assert float(found[2]) == pytest.approx(press_n, abs=0.4 * press_n + 1)
    assert float(found[1]) < 1.6 * press_n + 2
    stood = fly.arm.point.copy()
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(stood, abs=0.003), "it had gone on pressing"


def test_what_is_left_behind_on_the_way_round_is_told_from_where_on() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.3)
    there = rod(0.096)

    def slides(point: np.ndarray) -> np.ndarray:
        """There for the first 20 degrees, and again at the end, as the arm slows down."""
        out = off_the_line(tips(fly.arm))
        return point if 20 < np.degrees(np.arctan2(-out[1], out[2])) < 57 else there(point)

    fly.arm.wall = slides
    said = fly.ok("swing", **LINE, yaw=0, degrees=60, press_n=5)
    found = re.search(
        r"pressed with up to \d+ N, and under 2 N from (\d+) degrees on: what it pushed slid", said
    )
    assert found is not None and 15 < float(found[1]) < 25, said


@pytest.mark.parametrize(
    ("hand", "line", "press_n"),
    [
        (
            {"x": 0.45, "y": 0.0, "z": 0.15, "pitch": 45, "yaw": 0},
            {"x": 0.6, "y": 0, "yaw": 90},
            10,
        ),
        (
            {"x": 0.45, "y": 0.08, "z": 0.03, "pitch": 45, "yaw": 10},
            {"x": 0.643, "y": 0.115, "yaw": 100},
            5,
        ),
    ],
)
def test_a_hand_that_goes_far_aside_for_its_push_still_goes_by_the_joints_of_its_way(
    hand: dict[str, float], line: dict[str, float], press_n: float
) -> None:
    """With nothing to press on it goes up to 3 cm aside, and joints solved for that come out 2 mm
    and more beside the pose that came with them. The transport takes no such ones: it laid its own,
    and the arm that braked for them read 150 to 375 N where nothing pushed. The arm here refuses
    them outright."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", **hand, roll=180)
    said = fly.ok("swing", **line, z=0, degrees=85, turn_hand=False, press_n=press_n)
    assert said.startswith("Went 8"), said


def test_it_gives_up_at_the_push_that_was_named_and_says_how_far_round() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.3)
    fly.arm.wall = beside(-0.05)  # reached after 30 of the degrees
    said = fly.no("swing", **LINE, yaw=0, degrees=60, most_n=12)
    found = re.match(
        r"Stopped (\d+) of 60 degrees round, took \d\.\d s: (\d+) N, over most_n, "
        r"on its way down\.",
        said,
    )
    assert found is not None, said
    assert 25 < float(found[1]) < 45 and 12 <= float(found[2]) < 40
    stood = fly.arm.point.copy()
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(stood, abs=0.003), "it had gone on pressing"


@pytest.mark.parametrize(("degrees", "ends"), [(-85, "on its way down."), (85, "")])
def test_the_wrong_sign_of_a_round_shows_in_which_way_the_hand_was_going(
    degrees: float, ends: str
) -> None:
    """To tip something up it went down into the table, three times of twenty in a flight, and once
    more the same way with a higher `most_n`: the answer did not say which way it had gone."""
    fly = Pilot(SolvedArm("joint", wall=floor(0.02)))
    fly.ok("move_tool", x=0.4, y=0.0, z=0.03)
    line = {"x": 0.55, "y": 0, "z": 0, "yaw": 90, "press_n": 5, "turn_hand": False}
    if ends:
        assert f" N, over most_n, {ends}" in fly.no("swing", **line, degrees=degrees)
    else:
        assert fly.ok("swing", **line, degrees=degrees).startswith("Went ")


def test_a_round_that_cannot_be_gone_says_how_far_it_would_go_and_nothing_moves() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.6, y=0.0, z=0.3)
    sent = len(fly.arm.sent)
    said = fly.no("swing", x=0.8, y=0.0, z=0.3, degrees=-180)
    found = re.match(
        r"Not moved: from here the arm goes only (\d+) of the 180 degrees round: ", said
    )
    assert found is not None and 20 < float(found[1]) < 170, said
    assert fly.no("swing", **LINE, yaw=0, degrees=0).startswith("Not moved: ")
    assert len(fly.arm.sent) == sent


@pytest.mark.parametrize("kilos", [0.3, 1.5])
def test_a_hand_that_a_weight_holds_beside_its_place_went_round_all_the_same(kilos: float) -> None:
    fly = holding(kilos)
    fly.ok("move_tool", z=0.25)
    said = fly.ok("swing", x=0.5, y=-0.1, z=0.2, yaw=0, degrees=60)
    assert re.match(r"Went (5[5-9]|6[0-5]) degrees round, took ", said), said


def test_going_round_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.15)
    said = fly.no("swing", x=0.4, y=-0.1, z=0.15, yaw=90, degrees=-60)
    assert re.match(r"What the hand held is gone, -\d+ degrees round, took ", said), said


# ── tip_over ─────────────────────────────────────────────────────────────────────────────────

EDGE = np.array([0.5, 0.0, 0.0])
"""The far lower edge of something 9 cm wide, wherever the hand comes from."""
AWAY = np.array([0.0, 1.0, 0.0])
"""The way over that edge, away from where y is less."""


def bears(arm: SolvedArm, point: np.ndarray, *newtons: float) -> np.ndarray:
    """Where such a push along x, y and z leaves the tool point in a step, by the arm's springs."""
    moves, share = arm.levers(arm.q), 1.0 - math.exp(-1 / 15 / kinematics.LAG_S)
    return np.asarray(point + share * moves @ moves.T @ newtons / kinematics.STIFFNESS_NM)


def stands_there(
    fly: Pilot,
    way: np.ndarray,
    high: float,
    wide: float = 0.09,
    *,
    pushed: float = 7,
    drags: float = 0.0,
    lost: float = math.inf,
    after: Any = lambda point: point,
) -> list[np.ndarray]:
    """Such a thing for the hand, 1 cm before its fingers' middle, which goes over once it has been
    pushed for half a second, and is `after` that for it. From then on it `drags` down on the
    fingertips with so many newtons, until they are so high. Where the tool point was in every step,
    as it comes along."""
    path, pushes = list[np.ndarray](), 0

    def wall(point: np.ndarray) -> np.ndarray:
        nonlocal pushes
        path.append(point)
        into = float((point - EDGE) @ way) + wide + 0.01
        if pushes > pushed:
            tips = point[2] - verbs.TIP_M
            return (
                bears(fly.arm, point, 0.0, 0.0, -drags) if drags and tips < lost else after(point)
            )
        if 0.0 < into <= wide and point[2] - verbs.TIP_M < high:
            pushes += 1
            return np.asarray(point - into * way)
        return point

    fly.arm.wall = wall
    return path


def tips_over(way: np.ndarray, high: float, wide: float = 0.09) -> Pilot:
    """The hand 5 cm beside such a thing."""
    fly = Pilot(SolvedArm("joint"))
    at = EDGE - (wide + 0.05) * way
    fly.ok("move_tool", x=float(at[0]), y=float(at[1]), z=high)
    stands_there(fly, way, high, wide)
    return fly


WENT = (
    r"Touched at \((.*?), (.*?), (.*?)\), (\d+) cm before that edge, went (\d+) degrees round, "
    r"took \d+\.\d s: "
)


@pytest.mark.parametrize("angle", [0, 90, 180, 215])
def test_tipping_over_goes_up_and_over_the_far_edge_from_whatever_side_it_begins(
    angle: int,
) -> None:
    """Round a line that nobody has named, and the right way round it, until the fingertips are 3 cm
    past it. And then straight up, out of the way of what comes next."""
    way = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])
    fly = tips_over(way, high=0.13)
    said = fly.ok("tip_over", x=EDGE[0], y=EDGE[1], z=EDGE[2])
    found = re.match(f"{WENT}.* No look had shown where it falls. Look what became of it. ", said)
    assert found is not None and found[4] == "10", said
    touched = np.array([float(found[n]) for n in (1, 2, 3)])
    assert (touched - EDGE) @ way == pytest.approx(-0.1, abs=0.005)
    corner = touched + [0.0, 0.0, -verbs.TIP_M] + 0.01 * way - EDGE
    far, first = float(np.linalg.norm(corner)), np.degrees(np.arctan2(corner[2], -corner @ way))
    assert float(found[5]) == pytest.approx(90 - first + np.degrees(0.03 / far), abs=3)
    out = tips(fly.arm) + 0.01 * way - EDGE
    assert out[:2] == pytest.approx(0.03 * way[:2], abs=0.012)
    assert far + 0.07 < out[2] < far + 0.11, "10 cm over where it ended"
    assert fly.arm.closed


def test_what_it_does_not_find_or_has_the_wrong_edge_of_is_not_gone_round() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=-0.14, z=0.13)
    said = fly.no("tip_over", x=0.5, y=0.0, z=0.0)
    assert said.startswith("Felt no push of 2 N on 14 cm, up to over that edge. Look: what "), said
    said = fly.no("tip_over", x=0.5, y=0.0, z=0.0)
    assert said.startswith("Not moved: the hand is over that edge. Begin beside "), said
    fly = tips_over(AWAY, high=0.13)
    said = fly.no("tip_over", x=0.5, y=-0.1, z=0.0)
    assert said.startswith("Felt no push of 2 N on 4 cm, up to over that edge. Look: what "), said
    assert "may lie there all the same, or that is its near edge. " in said
    said = fly.no("tip_over", x=0.5, y=-0.09, z=0.0)
    assert "that is its near edge. Name the one on its other side. Before that: touched" in said


TALL = (0.5, -0.045, 0.09), (0.05, 0.09, 0.18), 0.0
"""Such a thing for the cameras, tipped away from where y is less."""
FLAT = (0.5, -0.045, 0.0225), (0.18, 0.09, 0.045), 0.0
"""And one that lies there, too wide for the hand."""
OVER: dict[str, Any] = {"x": 0.5, "y": 0.0, "z": 0.0}
"""The call that tips either, from where `looked` leaves the hand."""


def looked(
    *things: Any, thing: Any = TALL, eyes: Sequence[Any] = (FRONT, ABOVE), up: float = 0.0
) -> Pilot:
    """The hand beside it, after a look at it and at these. It stands so far `up`."""
    (x, y, z), size, yaw = thing
    fly = tips_over(AWAY, high=(0.72 if thing is TALL else 1.0) * size[2] + up)
    if thing is not TALL:
        stands_there(fly, AWAY, high=size[2] + up, after=on_its_side)
    fly.arm.cameras = scene(((x, y, z + up), size, yaw), *things, eyes=eyes)
    fly.ok("observe")
    return fly


def on_its_side(point: np.ndarray) -> np.ndarray:
    """What lay flat, once it is over: 4.5 cm wide behind that edge, and 9 cm high."""
    over = abs(point[1] - 0.0225) < 0.0325
    return floor(0.09 + verbs.TIP_M)(point) if over else point


def named(said: str) -> dict[str, Any]:
    """The one call that an answer has ready."""
    assert said.count("`tip_over` {") == 1, said
    return dict(json.JSONDecoder().raw_decode(said.partition("`tip_over` ")[2])[0])


def right(call: dict[str, Any], yaw: float = 90, y: float = 0.0) -> bool:
    turned = (call["yaw"] - yaw + 180) % 360 - 180
    at = [call["x"], call["y"], call["z"]]
    return bool(abs(turned) <= 3 and np.allclose(at, [0.5, y, 0.0], atol=0.006))


@pytest.mark.parametrize(
    ("thing", "asked", "why"),
    [
        (TALL, {"y": 0.04}, r"that point is 4\.\d cm beyond its far lower edge"),
        (FLAT, {"y": 0.04}, r"that point is 4\.\d cm beyond its far lower edge"),
        (FLAT, {"y": -0.03}, r"that point is [23]\.\d cm before its far lower edge"),
        (TALL, {"yaw": 75}, r"that way is 1[3-7] degrees off square to its side"),
        (FLAT, {"yaw": 75}, r"that way is 1[3-7] degrees off square to its side"),
        (TALL, {"x": 0.52}, r"that way goes 2 cm beside the middle of its side"),
        (FLAT, {"x": 0.55}, r"that way goes 5 cm beside the middle of its side"),
        (TALL, {"z": 0.18}, r"that point is 18\.0 cm over what it stands on"),
        (FLAT, {"z": 0.045}, r"that point is 4\.5 cm over what it stands on"),
    ],
)
def test_a_call_that_is_off_is_not_begun_and_its_answer_has_the_right_one(
    thing: Any, asked: dict[str, float], why: str
) -> None:
    """In our practice flights 6 of 6 went over with the hand square to the long side, at its middle
    and that edge named to 2 cm, and 0 of 9 with one of these wrong."""
    fly = looked(thing=thing)
    sent = len(fly.arm.sent)
    said = fly.no("tip_over", **{**OVER, "yaw": 90, **asked})
    assert re.match(rf"Not moved: {why}\. By the looks this is right: `tip_over` \{{", said), said
    assert "}. With anyway true it goes as you named it. Tool point " in said
    assert len(fly.arm.sent) == sent
    assert right(named(said)), said
    assert fly("tip_over", **named(said)).summary.startswith("Touched at (")


def test_told_to_go_anyway_it_goes_and_the_answer_says_what_spoke_against_it() -> None:
    fly = looked(thing=FLAT)
    stands_there(fly, AWAY, high=0.045)
    said = fly.no("tip_over", **{**OVER, "y": 0.04}, anyway=True)
    assert said.startswith("Not tipped: ") and "`tip_over` {" not in said, said
    assert "It went anyway, though by the looks that point is 4.0 cm beyond its far lower" in said


def test_what_lies_too_flat_goes_over_its_long_side_or_not_at_all() -> None:
    fly = looked(thing=FLAT)
    said = fly.no("tip_over", x=0.59, y=-0.045, z=0.0, yaw=0)
    flat = r"Not moved: it lies too flat to come up, 4[4-6] mm high and 1[78]\d wide that way\. "
    assert re.match(f"{flat}Over its long side it goes: ", said) and right(named(said)), said
    fly = looked(thing=((0.5, -0.065, 0.0125), (0.2, 0.13, 0.025), 0.0))
    sent = len(fly.arm.sent)
    said = fly.no("tip_over", **OVER, yaw=90)
    assert ", 25 mm high and 130 wide that way. By the looks it goes over no other side " in said
    assert "`push` moves it along." in said and "anyway" not in said, said
    assert len(fly.arm.sent) == sent


@pytest.mark.parametrize("yaw", [0, 90, 140])
def test_with_a_yaw_the_hand_comes_down_behind_the_thing_by_itself(yaw: float) -> None:
    """From the other side of it, open and turned otherwise: up, shut, across over it, and down."""
    fly = looked()
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", x=0.45, y=0.12, z=0.06, yaw=yaw)
    fly.ok("observe")
    path = stands_there(fly, AWAY, high=0.18)
    said = fly.ok("tip_over", **OVER, yaw=90)
    found = re.match(WENT, said)
    assert found is not None and fly.arm.closed, said
    assert float(found[2]) == pytest.approx(-0.1, abs=0.005)
    assert 0.13 < float(found[3]) < 0.17, "a third of its height under its top, or 4 cm"
    came = next(i for i, at in enumerate(path) if at[1] < -0.11 and at[2] < 0.17)
    over = np.array([at for at in path[:came] if -0.11 < at[1] < 0.02])
    assert over[:, 2].min() - verbs.TIP_M > 0.18 + 0.02
    square = angle_between(fly.arm.tool[3:], verbs.rotation_of(90, 90, 0))
    assert min(square, math.pi - square) < 0.05, "its fingers one behind the other along the way"


def test_a_hand_with_no_way_behind_the_thing_goes_the_other_way_round() -> None:
    behind = (0.5, -0.14, 0.12), (0.2, 0.06, 0.24), 0.0
    fly = looked(behind)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", x=0.35, y=0.1, z=0.3)
    fly.ok("observe")
    sent = len(fly.arm.sent)
    said = fly.no("tip_over", **OVER, yaw=90)
    assert said.startswith("Not moved: the hand does not get behind it: "), said
    assert len(fly.arm.sent) == sent
    assert " By the looks it goes over no other side either. " in said, "it would fall on that"


def test_a_hand_that_begins_over_the_thing_or_too_low_is_sent_behind_it() -> None:
    for y, z, why in (
        (-0.05, 0.25, "the hand is over it and not beside it"),
        (-0.14, 0.25, r"the fingertips are at z 0\.2\d\d and pass over its top at 0\.1[78]\d"),
        (-0.14, 0.05, "the fingertips are too low to tip what is so tall"),
    ):
        fly = looked()
        fly.arm.wall = lambda point: point
        fly.ok("move_tool", x=0.5, y=y, z=z)
        said = fly.no("tip_over", **OVER)
        assert re.match(rf"Not moved: {why}\. By the looks this is right: ", said), said
        assert right(named(said))


def test_what_is_open_is_tipped_by_the_numbers_of_the_call_since_a_look_shows_a_wall_of_it() -> (
    None
):
    """And no more of it as one. In our practice flights 8 calls were for such a thing."""
    walls = [((x, -0.09, 0.09), (0.01, 0.17, 0.18), 0.0) for x in (0.41, 0.59)]
    far = (0.5, -0.17, 0.09), (0.18, 0.01, 0.18), 0.0
    fly = looked(*walls, far, thing=((0.5, -0.005, 0.09), (0.18, 0.01, 0.18), 0.0))
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", x=0.5, y=-0.25, z=0.15)
    fly.ok("observe")
    stands_there(fly, AWAY, high=0.18, wide=0.175)
    said = fly("tip_over", **OVER).summary
    assert not said.startswith("Not moved") and "touched at (0.500, -0.1" in said, said
    # and where the picture shows the wall at that edge alone, `measure` is to find all of it
    low = [((x, -0.09, 0.025), (0.01, 0.158, 0.05), 0.0) for x in (0.41, 0.59)]
    fly = looked(*low, far, thing=((0.5, -0.005, 0.09), (0.18, 0.01, 0.18), 0.0))
    said = fly.no("tip_over", **OVER, yaw=90)
    assert re.match(
        r"Not moved: by the looks so far only a wall stands before that edge, as of something "
        r"open\. `measure` finds all of it, and then the same call goes by that: "
        r'`measure` \{"camera": "eye\d", "u": \d+, "v": \d+\}\. ',
        said,
    ), said


def test_with_a_yaw_it_looks_by_itself_once_something_was_touched() -> None:
    """Its card says that it goes by a look. Without one it was refused, and the LLM had to look
    and to call it once more."""
    fly = looked()
    fly.ok("feel", y=0.0)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", y=-0.14)
    stands_there(fly, AWAY, high=0.18)
    said = fly.ok("tip_over", **OVER, yaw=90)
    assert said.startswith("Touched at (") and "No look had shown" not in said, said


def test_where_nothing_is_known_before_an_edge_the_answer_has_the_call_that_goes_on() -> None:
    nothing = "Not moved: by the looks so far nothing stands in the 12 cm before that edge. "
    fly = looked()
    said = fly.no("tip_over", x=0.5, y=-0.14, z=0.0, yaw=90)
    assert said.startswith(f"{nothing}What stands behind it goes over its own far edge by "), said
    assert right(named(said)), said
    said = fly.no("tip_over", x=0.35, y=0.3, z=0.0, yaw=90)
    assert said.startswith(f"{nothing}`measure` what is to go over, and name its far lower "), said
    u, w = pixel(fly.arm.cameras["eye1"], (0.5, -0.045, 0.18))
    fly.ok("measure", camera="eye1", u=u, v=w)
    said = fly.no("tip_over", x=0.35, y=0.3, z=0.0, yaw=90)
    assert said.startswith(f"{nothing}What was measured last goes over by `tip_over` {{"), said
    call = named(said)
    assert call["y"] == pytest.approx(-0.09, abs=0.006) or right(call), said
    # and what stands there may be hidden behind something tall
    fly = looked(eyes=(((0.5, -0.5, 0.3), (0.5, -0.05, 0.05)),))
    said = fly.no("tip_over", x=0.5, y=0.42, z=0.0, yaw=90)
    unseen = "Not moved: no look so far shows what stands before that edge. Look there first: `"
    assert said.startswith(unseen), said
    assert "}. Or bring the shut hand beside it and leave yaw out. " in said


def test_a_thing_too_low_on_that_line_is_found_by_what_it_has_beside_it() -> None:
    """As a spoon is, which is 1 cm high there and 2 at its bowl: in a practice flight the call that
    an answer had named was refused for that."""
    low = (
        ((0.5, -0.03, 0.005), (0.1, 0.06, 0.01), 0.0),
        ((0.525, -0.03, 0.015), (0.01, 0.06, 0.03), 0.0),
    )
    fly = looked()
    fly.arm.cameras = scene(*low, eyes=(FRONT, ABOVE))
    fly.ok("observe")
    said = fly("tip_over", **OVER, yaw=90).summary
    assert "nothing stands" not in said and "No look " not in said, said


def test_an_edge_named_too_far_is_that_of_the_thing_before_it() -> None:
    """And not of the next one, whose near side begins there."""
    fly = looked(((0.5, 0.075, 0.03), (0.18, 0.09, 0.06), 0.0), thing=FLAT)
    said = fly.no("tip_over", **{**OVER, "y": 0.04}, yaw=90)
    assert said.startswith("Not moved: that point is 4.0 cm beyond its far lower edge"), said


def test_what_stands_where_it_would_fall_is_named_and_nothing_moves_unless_it_is_to() -> None:
    behind = (0.5, 0.08, 0.05), (0.05, 0.04, 0.1), 0.0
    fly = looked(behind)
    sent = len(fly.arm.sent)
    said = fly.no("tip_over", **OVER)
    assert re.match(
        r"Not moved: what falls there is 18 cm high, and behind that edge after [67] cm something "
        r"stands at \(0\.\d\d, 0\.0[67]\), up to z 0\.10\. The other way round it goes: ",
        said,
    ), said
    assert right(named(said), yaw=-90, y=-0.09) and len(fly.arm.sent) == sent
    assert fly.ok("tip_over", **OVER, anyway=True).startswith("Touched at (")
    both = looked(behind, ((0.5, -0.2, 0.05), (0.05, 0.04, 0.1), 0.0))
    said = both.no("tip_over", **OVER)
    assert " By the looks it goes over no other side either. With anyway true " in said, said
    beyond = looked(behind, eyes=(((0.5, 0.6, 0.5), (0.5, 0.0, 0.05)),))
    hidden = " it goes, though most of the place where it falls no look shows: `tip_over` "
    assert hidden in beyond.no("tip_over", **OVER), "what it stands on is hidden from there"


def test_where_it_has_room_it_is_tipped_and_what_no_look_shows_is_told() -> None:
    shown = "No look had shown where it falls."
    assert shown not in looked().ok("tip_over", **OVER)
    said = tips_over(AWAY, high=0.13).ok("tip_over", **OVER)
    assert f"{shown} Look what became of it." in said, said


@pytest.mark.parametrize("ends", [0.08, 0.145])
def test_where_its_ground_ends_soon_it_does_not_move_and_where_that_is_later_it_says_so(
    ends: float,
) -> None:
    """All of it on something 10 cm high: of what is 18 cm high the ground has to go on for 13."""
    fly = looked(((0.5, ends - 0.4, 0.05), (0.8, 0.8, 0.1), 0.0), up=0.1)
    result = fly("tip_over", x=0.5, y=0.0, z=0.1)
    assert result.ok is (ends > 0.13), result.summary
    if result.ok:
        says = r"The ground ends (\d+) cm behind that edge, less than its height: look whether "
    else:
        says = r"is 18 cm high, and behind that edge after (\d+) cm the ground ends\. The other "
    told = re.search(says, result.summary)
    assert told is not None and float(told[1]) == pytest.approx(100 * ends, abs=3), result.summary


def test_what_a_look_showed_before_the_last_touch_is_not_held_against_it() -> None:
    """What was touched may stand elsewhere now, and so may what stood beside it."""
    fly = looked(((0.5, 0.08, 0.05), (0.05, 0.04, 0.1), 0.0))
    fly.ok("feel", y=0.0)
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", y=-0.14)
    stands_there(fly, AWAY, high=0.18)  # it did not fall yet
    said = fly.ok("tip_over", **OVER)
    assert "No look had shown where it falls. Look what became of it." in said, said


def test_what_lay_flat_is_felt_for_on_its_side_and_the_answer_says_where_it_stands() -> None:
    said = looked(thing=FLAT).ok("tip_over", **OVER, yaw=90)
    now = re.search(
        r"it stands on its side now, its middle at \((.*?), (.*?), (.*?)\)\. Look", said
    )
    assert now is not None, said
    assert [float(at) for at in now.groups()] == pytest.approx([0.5, 0.0225, 0.045], abs=0.006)
    fly = looked(thing=FLAT)
    stands_there(fly, AWAY, high=0.045)
    said = fly.no("tip_over", **OVER, yaw=90)
    assert re.match(
        r"Not tipped: it was felt up to \d+ degrees, past 6[34] it falls by itself, and it does "
        r"not stand there: it slid or slipped off\. Took \d+\.\d s\. Look\. Before that: touched ",
        said,
    ), said


def test_what_slips_off_the_fingertips_too_soon_stood_back_and_how_far_it_came_is_said() -> None:
    fly = looked(thing=FLAT)
    stands_there(fly, AWAY, high=0.045, drags=5.0, lost=0.05)
    said = fly.no("tip_over", **OVER, yaw=90)
    found = re.match(
        r"Not tipped: it came to (\d+) degrees and stood back, past 6[34] it falls by itself\. ",
        said,
    )
    assert found is not None and 5 < float(found[1]) < 30, said
    assert "tip_over` {" not in said, "the numbers were right, so none are better"


def test_fingertips_that_came_off_over_its_top_tipped_nothing_though_nobody_felt_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a practice flight something stopped the hand on its way to feel for the box, which dragged
    on it with less than counts. The answer said that the hand went 15 degrees round, and no more:
    the box lay there as before."""

    async def nobody(*_: Any) -> None:
        return None

    monkeypatch.setattr(tip_over, "_stands", nobody)
    monkeypatch.setattr(tip_over, "SLID_M", 0.0102)  # so far they come in here by some 24 degrees
    fly = looked(thing=FLAT)
    stands_there(fly, AWAY, high=0.045, drags=2.0, lost=0.05)
    said = fly.no("tip_over", **OVER, yaw=90)
    off = r"Not tipped: the fingertips slipped off over its top at (\d+) degrees\. Took "
    found = re.match(off, said)
    assert found is not None and 5 < float(found[1]) < 30, said


class Round:
    """The way round the far edge of a flat box 13 cm wide and 5 high that is pushed to the left,
    and the body that is led along it: where its fingertips are, how far round and how far from
    that edge, and what they feel. It gives way by a millimetre to a newton."""

    way, step_s = np.array([0.0, 1.0, 0.0]), 1 / 15

    def __init__(self) -> None:
        turn = verbs.rotation_of(90, 90, 0)
        self.corner = tip_over._corner(turn, self.way)
        self.arm: Any = SimpleNamespace(at=np.array([0.5, -0.13, 0.035]) - self.corner)
        self.arm.leaves = lambda: (self.arm.at, turn, None)
        self.felt, self.aside = np.zeros(3), 0.0
        side: Any = SimpleNamespace(
            falls=69.0, top=0.05, wide=0.13, ahead=SimpleNamespace(high=0.05, ground=0.0)
        )
        body: Any = self
        self.round = tip_over._Round(body, np.array([0.5, 0.0, 0.0]), self.way, side)
        self.first, self.far = self.round.circle.first, self.round.circle.radius

    def yields(self, push: np.ndarray) -> np.ndarray:
        return 0.001 * push

    def unfelt(self, way: np.ndarray) -> float:
        return self.aside * float(way[1]) ** 2

    def slides(self) -> None:
        """What comes first: it gives way to a level push of 10 N, and the hand rests there."""
        while not self.round.level:
            pushes = self.round.push
            self.felt = -min(pushes, 10.0) * self.way
            self.arm.at = self.arm.at + (0.003 if pushes > 10 else 0.0) * self.way
            assert self.goes() is not None
        while self.round.rest:
            assert self.goes() is not None

    def goes(self) -> Any:
        body: Any = self
        return self.round(body)

    def stands(self, degrees: float, farther: float = 0.0) -> Any:
        """The next step from so far round, and so much farther from the edge than it began: what it
        is sent to there."""
        circle = self.round.circle
        angle = self.first + math.radians(degrees)
        at = circle.middle + (circle.radius + farther) * circle.out(angle)
        self.arm.at = at - self.corner
        return self.goes()


def test_it_goes_round_with_a_share_of_what_made_the_thing_slide_and_so_did_its_edge() -> None:
    it = Round()
    it.slides()
    assert it.round.level == pytest.approx(tip_over.SHARE * 10, rel=0.05)
    assert it.round.circle.middle[1] == pytest.approx(0.003, abs=1e-6)


def test_the_edge_of_what_slides_as_it_comes_up_goes_on_with_it() -> None:
    """Else the hand goes round a point that the box has left behind it, up along its side and off
    over its top. In our practice engine the edge of a light one went on by 13 mm so."""
    it = Round()
    it.slides()
    begins, radius = it.round.circle.middle[1], it.round.circle.radius
    for _ in range(5):
        assert it.stands(10.0, -0.002) is not None
    slid = it.round.circle.middle[1] - begins
    assert slid == pytest.approx(5 * 0.002 * math.cos(it.first + math.radians(10)), rel=0.15)
    assert it.round.circle.radius == radius and it.round.slid == pytest.approx(slid)


@pytest.mark.parametrize(("farther", "share"), [(0.0, 1.0), (0.003, 0.5), (0.005, 0.0)])
def test_a_hand_that_goes_ahead_of_the_thing_waits_for_it(farther: float, share: float) -> None:
    """A flat side is farther from the far edge the higher up on it: by that the hand knows."""
    speeds = []
    for off in (0.0, farther):
        it = Round()
        it.slides()
        speeds.append(float(np.linalg.norm(it.stands(12.0, off).goes)))
    assert speeds[1] == pytest.approx(share * speeds[0], abs=0.002) and speeds[0] > 0.04


def test_it_presses_less_and_less_once_the_thing_should_fall_by_itself_and_not_at_once() -> None:
    """The box trails the hand by some degrees. One was let go at 67 of 69 and fell back."""
    presses = []
    for degrees in (68.0, 69.0 + tip_over.TRAILS_DEG / 2, 69.0 + tip_over.TRAILS_DEG + 1):
        it = Round()
        it.slides()
        it.felt = np.array([0.0, 0.0, -0.01])
        to = it.stands(degrees)
        inward = -it.round.circle.out(it.first + math.radians(degrees))
        presses.append(1000 * float((to.at - it.arm.at) @ inward))
    full, half, none = presses
    assert none == pytest.approx(tip_over.EASES * it.round.level, abs=0.15)
    assert none < half < full and half == pytest.approx((full + none) / 2, rel=0.35)


@pytest.mark.parametrize("numb", [False, True])
def test_a_thing_that_the_hand_does_not_feel_there_has_not_left_it(numb: bool) -> None:
    """In our practice engine a box was at 46 degrees and rising as the arm came to where it feels
    nothing from the side. The hand took that for a box that had stood back, and let it fall."""
    it = Round()
    it.slides()
    it.felt = np.array([0.0, 0.0, -6.0])
    for degrees in (20.0, 22.0, 24.0, 26.0, 28.0):
        assert it.stands(degrees) is not None
    it.felt, it.aside = np.zeros(3), float(numb)
    went = [it.stands(30.0 + n) for n in range(tip_over.LEFT_STEPS + 1)]
    assert (went[-1] is None) is not numb
    assert it.round.stood_back is not numb


def test_one_jolt_is_not_taken_for_the_weight_of_the_thing() -> None:
    """In our practice engine the arm met a box with 10 N as it came up to it. From then on every
    lull was a box that had stood back, and a tip that went well was over at 17 degrees."""
    it = Round()
    it.slides()
    for degrees, drags in (
        (5.0, 1.0),
        (6.0, 12.0),
        (7.0, 1.0),
        (8.0, 1.2),
        (9.0, 1.0),
        (10.0, 0.9),
    ):
        it.felt = np.array([0.0, 0.0, -drags])
        assert it.stands(degrees) is not None
    assert it.round.most == pytest.approx(1.0, rel=0.1)
    it.felt = np.zeros(3)
    assert all(it.stands(11.0 + n) is not None for n in range(tip_over.LEFT_STEPS + 1))
    assert not it.round.stood_back


@pytest.mark.parametrize("comes", [False, True])
def test_it_gives_up_where_it_has_come_no_farther_round_for_a_second(comes: bool) -> None:
    it = Round()
    it.slides()
    it.felt = np.array([0.0, 0.0, -2.0])
    each = tip_over.STALLS_DEG / (tip_over.STALLS_STEPS - 2) if comes else 0.0
    went = [it.stands(15.0 + each * n, 0.004) for n in range(3 * tip_over.STALLS_STEPS)]
    if comes:
        assert all(went) and not it.round.ends
        return
    assert went.index(None) == tip_over.STALLS_STEPS
    assert it.round.ends == "it came to 15 degrees and no farther: it slides on instead"


def test_where_the_hand_feels_no_push_what_it_was_sent_with_counts_until_it_goes_on() -> None:
    it = Round()
    it.aside = 1.0
    sent = []
    while not it.round.level:
        sent.append(it.round.push)
        if it.round.push > 6:  # slides from there on
            it.arm.at = it.arm.at + 0.001 * it.way
        assert it.goes() is not None
    slid = min(push for push in sent if push > 6)
    assert it.round.level == pytest.approx(tip_over.SHARE * slid, rel=0.3) and sent[-1] > slid + 1


@pytest.mark.parametrize("way", ["on", "aside"])
def test_a_push_to_the_side_is_sent_farther_ahead_where_the_arm_has_little_hold(way: str) -> None:
    """A third to a half of it comes through there. Away from the robot nothing changes."""
    q, at, turn = [0.0, 0.05, 0.0, -2.0, 0.0, 2.05, 0.8], np.array([0.45, 0.0, 0.1]), np.zeros(4)
    arm = verbs.Arm(0.0, at, turn, at, turn, closure=1.0, closed=True, q=np.array(q))
    push = np.array([1.0, 0.0, 0.0] if way == "on" else [0.0, 1.0, 0.0])
    ctx: Any = None
    bodies = [Body(ctx, one, one, True) for one in (arm, replace(arm, loose=True))]
    held, loose = (float(body.yields(push) @ push) for body in bodies)
    assert loose == pytest.approx(held if way == "on" else held / 0.4, rel=0.25)
    assert [round(body.unfelt(push), 3) for body in bodies] == [0.0, float(way == "aside")]


def test_what_does_not_give_at_all_is_heavy_or_fixed() -> None:
    fly = looked(thing=FLAT)
    stands_there(fly, AWAY, high=0.045, pushed=10**6)
    said = fly.no("tip_over", **OVER, yaw=90)
    assert "it did not give at 25 N, so it weighs over 2 kg or is fixed. Took " in said, said


@pytest.mark.parametrize("thing", [TALL, ((0.5, -0.025, 0.09), (0.09, 0.05, 0.18), 0.0)])
def test_how_wide_it_lies_then_is_said_where_that_is_too_wide_for_the_hand(thing: Any) -> None:
    fly = looked(thing=thing)
    if thing is TALL:
        assert " mm wide then" not in fly.ok("tip_over", **OVER)
        return
    said = fly.ok("tip_over", **OVER, yaw=90)
    assert re.search(
        r"By the looks it lies (8[5-9]|9[0-4]) mm wide then, and over its longer side (4[5-9]|"
        r"5[0-4])\. Look what became of it\.",
        said,
    ), said


def pressed(steps: int) -> tuple[Pilot, list[bool]]:
    """An open hand beside what tips over. From the first touch on its wrist reads for so many steps
    as with something thin in the hand, and then as with nothing: what it read, step by step."""
    fly = tips_over(AWAY, high=0.13)
    wall, feel, met, read = fly.arm.wall, fly.arm.reads.feel, [], []

    def pushes(point: np.ndarray) -> np.ndarray:
        held = wall(point)
        if np.any(held != point):
            met.append(held)
        return held

    def misreads(*row: Any) -> None:
        feel(*row)
        if met:
            read.append(len(read) < steps)
            fly.arm.reads.pinches = read[-1]

    fly.arm.wall, fly.arm.reads.feel = pushes, misreads
    return fly, read


@pytest.mark.parametrize("steps", [4, 8, 12, 16])
def test_what_pushes_on_shut_tips_is_nothing_that_they_can_lose(steps: int) -> None:
    """The push turns the wrist as something thin between the tips does, and reads so for a while.
    In our practice flights 3 of 54 calls ended there, with something "gone" that was never held."""
    fly, read = pressed(steps)
    said = fly.ok("tip_over", x=EDGE[0], y=EDGE[1], z=EDGE[2])
    assert "gone" not in said and re.match(WENT, said), said
    assert read.count(True) == steps


@pytest.mark.parametrize("steps", [40, 400])
def test_a_hand_that_shut_itself_for_a_push_holds_nothing_after_it_either(steps: int) -> None:
    """The wrist may read so up to the end of the call and beyond it."""
    fly, _ = pressed(steps)
    for verb, asked in (("tip_over", OVER), ("move_tool", {"z": 0.3})):
        said = fly.ok(verb, **asked)
        assert "gripper closed at 2 mm, " in said and "something thin" not in said, said


def test_a_hand_that_holds_something_tips_nothing_over() -> None:
    fly = holding(0.3)
    sent = len(fly.arm.sent)
    assert fly.no("tip_over", x=0.5, y=0.1, z=0.0).startswith("Not moved: the hand holds something")
    assert len(fly.arm.sent) == sent


# ── take ─────────────────────────────────────────────────────────────────────────────────────


def above(**arm: Any) -> Pilot:
    """The open hand 8 cm above something that stands there."""
    fly = Pilot(SolvedArm("joint", **arm))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    return fly


@pytest.mark.parametrize(
    ("kilos", "lean", "weighs"),
    [
        (0.05, {}, "weighs under 200 g"),
        (0.4, {}, "carries about 0.4 kg"),
        (1.5, {"lean": 0}, "carries about 1.5 kg"),
    ],
)
def test_what_is_taken_hangs_in_the_hand_and_is_weighed(
    kilos: float, lean: dict[str, float], weighs: str
) -> None:
    fly = above(kilos=kilos, thing_mm=36, stands=True)
    said = fly.ok("take", z=0.04, **lean)
    assert re.match(rf"Closed on 36 mm at \(.*\), lifted 3 cm, {weighs}.*, took \d\.\d s\. T", said)
    assert fly.arm.point[2] == pytest.approx(0.07, abs=0.006)


def test_what_is_heavy_stays_where_it_stands_until_somebody_names_a_lean() -> None:
    """In our practice flights the next take after one out of which it had slipped held in 19 of 98,
    and 101 of 118 that failed were at things of 0.45 kg and more."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    said = fly.ok("take", z=0.04)
    assert re.match(
        r"Closed on 36 mm at \(0\.500, -0\.100, 0\.04\d\), not lifted: it weighs about 0\.9 kg, "
        r"if not more, or something holds it down\. It is back where it was, in the closed hand\.",
        said,
    ), said
    over = 'From right here it can be set over by `hop` {"x": .., "y": ..}, the tool point where it'
    assert (
        f"{over} is to stand, 8 cm on at the most, and look. Onto, into or over something " in said
    )
    assert "With lean 0 `take` lifts it all the same. " in said and "lean 30" not in said
    assert fly.arm.grips and fly.arm.point == pytest.approx([0.5, -0.1, 0.04], abs=0.005)
    assert fly.no("take", x=0.6, z=0.04).startswith("Not moved: the hand is closed on something.")
    said = fly.ok("take", z=0.04, lean=30)
    assert "lifted 5 cm, leaning 30 degrees" in said and "carries about 0.9 kg" in said
    assert "grips here" not in said


def test_over_a_kilogram_the_answer_names_the_push_too_for_what_stands_high() -> None:
    """Named after the hop, which is what goes from right here, and only from that weight on."""
    push = "If it stands over 20 cm high, `push` is surer where the ground on its way is free: "
    said = above(kilos=1.4, thing_mm=36, stands=True).ok("take", z=0.04)
    assert ", not lifted: it weighs about 1.4 kg, " in said and push in said, said
    assert said.index("`hop`") < said.index(push) < said.index("With lean 0 `take` lifts it all ")
    assert "`push`" not in above(kilos=0.9, thing_mm=36, stands=True).ok("take", z=0.04)


def test_a_hand_that_is_closed_on_what_is_heavy_leans_with_it_from_there() -> None:
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    said = fly.ok("take", z=0.04)
    onto = ' Onto, into or over something it goes in one, from 20 cm off or nearer: with "z", '
    assert f'{onto}"each_cm" 20 and "over_cm" 3 more than a wall is high. ' in said, said
    assert "leaning 30 degrees" in fly.ok("take", lean=30)
    assert "which `set_down` levels" in fly.ok("carry", y=0.1, z=0.2)


def test_what_does_not_come_free_is_pushed_from_the_same_weight_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "`push`" not in stays(0.006).no("take", z=0.04, lean=0)
    monkeypatch.setattr("roboglot_robolab.movements.take.PUSHED_KG", 0.5)  # this arm reads 0.6
    said = stays(0.006).no("take", z=0.04, lean=0)
    assert "it can be set over by `hop` " in said and "way is free: open, go behind it" in said


def test_a_hand_that_leans_already_lifts_what_is_heavy_as_it_is() -> None:
    """One finger is partly under it then, and nothing slides out."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("move_tool", y=0.1, pitch=45, yaw=90, roll=90)
    assert "lifted 3 cm, carries about 0.9 kg" in fly.ok("take", z=0.04)


@pytest.mark.parametrize(
    ("kilos", "turn"), [(0.3, {}), (1.2, {"pitch": 45, "yaw": 90, "roll": 90})]
)
def test_what_turns_the_wrist_by_itself_is_no_weight_and_no_push(
    kilos: float, turn: dict[str, float]
) -> None:
    """By all seven joints 2 N pushed where a carry ended, and a hand that leans bore 100 g less."""
    fly = above(kilos=kilos, thing_mm=36, stands=True, wrist=WRIST)
    fly.ok("move_tool", y=0.1, **turn)
    assert f"lifted 3 cm, carries about {kilos} kg" in fly.ok("take", z=0.04)
    assert "felt no touch" in fly.ok("carry", x=0.55, y=0.0, z=0.25)


@pytest.mark.parametrize("own", [THIN, (-20.0, 45.0, 30.0)])
def test_something_thin_is_taken_and_carried_and_set_down(own: tuple[float, ...]) -> None:
    """Of which the fingers read nothing. By them the hand held nothing, and by its wrist, which
    was not sent against that turn, it got nowhere."""
    fly = above(kilos=0.4, thing_mm=1, stands=True, wrist=own)
    fly.ok("move_tool", yaw=30)
    said = fly.ok("take", z=0.04)
    assert said.startswith("Closed on something thin at (0.500, -0.100, 0.04"), said
    assert "lifted 3 cm, carries about 0.4 kg" in said
    said = fly.ok("carry", x=0.55, y=0.05, z=0.25, yaw=0)
    assert "felt no touch" in said and "on something thin" in said
    assert fly.arm.point == pytest.approx([0.55, 0.05, 0.25], abs=0.003)
    fly.arm.wall = floor(0.18)
    said = fly.ok("set_down")
    assert re.search(r"stopped from below with the tool point at \(0\.5\d\d, 0\.050, 0\.18", said)
    assert fly.arm.point[:2] == pytest.approx([0.55, 0.05], abs=0.003)


def test_a_hand_that_is_stopped_right_before_its_point_closes_there_and_says_so() -> None:
    fly = above(kilos=0.4, thing_mm=36, wall=floor(0.048))
    said = fly.ok("take", z=0.04)
    assert said.startswith("Something stopped it 0.8 cm before the point, closed on 36 mm at (")
    assert "lifted 3 cm, carries about 0.4 kg" in said
    assert fly.no("take", z=0.04).startswith("Not moved: the hand is closed on something.")


@pytest.mark.parametrize(
    ("space", "to", "wall", "said_so", "back"),
    [
        (
            "joint",
            {"z": 0.04},
            floor(0.095),
            r"5\.5 cm before the point, at \(0\.500, -0\.100, 0\.095\), with \d+ N",
            [0.5, -0.1, 0.195],
        ),
        (
            "joint",
            {"z": 0.04},
            floor(0.052),
            r"1\.2 cm before the point, at \(0\.500, -0\.100, 0\.052\), with \d+ N",
            [0.5, -0.1, 0.152],
        ),
        (
            "joint",
            {"y": -0.35},
            beside(-0.2),
            r"15\.0 cm before the point, at \(0\.50\d, -0\.200, 0\.120\), with \d+ N",
            [0.5, -0.2, 0.22],
        ),
        (
            "abs_ik",
            {"z": 0.04},
            floor(0.095),
            r"5\.5 cm before the point, at \(0\.500, -0\.100, 0\.095\)",
            [0.5, -0.1, 0.195],
        ),
    ],
)
def test_a_hand_that_is_stopped_before_its_point_does_not_close(
    space: str, to: dict[str, float], wall: Any, said_so: str, back: list[float]
) -> None:
    """In our practice flights 2 of 78 takes that something had stopped 1 cm or more before the
    point brought something up, and 296 of 531 that nothing had. It goes back far enough to see what
    stands there."""
    fly = Pilot(SolvedArm(space, kilos=0.4, thing_mm=36, wall=wall))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.no("take", **to)
    assert re.match(
        rf"Not closed: something stopped the open hand {said_so}\. No look so far shows what "
        r"stands there\. The hand is open and 10 cm from there, took \d\.\d s\. Look what is there "
        r"now: `robot_observe` \{\}\. ",
        said,
    ), said
    assert "gripper open at 85 mm" in said and "grips here" not in said
    ((at, _),) = verbs._MEMORIES[fly.arm.move_lock].missed  # where it was to close: no grip there
    assert at == pytest.approx(list((dict(x=0.5, y=-0.1, z=0.12) | to).values()))
    fly.arm.wall = lambda point: point
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(back, abs=0.004), "it had gone on pressing"


def test_a_hand_whose_palm_comes_upon_the_thing_closes_there_however_early_that_is() -> None:
    """For a point that is too deep between the fingers. The looks know that the thing reaches up to
    the palm there, and deeper no hand gets."""
    fly = above(kilos=0.4, thing_mm=36, wall=floor(0.095))
    fly.arm.cameras = scene(((0.5, -0.1, 0.068), (0.08, 0.036, 0.136), 0.0), eyes=(FRONT, ABOVE))
    fly.ok("observe")
    said = fly.ok("take", z=0.04)
    start = "Its palm came upon the thing 5.5 cm before the point, closed on 36 mm at (0.500, "
    assert said.startswith(start) and "lifted 3 cm, carries about 0.4 kg" in said, said


@pytest.mark.parametrize(
    ("height", "said_so"),
    [
        (
            0.095,
            r"Not closed: .*, with \d+ N\. By {}\. The hand is open and 10 cm from there, took ",
        ),
        (0.048, r"Something stopped it 0\.8 cm before the point, where by {}, closed on 36 mm at "),
    ],
)
def test_what_stopped_early_or_late_is_told_where_a_look_knew_of_it(
    height: float, said_so: str
) -> None:
    tall = (0.5, -0.19, 0.1), (0.3, 0.1, 0.2), 0.0  # 4 cm to the right of where the hand goes
    stands = r"the looks so far the [a-z ]+ would stand in what is \d cm to its right, at \(.*\), "
    for looked, touched in ((True, False), (False, False), (True, True)):
        fly = above(kilos=0.4, thing_mm=36, wall=floor(height))
        fly.arm.cameras = scene(tall, eyes=(FRONT, ABOVE))
        if looked:
            fly.ok("observe")
        if touched:
            fly.ok("gripper", action="close")
            fly.ok("gripper", action="open")
        said, knows = fly("take", z=0.04, anyway=True).summary, looked and not touched
        told = re.match(said_so.format(stands + r"up to z 0\.(?:19|20)\d"), said)
        assert (told is not None) is knows and ("by the looks" in said.lower()) is knows, said


def test_tips_that_stand_on_the_table_just_before_the_point_close_all_the_same() -> None:
    fly = above(kilos=0.4, thing_mm=30, wall=floor(0.044))
    assert "carries about 0.4 kg" in fly.ok("take", z=0.04)


def test_a_hand_that_closed_on_nothing_does_not_lift_and_opens_out_of_the_way() -> None:
    """It went up with nothing, stayed shut where the thing had been, and the look after it showed
    the hand: 20 of 85 answers after that in a test only cleared that up."""
    fly, heights = above(thing_mm=0), list[float]()

    async def beside() -> None:
        heights.append(float(fly.arm.point[2]) if fly.arm.closed else 0.0)

    fly.arm.beside = beside
    said = fly.no("take", z=0.04)
    assert re.match(
        r"Nothing hangs in the hand: closed on nothing at \(0\.500, -0\.100, 0\.04\d\), so it did "
        r"not lift\. The hand is open and 10 cm from there, took \d\.\d s\. Look what is there ",
        said,
    ), said
    assert max(heights) < 0.05 and "gripper open at 85 mm" in said and "grips here" not in said
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.14], abs=0.005)
    fly.arm.beside, fly.arm.thing_mm, fly.arm.kilos = None, 36, 0.4
    assert "carries about 0.4 kg" in fly.ok("take", z=0.04), "and the hand is ready for the next"


def test_a_grip_that_failed_here_before_is_told_as_such() -> None:
    """In our practice flights one more such grip brought something up in 4 of 26 tries, and one
    elsewhere or turned otherwise in 17 of 44."""

    def takes(ok: bool = False, **to: float) -> str:
        fly.ok("gripper", action="open")
        fly.ok("move_tool", z=0.12, **to)
        return (fly.ok if ok else fly.no)("take", z=0.04)

    fly, again = above(thing_mm=0, kilos=0.4), "grips here, within 3 cm and turned alike"
    assert again not in fly.no("take", z=0.04)
    assert f"That makes 2 {again}, that brought nothing up" in takes(x=0.515)
    assert f"That makes 3 {again}" in takes(x=0.5, yaw=10)
    assert again not in takes(yaw=60)
    assert again not in takes(x=0.58, yaw=0)
    assert f"That makes 4 {again}" in takes(x=0.505, yaw=0)
    fly.arm.thing_mm = 36
    assert again not in takes(ok=True, x=0.5)
    fly.arm.thing_mm = 0
    assert again not in takes(x=0.5), "something came up there since, so what lies there is new"


def test_what_slips_out_on_the_lift_was_not_taken() -> None:
    fly = Pilot(Loses("joint", kilos=0.5, thing_mm=36))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.17)
    said = fly.no("take", lift_cm=10)
    assert re.match(
        r"Nothing hangs in the hand: closed on 36 mm at \(.*, 0\.17\d\), its fingers "
        r"ran shut [2-4] cm further up\. The hand is open and 1\d cm from there, took ",
        said,
    ), said
    assert "gripper open at 85 mm" in said and "grips here" not in said
    fly.ok("move_tool", x=0.51, z=0.17)
    fly.arm.kilos, fly.arm.thing_mm = 0.5, 36
    said = fly.no("take", lift_cm=10)
    assert "That makes 2 grips here, within 3 cm and turned alike, that brought nothing up" in said


@pytest.mark.parametrize(
    "way", [("carry", {"y": 0.1, "z": 0.3}), ("move_tool", {"z": 0.3}), ("gripper", {})]
)
def test_a_hand_that_has_lost_what_it_held_is_empty_whatever_its_wrist_reads_then(
    way: tuple[str, dict[str, float]],
) -> None:
    """What pushed on the arm after that read as something thin between the fingers, and the next
    `take` was refused, since the hand was closed on something."""
    fly = Pilot(Loses("joint", kilos=0.5, thing_mm=36))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.17)
    fly.ok("gripper", action="close")
    verb, asked = way
    if verb != "gripper":
        assert "gap went from 36" in (said := fly.no(verb, **asked)) or "is gone" in said, said
    fly.arm.above, fly.arm.thing_mm = 9.0, 1.0  # type: ignore[attr-defined]
    fly.arm.wrist = np.array([0.0, 0.0, 0.0, 0.0, *THIN])
    fly.ok("wait", seconds=1.0)
    said = fly("take", x=0.5, y=0.1, z=0.15).summary
    empty = said.startswith("Opened the hand, which was shut on nothing, ")
    assert empty is (verb != "gripper"), said
    assert empty or said.startswith("Not moved: the hand is closed on something. "), said


def test_something_thin_that_slips_out_on_the_lift_is_told_by_the_wrist() -> None:
    fly = Pilot(Loses("joint", kilos=0.1, thing_mm=1, wrist=THIN))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.17)
    said = fly.no("take", lift_cm=10)
    assert re.match(
        r"Nothing hangs in the hand: closed on something thin at \(.*\), its wrist read nothing "
        r"thin between the fingers any more [3-6] cm further up\. The hand is open and 1\d cm ",
        said,
    ), said


def test_what_slips_out_after_the_lift_was_not_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """The arm had weighed it by then, and the answer told that weight as hanging in the hand."""
    fly, stands, stood = above(kilos=0.9, thing_mm=36, stands=True), Body.still, [0, 0]

    async def still(body: Body) -> np.ndarray:
        stood.pop()
        if not stood:
            fly.arm.kilos, fly.arm.thing_mm = 0.0, 0.0
        return await stands(body)

    monkeypatch.setattr(Body, "still", still)
    said = fly.no("take", z=0.04, lean=0)
    assert re.match(
        r"Nothing hangs in the hand: closed on 36 mm at \(.*\), it slipped out after the lift, "
        r"[45] cm further up\. The hand is open and (9|10) cm from there, took ",
        said,
    ), said
    monkeypatch.undo()
    assert "hangs" not in fly.ok("wait", seconds=1) and fly.arm.load_n == 0


class Sticks(SolvedArm):
    """One whose fingers stand still on nothing until the hand has gone up a little, as some do in
    RoboLab's own hand. By the end of a short lift they have shut on it, and not lifted it yet."""

    firm, low = (38.0, 0.9), math.inf

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        self.low = min(self.low, float(self.point[2])) if self.closed else math.inf
        if self.point[2] > self.low + 0.008:
            self.thing_mm = self.firm[0]
        if self.point[2] > self.low + 0.018:
            self.kilos = self.firm[1]


@pytest.mark.parametrize(
    ("kilos", "came"),
    [
        (
            0.9,
            r"the fingers shut on to 38 mm as it rose, not lifted: it weighs about 0\.9 kg, .* It "
            r"is back where it was, in the closed hand",
        ),
        (
            0.3,
            r"lifted 3 cm, on the way the gap went from 52 to 38 mm, carries about 0\.3 kg, took",
        ),
    ],
)
def test_fingers_that_shut_on_as_they_weighed_weigh_once_more(kilos: float, came: str) -> None:
    """The first time they had not got it yet, so something of 1 kg was taken for light."""
    fly = Pilot(Sticks("joint", thing_mm=52))
    fly.arm.firm = 38.0, kilos
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.ok("take", z=0.04)
    assert re.match(rf"Closed on 52 mm at \(0\.500, -0\.100, 0\.04\d\), {came}", said), said
    assert fly.arm.point[2] == pytest.approx(0.04 if kilos > 0.6 else 0.07, abs=0.004)


def test_what_is_firm_in_the_hand_is_weighed_by_one_short_lift() -> None:
    fly, heights = above(kilos=0.9, thing_mm=36, stands=True), list[float]()

    async def beside() -> None:
        heights.append(float(fly.arm.point[2]) if fly.arm.closed else 0.0)

    fly.arm.beside = beside
    fly.ok("take", z=0.04)
    assert 0.05 < max(heights) < 0.06


@pytest.mark.parametrize(("over", "lift_cm"), [(0.03, None), (0.05, 15)])
def test_what_turns_out_heavy_on_the_way_up_is_set_back_at_once(
    over: float, lift_cm: float | None
) -> None:
    """It was weighed as light, since a part of it stood on the ground still, say."""
    fly = Pilot(Loses("joint", kilos=0.3, thing_mm=36))
    fly.arm.above, fly.arm.left = 0.04 + over, (0.9, 36.0)
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    heights: list[float] = []

    async def beside() -> None:
        heights.append(float(fly.arm.point[2]) if fly.arm.closed else 0.0)

    fly.arm.beside = beside
    said = fly.ok("take", z=0.04, lift_cm=lift_cm)
    back = r"set it back from [4-9] cm up, where it bore more than at first, not lifted: it weighs"
    assert re.search(rf", {back} about 0\.9 kg, ", said), said
    assert max(heights) < 0.04 + over + 0.05, "it went on up with it"
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.04], abs=0.004) and fly.arm.grips


class Stays(SolvedArm):
    """Shut, its fingers slide up and down on something that stays where it is, and that takes some
    force each way: so many newtons as millimetres here."""

    rubs = 0.0

    def _step(self, target: np.ndarray) -> None:
        self.wall, self.before = self._slid, self.point
        super()._step(target)

    def _slid(self, point: np.ndarray) -> np.ndarray:
        if not self.grips:
            return point
        goes = float(point[2] - self.before[2])
        less = self.rubs * (1.0 - math.exp(-self.step_s / self.lag))
        went = math.copysign(max(0.0, abs(goes) - less), goes)
        return np.array([*point[:2], self.before[2] + went])


PUSHED = r"It does not hang free: up to \d+ N push up on the hand after the lift and 1 cm down "


@pytest.mark.parametrize(
    ("rubs", "why", "goes_on"),
    [
        (0.00125, PUSHED, "An end or a side of it still stands, or it is fixed and the pads slid "),
        (0.006, PUSHED, " kg, but it did not come along: the pads slid on it, or something holds "),
        (
            0.012,
            r"It does not come along: the hand got no further than 4 cm up\.",
            "An end or a side of it still stands, or it is fixed and the pads slid on it. Took ",
        ),
    ],
)
def test_fingers_that_slide_on_something_that_stays_have_taken_nothing(
    rubs: float, why: str, goes_on: str
) -> None:
    """On the way up it reads as a weight, which only the way down tells from one. What rubs with
    little more than 1 N is told by the hand that stands: on its way down it trails by more."""
    fly = Pilot(Stays("joint", thing_mm=16))
    fly.arm.rubs = rubs
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.no("take", z=0.04, lean=0)
    assert re.match(why, said), said
    assert "Before that: closed on 16 mm at (" in said and "gripper closed at 16 mm" in said
    assert goes_on in said, said
    if "An end or a side" in said:
        [params] = map(json.loads, re.findall(r"`robot_run_verbs` (\{.*\})\. ", said))
        assert params == {"steps": [{"verb": "set_down"}, {"verb": "observe"}]}


def stays(rubs: float) -> Pilot:
    """The open hand over something that does not come along, and pushes up on it by so much."""
    fly = Pilot(Stays("joint", thing_mm=16))
    fly.arm.rubs = rubs
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    return fly


class Tips(Stays):
    """Something light whose far end still stands for as long as the pads are lower than `free`."""

    rubs, free = 0.00125, 0.15

    def _slid(self, point: np.ndarray) -> np.ndarray:
        return point if self.point[2] > self.free else super()._slid(point)


def tipping(free: float = 0.15, **arm: Any) -> Pilot:
    """The open hand over that, 8 cm above where it closes on it."""
    fly = Pilot(Tips("joint", **{"thing_mm": 16, "kilos": 0.3, **arm}))
    fly.arm.free = free
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    return fly


@pytest.mark.parametrize("asked", [{}, {"lean": 0}, {"lift_cm": 5}])
def test_what_still_stands_on_one_end_goes_straight_on_up_until_it_hangs_free(
    asked: dict[str, float],
) -> None:
    """In RoboLab's own hand such things turned between the pads on that way and stayed in it. In
    our practice flights an answer that said to put them down sent the pilot round in circles."""
    fly = tipping()
    said = fly.ok("take", z=0.04, **asked)
    up = r", lifted 20 cm, as an end of it still stood [46] cm up, carries about 0\.[34] kg, took "
    assert re.search(up, said) and " push up on it" not in said, said
    assert fly.arm.point == pytest.approx([0.5, -0.1, 0.24], abs=0.01) and fly.arm.grips


def test_what_still_does_not_hang_free_as_high_as_a_lift_goes_is_to_be_put_down() -> None:
    fly = tipping(free=1.0)
    said = fly.no("take", z=0.04, lean=0)
    assert "It does not hang free: up to " in said and " still stands, or it is fixed and " in said
    assert fly.arm.point[2] == pytest.approx(0.24, abs=0.015)
    [params] = map(json.loads, re.findall(r"`robot_run_verbs` (\{.*\})\. ", said))
    assert params == {"steps": [{"verb": "set_down"}, {"verb": "observe"}]}


def test_what_bears_down_as_heavy_once_it_hangs_free_is_set_back() -> None:
    """While its far end stands the arm bears a part of it alone."""
    fly = tipping(kilos=0.4)
    heavier = fly.arm._step

    def step(target: np.ndarray) -> None:
        fly.arm.kilos = 0.9 if fly.arm.point[2] > fly.arm.free else 0.4
        heavier(target)

    fly.arm._step = step
    said = fly.ok("take", z=0.04)
    assert re.search(
        r", set it back from [12]\d cm up, where it bore more than at first, not lifted: ", said
    ), said
    assert fly.arm.point[2] == pytest.approx(0.04, abs=0.01) and fly.arm.grips


def test_what_counts_as_taken_and_is_still_pushed_up_is_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In our practice flights an end still stood in 30 of 250 takes that were told as done, and no
    answer had a word of it."""
    monkeypatch.setattr("roboglot_robolab.movements.take.STAYS_N", 7.0)  # this arm says 5
    said = stays(0.00125).ok("take", z=0.04, lean=0)
    assert re.search(
        r", took \d\.\d s\. But [2-6] N still push up on it, as where an end of it stands on "
        r"something: look how it hangs before it goes across\. Tool point \(",
        said,
    ), said
    assert " push up on it" not in above(kilos=0.4, thing_mm=36, stands=True).ok("take", z=0.04)


def test_the_grip_counts_though_the_answer_names_what_goes_next() -> None:
    fly = stays(0.00125)
    fly.no("take", z=0.04, lean=0)
    fly.ok("gripper", action="open")
    said = fly.no("take", z=0.04, lean=0)
    assert "still stands, or it is fixed" in said and "That makes 2 grips here, " in said


def test_what_did_not_come_along_as_it_was_weighed_is_not_told_as_heavy() -> None:
    """What the arm reads there is how hard it rubs between the pads."""
    fly = Pilot(Stays("joint", thing_mm=16))
    fly.arm.rubs = 0.006
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.ok("take", z=0.04)
    stays = r", not lifted: it reads 0\.\d kg, but it did not come along: the pads slid on it, or "
    assert re.search(f"{stays}something holds it that no look shows\\. It is back where it", said)
    assert "lean" not in said, said


def test_what_is_held_by_its_wall_and_turns_with_it_is_told_from_what_is_too_heavy() -> None:
    """The wall lies along the pads then, which are far nearer to each other than they closed."""

    class Turns(Stays):
        def _step(self, target: np.ndarray) -> None:
            super()._step(target)
            if self.grips and self.point[2] > 0.06:
                self.thing_mm = 6.0

    fly = Pilot(Turns("joint", thing_mm=28))
    fly.arm.rubs = 0.0035
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.no("take", z=0.04)
    assert re.match(
        r"It does not hang free: up to \d+ N push up .*\. It seems to have turned until its wall ",
        said,
    )
    assert "lies along the pads, 28 mm apart as they closed and 6 mm now, and its other " in said
    assert "and take it by its wall, the hand leaning as that: `robot_run_verbs` {" in said


def test_as_wide_as_open_it_is_known_by_its_weight_alone() -> None:
    assert "carries about 0.5 kg" in above(thing_mm=83, kilos=0.5).ok("take", z=0.04)
    said = above(thing_mm=83, kilos=0.05).no("take", z=0.04)
    wide = r"its fingers are 83 mm apart, as wide as open, and nothing of 200 g or more hangs there"
    assert re.match(rf"Nothing hangs in the hand: closed on 83 mm at \(.*\), {wide}, 4 cm ", said)


def test_a_hand_that_ran_wholly_shut_holds_nothing_whatever_pulls_at_it() -> None:
    """In a practice flight what stood beside such a hand pushed on it, that read as 200 g, and the
    answer was that it had taken something."""
    said = above(thing_mm=0, hung=0.3).no("take", z=0.04)
    assert re.match(
        r"Nothing hangs in the hand: closed on nothing at \(.*\), so it did not lift\. ", said
    ), said


@pytest.mark.parametrize(
    ("hung", "pulls"),
    [
        (0.0, "and the wrist reads nothing thin between them"),
        (
            0.3,
            r"the wrist reads nothing thin between them, and something of about 0\.3 kg hangs on "
            r"the hand, or holds it down or back",
        ),
    ],
)
def test_where_the_wrist_has_yet_to_tell_what_is_thin_it_lifts_and_says_what_it_read_then(
    hung: float, pulls: str
) -> None:
    class Asks(SolvedArm):
        low = math.inf

        async def get_state(self) -> Any:
            state = await super().get_state()
            self.low = min(self.low, float(self.point[2])) if self.closed else math.inf
            if self.closed and self.point[2] < self.low + 0.03:
                state.extras["pinches"] = None
            return state

    fly = Pilot(Asks("joint", thing_mm=0, hung=hung))
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    said = fly.no("take", z=0.04)
    assert re.match(
        r"Nothing hangs in the hand: closed to 2 mm at \(.*, 0\.04\d\), its fingers "
        rf"are 2 mm apart, {pulls}, [34] cm further up\. The hand is open and 10 cm from there, ",
        said,
    ), said


# ── set_down ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("kilos", "above"), [(0.2, 0.07), (1.0, 0.07), (0.5, 0.0)])
def test_what_is_held_is_let_go_where_it_stands_by_a_still_hand(kilos: float, above: float) -> None:
    fly = holding(kilos)
    foot = fly.arm.point[2]
    if above:
        fly.ok("move_tool", z=float(foot) + above)
    seen: list[tuple[bool, float, float]] = []

    async def beside() -> None:
        arm = fly.arm
        ahead = float(np.linalg.norm(arm.commanded[:3] - arm.tool[:3]))
        seen.append((arm.closed, float(arm.point[2]), ahead))

    fly.arm.beside = beside
    said = fly.ok("set_down")
    down = re.match(r"It was stopped from below with .* at \(.*\), (\d\.\d) cm down, ", said)
    assert down and abs(float(down[1]) - 100 * above) < 0.5
    assert ", opened to 85 mm, drew back 8 cm, took " in said
    assert said.count("Nothing of 200 g or more hangs on the hand: look whether it stands.") == 1
    let_go = next(i for i, (closed, *_) in enumerate(seen) if not closed)
    heights = [height for _, height, _ in seen[let_go - 2 : let_go + 1]]
    assert max(heights) - min(heights) < 0.001, "it still moved as it opened"
    assert abs(heights[-1] - foot) < 0.004 and seen[let_go - 1][2] < 0.004, "it still pressed"


@pytest.mark.parametrize(("off", "told"), [(-0.04, ", 4 cm over that z"), (0.0, ""), (0.03, "")])
def test_to_a_height_that_is_known_it_goes_quickly_and_stands_as_softly(
    off: float, told: str
) -> None:
    fly = holding(0.5)
    foot = float(fly.arm.point[2])
    took = []
    for given in ({}, {"z": foot + off}):
        fly = holding(0.5)
        fly.ok("move_tool", z=foot + 0.2)
        pressed: list[float] = []

        async def beside(fly: Pilot = fly, pressed: list[float] = pressed) -> None:
            arm = fly.arm
            if not arm.closed:
                pressed.append(float(np.linalg.norm(arm.commanded[:3] - arm.tool[:3])))

        fly.arm.beside = beside
        said = fly.ok("set_down", down_cm=25, **given)
        down = re.match(
            r"It was stopped from below with .* at \(.*\), (\d+\.\d) cm down(.*?), op", said
        )
        assert down and abs(float(down[1]) - 20) < 0.5
        assert down[2] == (told if given else "")
        assert pressed[0] < 0.004, "it still pressed"
        took.append(float(re.search(r"took (\d+\.\d) s", said)[1]))
    assert took[1] < took[0] - 1.5


def test_at_a_height_that_was_named_too_high_it_is_not_let_go() -> None:
    fly = holding(0.5)
    foot = float(fly.arm.point[2])
    fly.ok("move_tool", z=foot + 0.15)
    said = fly.no("set_down", z=foot + 0.06)
    assert said.startswith("Not let go: it felt no touch on 13 cm down. Something thin may have ")
    assert " slid up between the fingers, so look where its lower end is. Tool point (" in said
    said = fly.no("set_down", z=foot + 0.08)
    assert said.startswith("Not moved: the tool point is more than 4 cm under that z.")
    assert "gripper closed at 36 mm" in said


def test_what_something_stops_far_over_the_height_that_was_named_is_not_let_go() -> None:
    fly = holding(0.5)
    foot = float(fly.arm.point[2])
    fly.ok("move_tool", z=foot + 0.15)
    said = fly.no("set_down", z=foot - 0.07)
    assert said.startswith("Not let go: something stopped it from below with the tool point at (")
    assert re.search(
        r"\), 1[45] cm down and still [78] cm over that z\. An end of it may stand there, or a "
        r"part of it on something higher\. Go up and look how it hangs: `robot_run_verbs` \{",
        said,
    ), said
    assert "gripper closed at 36 mm" in said
    assert float(np.linalg.norm(fly.arm.commanded[:3] - fly.arm.tool[:3])) < 0.004, "it presses"
    assert ", opened to 85 mm, drew back 8 cm, took " in fly.ok("set_down")


def test_on_the_quick_part_of_the_way_down_the_arm_folds_for_the_slow_one() -> None:
    """There are many ways to fold it for each pose, and from the one it had come to 3 cm over the
    height it could go on by 5 cm of the 7. It said so down there, with the thing in its hand."""
    fly = Pilot(SolvedArm("joint", thing_mm=66, kilos=0.35))
    fly.ok("move_tool", x=0.72, y=0.429, z=0.2, yaw=31, pitch=60, roll=26)
    fly.ok("move_tool", z=0.065)
    fly.ok("gripper", action="close")
    fly.ok("carry", x=0.34, y=0.24, z=0.42)
    fly.arm.wall = floor(0.062)
    said = fly.ok("set_down", z=0.065)
    assert re.match(
        r"It was stopped from below with the tool point at \(0\.34\d, 0\.2[34]\d, 0\.06\d\), "
        r"3[56]\.\d cm down, opened to 85 mm, ",
        said,
    ), said


def test_where_the_arm_gets_no_lower_it_says_so_before_it_moves_and_names_what_goes() -> None:
    def held() -> Pilot:
        fly = Pilot(SolvedArm("joint", thing_mm=36, kilos=0.3))
        fly.ok("move_tool", x=0.3, y=0.0, z=0.35, yaw=-45, pitch=60)
        fly.ok("gripper", action="close")
        return fly

    fly = held()
    stood = fly.arm.point.copy()
    said = fly.no("set_down", z=0.05)
    told = re.match(
        r"Not moved: straight down from here the arm gets no lower than z (0\.[12]\d\d), as it is "
        r"folded now\. It goes with the hand turned to pitch (\d\d) first, or from x (0\.\d+), "
        r"y (0(?:\.\d+)?)\. Tool point \(",
        said,
    )
    assert told is not None, said
    assert np.array_equal(fly.arm.point, stood)
    low, pitch, x, y = (float(one) for one in told.groups())
    for first in ({"pitch": pitch}, {"x": x, "y": y}):
        fly = held()
        fly.ok("move_tool", **first)
        fly.arm.wall = floor(0.05)
        assert fly.ok("set_down", z=0.05).startswith("It was stopped from below with ")
    # and where it gets as low as that, it looks no lower than it can
    for asked in ({"z": low + 0.04}, {"down_cm": 30}):
        said = held().no("set_down", **asked)
        nothing = r"Not let go: it felt no touch on 1[3-6] cm down, and the arm gets no lower "
        assert re.match(rf"{nothing}there\. Something thin may ", said), said


class Presses(SolvedArm):
    """One whose pads lose what they hold by and by, once it has come to stand on something."""

    lowered = touched = False

    def _stands(self, point: np.ndarray) -> np.ndarray:
        there = super()._stands(point)
        self.touched |= self.lowered and bool(np.any(there != point))
        return there

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        if self.touched and self.grips:
            self.thing_mm = max(0.0, self.thing_mm - 3.0)
            self.closure = self.held


@pytest.mark.parametrize("under", [0.0, 0.07])
def test_what_is_pressed_out_by_and_by_as_it_touches_is_gone(under: float) -> None:
    """The answer said of an empty hand that it had not let go, or that it had."""
    fly = holding(0.5, Presses)
    foot = float(fly.arm.point[2])
    fly.ok("move_tool", z=foot + 0.15)
    fly.arm.lowered = True  # type: ignore[attr-defined]
    said = fly.no("set_down", z=foot - under)
    assert re.match(
        r"What the hand held is gone, 1[45] cm further down\. It opened all the same and drew back "
        r"8 cm: look where it lies\. Tool point ",
        said,
    ), said
    assert "gripper open at 85 mm" in said


def test_what_touches_nothing_is_not_let_go() -> None:
    fly = holding(0.5)
    fly.ok("move_tool", z=0.25)
    said = fly.no("set_down", down_cm=6)
    assert said.startswith("Not let go: it felt no touch on 6 cm down. Something thin may have ")
    assert "gripper closed at 36 mm" in said


def test_an_open_hand_says_what_still_hangs_on_it() -> None:
    fly = Pilot(SolvedArm("joint", hung=0.4, wall=floor(0.1)))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.14)
    said = fly.no("set_down", turn=60)
    assert (
        "turned 60 degrees, drew back " in said and "about 0.4 kg still hangs on the hand" in said
    )


def test_a_finger_that_a_wall_holds_up_at_first_is_out_all_the_same() -> None:
    fly = holding(0.2)
    foot = float(fly.arm.point[2])
    fly.ok("move_tool", z=foot + 0.1)
    under = fly.arm.wall

    def bowl(point: np.ndarray) -> np.ndarray:
        """Its wall, as far as 5 cm up, holds the hand 8 mm beside once that opens in it."""
        x, y, z = under(point)
        inside = not fly.arm.closed and z < foot + 0.05
        return np.array([x, min(y, -0.108) if inside else y, z])

    fly.arm.wall = bowl
    said = fly.ok("set_down", down_cm=15)
    assert ", drew back 8 cm, took " in said and "got no further" not in said


def test_a_hand_that_cannot_turn_so_far_does_not_let_go() -> None:
    fly = holding(0.5)
    fly.ok("move_tool", z=0.12, yaw=180)
    said = fly.no("set_down", turn=-90)
    assert said.startswith("Stopped, since from here the arm cannot go on: ")
    assert "the wrist runs out of turn" in said
    assert "Before that: it was stopped from below with the tool point at (" in said
    assert "gripper closed at 36 mm" in said
    assert "turned 90 degrees, drew back 8 cm" in fly.ok("set_down", turn=90)


# ── push ─────────────────────────────────────────────────────────────────────────────────────


class Slides:
    """Something that stands in the way of a hand that goes along `way`, and rubs on what it stands
    on, and on the hand, which it holds as high as that touched it."""

    def __init__(self, at: float, newtons: float, way: tuple[float, float] = (0, -1)) -> None:
        self.at, self.newtons, self.way = at, newtons, np.array([*way, 0.0])
        self.height: float | None = None

    def __call__(self, point: np.ndarray) -> np.ndarray:
        """In a step the arm comes nearer by a share of what is left, and it gives way to a newton
        by about a millimetre: so far it can be behind before the thing slides."""
        into = float(point @ self.way) - self.at
        if into < 0:
            return point
        self.height = point[2] if self.height is None else self.height
        behind = 0.001 * self.newtons * (1 - math.exp(-1 / 15 / kinematics.LAG_S))
        self.at += max(0.0, into - behind)
        held = point - (float(point @ self.way) - self.at) * self.way
        return np.array([held[0], held[1], self.height])


@pytest.mark.parametrize("newtons", [1.5, 6, 18])
@pytest.mark.parametrize("speed", [0.04, 0.12])
def test_what_is_pushed_goes_as_far_as_it_was_told_light_or_heavy(
    newtons: float, speed: float
) -> None:
    thing = Slides(-0.02, newtons)
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    fly.arm.wall = thing
    said = fly.ok("push", y=-0.3, by_cm=8, speed=speed)
    found = re.match(
        r"Touched at \(.*\), went (\d\.\d) cm on from there with (\d+) N, up to \d+, took ", said
    )
    assert found is not None, said
    assert point_in(said) == pytest.approx([0.5, 0.02, 0.25], abs=0.003 + speed / 15)
    assert float(found[1]) == pytest.approx(8, abs=0.5)
    assert thing.at == pytest.approx(0.06, abs=0.008), said
    assert float(found[2]) == pytest.approx(newtons, abs=0.35 * newtons + 1)


class Lifts(Slides):
    """Something on which the hand goes up by so much of the way it pushes it, or that leaves the
    hand as high as it is sent."""

    def __init__(self, at: float, much: float | None) -> None:
        super().__init__(at, 12)
        self.first, self.much = at, much

    def __call__(self, point: np.ndarray) -> np.ndarray:
        held = super().__call__(point)
        if self.height is None:
            return held
        by = None if self.much is None else self.much * (self.at - self.first)
        return np.array([*held[:2], point[2] if by is None else self.height + by])


@pytest.mark.parametrize(
    ("much", "to", "climbs"), [(0.7, {}, True), (0.2, {}, False), (None, {"z": 0.5}, False)]
)
def test_a_push_says_how_far_the_hand_climbed_and_not_how_far_it_was_sent_up(
    much: float | None, to: dict[str, float], climbs: bool
) -> None:
    """What rubs too hard to slide tips up, and the hand goes up on it. That it went 8 cm on reads
    then as if the thing had."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    fly.arm.wall = Lifts(-0.02, much)
    said = fly("push", y=-0.3, by_cm=8, **to).summary
    went = re.search(r"ouched at \(.*, 0\.\d+\), went (\d\.\d) cm on from there with ", said)
    assert went is not None and float(went[1]) > 7, said
    found = re.search(r" The hand rose (\d) cm: it climbed on the thing, or tipped it up\. ", said)
    assert (found is not None) is climbs, said
    assert not found or abs(float(found[1]) - 100 * (fly.arm.point[2] - 0.25)) < 1, said


def test_a_push_that_felt_no_touch_says_too_how_far_the_hand_climbed() -> None:
    """In two practice flights the hand went up by 4 cm on what it had tipped over, and the answer
    was that it had touched nothing."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)

    def rises(point: np.ndarray) -> np.ndarray:
        return np.maximum(point, [-1.0, -1.0, 0.25 + 0.4 * np.clip(-point[1], 0.0, 0.1)])

    fly.arm.wall = rises
    said = fly.no("push", y=-0.12)
    assert said.startswith("Felt no touch on 20 cm, took "), said
    assert " The hand rose 4 cm: it climbed on the thing, or tipped it up. " in said, said


def test_a_push_goes_to_its_point_and_not_short_of_it_by_what_it_pushes_with() -> None:
    thing = Slides(-0.02, 15)
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    fly.arm.wall = thing
    said = fly.ok("push", y=-0.05)
    assert said.startswith("Touched at ")
    assert fly.arm.point[1] == pytest.approx(-0.05, abs=0.005), said
    assert fly.no("move_tool", y=-0.12, speed=0.1).startswith("NOT reached, "), "which this is for"


def test_a_push_that_goes_away_from_the_arm_presses_nothing_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pushed back, an arm that is stretched out gives way downwards too, and what it rubs on would
    be held down by that, the harder the further it is pushed."""
    felt: list[np.ndarray] = []
    real = Body.felt.fget
    assert real is not None
    monkeypatch.setattr(Body, "felt", property(lambda body: felt.append(real(body)) or felt[-1]))
    thing = Slides(0.45, 12, (1, 0))
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.4, y=0.0, z=0.05)
    fly.arm.wall = thing
    said = fly.ok("push", x=0.65, by_cm=8)
    assert said.startswith("Touched at ")
    pushes = np.array(felt[-12:-2])
    assert np.all(pushes[:, 0] < -8) and np.abs(pushes[:, 2]).max() < 2.5, pushes


@pytest.mark.parametrize("high", [0.008, 0.012])
def test_a_push_gives_way_to_what_lifts_the_hand_and_does_not_hold_it_down(
    high: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Up onto a board, with a thing on it. A hand that kept its height pressed on it all the way,
    and on our practice engine it stuck there in 8 of 18 pushes."""
    felt: list[np.ndarray] = []
    real = Body.felt.fget
    assert real is not None
    monkeypatch.setattr(Body, "felt", property(lambda body: felt.append(real(body)) or felt[-1]))
    thing = Slides(-0.06, 12)

    def board(point: np.ndarray) -> np.ndarray:
        up = 0.05 + high * np.clip((0.06 - point[1]) / 0.05, 0.0, 1.0)
        return np.maximum(thing(point), [-1.0, -1.0, up])

    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.12, z=0.05, pitch=55, yaw=-90)
    fly.arm.wall = board
    said = fly.ok("push", y=-0.3, by_cm=8)
    down = np.array(felt[-12:-2])[:, 2]
    assert np.abs(down).max() < 5, (said, down)


@pytest.mark.parametrize(("high", "tells"), [(0.25, True), (0.15, False)])
def test_a_push_says_that_the_hand_went_up_on_what_is_tall(high: float, tells: bool) -> None:
    """From 3 cm on it says so of all. What is tall tips sooner."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.05)
    fly.arm.cameras = scene(((0.5, -0.07, high / 2), (0.08, 0.1, high), 0.0), eyes=(FRONT, ABOVE))
    fly.arm.wall = Lifts(-0.02, 0.25)
    fly.ok("observe")
    said = fly.ok("push", y=-0.3, by_cm=8)
    rose = " The hand rose 2 cm, and what is tall tips where it is pushed higher up: go back and "
    assert (rose + "down again before you push on. " in said) is tells, said


def test_a_push_gives_up_at_what_was_named_and_says_how_far_it_came() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    fly.arm.wall = Slides(-0.02, 60)
    said = fly.no("push", y=-0.3, by_cm=8, most_n=20)
    assert re.match(r"Stopped at most_n: touched at \(.*\), went 0\.\d cm on from there ", said), (
        said
    )
    assert " It does not move at 20 N, so it weighs over 1 kg or is fixed. " in said
    stood = fly.arm.point.copy()
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(stood, abs=0.003), "it had gone on pressing"


def stands_fast(x: float, way: tuple[float, float], pitch: int = 90) -> tuple[Pilot, str]:
    """A push from there at something 4 cm ahead that does not give way."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=x, y=0.0, z=0.05, pitch=pitch)
    start = fly.arm.point.copy()
    fly.arm.wall = Slides(float(start @ [*way, 0.0]) + 0.04, 1e6, way)
    return fly, fly.no("push", x=x + 0.2 * way[0], y=0.2 * way[1], by_cm=8)


@pytest.mark.parametrize("x", [0.26, 0.5])
def test_what_stands_fast_ends_a_push_near_the_base_and_far_out(x: float) -> None:
    fly, said = stands_fast(x, (1, 0))
    assert re.match(r"Stopped at most_n: touched at \(.*\), went -?0\.\d cm on from there", said)
    assert fly.arm.point[0] == pytest.approx(x + 0.04, abs=0.01), said


def test_a_push_that_gives_up_says_that_the_hand_pressed_down_too() -> None:
    """A pilot took such a stop for a false alarm, raised most_n to 80 and tried five times. The
    push was real, and near its base this arm presses down harder than on."""
    _, said = stands_fast(0.26, (1, 0))
    assert (
        " The hand also pressed down hard, which holds a thing fast or tips it, and a higher "
        "most_n does not help. With the fingertips ahead (pitch 55) it goes better. "
    ) in said
    assert "also pressed down" not in stands_fast(0.5, (0, 1))[1]


def test_a_push_with_its_fingertips_ahead_is_not_told_to_put_them_there() -> None:
    _, said = stands_fast(0.34, (1, 0), pitch=55)
    assert "The hand also pressed down hard" in said and "fingertips ahead" not in said


@pytest.mark.parametrize(("yaw", "along"), [(0, True), (90, False)])
def test_a_push_says_when_the_fingers_close_along_its_way(yaw: float, along: bool) -> None:
    """They do so from left and right at yaw 0, and from front and back at yaw 90."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25, yaw=yaw)
    fly.arm.wall = Slides(-0.02, 5)
    assert ("The fingers close along this way" in fly.ok("push", y=-0.3, by_cm=5)) is along


def test_a_push_that_ends_at_its_point_before_its_way_is_gone_says_so() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    fly.arm.wall = Slides(-0.02, 5)
    said = fly.ok("push", y=-0.03, by_cm=10)
    assert "It ended at the point, 5 cm short of by_cm." in said
    assert "short of by_cm" not in fly.ok("push", y=-0.3, by_cm=4)


@pytest.mark.parametrize(("until", "goes"), [(0.02, (4.0, 6.0)), (0.0545, (7.4, 8.7))])
def test_what_pushes_back_no_more_is_not_pushed_on(until: float, goes: tuple[float, float]) -> None:
    """It fell over, or went ahead, or the hand went past it: on the way, or just before the end."""
    thing = Slides(-0.02, 6)
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    fly.arm.wall = lambda point: thing(point) if thing.at < until else point
    said = fly.no("push", y=-0.3, by_cm=8)
    assert said.startswith("Look: nothing pushes back any more, so it fell over, went ahead or ")
    found = re.search(r"\. Touched at \(.*\), went (\d\.\d) cm on from there with ", said)
    assert found is not None and goes[0] < float(found[1]) < goes[1], said


@pytest.mark.parametrize("off", [-1.6, 1.0])
def test_a_push_counts_from_what_the_hand_read_before_it_touched(
    off: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So much a shut hand read in free air, in what others recorded of RoboLab's own arm. What is
    light and comes along was gone then, and what was gone was not."""
    real, shift = Body.felt.fget, np.array([0.0, off, 0.0])
    assert real is not None
    monkeypatch.setattr(Body, "felt", property(lambda body: real(body) + shift))

    def pushed(until: float) -> Any:
        thing, fly = Slides(-0.02, 1.5), Pilot(SolvedArm("joint"))
        assert fly("move_tool", x=0.5, y=0.08, z=0.25).ok
        fly.arm.wall = lambda point: thing(point) if thing.at < until else point
        return fly("push", y=-0.3, by_cm=8)

    along, gone = pushed(1.0), pushed(0.02)
    assert along.ok and re.search(r", went (7\.[5-9]|8\.\d) cm on .* with [12] N", along.summary)
    assert gone.summary.startswith("Look: nothing pushes back any more, "), gone.summary


@pytest.mark.parametrize(("inertia", "before"), [(0.0, 0.005), (3.0, 0.01)])
def test_what_is_touched_while_the_arm_gathers_speed_is_not_gone(
    inertia: float, before: float
) -> None:
    """It holds the arm back, so its touch is told only once the arm goes as fast as it was told.
    What the hand read until then was the push of the thing, and counted from that it was gone."""
    fly = Pilot(SolvedArm("joint", inertia=inertia))
    fly.ok("move_tool", x=0.5, y=0.02 + before, z=0.25)
    fly.arm.wall = Slides(-0.02, 4.5)
    said = fly.ok("push", y=-0.3, by_cm=8)
    assert re.search(r", went (7\.[5-9]|8\.\d) cm on .* with [34] N", said), said


def test_an_arm_that_feels_nothing_does_not_say_that_nothing_was_there() -> None:
    fly = Pilot(SolvedArm("abs_ik"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    assert "This arm does not feel what it pushes." in fly.ok("push", y=-0.02)


def test_a_push_at_nothing_says_so() -> None:
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.25)
    said = fly.no("push", y=-0.12, speed=0.2)
    assert re.match(r"Felt no touch on 20 cm, took \d\.\d s\. Tool point \(", said), said
    assert fly.arm.point[1] == pytest.approx(-0.12, abs=0.01)
    assert fly.no("push").startswith("Not moved: the tool point is there already.")


PUSHED = (0.5, -0.07, 0.04), (0.08, 0.1, 0.08), 0.0
"""It is pushed towards where y is less, by a hand that comes from where y is more."""


def low_beside(*things: Any, up: float = 0.0) -> Pilot:
    """The hand low beside it, after a look at it and at these, with all of it `up` so far."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.05 + up)
    (x, y, z), size, yaw = PUSHED
    fly.arm.cameras = scene(((x, y, z + up), size, yaw), *things, eyes=(FRONT, ABOVE))
    fly.arm.wall = Slides(-0.02, 6)
    fly.ok("observe")
    return fly


def ends_after(centimetres: float, high: float) -> Any:
    """Something so high, on which it stands, and which ends so far behind it."""
    return (0.5, 0.28 - centimetres / 100, high / 2), (0.8, 0.8, high), 0.0


def test_a_push_leaves_alone_what_would_fall_over_the_end_of_the_ground_unless_anyway() -> None:
    fly = low_beside(ends_after(6, 0.1), up=0.1)
    sent = len(fly.arm.sent)
    said = fly.no("push", y=-0.3, by_cm=14)
    found = re.match(
        r"Not moved: by the looks it would push the thing 14 cm on, and after (\d+) cm the ground "
        r"ends, so it would fall\. This keeps it on: `push` (\{.*?\})\. With anyway true it goes ",
        said,
    )
    assert found is not None and 5 <= int(found[1]) <= 8, said
    assert len(fly.arm.sent) == sent
    told = f"By the looks before, after {found[1]} cm the ground ends: look what became of it."
    assert told in fly.ok("push", y=-0.3, by_cm=14, anyway=True)
    keeps = json.loads(found[2])
    assert keeps == {"y": -0.3, "by_cm": pytest.approx(int(found[1]) + 2, abs=1)}
    assert low_beside(ends_after(6, 0.1), up=0.1).ok("push", **keeps).startswith("Touched at (")


def test_what_is_open_counts_with_its_far_wall_and_not_only_with_the_near_one() -> None:
    """A look shows no more of it as one than its nearest wall. In our practice flights such a thing
    was pushed 15 cm over the end of the table without a word."""

    def walls(high: float) -> list[Any]:
        """20 cm deep, from y -0.02 on, and open above."""
        sides = [((x, -0.12, high + 0.04), (0.01, 0.2, 0.08), 0.0) for x in (0.4, 0.6)]
        return [*sides, ((0.5, -0.215, high + 0.04), (0.2, 0.01, 0.08), 0.0)]

    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.5, y=0.08, z=0.15)
    near, ground = ((0.5, -0.025, 0.14), (0.2, 0.01, 0.08), 0.0), ends_after(18, 0.1)
    fly.arm.cameras = scene(near, *walls(0.1), ground, eyes=(FRONT, ABOVE))
    fly.arm.wall = Slides(-0.02, 6)
    fly.ok("observe")
    said = fly.no("push", y=-0.4, by_cm=20)
    found = re.match(
        r"Not moved: by the looks it would push the thing 20 cm on, and after (\d+) cm the ground "
        r"ends, so it would fall\. This keeps it on: ",
        said,
    )
    assert found is not None and 7 <= int(found[1]) <= 9, said
    assert fly.ok("push", y=-0.4, by_cm=5).startswith("Touched at (")


@pytest.mark.parametrize(("z", "behind"), [(0.13, False), (0.097, True)])
def test_fingertips_that_would_pass_over_the_thing_are_sent_down_first(
    z: float, behind: bool
) -> None:
    """They rub over its top then, and a push of 1 or 2 N reads as if something light went along.
    What stands higher behind it is not its top."""
    fly = low_beside(*([((0.5, -0.27, 0.1), (0.2, 0.04, 0.2), 0.0)] if behind else []))
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", z=z)
    fly.ok("observe")
    said = fly.no("push", y=-0.3, by_cm=8)
    found = re.match(
        r"Not moved: by the looks the fingertips would pass over it, at z (.*?), and its top is at "
        r"0\.0[78]\d\. First down: `move_tool` (\{.*?\}), then push level\. With anyway true ",
        said,
    )
    assert found is not None, said
    assert float(found[1]) == pytest.approx(z - verbs.TIP_M, abs=0.003)
    fly.ok("move_tool", **json.loads(found[2]))
    fly.arm.wall = Slides(-0.02, 6)
    fly.ok("observe")
    assert fly.ok("push", y=-0.3, by_cm=8).startswith("Touched at (")
    assert point_in(fly.ok("wait", seconds=0.1))[2] == pytest.approx(0.044, abs=0.004)


def test_a_push_past_all_that_stands_there_does_not_set_out() -> None:
    """In our practice flights 27 pushes felt no touch, and took 34 s of the longest flight."""
    fly = low_beside()
    fly.arm.wall = lambda point: point
    fly.ok("move_tool", x=0.35, y=0.08)
    fly.ok("observe")
    sent = len(fly.arm.sent)
    said = fly.no("push", y=-0.3, by_cm=8)
    assert re.match(
        r"Not moved: by the looks nothing stands on that way, and the nearest thing is 1[0-2] cm "
        r"to its (left|right), at \(0\.4[56]\d, -0\.\d+, 0\.\d+\)\. With anyway true it goes as ",
        said,
    ), said
    assert " to its left, " in said and len(fly.arm.sent) == sent
    said = fly.no("push", y=-0.3, by_cm=8, anyway=True)
    assert said.startswith("Felt no touch on 38 cm") and "It went anyway, though by the " in said


def test_a_push_goes_where_less_than_half_of_the_thing_comes_over_the_end() -> None:
    said = low_beside(ends_after(6, 0.1), up=0.1).ok("push", y=-0.3, by_cm=9)
    assert re.search(r" By the looks before, after [5-8] cm the ground ends: look ", said), said
    assert "ends" not in low_beside(ends_after(6, 0.1), up=0.1).ok("push", y=-0.3, by_cm=4)
    # a step down to the next thing is no end
    assert "ends" not in low_beside(ends_after(6, 0.02), up=0.02).ok("push", y=-0.3, by_cm=14)


def test_what_a_push_shoves_the_thing_against_is_told_and_does_not_stop_it() -> None:
    block = (0.5, -0.2, 0.05), (0.06, 0.04, 0.1), 0.0
    said = low_beside(block).ok("push", y=-0.3, by_cm=8)
    assert re.search(
        r" By the looks before, after [56] cm something stands at \(0\.\d\d, -0\.1[78]\), up to z "
        r"0\.10: look what became of it\.",
        said,
    ), said
    assert "something stands" not in low_beside(block).ok("push", y=-0.3, by_cm=4)
    aside = (0.62, -0.2, 0.05), (0.06, 0.04, 0.1), 0.0
    assert "something stands" not in low_beside(aside).ok("push", y=-0.3, by_cm=8)


def test_a_push_that_no_look_shows_goes_as_before() -> None:
    fly = low_beside(ends_after(6, 0.1), up=0.1)
    assert "By the looks" not in fly.ok("push", y=-0.3, by_cm=4)
    # it has touched the thing by now, and nobody has looked since
    assert "By the looks" not in fly.ok("push", y=-0.3, by_cm=14)


# ── carry ────────────────────────────────────────────────────────────────────────────────────


def test_it_does_not_set_out_where_the_looks_show_something_on_its_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`over.in_the_way` has it from the pictures. It is asked about all of the way, up and then
    across, with the hand as it is to be turned there."""
    asked: list[Any] = []

    def shows(_: Any, way: Any, **__: Any) -> str:
        asked.append(way)
        return "what stands at (0.55, 0.10) is 0.30 m high."

    monkeypatch.setattr("roboglot_robolab.movements.carry.in_the_way", shows)
    fly = holding(0.3)
    stood = fly.arm.point.copy()
    said = fly.no("carry", x=0.6, y=0.2, z=0.25, yaw=30)
    assert said.startswith("Not moved: what stands at (0.55, 0.10) is 0.30 m high.")
    assert fly.arm.point == pytest.approx(stood, abs=1e-6)
    [(here, up, across)] = asked
    assert here[0] == pytest.approx(stood, abs=0.003)
    assert up[0] == pytest.approx([*stood[:2], 0.25], abs=0.003)
    assert across[0] == pytest.approx([0.6, 0.2, 0.25])
    turned = verbs.angle_between(here[1], across[1])
    assert math.degrees(turned) == pytest.approx(30, abs=1)


@pytest.mark.parametrize("lean", [{}, {"lean": 0}])
def test_what_would_slide_out_on_the_way_is_not_carried_and_the_answer_names_the_hop(
    lean: dict[str, float],
) -> None:
    """In our practice flights 22 of 27 such ways lost it, and the small LLM began one of them eight
    times running."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, **lean)
    stood = fly.arm.point.copy()
    said = fly.no("carry", x=0.6, y=0.1, z=0.2)
    assert said.startswith(
        "Not moved: it weighs about 0.9 kg, and in a hand that does not lean 22 "
    )
    hops = [(one["x"], one["y"]) for one in ready(said)]
    each = ((0.533, -0.033), (0.567, 0.033), (0.6, 0.1))
    assert hops == [pytest.approx(one, abs=0.004) for one in each]
    assert "Low hops lose less, once it stands and only as far as a wall: `robot_run_" in said
    said = fly.no("carry", z=0.2)
    assert "`hop`" not in said and "With lean 0 it goes all the same." in said, "straight up"
    assert fly.arm.point == pytest.approx(stood, abs=0.002)
    assert "20 cm across" in fly.ok("carry", y=0.1, z=0.2, lean=0), "who names it means it"


@pytest.mark.parametrize("lean", [{}, {"lean": 0}])
def test_the_hops_that_carry_names_go_there_from_the_closed_hand(lean: dict[str, float]) -> None:
    """The first of them begins where `take` has left the hand: closed on what stands, or with it
    hanging a little higher, and that one lowers it first."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, **lean)
    told = [fly.ok("hop", **one) for one in ready(fly.no("carry", x=0.6, y=0.1, z=0.2))]
    assert ["owered it 3 cm until it stood, closed on 36 mm, " in said for said in told] == [
        bool(lean),
        False,
        False,
    ], told
    assert fly.arm.point == pytest.approx([0.6, 0.1, 0.04], abs=0.02) and not fly.arm.closed


@pytest.mark.parametrize("kilos", [0.3, 1.5])
@pytest.mark.parametrize("speed", [0.1, 0.4])
def test_what_is_held_goes_up_and_then_across_and_touches_nothing(
    kilos: float, speed: float
) -> None:
    """From where it stands, though the arm does not know its weight yet and it stands fast until
    the arm bears it. Across it goes level, at the height that was asked for."""
    fly = holding(kilos, inertia=1.0, lag=0.155)
    points: list[np.ndarray] = []

    async def beside() -> None:
        points.append(fly.arm.point.copy())

    fly.arm.beside = beside
    said = fly.ok("carry", x=0.6, y=0.2, z=0.25, speed=speed)
    assert re.match(r"20 cm up, 32 cm across, took \d\.\d s, felt no touch; carries about ", said)
    assert fly.arm.point == pytest.approx([0.6, 0.2, 0.25], abs=verbs.ARRIVED_M)
    for x, y, z in points:
        beside = np.hypot(x - 0.5, y + 0.1)  # and by how much the weight bends the arm
        assert z > 0.24 or beside < 0.005 + 0.005 * kilos, "it went across too low"


def test_who_named_a_lean_is_told_to_name_it_again_for_the_way_up() -> None:
    """What is heavy is not carried without one, straight up neither."""
    fly = holding(0.9)
    fly.arm.wall = beside_of_what_is_held(fly.arm, 0.05)
    said = fly.no("carry", x=0.5, y=0.3, z=0.2, lean=0)
    assert " Go straight up before anything else, the lean named again. " in said, said


@pytest.mark.parametrize("speed", [0.1, 0.2, 0.4])
def test_a_carry_ends_at_the_first_touch_and_says_which_way_it_was_pushed(speed: float) -> None:
    fly = holding(0.3)
    fly.arm.wall = beside_of_what_is_held(fly.arm, 0.05)
    said = fly.no("carry", x=0.5, y=0.3, z=0.2, speed=speed)
    found = re.match(
        r"Stopped at the first touch, 1[3-7] cm across, at \(.*\): something pushed right with "
        r"(\d+) N\. What the hand holds may sit askew in it now\. Go straight up before anything "
        r"else\. Before that: 1[45] cm up\. Tool point \(",
        said,
    )
    assert found and int(found[1]) >= 2, said
    met = fly.arm.point.copy()
    assert met[1] == pytest.approx(0.05, abs=0.002)
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(met, abs=0.003), "it had gone on pressing"
    # on the way up it is the same. What is above pushes down, and holds the tool point there
    fly = holding(0.3)
    fly.arm.wall = lambda point: np.minimum(point, [9, 9, 0.17])
    said = fly.no("carry", y=0.3, z=0.3, speed=speed)
    assert re.match(
        r"Stopped at the first touch, 12 cm up, .* pushed (forward and )?down with \d+ N\. ", said
    ), said


@pytest.mark.parametrize(("newtons", "told"), [(1.2, True), (0.4, False)])
def test_a_carry_is_stopped_by_something_light_that_slides_away(newtons: float, told: bool) -> None:
    """A push reads as about three times as hard as it begins. So what never pushes back with more
    than 1.2 N is told, though a touch of 5 N it is not."""
    fly = holding(0.3)
    fly.arm.wall = slides(fly.arm, np.array([0.0, 1.0, 0.0]), 0.05, newtons)
    if not told:
        assert "felt no touch" in fly.ok("carry", x=0.5, y=0.3, z=0.2)
        return
    said = fly.no("carry", x=0.5, y=0.3, z=0.2)
    assert re.match(r"Stopped at the first touch, 1[4-7] cm across, .* pushed right with ", said)


def test_the_push_in_the_answer_is_the_one_that_ended_the_carry() -> None:
    """Something soft pushed on the first part of the way, and gave way by and by. The answer took
    the touch against the middle of all the way before it, and read -13 N from the other side."""
    fly, way = holding(0.3), np.array([0.0, 1.0, 0.0])
    light = slides(fly.arm, way, 0.05, 4.0)

    def wall(point: np.ndarray) -> np.ndarray:
        x, y, z = light(point)
        moves = way @ fly.arm.levers(fly.arm.q)
        soft = 8.0 * float(np.interp(y, [-0.1, -0.09, -0.07, 0.0], [0.0, 1.0, 1.0, 0.0]))
        yields = soft * float(moves @ moves) / kinematics.STIFFNESS_NM if z > 0.17 else 0.0
        return np.array([x, y - yields, z])

    fly.arm.wall = wall
    said = fly.no("carry", x=0.5, y=0.3, z=0.2)
    told = re.match(
        r"Stopped at the first touch, 1[4-6] cm across, at \(.*\): something pushed right with "
        r"(-?\d+) N\. ",
        said,
    )
    assert told is not None and 2 <= int(told[1]) <= 6, said


def beside_of_what_is_held(arm: SolvedArm, y: float) -> Any:
    """Something to the left that ends the way there, once the arm has come up."""
    stands = arm.wall

    def wall(point: np.ndarray) -> np.ndarray:
        point = stands(point)
        return np.array([point[0], min(point[1], y), point[2]])

    return wall


@pytest.mark.parametrize("short_mm", [2, 4, 10, 14])
def test_a_carry_that_ends_against_something_says_so(short_mm: int) -> None:
    """Where the arm slows down no touch is told, so it is asked once more what pushes at the end:
    an arm that is held up by a few millimetres counts as there."""
    fly = holding(0.3)
    fly.arm.wall = beside_of_what_is_held(fly.arm, 0.3 - short_mm / 1000)
    said = fly.no("carry", y=0.3, z=0.2)
    began = "It is at its place, but not free there" if short_mm < 5 else ".* 39 cm across, .*"
    found = re.match(rf"{began}: something pushed right with (\d+) N\. What the hand holds ", said)
    assert found and int(found[1]) >= 2, said
    met, fly.arm.wall = fly.arm.point.copy(), lambda point: point
    fly.ok("wait", seconds=1)
    assert fly.arm.point[1] < met[1] + 0.0005, "it had gone on pressing"


@pytest.mark.parametrize(
    ("reads", "free"), [([4.5, 3.9, 0.4, 0.4], True), ([0.9, 1.2, 1.4, 4.5, 4.5, 4.5], False)]
)
def test_the_end_of_a_carry_is_looked_at_until_it_is_quiet_or_something_stands_there(
    reads: list[float], free: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the first look the hand may still sway, or the arm still come on against what is there."""
    fly, stands, left = holding(0.3), Body.still, list(reads)

    async def still(body: Body) -> np.ndarray:
        await stands(body)
        return np.array([0.0, left.pop(0), 0.0])

    monkeypatch.setattr(Body, "still", still)
    said = fly("carry", y=0.1, z=0.2)
    assert said.ok is free and not left, said.summary
    assert ("but not free there" in said.summary) is not free, said.summary


@pytest.mark.parametrize(("goes_n", "stood_n"), [(-3.0, -3.0), (3.0, 0.0)])
def test_what_the_hand_reads_on_the_way_does_not_stand_at_its_end(
    goes_n: float, stood_n: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RoboLab's own arm reads a push in some carries that nothing makes, at the end as on the way.
    And what an arm trails by, or is ahead by, reads as one that is gone once it stands."""
    fly, felt, still = holding(0.3), Body.__dict__["felt"].fget, Body.still
    goes, stood = np.array([0.0, goes_n, 0.0]), np.array([0.0, stood_n, 0.0])

    async def stands(body: Body) -> np.ndarray:
        await still(body)
        return np.asarray(felt(body) + stood)

    monkeypatch.setattr(Body, "felt", property(lambda body: felt(body) + goes))
    monkeypatch.setattr(Body, "still", stands)
    assert "felt no touch" in fly.ok("carry", y=0.1, z=0.2)
    fly.arm.wall = beside_of_what_is_held(fly.arm, 0.197)
    assert "but not free there: something pushed right with " in fly.no("carry", y=0.2)


def test_what_slips_out_as_the_arm_comes_to_stand_was_not_carried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly, stands = holding(0.5), Body.still

    async def still(body: Body) -> np.ndarray:
        fly.arm.kilos, fly.arm.thing_mm = 0.0, 0.0
        return await stands(body)

    monkeypatch.setattr(Body, "still", still)
    said = fly.no("carry", y=0.3, z=0.2)
    gone = "What the hand held is gone, as the arm came to a stand. Before that: 14 cm up; 40 cm "
    assert said.startswith(gone), said
    monkeypatch.undo()
    assert "hangs" not in fly.ok("wait", seconds=1) and fly.arm.load_n == 0


def test_a_carry_with_nothing_in_the_hand_says_so() -> None:
    fly = Pilot(SolvedArm("joint"))
    assert re.match(r".* cm across, .*felt no touch; the hand is open\. ", fly.ok("carry", y=0.1))
    fly.ok("gripper", action="close")
    said = fly.ok("carry", y=-0.1)
    assert re.match(r"20 cm across, .*felt no touch; the hand is closed on nothing\. ", said), said


def test_a_carry_that_goes_nowhere_or_cannot_be_gone_moves_nothing() -> None:
    fly = holding(0.3)
    fly.ok("move_tool", z=0.2)
    sent = len(fly.arm.sent)
    assert fly.no("carry").startswith("Not moved: the tool point is there already.")
    assert fly.no("carry", x=1.2, z=0.3).startswith("Not moved: ")
    assert len(fly.arm.sent) == sent


def test_a_carry_ends_where_what_was_held_is_gone() -> None:
    fly = holding(0.5, Loses)
    said = fly.no("carry", y=0.2, z=0.4)
    assert re.match(r"What the hand held is gone, \d+ cm up\. Tool point \(", said), said
    stood = fly.arm.point.copy()
    fly.ok("wait", seconds=1)
    assert fly.arm.load_n == 0 and fly.arm.point == pytest.approx(stood, abs=0.003)


@pytest.mark.parametrize(
    ("start", "to", "side", "lower"),
    [
        ({}, {"y": 0.3, "z": 0.25}, "right", (0, -1)),
        ({"x": 0.65, "y": 0.0, "z": 0.2, "yaw": 90}, {"y": 0.4}, "back", (-1, 0)),  # not forward
        ({"z": 0.2, "yaw": 45}, {"z": 0.4}, "back and left", (-0.7, 0.7)),
    ],
)
def test_a_carry_that_leans_has_one_finger_under_what_it_holds_to_its_end(
    start: dict[str, float], to: dict[str, float], side: str, lower: tuple[float, float]
) -> None:
    fly = holding(1.2)
    if start:
        fly.ok("move_tool", **start)
    began, stood = fly.arm.point.copy(), fly.arm.tool[3:].copy()
    seen: list[tuple[float, np.ndarray]] = []

    async def beside() -> None:
        closes = matrix(fly.arm.tool[3:])[:, 1]
        way = float(np.linalg.norm(fly.arm.point[:2] - began[:2]))
        seen.append((way, -np.sign(closes[2]) * closes))

    fly.arm.beside = beside
    said = fly.ok("carry", **to, lean=30)
    levels = f"leaning 30 degrees {side}, which `set_down` levels, took "
    assert re.match(rf".* cm (up|across), {levels}", said), said
    there = [to.get(axis, at) for axis, at in zip("xyz", began, strict=True)]
    assert fly.arm.point == pytest.approx(there, abs=verbs.ARRIVED_M)
    assert angle_between(fly.arm.tool[3:], stood) == pytest.approx(math.radians(30), abs=0.03)
    whole = max(way for way, _ in seen)
    leant = [math.degrees(math.asin(-under[2])) for way, under in seen if way > 0.05]
    assert leant == pytest.approx([30] * len(leant), abs=1.5) and (len(leant) > 20 or whole < 0.01)
    last = seen[-1][1]
    assert -last[2] == pytest.approx(0.5, abs=0.02) and last[:2] @ lower > 0.8


@pytest.mark.parametrize("lean", [0, 30])
def test_a_carry_turns_the_hand_evenly_on_the_way_across_and_not_before(lean: int) -> None:
    """It comes up as it was gripped, which may be between other things, and where it leans, the
    same finger stays the lower one on the whole way across."""
    fly = holding(0.3)
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    async def beside() -> None:
        seen.append((fly.arm.point.copy(), fly.arm.tool[3:].copy()))

    fly.arm.beside = beside
    said = fly.ok("carry", x=0.55, y=0.25, z=0.25, yaw=90, lean=lean)
    assert re.match(r"(19|20) cm up, 35 cm across, ", said), said
    assert ("leaning 30 degrees left and then back, which `set_down` " in said) == bool(lean)
    off = math.degrees(angle_between(fly.arm.tool[3:], verbs.rotation_of(90, 90, 0)))
    assert off == pytest.approx(lean, abs=1.5)
    came = [matrix(turn) for point, turn in seen if point[2] < 0.24]
    assert len(came) > 10 and all(abs(turn[0, 1]) < 0.02 for turn in came)  # it closes along y
    across = [(point[1], matrix(turn)[:, 1]) for point, turn in seen if -0.08 < point[1] < 0.24]
    assert len(across) > 15
    for y, closes in across:
        turned = math.degrees(math.atan2(-closes[0], closes[1]))
        assert turned == pytest.approx(90 * (y + 0.1) / 0.35, abs=4)
        assert math.degrees(math.asin(closes[2])) == pytest.approx(-lean, abs=1.5)


@pytest.mark.parametrize("lean", [0, 30])
def test_what_was_just_gripped_leaves_its_place_slowly_and_nothing_does_after(lean: int) -> None:
    fly = holding(0.3)
    heights: list[float] = []

    async def beside() -> None:
        heights.append(fly.arm.point[2])

    fly.arm.beside = beside
    began = fly.arm.point[2]
    fly.ok("carry", z=0.3, speed=0.4, lean=lean)
    rises = np.diff(heights) * 15
    off = np.array(heights[1:]) < began + 0.02
    assert off.sum() >= 3 and rises[off].max() < 0.11 and rises[~off].max() > 0.35
    assert (rises[:15] < 0.11).sum() < 11, "it began slowly a second time"
    heights.clear()
    fly.ok("carry", z=0.4, speed=0.4, lean=lean)  # it knows by now what it holds
    assert np.diff(heights)[:3].max() * 15 > 0.2


@pytest.mark.parametrize(("kilos", "least", "most"), [(0.4, 0.0, 0.0), (0.9, 0.025, 0.04)])
def test_a_carry_asks_the_looks_with_the_slide_of_what_is_heavy(
    kilos: float, least: float, most: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `SLIDES` counted for its weight, over the time that the way takes."""
    asked = list[float]()

    def passes(*_: Any, slides: float = 0.0, **__: Any) -> str:
        asked.append(slides)
        return ""

    monkeypatch.setattr("roboglot_robolab.movements.carry.in_the_way", passes)
    fly = above(kilos=kilos, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.3, speed=0.4)
    assert len(asked) == 1 and least <= asked[0] <= most, asked


@pytest.mark.parametrize(
    ("kilos", "met", "hops"),
    [
        (0.4, "what stands at (0.50, 0.10) is 0.30 m high.", False),
        (0.9, "what stands at (0.50, 0.10) is 0.30 m high.", True),
        (0.9, "on the way up the hand, or what it holds, would meet what is there.", False),
    ],
)
def test_a_carry_that_stays_names_the_hop_for_what_is_heavy(
    kilos: float, met: str, hops: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over what stands ahead, and not past what it would meet as it goes up."""
    monkeypatch.setattr("roboglot_robolab.movements.carry.in_the_way", lambda *_, **__: met)
    fly = above(kilos=kilos, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    said = fly.no("carry", y=0.2, z=0.3, speed=0.4)
    assert f"Not moved: {met}" in said and "With anyway true" in said
    assert ("beside that, and go over it in one `hop`." in said) is hops, said


def test_a_carry_with_no_way_across_turns_the_hand_at_the_top() -> None:
    fly = holding(0.3)
    said = fly.ok("carry", z=0.25, yaw=-45)
    assert re.match(r"(19|20) cm up, turned there, .* yaw -4\d, ", said), said
    assert angle_between(fly.arm.tool[3:], verbs.rotation_of(-45, 90, 0)) < verbs.ARRIVED_RAD
    assert fly.no("carry", yaw=0).startswith("Not moved: the tool point is there already. `move_t")


def half_round_by(said: str) -> np.ndarray:
    """The turn that an answer says half a turn led through."""
    found = re.search(r" by way of pitch (-?\d+), yaw (-?\d+)(?:, roll (-?\d+))?", said)
    assert found is not None, said
    pitch, yaw, roll = (int(named or 0) for named in found.groups())
    return verbs.rotation_of(yaw, pitch, roll)


@pytest.mark.parametrize(
    ("at", "begins", "asks"),
    [
        ((0.45, 0.09), {"pitch": 0, "yaw": -90}, {"roll": 180}),
        ((0.65, -0.01), {"pitch": 0, "yaw": -77}, {"roll": 180}),
        ((0.45, 0.09), {"yaw": 150}, {"yaw": -30, "lean": 30}),
    ],
)
def test_a_carry_turns_half_round_by_the_side_on_which_the_arm_can(
    at: tuple[float, float], begins: dict[str, float], asks: dict[str, float]
) -> None:
    """Both ways round are as long, and the wrist runs out on the one that a rounding picks."""
    fly = holding(0.3)
    fly.ok("move_tool", x=at[0], y=at[1], z=0.3, **begins)
    began, turns = fly.arm.tool[3:].copy(), watched(fly.arm)
    said = fly.ok("carry", z=0.4, **asks)
    assert re.match(r"\d+ cm up, turned there by way of [^.]*, where nothing is felt, ", said), said
    assert min(angle_between(turn, half_round_by(said)) for turn in turns) < 0.3
    assert angle_between(began, fly.arm.tool[3:]) > math.pi - verbs.HALF_TURN_RAD


def test_a_carry_never_turns_the_plainly_longer_way_round() -> None:
    """The arm could go it, and the thing in the hand would swing where nobody thinks of it."""
    fly = holding(0.3)
    fly.ok("move_tool", x=0.65, y=-0.01, z=0.3, pitch=0, yaw=-77)
    assert fly.no("carry", z=0.4, roll=165).startswith("Not moved: ")
    assert "by way of" in fly.ok("carry", z=0.4, roll=175), "and this is as good as half a turn"


@pytest.mark.parametrize("lean", [0, 30])
def test_a_carry_across_turns_half_round_and_says_by_which_side(lean: int) -> None:
    fly = holding(0.3)
    turns = watched(fly.arm)
    said = fly.ok("carry", x=0.5, y=0.1, z=0.3, yaw=180, lean=lean)
    assert " cm across, the hand turned by way of pitch " in said, said
    assert min(angle_between(turn, half_round_by(said)) for turn in turns) < 0.3


def test_half_a_turn_goes_by_the_side_that_was_laid_out_wherever_the_hand_begins_it() -> None:
    """The arm stands a little off where it was sent, so by then the other way may be shorter."""
    about, to = np.array([-1.0, 0.0, 0.0]), verbs.rotation_of(0, 0, 180)
    for off in (-3, 0, 3):
        begin = np.zeros(3), verbs.rotation_of(0, 0, off), None
        for sign in (1, -1):
            where, _, radians = straight(np.zeros(3), to, sign * about)(begin)
            middle = verbs.rotation_of(0, 0, -90 * sign)
            assert angle_between(where(0.5)[1], middle) == pytest.approx(0, abs=0.03)
            assert angle_between(where(1.0)[1], to) == pytest.approx(0, abs=1e-6)
            assert radians == pytest.approx(math.pi, abs=0.06)


@pytest.mark.parametrize(
    ("to", "goes"),
    [
        ({"x": 0.6, "y": 0.3, "z": 0.25, "lean": 45}, r"with lean (?P<lean>\d+)"),
        ({"x": 0.6, "y": 0.0, "z": 0.25, "pitch": 0, "yaw": 180}, r"without yaw, pitch and roll"),
        ({"x": 0.6, "y": 0.0, "z": 0.9}, r"with z (?P<z>[\d.]+)"),
        ({"x": 0.9, "y": 0.0, "z": 0.25}, r".*with x (?P<x>[\d.]+), y (?P<y>[-\d.]+)"),
    ],
)
def test_a_carry_the_arm_has_no_way_for_is_refused_with_what_goes_instead(
    to: dict[str, float], goes: str
) -> None:
    """What is flown is what was laid out before: up, then across, then straight again."""
    fly = holding(0.3)
    fly.ok("move_tool", x=0.35, y=0.0, z=0.1, yaw=90)
    sent = len(fly.arm.sent)
    said = fly.no("carry", **to)
    found = re.match(rf"Not moved: .*\. It goes {goes}(, or .*)?\. Tool point", said)
    assert found and len(fly.arm.sent) == sent, said
    turn = {"yaw", "pitch", "roll"} if "without" in goes else set()
    named = {name: float(number) for name, number in found.groupdict().items()}
    fly.ok("carry", **{name: n for name, n in to.items() if name not in turn} | named)


def test_a_carry_that_met_something_says_that_the_hand_still_leans() -> None:
    fly = holding(0.3)
    fly.arm.wall = beside_of_what_is_held(fly.arm, 0.05)
    said = fly.no("carry", y=0.3, z=0.2, lean=30)
    assert said.startswith("Stopped at the first touch, 1")
    assert "The hand is leaning 30 degrees right." in said and "pitch 60, " in said
    fly.arm.wall = Edge(fly.arm, slides=True)
    fly.ok("set_down")
    assert angle_between(fly.arm.tool[3:], verbs.rotation_of(0, 90, 0)) < verbs.ARRIVED_RAD


@pytest.mark.parametrize(("x", "yaw"), [(0.5, 0), (0.5, 60), (0.45, 150)])
def test_a_lean_stopped_within_half_a_turn_is_levelled_from_where_it_is(x: float, yaw: int) -> None:
    """Both ways round are as long for the hand as it would stand level too. By the other one what
    is heavy would be swung half round before it is let go of."""
    fly = holding(0.3)
    fly.ok("move_tool", x=x, y=-0.1, z=0.2, yaw=yaw)
    fly.arm.wall = beside_of_what_is_held(fly.arm, 0.0)
    said = fly.no("carry", y=0.1, yaw=yaw - 180, lean=30)
    assert said.startswith("Stopped at the first touch, "), said
    leant, fly.arm.wall = fly.arm.tool[3:].copy(), Edge(fly.arm, slides=True)
    fly.ok("set_down")
    assert angle_between(fly.arm.tool[3:], leant) < math.radians(35)


class Jams(SolvedArm):
    """What it holds meets a wall as the hand turns round, which lets its last joint go no further
    than so many radians from where it began."""

    def __init__(self, space: str, **options: Any) -> None:
        super().__init__(space, **options)
        self.begins, self.most = float(self.q[6]), 1.2

    def _step(self, target: np.ndarray) -> None:
        super()._step(target)
        self.q[6] = np.clip(self.q[6], self.begins - self.most, self.begins + self.most)
        self.tool = kinematics.forward(self.q)


def test_a_lean_jammed_as_the_hand_turns_round_is_levelled_from_where_it_is() -> None:
    fly = holding(0.3, Jams)
    said = fly.no("carry", z=0.2, yaw=180, lean=30)
    assert said.startswith("The arm got no further, as the hand turned, at "), said
    leant, fly.arm.wall = fly.arm.tool[3:].copy(), Edge(fly.arm, slides=True)
    said = fly.no("set_down")  # down as it leans, and there the last degrees are kept from it still
    assert said.startswith("Not let go: something stopped the hand as it levelled, and it "), said
    assert fly.arm.closed and fly.arm.grips
    fly.arm.most = math.inf  # and now what it met is gone
    assert fly.ok("set_down").startswith("It was stopped from below with the tool point at (")
    assert angle_between(fly.arm.tool[3:], leant) < math.radians(50), "its other joints went on"


def tilts(fly: Pilot) -> list[tuple[float, float, bool]]:
    """How high the tool point is after each step from here on, by how many degrees the hand leans
    over one finger, and whether it is shut."""
    seen: list[tuple[float, float, bool]] = []

    async def beside() -> None:
        lean = math.degrees(math.asin(abs(float(matrix(fly.arm.tool[3:])[2, 1]))))
        seen.append((float(fly.arm.point[2]), lean, fly.arm.closed))

    fly.arm.beside = beside
    return seen


class Edge:
    """A table under a box in the hand that ends `low` under the tool point and is `half` a width to
    either side of it: one that leans has a lower edge. That stays where it came to stand, or slides
    as it is drawn."""

    def __init__(self, arm: SolvedArm, low: float = 0.04, *, slides: bool = False) -> None:
        self.arm, self.table, self.low, self.half, self.slides = arm, 0.1, low, 0.018, slides
        self.stands: np.ndarray | None = None
        self.drawn: list[float] = []
        """How far to a side the edge has held the hand back from where it was sent, metres."""

    def __call__(self, point: np.ndarray) -> np.ndarray:
        ahead, closes = matrix(self.arm.tool[3:])[:, :2].T
        edge = point + self.low * ahead - math.copysign(self.half, closes[2]) * closes
        if not self.arm.grips or edge[2] > self.table:
            return point
        moves, up = self.arm.levers(self.arm.q), self.table - edge[2]
        if self.slides:  # as the arm gives way to what only pushes up
            gives = moves @ moves[2]
            return np.asarray(point + up / gives[2] * gives)
        if self.stands is None:
            self.stands = edge[:2].copy()
        off = np.append(self.stands - edge[:2], up)
        self.drawn.append(float(np.linalg.norm(off[:2])))
        return np.asarray(point + off)


def test_a_lean_goes_from_the_lift_to_the_place_where_it_is_set_down() -> None:
    """Of what is heavy every level moment in the air costs some millimetres of the grip. So one
    movement hands the lean to the next, and only what stands is levelled. A hand that leans does
    not hold it for sure: a pilot took such a grip for solid, and the thing came down 4 cm."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    seen = tilts(fly)
    said = fly.ok("take", z=0.04, lean=30)
    assert re.match(
        r"Closed on 36 mm at \(.*\), lifted 5 cm, leaning 30 degrees \w+, carries about 0\.9 kg, "
        r"which may slide out by some 1\d mm a second in motion, though the hand leans, took ",
        said,
    ), said
    assert min(lean for z, lean, shut in seen if shut and z > 0.06) > 28, "it hung level"
    assert seen[-1][1] == pytest.approx(30, abs=1.5) and seen[-1][0] == pytest.approx(
        0.09, abs=0.006
    )
    seen.clear()
    said = fly.ok("carry", x=0.55, y=0.2, z=0.25, yaw=45)
    assert ", leaning 30 degrees " in said and "which `set_down` levels" in said
    assert [lean for _, lean, _ in seen] == pytest.approx([30] * len(seen), abs=1.5)
    fly.arm.wall = Edge(fly.arm, slides=True)
    seen.clear()
    said = fly.ok("set_down", z=0.14)
    assert said.startswith("It was stopped from below with the tool point at (")
    assert point_in(said) == pytest.approx([0.55, 0.2, 0.14], abs=0.009)
    touch = next(i for i, (z, *_) in enumerate(seen) if z < 0.1 + 0.04 * 0.866 + 0.009 + 0.004)
    assert min(lean for _, lean, _ in seen[:touch]) > 28, "it was levelled in the air"
    let_go = next(i for i, (*_, shut) in enumerate(seen) if not shut)
    assert touch < let_go and max(lean for _, lean, _ in seen[let_go - 1 :]) < 5
    assert seen[let_go - 1][0] == pytest.approx(0.14, abs=0.006)
    assert angle_between(fly.arm.tool[3:], verbs.rotation_of(45, 90, 0)) < verbs.ARRIVED_RAD


def test_what_slid_down_in_a_hand_that_leans_is_levelled_where_it_stands() -> None:
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.25)
    fly.arm.wall = Edge(fly.arm, 0.06, slides=True)  # by 2 cm since it was gripped
    seen = tilts(fly)
    said = fly.ok("set_down", z=0.14)
    assert "It was stopped from below" in said
    let_go = next(i for i, (*_, shut) in enumerate(seen) if not shut)
    assert seen[let_go - 1][:2] == pytest.approx((0.16, 0), abs=5) and seen[let_go - 1][0] > 0.155


def test_a_take_leans_over_the_finger_for_which_the_arm_turns_less() -> None:
    """Over the other one it went by the way in, and not once the hand had closed: its joints were
    to swing by up to 1.9 rad there, one of them twice as fast as it can."""
    fly = Pilot(SolvedArm("joint", kilos=0.9, thing_mm=36, stands=True))
    fly.ok("move_tool", x=0.45, y=0.02, z=0.15, yaw=-61)
    began = fly.arm.q.copy()
    assert "lifted 5 cm, leaning 30 degrees forward and left" in fly.ok("take", z=0.05, lean=30)
    assert np.abs(fly.arm.q - began).max() < 1.0


def test_a_thing_is_levelled_over_the_edge_that_it_stands_on() -> None:
    """Held 4 cm over its foot the hand has to go 2 cm to a side for that. Where it did not, a heavy
    thing whose edge did not slide stayed as it stood and rolled out of the hand."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    said = fly.ok("carry", y=0.2, z=0.25)
    lower = 1 if "degrees left" in said else -1
    fly.arm.wall = edge = Edge(fly.arm)
    seen = tilts(fly)
    came = fly.arm.point[1]
    said = fly.ok("set_down", z=0.14)
    assert "It was stopped from below" in said
    let_go = next(i for i, (*_, shut) in enumerate(seen) if not shut)
    assert seen[let_go - 1][:2] == pytest.approx((0.14, 0), abs=3), seen[let_go - 1]
    assert max(edge.drawn) < 0.008, "it pulled at the edge"
    goes = 0.04 * 0.5 + 0.018 * (1 - math.cos(math.radians(30)))
    assert (came - point_in(said)[1]) * lower == pytest.approx(goes, abs=0.006)


def test_a_hand_that_leans_and_touches_nothing_does_not_let_go() -> None:
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.25)
    fly.arm.wall = floor(-0.5)
    said = fly.no("set_down", z=0.14)
    assert said.startswith("Not let go: it felt no touch on ") and "gripper closed" in said


def test_a_leaning_hand_that_is_stopped_far_too_high_says_that_it_leans() -> None:
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.ok("carry", y=0.2, z=0.35)
    fly.arm.wall = floor(0.28)
    said = fly.no("set_down", z=0.14)
    assert "still 14 cm over that z. The hand leans, so a side of it may stand there." in said
    assert "gripper closed at 36 mm" in said and "pitch 60, " in said


@pytest.mark.parametrize("since", ["turned", "let go"])
def test_nobody_levels_a_hand_that_has_turned_or_let_go_since_it_leaned(since: str) -> None:
    """The lean goes with what it was for, and an angle that the pilot asked for stays."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.ok("take", z=0.04, lean=30)
    fly.arm.wall = floor(0.02)
    if since == "turned":
        fly.ok("move_tool", z=0.15, pitch=70, yaw=0, roll=0)
        said = fly.ok("carry", y=0.1, lean=0)
        assert "leaning" not in said and re.search(r"pitch (69|70|71), yaw (0|1|359), ", said), said
    else:
        fly.ok("gripper", action="open")
        fly.ok("gripper", action="close")
        assert "leaning" not in fly.ok("carry", y=0.1, z=0.3)
        assert math.asin(abs(matrix(fly.arm.tool[3:])[2, 1])) == pytest.approx(0.52, abs=0.04)


STANDS = (0.5, -0.1, 0.05), (0.09, 0.036, 0.1), 0.0
"""It stands where `above` has the hand, which closes on it along y."""


def tall(side: int, beside: float = 0.12) -> Any:
    """Something 25 cm high beside that: the open hand has room between the two."""
    return (0.5, -0.1 + side * beside, 0.125), (0.15, 0.05, 0.25), 0.0


@pytest.mark.parametrize(("side", "away"), [(1, "right"), (-1, "left")])
def test_a_take_leans_to_the_side_where_the_hand_has_room(side: int, away: str) -> None:
    """The palm goes to the side of the lower finger. It went by its joints alone: beside something
    tall it leaned over that, pressed on it, and the answer said that nothing hangs free."""
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    fly.arm.cameras = scene(STANDS, tall(side), eyes=(FRONT, ABOVE))
    fly.ok("observe")
    assert f"leaning 30 degrees {away}," in fly.ok("take", z=0.05, lean=30)


def test_a_take_with_room_to_neither_side_says_what_it_leaned_on() -> None:
    fly = Pilot(Stays("joint", thing_mm=36))  # here it is the palm that does not go down again
    fly.arm.rubs = 0.006
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    fly.arm.cameras = scene(STANDS, tall(1), tall(-1), eyes=(FRONT, ABOVE))
    fly.ok("observe")
    said = fly.no("take", z=0.05, lean=30)
    assert re.search(
        r"does not hang free: up to \d+ N push up .* By the looks so far the (palm|wrist) would "
        r"stand in what is \d+ cm .*, up to z 0\.2\d+\. Open here, clear that first, or lean it ",
        said,
    ), said


HANDLE = (0.5, -0.1, 0.014), (0.3, 0.03, 0.028), 0.0
"""It lies along x where `above` has the hand, and that closes across it."""
HEAD = (0.56, -0.1, 0.018), (0.03, 0.14, 0.036), 0.0


@pytest.mark.parametrize("weighed", [False, True])
@pytest.mark.parametrize("lift", [{}, {"lift_cm": 5}])
def test_what_goes_on_beside_the_hand_is_not_pressed_down_as_that_leans(
    monkeypatch: pytest.MonkeyPatch, lift: dict[str, float], weighed: bool
) -> None:
    """A tool with a wide head that lies there. The hand went up by what its own lower finger went
    down, so one end of the head was pressed on the table and drew the handle out of the fingers: in
    our practice flights each of three such takes failed, and none of three that did not lean.

    It was so again after a take that had only weighed it: to close and to open counted as a touch,
    so nothing was known any more of what goes on beside the hand."""
    fly = above(kilos=0.9, thing_mm=30, stands=True)
    fly.arm.cameras = scene(HANDLE, HEAD, eyes=(FRONT, ABOVE))
    fly.ok("observe")
    if weighed:
        with monkeypatch.context() as no_lean:
            no_lean.setattr(take, "fits_lean", lambda *_: False)
            assert "not lifted: it weighs about 0.9 kg" in fly.ok("take", z=0.02)
    seen = tilts(fly)
    said = fly.ok("take", z=0.02, lean=30, **lift)
    assert "leaning 30 degrees" in said, said
    ends = [
        (z - 0.02 * math.cos(math.radians(lean)) - 0.07 * math.sin(math.radians(lean)), lean)
        for z, lean, shut in seen
        if shut
    ]
    assert min(ends)[0] > -0.007, "one end of the head went into the table"  # it was -0.025
    hung = max(end for end, lean in ends if lean < 15)
    assert hung < 0.012, "it hung in a hand that had hardly leaned"


def test_a_lift_too_short_for_what_goes_on_beside_the_hand_is_refused_with_the_one_it_needs() -> (
    None
):
    fly = above(kilos=0.9, thing_mm=30, stands=True)
    fly.arm.cameras = scene(HANDLE, HEAD, eyes=(FRONT, ABOVE))
    fly.ok("observe")
    sent = len(fly.arm.sent)
    said = fly.no("take", z=0.02, lean=45, lift_cm=3)
    assert said.startswith(
        "Not moved: what it closes on goes 7 cm beside the hand and down as that leans, so it "
        "needs lift_cm 5. Lean it less, or not at all."
    ), said
    assert len(fly.arm.sent) == sent and not fly.arm.closed
    assert "lifted 5 cm, leaning 45 degrees" in fly.ok("take", z=0.02, lean=45, lift_cm=5)


def test_a_take_that_cannot_lean_so_far_moves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The simulated arm can nearly everywhere, so here one that tilts the fingers by 40 at most."""
    follow, why = kinematics.follow, "the arm cannot tilt the fingers that far at this point"

    def stiff(poses: Any, seed: Any) -> Any:
        if abs(float(matrix(np.array(poses)[-1, 3:])[2, 1])) > math.sin(math.radians(40)):
            return kinematics.Unreachable(why)
        return follow(poses, seed)

    monkeypatch.setattr(kinematics, "follow", stiff)
    fly = above(kilos=0.9, thing_mm=36, stands=True)
    sent = len(fly.arm.sent)
    said = fly.no("take", z=0.04, lean=45)
    assert said.startswith(f"Not moved: {why}. Lean it less, or not at all. Tool point ("), said
    assert len(fly.arm.sent) == sent and not fly.arm.closed
    assert "lifted 5 cm, leaning 35 degrees" in fly.ok("take", z=0.04, lean=35)


# ── pull ─────────────────────────────────────────────────────────────────────────────────────


def held_long(
    yaw: float = 30, *, size: tuple[float, float] = (0.3, 0.03), off: float = 0.11
) -> tuple[Pilot, np.ndarray, np.ndarray]:
    """The hand closed on something that lies so long and wide along this yaw, so far from its
    middle, as a look showed it just before. With where its middle is, and the way to the end that
    is nearer to the hand."""
    fly, middle = Pilot(SolvedArm("joint", thing_mm=30)), np.array([0.6, 0.0, 0.015])
    out = -np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
    x, y, _ = middle + off * out
    fly.arm.cameras = scene((tuple(middle), (*size, 0.03), yaw), eyes=(FRONT, ABOVE))
    fly.ok("move_tool", x=x, y=y, z=0.2, yaw=yaw)
    fly.ok("observe")
    fly.ok("move_tool", z=0.02)
    fly.ok("gripper", action="close")
    return fly, middle, out


@pytest.mark.parametrize("yaw", [30, -70])
def test_what_is_caught_is_drawn_out_along_its_own_length_its_nearer_end_first(yaw: float) -> None:
    """In our practice flights something 1 kg heavy came along by 8 to 15 cm so where no lift had
    brought it out, and what is long slid out of the hand that lifted it by one end."""
    fly, middle, out = held_long(yaw)
    began = fly.arm.point.copy()
    said = fly.ok("pull", by_cm=12)
    goes = (fly.arm.point - began) / float(np.linalg.norm(fly.arm.point - began))
    assert goes @ out > math.cos(math.radians(3)), said
    found = re.search(
        r"The hand went 1[12]\.\d cm straight on, .* If it came along, its other end is at "
        r"\((.*?), (.*?), (.*?)\) now, by the looks before, (\d+) cm behind where the hand began: ",
        said,
    )
    assert found is not None, said
    other = [float(at) for at in found.groups()[:3]]
    assert other == pytest.approx(middle - 0.15 * out + 0.12 * out, abs=0.02)
    assert int(found[4]) == pytest.approx(26 - 12, abs=2)


def test_without_a_point_a_pull_needs_the_length_of_what_the_hand_holds() -> None:
    fly, _, _ = held_long(size=(0.06, 0.05), off=0.0)
    said = fly.no("pull", by_cm=12)
    assert "by the looks what the hand holds is about as wide as long, so it has no way " in said
    fly, _, _ = held_long(off=0.01)
    assert "holds it near its middle, so either end may be the one to go first" in fly.no(
        "pull", by_cm=12
    )
    fly = Pilot(SolvedArm("joint", thing_mm=30))
    fly.ok("gripper", action="close")
    assert "Not moved: no look since something was last touched shows the length" in fly.no(
        "pull", by_cm=12
    )
    assert fly.no("pull", degrees=30).startswith("Not moved: the tool point is there already.")
    upright = pull._Own(np.array([1.0, 0.0, 0.0]), np.zeros(3), long=8.0, nearer=0.2)
    with pytest.raises(Short, match="the end that is nearer to the hand points down"):
        pull._first(upright, verbs.rotation_of(0, 90, 0))


def test_a_pull_that_holds_nothing_and_feels_nothing_says_that_nothing_came_along() -> None:
    fly = Pilot(SolvedArm("joint"))
    x = float(fly.arm.point[0])
    for action, hand in (("close", "is shut on nothing"), ("open", "is open")):
        fly.ok("gripper", action=action)
        said = fly.no("pull", x=x + (0.1 if action == "close" else 0.0), y=0.0)
        assert said.startswith(f"Nothing came along: the hand {hand} and went "), said


class Leads:
    """What the hand holds and cannot take anywhere but on its own way, straight or round a hinge,
    where it rubs. It goes no further than `ends`."""

    def __init__(
        self,
        at: np.ndarray,
        way: np.ndarray,
        newtons: float,
        round_it: tuple[np.ndarray, np.ndarray] | None = None,
        ends: float = math.inf,
    ) -> None:
        self.at, self.way, self.newtons, self.round_it, self.ends = at, way, newtons, round_it, ends
        self.gone = 0.0

    def place(self) -> tuple[np.ndarray, np.ndarray]:
        """Where it is, and the way it goes from there."""
        if self.round_it is None:
            return self.at + self.gone * self.way, self.way
        hinge, axis = self.round_it
        spin = matrix(turned(axis, self.gone / float(np.linalg.norm(self.at - hinge))))
        return hinge + spin @ (self.at - hinge), spin @ self.way

    def __call__(self, point: np.ndarray) -> np.ndarray:
        """It rubs as `Slides` does."""
        at, way = self.place()
        into = float((point - at) @ way)
        behind = 0.001 * self.newtons * (1 - math.exp(-1 / 15 / kinematics.LAG_S))
        self.gone = min(self.gone + math.copysign(max(abs(into) - behind, 0.0), into), self.ends)
        return self.place()[0]


def gripped(x: float = 0.5, y: float = 0.1, z: float = 0.2, **pose: float) -> Pilot:
    """A hand that has closed on something."""
    fly = Pilot(SolvedArm("joint", thing_mm=20))
    fly.ok("move_tool", x=x, y=y, z=z, **pose)
    fly.ok("gripper", action="close")
    return fly


def askew(way: np.ndarray, degrees: float, axis: Any = (0, 0, 1)) -> np.ndarray:
    return np.asarray(matrix(turned(axis, math.radians(degrees))) @ way)


def towards(at: np.ndarray, way: np.ndarray, metres: float = 0.1) -> dict[str, float]:
    return dict(zip("xyz", (at + metres * way).tolist(), strict=True))


@pytest.mark.parametrize("newtons", [2, 12])
@pytest.mark.parametrize("named", [-15, 0, 10])
def test_what_goes_straight_is_followed_though_its_way_was_named_askew(
    newtons: float, named: float
) -> None:
    fly = gripped(x=0.6, pitch=60, yaw=0)
    at, turn, way = fly.arm.point.copy(), fly.arm.tool[3:].copy(), np.array([-1.0, 0, 0])
    thing = fly.arm.wall = Leads(at, way, newtons)
    said = fly.ok("pull", **towards(at, askew(way, named)), by_cm=12)
    found = re.match(
        r"The hand went (\d+\.\d) cm straight on, by yaw (-?\d+), with (\d+) N, up to (\d+), ", said
    )
    assert found is not None and " stands between " not in said, said
    assert thing.gone == pytest.approx(0.12, abs=0.006)
    assert abs(float(found[2])) >= 177 and float(found[1]) == pytest.approx(12, abs=0.6)
    assert newtons / 2 < float(found[3]) < 2 * newtons + 1
    assert float(found[4]) < 2 * newtons + 8, "it was not drawn aside"
    assert np.degrees(angle_between(fly.arm.tool[3:], turn)) < 4


@pytest.mark.parametrize("radius", [0.15, 0.3])
@pytest.mark.parametrize("axis", [(0, 0, 1), (0, 0, -1), (1, 0, 0)])
@pytest.mark.parametrize("named", [-15, 10])
def test_what_turns_on_a_hinge_takes_the_hand_round_it_and_back(
    radius: float, axis: tuple[int, int, int], named: float
) -> None:
    fly = gripped(x=0.55, y=-0.05 * axis[2])
    at, turn = fly.arm.point.copy(), fly.arm.tool[3:].copy()
    hinge = at + radius * np.array([0, axis[2] or -1, 0.0])
    way = np.cross(axis, at - hinge) / radius
    thing = fly.arm.wall = Leads(at, way, 4, (hinge, np.array(axis, dtype=float)))
    said = fly.ok("pull", **towards(at, askew(way, named, axis)), degrees=50)
    found = re.match(
        r"The hand went \d+\.\d cm round \(.*\), (\d+) cm off, (-?\d+) degrees about (.*), with ",
        said,
    )
    assert found is not None, said
    went = math.degrees(thing.gone / radius)
    assert went == pytest.approx(50, abs=5), said
    level = {"yaw": 0.0} if axis[0] else {}
    line = r"a level line with yaw (0|180|-180)$" if axis[0] else "a line straight up$"
    assert re.match(line, found[3]), said
    beside = (point_in(said) - hinge) * (1 - np.abs(axis))
    assert np.linalg.norm(beside) < 0.012 and float(found[1]) == pytest.approx(100 * radius, abs=1)
    spin = turned(axis, math.radians(went))
    assert np.degrees(angle_between(fly.arm.tool[3:], multiply(spin, turn))) < 6, "with it"
    if axis[0]:
        level["yaw"] = float(re.findall(r"yaw (-?\d+), with", said)[0])
    x, y, z = point_in(said)
    fly.ok("swing", x=x, y=y, z=z, **level, degrees=-float(found[2]))
    assert math.degrees(thing.gone / radius) == pytest.approx(0, abs=5), "and back by its own words"


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 0, 0)])
@pytest.mark.parametrize(("degrees", "ends"), [(60, math.inf), (90, 40), (12, math.inf)])
def test_after_a_good_part_of_a_turn_it_says_what_now_stands_in_the_way(
    axis: tuple[int, int, int], degrees: float, ends: float
) -> None:
    """What went round a line straight up, or a level one, is a wall by now: a plain move to where
    it was goes through it, moves it back with 2 to 3 N, and tells of nothing."""
    fly = gripped(x=0.55, y=-0.05)
    at = fly.arm.point.copy()
    hinge = at - np.array([0, 0.2, 0])
    way = np.cross(axis, at - hinge) / 0.2
    line = np.array(axis, dtype=float)
    fly.arm.wall = Leads(at, way, 4, (hinge, line), 0.2 * math.radians(ends))
    result = fly("pull", **towards(at, way), degrees=degrees)
    assert result.ok is (ends == math.inf), result.summary
    stands = re.search(
        r" s\. (What it moved now stands between (\(.*?\)) and the tool point: "
        r"going across there moves it back\.) Tool point \(",
        result.summary,
    )
    assert bool(stands) is (degrees > 20), result.summary
    if stands:
        assert f"cm round {stands[2]}, 20 cm off, " in result.summary, "the line it has named"
        assert len(stands[1].split()) <= 25


@pytest.mark.parametrize(("pitch", "z"), [(45, 0.241), (50, 0.221)])
def test_a_way_goes_on_slower_where_a_joint_would_have_to_turn_too_fast(
    pitch: float, z: float
) -> None:
    """Straight ahead of its base and gripped aslant the arm is folded so that joints 1, 3 and 5
    swing far for the hand to turn a little. The way ended there, 5 cm on."""
    fly = gripped(x=0.576, y=-0.005, z=z, pitch=pitch, yaw=0)
    at = fly.arm.point.copy()
    hinge = at + np.array([0.037, -0.265, 0.0])
    radius, line = float(np.linalg.norm(at - hinge)), np.array([0, 0, 1.0])
    thing = fly.arm.wall = Leads(at, np.cross(line, at - hinge) / radius, 3, (hinge, line))
    said = fly.ok("pull", x=0.476, degrees=90)
    assert math.degrees(thing.gone / radius) == pytest.approx(90, abs=4), said
    assert "about a line straight up, with " in said


def test_a_hand_that_keeps_its_angles_goes_the_same_way_round() -> None:
    fly = gripped(x=0.55)
    at, turn = fly.arm.point.copy(), fly.arm.tool[3:].copy()
    hinge = at + np.array([0, 0.25, 0])
    thing = fly.arm.wall = Leads(at, np.array([-1.0, 0, 0]), 4, (hinge, np.array([0, 0, -1.0])))
    said = fly.ok("pull", x=0.4, degrees=40, turn_hand=False)
    assert math.degrees(thing.gone / 0.25) == pytest.approx(40, abs=4), said
    assert np.degrees(angle_between(fly.arm.tool[3:], turn)) < 3


def test_with_neither_a_way_nor_degrees_it_goes_as_far_as_the_point() -> None:
    fly = gripped()
    thing = fly.arm.wall = Leads(fly.arm.point.copy(), np.array([0, 1.0, 0]), 5)
    said = fly.ok("pull", y=0.17)
    assert said.startswith(("The hand went 7", "The hand went 6.9")), said
    assert thing.gone == pytest.approx(0.07, abs=0.006)


@pytest.mark.parametrize(
    ("newtons", "ends", "says"),
    [
        (70, math.inf, r"It does not give: \d+ N and only 0\.\d cm, took "),
        (4, 0.06, r"Stopped at most_n, it gives no further: [67]\.\d cm straight on, by yaw 90, "),
    ],
)
def test_what_is_shut_fast_or_at_its_stop_ends_it(newtons: float, ends: float, says: str) -> None:
    fly = gripped()
    fly.arm.wall = Leads(fly.arm.point.copy(), np.array([0, 1.0, 0]), newtons, ends=ends)
    said = fly.no("pull", y=0.4, most_n=15)
    assert re.match(says, said), said
    stood = fly.arm.point.copy()
    fly.ok("wait", seconds=1)
    assert fly.arm.point == pytest.approx(stood, abs=0.004), "it had gone on pulling"


@pytest.mark.parametrize("speed", [0.08, 0.2])
def test_an_arm_whose_joints_nobody_knows_pulls_as_well_and_ends_where_it_stays_behind(
    speed: float,
) -> None:
    fly = Pilot(SolvedArm("abs_ik", thing_mm=20))
    fly.ok("move_tool", x=0.5, y=0.1, z=0.2)
    fly.ok("gripper", action="close")
    way = np.array([0, 1.0, 0])
    fly.arm.wall = Leads(fly.arm.point.copy(), way, 0, ends=0.06)
    assert fly.ok("pull", y=0.4, by_cm=3, speed=speed).startswith("The hand went ")
    said = fly.no("pull", y=0.4, speed=speed)
    assert re.match(r"Stopped, it goes no further: \d\.\d cm straight on, by yaw 90, ", said), said
    assert fly.no("pull", y=0.4).startswith("It does not give: ")


def test_a_pull_ends_where_what_was_held_is_gone_or_the_arm_can_go_no_further() -> None:
    fly = holding(0.5, Loses)
    fly.ok("move_tool", z=0.15)
    said = fly.no("pull", z=0.4)
    gone = r"What the hand held is gone\. Until then the hand went \d+\.\d cm straight up, "
    assert re.match(gone, said), said
    fly = gripped(x=0.6)
    fly.arm.wall = Leads(fly.arm.point.copy(), np.array([1.0, 0, 0]), 5)
    said = fly.no("pull", x=0.7, by_cm=50)
    far = r"Stopped, the arm goes no further: .*\. The hand went \d\d\.\d cm straight on, "
    assert re.match(far, said), said
    assert fly.no("pull").startswith("Not moved: the tool point is there already.")
