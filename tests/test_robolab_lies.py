"""The grips by which something that lies is stood up, and the way round its foot: against scenes
whose shapes are known, and by the kinematics of the arm."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.movements import lies, placed
from tests.test_robolab_held import looked
from tests.test_robolab_measure import SHOULDER, headdown, hollow, scene, under
from tests.test_robolab_over import ABOVE
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, pixel

__all__ = ["_loops_closed"]

EYES = SHOULDER, ABOVE


def measured(*things: Any, at: Any) -> tuple[str, list[lies.Upright]]:
    """What `measure` says of what a camera sees at a point, and the grips to stand it up by."""
    fly = looked(Pilot(SolvedArm("joint")), *things, eyes=EYES)
    u, w = pixel(fly.arm.cameras["eye1"], at)
    said = fly.ok("measure", camera="eye1", u=u, v=w)
    grips = verbs._MEMORIES[fly.arm.move_lock].grips
    return said, [one for one in grips if isinstance(one, lies.Upright)]


def test_what_is_held_by_a_handle_on_top_near_its_foot_is_held_by_a_hand_that_leans() -> None:
    """From straight above the hand would end level and in the ground, 4 cm over the foot."""
    x = np.linspace(0.47, 0.53, 31)
    handle = np.array([[a, b, z] for a in x for b in (-0.006, 0.006) for z in (0.09, 0.1, 0.11)])
    study = lies.g.Study(lies.g.Cloud(handle, np.empty((0, 3)), 0.0))
    one = study.given(np.array([0.5, 0.0, 0.1]), lies.hand_of((0.0, 90.0, 0.0)))
    assert one is not None
    of = object()
    both = [SimpleNamespace(size=of, share=share, at=one.at, rated=one) for share in (0.7, 0.8)]
    memory: Any = SimpleNamespace(grips=both)
    foot, out = np.array([0.54, 0.0]), np.array([-1.0, 0.0])
    some = list(lies._by_side(memory, study, of, SimpleNamespace(foot=foot, out=out)))
    assert [its is one for its, _ in some] == [True, True] + [False] * (len(some) - 2)
    line = np.cross(verbs._Z, [*out, 0.0])
    clears = []
    for its, slack in some:
        turn = verbs.rotation_of(*verbs.angles_of(g.from_matrix(its.hand)))
        assert slack == 0 and abs(its.hand[:, 1] @ line) > 0.99, "it goes across the handle no more"
        clears.append(lies.Up(its.at, turn, np.array([*foot, 0.0]), line).clears())
    assert not clears[0] and clears[-1]


@pytest.mark.parametrize("whose", ["", "points", "rest"])
def test_no_finger_goes_to_a_wall_with_a_handle_over_it(whose: str) -> None:
    """Whether `measure` takes that for a part of the thing or for another that stands on it."""
    x, y = np.meshgrid(np.linspace(0.45, 0.55, 51), np.linspace(-0.02, 0.02, 21))
    wall = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.09)))
    line = np.linspace(0.51, 0.54, 16)
    handle = np.array([[a, b, z] for a in line for b in (-0.006, 0.006) for z in (0.11, 0.12)])
    thing: Any = SimpleNamespace(points=wall, rest=np.empty((0, 3)))
    if whose:
        setattr(thing, whose, np.concatenate((getattr(thing, whose), handle)))
    study = lies.g.Study(lies.g.Cloud(thing.points, thing.rest, 0.0))
    end: Any = SimpleNamespace(out=np.array([-1.0, 0.0]), wall=np.array([0.5, 0.0, 0.09]))
    assert bool(list(lies._by_wall(thing, end, study, 0.0))) != bool(whose)


@pytest.mark.parametrize("yaw", [0.0, 35.0, -70.0])
def test_what_lies_closed_is_held_on_the_side_that_comes_up_and_square_across(yaw: float) -> None:
    """As near to that end as the fingers have room by these looks."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    said, some = measured(((0.5, 0.0, 0.03), (0.16, 0.06, 0.06), yaw), at=(0.5, 0.0, 0.06))
    assert len(some) == 2, "either end may be the one that is to be up"
    for one in some:
        side = math.copysign(1.0, float(one.up @ [c, s, 0.0]))
        assert one.up == pytest.approx([side * c, side * s, 0.0], abs=0.03)
        assert one.foot == pytest.approx([0.5 - side * 0.08 * c, -side * 0.08 * s, 0.0], abs=0.006)
        from_end = 0.08 - side * float((one.at[:2] - [0.5, 0.0]) @ [c, s])
        assert 0.01 < from_end < 0.078
        turned, pitch, _ = one.angles
        assert pitch == 90 and abs(math.sin(math.radians(turned - yaw))) < 0.05
        assert one.slack == 0 and one.size is None, "nobody is to take it for one to carry by"
    after = re.search(r"To stand it up: .*\.\n(.*)", said)
    assert after and ('`take` {"grip": 1} goes there' in after[1] or "`look_at` {" in after[1]), (
        said
    )
    numbers = re.findall(r'`stand_up` \{"grip": (\d+)\} with its end at \((.*?), (.*?)\) on', said)
    assert [int(n) for n, _, _ in numbers] == [one.number for one in some]
    for (_, x, y), one in zip(numbers, some, strict=True):
        top = np.array([0.5, 0.0]) + 0.08 * one.up[:2]
        assert [float(x), float(y)] == pytest.approx(top.tolist(), abs=0.011)


@pytest.mark.parametrize("yaw", [90.0, 140.0])
def test_a_hand_that_ends_level_and_low_has_its_camera_on_top_then(yaw: float) -> None:
    """The arm gets to this either way, and the other way round that would end on the ground."""
    _, some = measured(((0.5, 0.0, 0.03), (0.1, 0.06, 0.06), yaw), at=(0.5, 0.0, 0.06))
    assert len(some) == 2
    for one in some:
        turn, line = verbs.rotation_of(*one.angles), np.cross(verbs._Z, one.up)
        assert lies.Up(one.at, turn, one.foot, line).clears(lies.CLEARS_M)


def test_what_lies_on_its_narrow_side_is_held_no_deeper_than_the_palm_lets_it() -> None:
    thing = under(scene(((0.5, 0.0, 0.05), (0.16, 0.05, 0.1), 35.0), eyes=EYES), (0.5, 0.0, 0.1))
    study = lies.g.Study(lies.g.Cloud(thing.points, thing.rest, 0.0, thing.fine))
    ends = [[one.at[2] for one, _ in some] for _, _, some, _ in lies._ends(thing, study, 0.0)]
    assert len(ends) == 2 and all(ends)
    for heights in ends:
        assert heights[0] == pytest.approx(0.1 - lies.DEEP_M, abs=0.003)
        assert min(heights) == pytest.approx(0.1 - lies.DEEP_M, abs=0.003)
        assert max(heights) == pytest.approx(0.1 - lies.LESS_M, abs=0.003)


def test_what_lies_closed_is_not_held_by_a_thin_edge_on_its_end() -> None:
    """As the one on top of a carton: it turns between the pads and slips out."""
    edge = (0.395, 0.0, 0.03), (0.03, 0.008, 0.05), 0.0
    thing = under(
        scene(((0.5, 0.0, 0.03), (0.18, 0.06, 0.06), 0.0), edge, eyes=EYES), (0.5, 0.0, 0.06)
    )
    study = lies.g.Study(lies.g.Cloud(thing.points, thing.rest, 0.0, thing.fine))
    assert thing.length == pytest.approx(0.21, abs=0.01), "that edge is a part of it"
    for _, way, some, _ in lies._ends(thing, study, 0.0):
        wide = [one.marks.wide for one, _ in some]
        assert wide[0] > 0.05
        if way[0] < 0:
            assert min(wide) < 0.02 and wide.index(min(wide)) > wide.index(max(wide))


def test_nor_is_it_held_where_it_narrows_between_the_pads() -> None:
    """As under a roof that runs out into an edge: the pads slide off its slanting sides."""
    roof = [((0.405 - 0.01 * n, 0.0, 0.03), (0.01, 0.05 - 0.012 * n, 0.06), 0.0) for n in range(4)]
    thing = under(
        scene(((0.5, 0.0, 0.03), (0.18, 0.06, 0.06), 0.0), *roof, eyes=EYES), (0.5, 0.0, 0.06)
    )
    study = lies.g.Study(lies.g.Cloud(thing.points, thing.rest, 0.0, thing.fine))
    for _, way, some, _ in lies._ends(thing, study, 0.0):
        widens = [one.marks.widens for one, _ in some]
        assert widens[0] <= lies.g.CORNER_M[0]
        if way[0] < 0:
            assert max(widens) > lies.g.CORNER_M[0], "further out it does narrow between them"


@pytest.mark.parametrize("across", [True, False], ids=["level", "upright"])
def test_an_end_that_runs_out_into_an_edge_is_no_foot_to_stand_on(across: bool) -> None:
    """Whether that edge is level or upright as it lies: it is stood on its other end, and where
    both ends are like that on none."""

    def roof(side: float) -> list[Any]:
        def part(n: int) -> Any:
            size = 0.06, 0.05 - 0.012 * n
            return ((0.5 + side * (0.095 + 0.01 * n), 0, 0.03), (0.01, *size[:: 1 - 2 * across]), 0)

        return [part(n) for n in range(4)]

    body = (0.5, 0.0, 0.03), (0.18, 0.06, 0.06), 0.0
    said, some = measured(body, *roof(-1), at=(0.5, 0.0, 0.06))
    [one] = some
    assert one.up[0] < 0 and one.foot[0] > 0.57, said
    _, none = measured(body, *roof(-1), *roof(1), at=(0.5, 0.0, 0.06))
    assert not none


def test_what_is_nearly_as_wide_as_the_hand_opens_is_held_less_deep() -> None:
    """Its upper edges are in the way of the fingers farther up, where they have less room."""
    for wide, deep in ((0.06, 0.03), (0.072, lies.LESS_M)):
        _, some = measured(((0.5, 0.0, wide / 2), (0.19, wide, wide), 20.0), at=(0.5, 0.0, wide))
        assert len(some) == 2, "either end may come up"
        assert min(wide - one.at[2] for one in some) <= deep + 0.002
        assert all(one.rated.marks.wide > 0.05 for one in some)


@pytest.mark.parametrize("yaw", [0.0, -30.0])
def test_what_is_too_wide_for_the_hand_comes_up_by_the_end_where_it_is_narrower(yaw: float) -> None:
    """As something with a neck does, and by that alone: its other end goes between no pads."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

    def part(begins: float, long: float, wide: float) -> Any:
        at = begins + long / 2
        return (0.5 + at * c, at * s, 0.05), (long, wide, wide), yaw

    shoulder = [part(0.08 + 0.006 * n, 0.006, 0.09 - 0.01 * n) for n in range(5)]
    body, neck = part(-0.08, 0.16, 0.1), part(0.11, 0.04, 0.045)
    said, [one] = measured(body, *shoulder, neck, at=(0.5, 0.0, 0.1))
    assert one.up == pytest.approx([c, s, 0.0], abs=0.03)
    assert one.foot == pytest.approx([0.5 - 0.08 * c, -0.08 * s, 0.0], abs=0.006)
    deep = float((one.at[:2] - [0.5, 0.0]) @ [c, s])
    assert 0.09 < deep < 0.14 and 0.04 < one.rated.marks.wide < 0.07
    assert f'To stand it up: `stand_up` {{"grip": {one.number}}} with its end at (' in said


def _with_a_handle(length: float, wide: float, high: float, round_: bool) -> Any:
    """Something wide, seen from above, with a handle at one end that the pads go round."""
    x, y = np.meshgrid(np.arange(-length / 2, length / 2, 0.003), np.arange(-0.15, 0.15, 0.003))
    x, y = x.ravel(), y.ravel()
    over = wide / 2 - length / 2  # where the middle of the body is
    its = np.hypot(x - over, y) < wide / 2 if round_ else (np.abs(y) < wide / 2) & (x < over * -1)
    grip = (np.abs(y) < 0.015) & (x > length / 2 - 0.06)
    on = np.column_stack((x + 0.5, y, np.where(its, high, 0.6 * high)))[its | grip]
    return SimpleNamespace(
        points=on, rest=np.empty((0, 3)), length=length, width=wide, yaw=0.0, top=high, whole=True,
        middle=np.array([0.5, 0.0]),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("wide", "high", "round_", "comes_up"),
    [(0.14, 0.12, False, True), (0.14, 0.12, True, False), (0.14, 0.06, False, False)],
    ids=["its foot is flat", "it is round across from there", "it lies flat"],
)
def test_what_stands_with_a_handle_to_one_side_is_not_taken_for_one_that_lies(
    wide: float, high: float, round_: bool, comes_up: bool
) -> None:
    thing = _with_a_handle(0.2, wide, high, round_)
    study = lies.g.Study(lies.g.Cloud(thing.points, thing.rest, 0.0))
    ends = [(way[0], list(some)) for _, way, some, _ in lies._ends(thing, study, 0.0)]
    assert any(way > 0 and some for way, some in ends) is comes_up
    assert not any(some for way, some in ends if way < 0), "the body goes between no pads"


def test_what_lies_open_is_held_by_the_upper_wall_there_and_turns_by_itself_first() -> None:
    said, some = measured(*hollow(175), at=(0.5, 0.0, 0.0975))
    [one] = some
    _, pitch, roll = one.angles
    assert pitch in lies.INTO_DEG and abs(roll) == 90
    assert one.slack == pytest.approx(math.radians(pitch)) and not one.top
    way = [math.cos(math.radians(175)), math.sin(math.radians(175)), 0.0]
    assert float(one.up @ way) > math.cos(math.radians(4))
    assert f'To stand it up on its foot: `stand_up` {{"grip": {one.number}}}.' in said


def test_the_hand_turns_aside_where_it_would_end_in_something_else_that_stands_there() -> None:
    """The one end comes up with the hand level beyond the other, where something tall stands."""
    its, tall = ((0.5, 0.0, 0.03), (0.16, 0.06, 0.06), 90.0), ((0.5, -0.25, 0.08), (0.1, 0.1, 0.16))
    _, alone = measured(its, at=(0.5, 0.0, 0.06))
    _, beside = measured(its, (*tall, 0.0), at=(0.5, 0.0, 0.06))
    for some, aside in ((alone, False), (beside, True)):
        [one] = [one for one in some if one.up[1] > 0]
        assert (one.spin != 0) == aside


@pytest.mark.parametrize("ends", [0.03, 0.2])
def test_what_is_stood_up_comes_down_on_the_ground_and_not_past_the_end_of_that(
    ends: float,
) -> None:
    """It lies on a board, along it, and comes down beyond the end that stays down. Round the one so
    near the end of the board it is turned aside, or not stood up at all."""
    board = (0.5, 0.3 - 0.08 - ends, 0.05), (0.4, 0.6, 0.1), 0.0
    _, some = measured(board, ((0.5, 0.0, 0.13), (0.16, 0.06, 0.06), 90.0), at=(0.5, 0.0, 0.16))
    assert any(one.up[1] < 0 and one.spin == 0 for one in some), "there the board goes on"
    for one in some:
        out = -g.matrix(g.turned(verbs._Z, one.spin)) @ one.up
        assert (one.foot + 0.06 * out)[1] > -0.08 - ends - 0.015
        assert round(math.degrees(one.spin)) in one.spins
    assert any(one.up[1] > 0 and one.spin == 0 for one in some) == (ends > 0.1)


@pytest.mark.parametrize(
    "its",
    [
        ((0.5, 0.0, 0.08), (0.06, 0.06, 0.16), 0.0),
        ((0.5, 0.0, 0.03), (0.2, 0.12, 0.06), 0.0),
        ((0.5, 0.0, 0.01), (0.16, 0.02, 0.02), 0.0),
    ],
    ids=["it stands", "it is too wide for the hand", "it is too slim to stand"],
)
def test_what_does_not_lie_or_goes_no_way_has_no_such_grip(its: Any) -> None:
    said, some = measured(its, at=(0.5, 0.0, its[1][2]))
    assert not some and "stand_up" not in said


def test_what_stands_on_its_open_end_has_no_such_grip_either() -> None:
    said, some = measured(*headdown(), at=(0.5, 0.0, 0.08))
    assert not some and "stand_up" not in said and " lies" not in said


def test_the_hand_goes_round_the_foot_and_leaves_a_part_of_the_turn_to_the_thing() -> None:
    """As it holds the upper wall of something 9 cm high and as wide, whose open end is where the
    hand comes from: at a quarter of the way the wall is not flat between the pads yet."""
    at, foot = np.array([0.5, 0.0, 0.09]), np.array([0.59, 0.0, 0.0])
    turn = verbs.rotation_of(0.0, 55.0, 90.0)
    way = lies.Up(at, turn, foot, np.cross(verbs._Z, [-1.0, 0.0, 0.0]), math.radians(55))
    where, off = way.pose(0.0), float(np.linalg.norm(at - foot))
    for share in (0.0, 0.25, 0.6, 1.0):
        here, hand = where(share)
        here = here - share * lies.RISES_M * verbs._Z
        assert float(np.linalg.norm(here - foot)) == pytest.approx(off)
        turned = max(0.0, 90 * share - 55)
        assert math.degrees(verbs.angle_between(hand, turn)) == pytest.approx(turned, abs=1e-3)
    assert g.matrix(where(1.0)[1])[2, 0] < -0.9999, "the fingers do not point straight down"
    assert here == pytest.approx([0.68, 0.0, 0.09], abs=1e-6)
    assert way.stands(0.0) == pytest.approx(0.09) and way.clears()
    assert math.degrees(way.turns) == pytest.approx(35)


@pytest.mark.parametrize(("off", "clears"), [(0.03, False), (0.09, True)])
def test_a_hand_that_ends_level_needs_room_over_the_foot(off: float, clears: bool) -> None:
    at, foot = np.array([0.5, 0.0, 0.03]), np.array([0.5 + off, 0.0, 0.0])
    way = lies.Up(at, verbs.rotation_of(0, 90, 0), foot, np.cross(verbs._Z, [-1.0, 0.0, 0.0]))
    assert abs(g.matrix(way.pose(0.0)(1.0)[1])[2, 0]) < 1e-9, "it does not end level"
    assert way.stands(0.0) == pytest.approx(off) and way.clears() == clears


def size(long: float, wide: float, high: float, up: Any = None) -> placed.Size:
    none = np.empty((0, 3))
    return placed.Size(np.array([0.5, 0.0]), 90.0, long, wide, 0.0, high, none, False, 0.0, up)


def test_which_line_of_a_thing_is_upright_once_it_stands() -> None:
    assert lies.uprights(size(0.06, 0.06, 0.16))[0].tolist() == [0, 0, 1], "it stood"
    ends = lies.uprights(size(0.16, 0.06, 0.06))
    assert [one.round(6).tolist() for one in ends] == [[0, 1, 0], [0, -1, 0]]
    out = np.array([1.0, 0.0, 0.0])
    assert lies.uprights(size(0.1, 0.09, 0.09, out)) == [out], "it lay with an open end"
