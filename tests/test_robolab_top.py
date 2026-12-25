"""What `measure` says of how level the top of a thing is, against made scenes in which that is
known: faces and rims that lean by so much towards somewhere, and tops that are no plane."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.movements import measure
from roboglot_robolab.movements.earlier import Earlier
from tests.test_robolab_measure import SHOULDER, Box, lying, ring, scene, straight_down, under

ABOVE = ((0.5, 0.02, 0.6), (0.5, 0.0, 0.0))


def tilted(by: float, towards: float, *things: Box, up: float = 0.03) -> list[Box]:
    """Boxes as one thing that leans by so many degrees towards a yaw, about a place so high over
    the table."""
    a, t = math.radians(by), math.radians(towards)
    x, y, _ = axis = np.array([-math.sin(t), math.cos(t), 0.0])
    cross = np.array([[0.0, 0.0, y], [0.0, 0.0, -x], [-y, x, 0.0]])
    turn = math.cos(a) * np.eye(3) + math.sin(a) * cross + (1 - math.cos(a)) * np.outer(axis, axis)
    out: list[Box] = []
    for middle, size, *angles in things:
        yaw, pitch, roll = (math.radians(b) for b in (*angles, 0.0, 0.0)[:3])
        c, s, u, d = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        along, side = np.array([u * c, u * s, d]), np.array([-s, c, 0.0])
        over = np.cross(along, side)
        side = math.cos(roll) * side + math.sin(roll) * over
        along, side = turn @ along, turn @ side
        over = np.cross(along, side)
        at = turn @ (np.array(middle) - [0.5, 0.0, 0.0]) + [0.5, 0.0, up]
        flat = math.hypot(along[0], along[1])
        out.append(
            (
                tuple(at),
                size,
                math.degrees(math.atan2(along[1], along[0])),
                math.degrees(math.atan2(along[2], flat)),
                math.degrees(math.atan2(side[2], over[2])),
            )
        )
    return out


BLOCK: Box = ((0.5, 0.0, 0.05), (0.09, 0.06, 0.1), 20.0)
RIM = ring(4.0, 0.09, 16)
FLOOR: Box = ((0.5, 0.0, 0.004), (0.12, 0.12, 0.008), 0.0)
GRIP: Box = ((0.5, 0.095, 0.05), (0.012, 0.045, 0.05), 0.0)
"""A block, a round rim, what closes that below, and a handle at its side."""
CAP: Sequence[Box] = (
    ((0.5, 0.0, 0.06), (0.06, 0.06, 0.12), 0.0),
    ((0.5, 0.0, 0.135), (0.028, 0.028, 0.03), 0.0),
)
"""Something tall with a narrow end."""


def off(thing: measure.Thing) -> tuple[float, float]:
    """How many degrees off level its top is, and towards which yaw it is lowest."""
    assert thing.level is not None, measure.words(thing)
    return math.degrees(thing.level.off), math.degrees(thing.level.towards)


def its_top(thing: measure.Thing) -> list[str]:
    return [line for line in measure.words(thing).split("\n") if line.startswith("Its top is ")]


@pytest.mark.parametrize(("by", "towards"), [(3, 45), (5, -120), (12, 170), (25, 80)])
@pytest.mark.parametrize(
    ("things", "point"),
    [([BLOCK], (0.5, 0.0, 0.1)), ([*RIM, FLOOR, GRIP], (0.5, -0.0675, 0.0895))],
    ids=["a face", "a rim"],
)
def test_a_top_that_leans_is_told_with_how_far_and_towards_where(
    things: list[Box], point: tuple[float, float, float], by: float, towards: float
) -> None:
    ((at, *_),) = tilted(by, towards, (point, (0.0, 0.0, 0.0), 0.0))
    thing = under(scene(*tilted(by, towards, *things), eyes=(SHOULDER, ABOVE)), at, "eye1")
    lean, lowest = off(thing)
    assert lean == pytest.approx(by, abs=0.5)
    assert abs((lowest - towards + 180) % 360 - 180) < 8
    ((said),) = its_top(thing)
    told = re.fullmatch(r"Its top is (\d+) degrees off level, lowest towards yaw (-?\d+)\.", said)
    assert told is not None, said
    assert [int(n) for n in told.groups()] == [round(lean), round(lowest)]
    assert len(said.split()) <= 12


@pytest.mark.parametrize(
    ("things", "point"),
    [
        ([BLOCK], (0.5, 0.0, 0.1)),
        ([*RIM, FLOOR], (0.5, 0.0, 0.008)),
        ([*RIM, FLOOR, GRIP], (0.5, 0.06, 0.0895)),
    ],
    ids=["a face", "the floor in a rim", "a rim with a handle"],
)
def test_a_level_top_is_told_to_be_level(
    things: list[Box], point: tuple[float, float, float]
) -> None:
    thing = under(scene(*things, eyes=(SHOULDER, ABOVE)), point, "eye1")
    assert off(thing)[0] < 0.5 and its_top(thing) == ["Its top is level."]


def test_what_rises_over_a_rim_at_one_place_does_not_turn_its_top() -> None:
    high: Box = ((0.5, 0.074, 0.075), (0.012, 0.012, 0.07), 0.0)  # 2 cm over it, right at it
    for by, said in ((0.0, "level"), (6.0, "6 degrees off level, lowest towards yaw ")):
        things = tilted(by, -60.0, *RIM, FLOOR, high)
        thing = under(scene(*things, eyes=(SHOULDER, ABOVE)), tuple(things[-2][0]), "eye1")
        assert off(thing)[0] == pytest.approx(by, abs=0.5)
        assert its_top(thing)[0].startswith(f"Its top is {said}")


def test_a_narrow_end_of_something_tall_tells_how_that_leans() -> None:
    for by, said in ((0.0, "level"), (8.0, "8 degrees off level")):
        things = tilted(by, 30.0, *CAP)
        ((at, *_),) = tilted(by, 30.0, ((0.5, 0.0, 0.15), (0.0, 0.0, 0.0), 0.0))
        thing = under(scene(*things, eyes=(SHOULDER, ABOVE)), at)
        assert its_top(thing)[0].startswith(f"Its top is {said}")


@pytest.mark.parametrize(
    ("things", "point"),
    [
        ([((0.5, 0.0, 0.035), 0.035)], (0.5, 0.0, 0.07)),
        (lying(30.0, 0.0, 0.035, 0.12), (0.5, 0.0, 0.07)),
        (tilted(45.0, 90.0, ((0.5, 0.0, 0.05), (0.1, 0.06, 0.06), 0.0)), (0.5, 0.0, 0.1077)),
        ([((0.5, 0.0, 0.05), (0.012, 0.012, 0.1), 0.0)], (0.5, 0.0, 0.1)),
    ],
    ids=["round", "round and lying", "on its edge", "too narrow"],
)
def test_nothing_is_said_of_a_top_that_is_no_plane_or_too_small(
    things: list[Box], point: tuple[float, float, float]
) -> None:
    thing = under(scene(*things, eyes=(SHOULDER, ABOVE)), point, "eye1")
    assert thing.level is None and not its_top(thing)


def test_nothing_is_said_of_a_rim_of_which_one_side_is_seen() -> None:
    wall: Box = ((0.5, 0.03, 0.2), (0.3, 0.004, 0.1), 0.0)
    whole = under(scene(*RIM, FLOOR, eyes=(SHOULDER,)), (0.5, 0.0675, 0.0895))
    assert whole.level is not None
    hidden = under(scene(*RIM, FLOOR, wall, eyes=(SHOULDER,)), (0.5, 0.0675, 0.0895))
    assert hidden.level is None and not its_top(hidden)


def test_what_stands_on_a_thing_has_a_top_of_its_own() -> None:
    base: Box = ((0.5, 0.0, 0.02), (0.2, 0.16, 0.04), 0.0)
    small = tilted(7.0, 100.0, ((0.5, 0.0, 0.03), (0.06, 0.05, 0.06), 0.0), up=0.045)
    seen = scene(base, *small, eyes=(SHOULDER, ABOVE))
    assert its_top(under(seen, (0.57, 0.05, 0.04), "eye1")) == ["Its top is level."]
    ((at, *_),) = tilted(7.0, 100.0, ((0.5, 0.0, 0.06), (0.0, 0.0, 0.0), 0.0), up=0.045)
    assert its_top(under(seen, at, "eye1"))[0].startswith("Its top is 7 degrees off level, ")


def test_the_last_look_tells_how_it_leans_now() -> None:
    other_side = ((0.95, -0.35, 0.5), (0.5, 0.0, 0.05))
    before = scene(*tilted(3.0, 0.0, *RIM, FLOOR), eyes=(other_side,))
    now = scene(*tilted(5.0, 0.0, *RIM, FLOOR), eyes=(SHOULDER, ABOVE))
    ((at, *_),) = tilted(5.0, 0.0, ((0.5, -0.0675, 0.0895), (0.0, 0.0, 0.0), 0.0))
    column, row = measure._pixels(now["eye1"], np.array(at))[:2]
    more = [Earlier(camera, straight_down(0.0), 1) for camera in before.values()]
    thing = measure.grow(now, "eye1", round(float(column)), round(float(row)), None, more)
    assert isinstance(thing, measure.Thing) and thing.looks == 2
    assert off(thing)[0] == pytest.approx(5.0, abs=0.4)


def test_beside_the_hand_nothing_is_said_and_between_level_and_leaning_neither() -> None:
    thing = under(scene(BLOCK, eyes=(SHOULDER, ABOVE)), (0.5, 0.0, 0.1), "eye1")
    assert its_top(thing) and not its_top(replace(thing, handed=True))
    assert thing.level is not None
    for by, said in ((1.4, "Its top is level."), (1.6, ""), (2.4, ""), (2.6, "Its top is 3 deg")):
        one = replace(thing, level=replace(thing.level, off=math.radians(by)))
        assert "".join(its_top(one)).startswith(said) and bool(its_top(one)) == bool(said)


def test_the_rest_of_the_answer_is_as_it_is_without_that_line() -> None:
    for things in ([BLOCK], [*RIM, FLOOR, GRIP], list(CAP)):
        top = max(box[0][2] + box[1][2] / 2 for box in things if len(box) < 4)
        at = (0.5, 0.0, 0.008) if FLOOR in things else (0.5, 0.0, top)
        thing = under(scene(*things, eyes=(SHOULDER, ABOVE)), at, "eye1")
        lines, bare = measure.words(thing).split("\n"), measure.words(replace(thing, level=None))
        (said,) = its_top(thing)
        assert [line for line in lines if line != said] == bare.split("\n")
        assert " mm from above, " in lines[lines.index(said) - 1]
