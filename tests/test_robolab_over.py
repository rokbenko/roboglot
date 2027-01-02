"""What `over.py` says of a grip whose fingers have room and the hand that follows them has not, in
scenes whose things are known."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.wirecodec import State
from roboglot_robolab.movements import measure, over, placed, space
from roboglot_robolab.transport import Seen
from tests.test_robolab_measure import Box, scene, under

FRONT, ABOVE = ((-0.1, 0.35, 0.3), (0.6, 0.0, 0.08)), ((0.1, 0.5, 1.0), (0.55, 0.0, 0.1))
"""One camera that sees under a roof from the front, and one that sees over what is tall."""
LOW: Box = (0.6, 0.0, 0.03), (0.05, 0.05, 0.06), 0.0
"""A small box on the table."""
TABLE: Box = (0.5, 0.0, -0.05), (2.0, 2.0, 0.1), 0.0


def look(*things: Any, eyes: Sequence[Any] = (FRONT, ABOVE)) -> Seen:
    """What the cameras see with the arm out of the way."""
    tool = g.base_for_point(np.array([0.36, 0.0, 0.6]), g.DOWN, g.pad_forward(0.0))
    q = kinematics.inverse(tool, kinematics.START_RAD)
    assert isinstance(q, kinematics.Solved)
    return Seen(State(0.0, 0, np.array(tool), q.q, 0.0), scene(*things, eyes=eyes))


def found(*yaws: float, stands: float = 0.0) -> measure.Thing:
    """What `measure` finds on the small box: a grip from above at each of these yaws."""
    spot = np.array([0.6, 0.0])
    grips = [measure.Grip(math.radians(yaw), 0.05, spot, spot, 0.06, 0.04) for yaw in yaws]
    none = np.empty((0, 3))
    return measure.Thing(none, [], middle=spot, top=0.06, stands=stands, grips=grips)


def room(yaw: float, pitch: float, at: Sequence[float], *boxes: Box, roll: float = 0.0) -> float:
    """How far the skin of the hand is from these boxes, whose sides run along x and y."""
    turn = g.matrix(verbs.rotation_of(yaw, pitch, roll))
    hand = space.Hand.of(0.0)
    skin = hand.stands(np.array(at)[None], turn[None])[0]
    gaps = []
    for middle, size, _ in boxes:
        beyond = np.maximum(np.abs(skin - np.array(middle)) - np.array(size) / 2, 0.0)
        gaps.append(float((np.linalg.norm(beyond, axis=1) - hand.radii).min()))
    return min(gaps)


def leant(thing: measure.Thing) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Yaw, pitch, the place before and the tool point of the hand that leans over a grip."""
    hold = thing.leant
    assert hold is not None and hold.begins is not None and hold.grip.stuck == ""
    yaw, pitch, roll = hold.angles
    assert roll == 0
    return yaw, pitch, hold.begins, hold.at


def stuck(looks: Sequence[Seen], thing: measure.Thing) -> str:
    """Why all of the hand has no room at the first grip, by these looks."""
    assert over.whole_hand(looks, thing) == []
    return thing.grips[0].stuck


def test_where_all_of_the_hand_has_room_nothing_is_added_and_no_grip_is_turned() -> None:
    thing = found(0, 90)
    assert over.whole_hand([look(LOW)], thing) == []
    assert [math.degrees(grip.yaw) for grip in thing.grips] == [0, 90]
    assert thing.leant is None and not any(grip.stuck for grip in thing.grips)


def test_under_a_roof_it_says_what_is_over_it_and_names_a_lean_that_goes() -> None:
    roof: Box = (0.65, 0.0, 0.26), (0.24, 0.4, 0.02), 0.0
    thing = found(0)
    said = stuck([look(LOW, roof)], thing)
    assert re.match(r"there is no room: the [a-z ]+ would stand in what is ", said), said
    assert said.endswith("up to z 0.270, and turned by 180 degrees too"), said
    holds = replace(look(LOW, roof), pinches=True)
    assert stuck([holds], found(0)) == "", "it grips nothing more until that is let go"
    yaw, pitch, before, at = leant(thing)
    assert pitch <= 60 and abs(yaw) < 1, "from the front, where it is open"
    assert at[:2] == pytest.approx([0.6, 0.0], abs=0.001)
    for place in (before, at):
        assert room(yaw, pitch, place, roof, TABLE) > -0.005


def test_a_grip_that_has_room_only_turned_half_round_is_turned_and_that_is_told() -> None:
    tall: Box = (0.6, -0.12, 0.2), (0.3, 0.1, 0.4), 0.0  # 7 cm behind the hand at yaw 90
    assert room(90, 90, (0.6, 0.0, 0.04), tall) > 0 > room(-90, 90, (0.6, 0.0, 0.04), tall) + 0.005
    thing = found(-90)
    thing.grips[0].left = measure.Beside(0.03, None)
    (said,) = over.whole_hand([look(LOW, tall)], thing)
    assert said.startswith("Turned by 180 degrees, at yaw -90, the wrist would stand in what is ")
    assert re.search(r" is \d cm ahead, at \(0\.\d+, -0\.07\d\), up to z 0\.4\d\d\.$", said), said
    (grip,) = thing.grips
    assert math.degrees(grip.yaw) == pytest.approx(90)
    assert grip.left is None and grip.right is not None, "what is beside it is on its other side"

    thing, part = found(), measure.Piece(0.05, 0.05, 0.0, 0.06, 0.0, 0.05, [])
    part.holds.append(
        measure.Hold(grip, np.array([0.6, 0.0, 0.04]), (-90.0, 90.0, 0.0), ("a", "b"))
    )
    thing.part = part
    (said,) = over.whole_hand([look(LOW, tall)], thing)
    (hold,) = part.holds
    assert said.startswith("Turned by 180 degrees, at yaw -90, the wrist would")
    assert (hold.angles, hold.sides) == ((90.0, 90.0, 0.0), ("b", "a")), (
        "a part's grip is turned too"
    )


def test_a_hand_that_leans_along_a_rim_is_turned_half_round_for_its_room_too() -> None:
    tall: Box = (0.72, 0.0, 0.2), (0.1, 0.3, 0.4), 0.0  # 7 cm beyond it, where the arm is not
    spot, rolls = [0.6, 0.0, 0.04], (90.0, -90.0)
    stuck, goes = sorted(rolls, key=lambda roll: room(90, 70, spot, tall, roll=roll))
    assert room(90, 70, spot, tall, roll=goes) > 0 > room(90, 70, spot, tall, roll=stuck) + 0.005
    said = {}
    for roll in rolls:
        thing, grip = found(), found(90).grips[0]
        hold = measure.Hold(grip, np.array(spot), (90.0, 70.0, roll), ("below", "above"))
        thing.along = [hold]
        said[roll] = over.whole_hand([look(LOW, tall)], thing)
        assert thing.along[0].angles == (90.0, 70.0, goes)
        assert thing.along[0].sides == ("below", "above"), "it leans as before"
    assert said[goes] == []
    named = f"Turned by 180 degrees, at pitch 70, yaw 90, roll {stuck:.0f}, the "
    assert len(said[stuck]) == 1 and said[stuck][0].startswith(named), said


def test_beside_something_tall_it_leans_away_from_it() -> None:
    near: Box = (0.6, -0.09, 0.2), (0.3, 0.1, 0.4), 0.0  # 4 cm behind the hand at yaw 90
    thing = found(90)
    said = stuck([look(LOW, near)], thing)
    assert re.search(r": the .* is [45] cm behind it, at .*, up to z 0\.4", said), said
    yaw, pitch, before, at = leant(thing)
    assert pitch >= 45 and before[1] > at[1] + 0.01, "with the fingertips towards it"
    assert room(yaw, pitch, at, near) > -0.005


def test_a_leaning_hand_is_told_for_which_of_its_own_fingers_no_camera_sees_room() -> None:
    roof: Box = (0.65, 0.0, 0.26), (0.24, 0.4, 0.02), 0.0
    behind: Box = (0.6, -0.055, 0.018), (0.04, 0.03, 0.036), 0.0  # the small box hides it
    left, right = (((0.6, y, 0.35), (0.6, 0.0, 0.03)) for y in (0.6, -0.6))

    def said(*things: Box, eyes: Sequence[Any]) -> tuple[str, float]:
        thing = found(0)
        assert stuck([look(LOW, roof, *things, eyes=eyes)], thing)
        yaw, pitch, _, at = leant(thing)
        assert thing.leant is not None and abs(yaw) < 1, "its right side is that of the lower y"
        words = measure._hold_words(thing.leant, "")
        return words, room(yaw, pitch, at, *things) if things else math.inf

    words, free = said(behind, eyes=[left])
    assert free < -0.005, "the right finger would stand in it"
    unseen = "by the looks all of the hand has room, but no camera sees whether the finger to the "
    assert f"{unseen}right of it has room" in words
    words, _ = said(eyes=[left, right])
    assert "and all of the hand has room" in words and "no camera" not in words


def test_a_grip_that_goes_is_enough_and_the_other_one_is_told() -> None:
    near: Box = (0.6, -0.11, 0.12), (0.3, 0.1, 0.24), 0.0  # 6 cm to the right at yaw 0
    thing = found(0, 90)
    said = stuck([look(LOW, near)], thing)
    assert re.search(r": the .* is [67] cm to its right, .*, up to z 0\.24", said), said
    assert [grip.stuck for grip in thing.grips] == [said, ""] and thing.leant is None


def test_where_no_lean_goes_either_it_says_so() -> None:
    walls = [((0.6, y, 0.2), (0.4, 0.1, 0.4), 0.0) for y in (-0.11, 0.11)]
    walls += [((x, 0.0, 0.2), (0.1, 0.3, 0.4), 0.0) for x in (0.49, 0.71)]
    eyes = (((0.55, 0.05, 1.0), (0.6, 0.0, 0.0)), ABOVE)
    thing = found(0)
    assert stuck([look(LOW, *walls, eyes=eyes)], thing) and thing.leant is None
    assert len(thing.grips) == 1


def test_the_arm_behind_the_hand_needs_room_too() -> None:
    tall: Box = (0.42, 0.0, 0.16), (0.1, 0.3, 0.32), 0.0  # 13 cm off, towards the robot
    assert room(90, 90, (0.6, 0.0, 0.04), tall) > 0.02, "the hand itself has it"
    thing, low = found(90), found(90, stands=0.05)
    said = stuck([look(LOW, tall)], thing)
    assert re.search(r": the arm behind the hand .* 13 cm to its left", said), said
    assert said.endswith(", up to z 0.320, and turned by 180 degrees too"), said
    yaw, pitch, _, at = leant(thing)
    assert yaw == pytest.approx(90) and pitch <= 75 and room(yaw, pitch, at, tall) > 0
    assert stuck([look(LOW, tall)], low) == said
    assert low.leant is None, "no lean on what goes up by a centimetre only"


def lying(high: float, *others: Box, long: float = 0.2, wide: float = 0.02) -> measure.Thing:
    """What `measure` finds of a bar that lies on the table, and then of all of the hand there. An
    arm that holds a hand at pitch 35 goes in straight from both of its ends."""
    seen = look(((0.5, -0.2, high / 2), (long, wide, high), 70.0), *others)
    thing = under(seen.cameras, (0.5, -0.2, high), "eye1")
    over.whole_hand([seen], thing)
    return thing


def test_what_lies_flat_and_thin_is_first_taken_by_a_hand_that_leans_along_it() -> None:
    thing = lying(0.007)
    yaw, pitch, before, at = leant(thing)
    assert (yaw, pitch) == (pytest.approx(-110, abs=1), 35), "its fingers away from the robot"
    assert at == pytest.approx([0.5, -0.2, 0.021], abs=0.002)
    fingers = g.matrix(verbs.rotation_of(yaw, pitch, 0.0))[:, 0]
    assert at - before == pytest.approx(over.BACK_M * fingers, abs=0.001), "straight in along them"
    first, *named = (one for one in measure.words(thing).splitlines() if "With the hand" in one)
    assert first.startswith("With the hand at pitch 35, yaw -110, roll 0 the pads close on 2")
    assert ", straight in from (" in first and "and all of the hand has room." in first
    assert len(named) == 1 and named[0].startswith("With the hand at yaw 70 the pads close on 2")


def test_a_hand_leans_along_what_is_thin_from_the_end_that_has_room_and_from_none_without() -> None:
    a = math.radians(70)
    ends = [(0.5 + by * math.cos(a), -0.2 + by * math.sin(a), 0.06) for by in (0.155, -0.155)]
    walls: list[Box] = [(end, (0.03, 0.3, 0.12), 70.0) for end in ends]  # 14 cm off its middle
    yaws = [leant(lying(0.007, *some))[0] for some in ([], walls[:1], walls[1:])]
    assert yaws == pytest.approx([-110, 70, -110], abs=1)
    shut = lying(0.007, *walls)
    assert shut.leant is None and [grip.goes for grip in shut.grips] == [True], "as it was"


def test_no_hand_leans_along_what_is_thin_where_a_finger_would_come_down_on_a_neighbour() -> None:
    """Its fingers are where those of the one that points straight down would be, and that one had
    no room there. The lean was named first, and all of its hand had room."""
    a, off = math.radians(70), 0.042  # 2.2 cm between the two
    beside = 0.5 - off * math.sin(a), -0.2 + off * math.cos(a), 0.006
    thing = lying(0.007, (beside, (0.2, 0.02, 0.012), 70.0))
    assert thing.leant is None and [grip.free for grip in thing.grips] == [2]
    said = measure.words(thing)
    assert "pitch" not in said and "a finger would come down on what stands 22 mm" in said, said


def test_no_hand_leans_in_under_a_board_that_slopes() -> None:
    """The looks show its upper side, and all under that looked free. A level hand was named here,
    one of its fingers in the board or under it, wherever along the board the grip was."""
    yaw, slope = math.radians(95), math.radians(28)
    flat = math.cos(slope)
    up = np.array([math.cos(yaw) * flat, math.sin(yaw) * flat, math.sin(slope)])
    middle = np.array([0.55, 0.02, 0.12])
    eyes = ((-0.05, 0.45, 0.65), (0.5, 0.0, 0.05)), ((-0.1, 0.1, 0.45), (0.6, 0.0, 0.15))
    seen = look((tuple(middle), (0.43, 0.13, 0.018), 95.0, 28.0), eyes=eyes)
    for along in (-0.12, 0.0, 0.12):
        spot = middle + along * up
        top = float(spot[2]) + 0.009 / flat
        beside = measure.Beside(0.003, top)  # no finger has room from straight above
        grip = measure.Grip(yaw, 0.021, spot[:2], spot[:2], top, top - 0.02, beside, beside)
        none = np.empty((0, 3))
        thing = measure.Thing(none, [], middle=spot[:2], top=top, stands=None, grips=[grip])
        thing.length = thing.width = 0.021
        assert over.whole_hand([seen], thing) == [] and grip.free == 2
        assert thing.leant is None, thing.leant


def test_what_is_higher_or_has_no_clear_length_is_named_straight_down_as_before() -> None:
    for thing in (lying(0.02), lying(0.007, long=0.06, wide=0.058)):
        assert thing.leant is None and thing.grips and all(grip.goes for grip in thing.grips)
        assert "pitch" not in measure.words(thing)


def test_a_hand_that_was_stopped_is_told_what_stands_there_by_the_looks_before() -> None:
    tall: Box = (0.42, 0.0, 0.16), (0.1, 0.3, 0.32), 0.0
    at, turn = np.array([0.6, 0.0, 0.04]), verbs.rotation_of(90.0, 90.0, 0.0)
    said = over.stands([look(LOW, tall), None], at, turn)
    assert re.match(r"the arm behind the hand would stand in what is 13 cm to its left, at ", said)
    assert over.stands([look(LOW)], at, turn) == "" == over.stands([], at, turn)


SIDES = ((-0.3, 0.9, 0.9), (0.45, 0.0, 0.25)), ((1.2, -0.9, 0.9), (0.45, 0.0, 0.25))
"""Two cameras that see all the space over the table, from two sides."""
WALL: Box = (0.5, 0.0, 0.15), (0.3, 0.05, 0.3), 0.0
HELD: Box = (0.5, 0.25, 0.26), (0.05, 0.05, 0.12), 0.0
"""What the hand holds at z 0.30, 2 cm under its upper side, so that it reaches down 10 cm."""


def carries(*things: Any, wide: float = 0.05, z: float = 0.3, **memory: Any) -> Any:
    """The hand straight down at (0.5, 0.25, 0.30), closed on what is so wide, and what the last
    look showed; without a width it is open."""
    closure = float(np.interp(-wide, -np.array(g.PAD_GAP_M), g.PAD_CLOSURE)) if wide else 0.0
    at, ahead = np.array([0.5, 0.25, z]), g.pad_forward(closure)
    tool = g.base_for_point(at, g.DOWN, ahead)
    q = kinematics.inverse(tool, kinematics.START_RAD)
    assert isinstance(q, kinematics.Solved)
    state = State(0.0, 0, np.array(tool), q.q, closure)
    itself = ((tuple(place), r) for *place, r in space.body_of(q.q, tool, closure, None).tolist())
    seen = {"shown": Seen(state, scene(*things, *itself, eyes=SIDES)), **memory}
    arm = verbs.Arm(0.0, at, g.DOWN, at, g.DOWN, closure, bool(wide), q.q)
    return SimpleNamespace(ctx=verbs._Memory(**seen), arm=arm)


@pytest.mark.parametrize("most", [0.01, 0.05, 0.3])
def test_what_is_far_above_all_points_is_left_out_and_the_rest_is_measured_as_before(
    most: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ways over a place were worked out in minutes, most of that for a hand far above all."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    free = over.Free.of(carries(HELD, WALL))
    assert free is not None
    load, dice = free.load, np.random.default_rng(5)
    at = np.vstack(
        [
            dice.uniform((0.2, -0.5, -0.1), (0.9, 0.6, 0.9), (4000, 3)),
            load.points[dice.integers(len(load.points), size=500)] + dice.normal(0, most, (500, 3)),
            [[5.0, 5.0, 0.1], [-5.0, 0.0, 0.1], [0.5, 0.0, 5.0]],
        ]
    )
    (far, which), (its, theirs) = load.nearest(at, most), space.nearest(load.points, at, most)
    assert far == pytest.approx(its, abs=1e-9)
    near = its < most
    assert near.sum() > 100 and (which[near] == theirs[near]).all()
    counted, plain = list[int](), space.nearest

    def counts(points: np.ndarray, at: np.ndarray, most: float) -> Any:
        counted.append(len(at))
        return plain(points, at, most)

    monkeypatch.setattr(space, "nearest", counts)
    load.nearest(at, most)
    assert sum(counted) < 0.75 * len(at)


def across(z: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Up or down to a height and over the wall on it."""
    return [(np.array(at), g.DOWN) for at in ((0.5, 0.25, 0.3), (0.5, 0.25, z), (0.5, -0.25, z))]


def test_what_stands_in_the_way_of_what_hangs_from_the_hand_is_told_with_its_height(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    said = over.in_the_way(carries(HELD, WALL), across(0.36))
    told = re.fullmatch(
        r"what stands at \(0\.\d\d, 0\.0\d\) is 0\.30 m high, ([345]) cm higher than the lower "
        r"side of what you hold on this way\. Go over it from z (0\.4\d), or round it\.",
        said,
    )
    assert told is not None, said
    assert over.in_the_way(carries(HELD, WALL), across(float(told[2]))) == ""
    assert over.in_the_way(carries(HELD), across(0.36)) == "", "nothing stands there"
    assert over.in_the_way(carries(WALL, wide=0.0), across(0.36)) == "", "the hand alone goes over"
    said = over.in_the_way(carries(WALL, wide=0.0), across(0.25))
    assert re.match(r"what .* is 0\.30 m high, \d+ cm higher than the fingertips on ", said), said


def test_what_slides_down_in_the_hand_on_its_way_may_meet_what_it_would_have_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A box of 0.9 kg came down by 3.5 cm in a leaning hand before it met a rim that it was to pass
    by 2, and the looks had shown both."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    hand = carries(HELD, WALL)
    passes = next(z for z in np.arange(0.36, 0.5, 0.01) if not over.in_the_way(hand, across(z)))
    said = over.in_the_way(hand, across(passes), slides=0.04)
    told = re.fullmatch(
        r"what stands at \(0\.\d\d, -?0\.0\d\) is 0\.30 m high, \d cm higher than the lower side "
        r"of what you hold on this way if that slides down in the hand by ([1-4]) cm, as what is "
        r"so heavy may\. Go over it from z (0\.4\d), or round it\.",
        said,
    )
    assert told is not None, said
    for slides in (0.01, 0.02, 0.03, 0.04):  # however far it does by then
        assert over.in_the_way(hand, across(float(told[2])), slides=slides) == "", slides
        assert bool(over.in_the_way(hand, across(passes), slides=slides)) == (
            100 * slides >= int(told[1])
        ), "nor is it told less the farther it may slide"
    assert over.in_the_way(carries(HELD), across(passes), slides=0.04) == "", "nothing is there"
    alone = carries(WALL, wide=0.0)
    assert over.in_the_way(alone, across(0.36), slides=0.04) == "", "the hand itself stays"


def test_what_slides_down_onto_the_bare_table_meets_nothing_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`carry` set out with nothing that may slide by more than it hangs over the table: that was
    "0.00 m high" then, and to go round it. What stands on the table counts as before."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    low: Box = (0.5, 0.25, 0.09), (0.05, 0.05, 0.12), 0.0  # its lower side 3 cm over the table
    rim: Box = (0.5, 0.0, 0.01), (0.3, 0.05, 0.02), 0.0
    way = [(np.array([0.5, y, 0.13]), g.DOWN) for y in (0.25, -0.25)]
    assert over.in_the_way(carries(low, z=0.13), way, slides=0.05) == ""
    assert over.in_the_way(carries(low, rim, z=0.13), way) == ""
    said = over.in_the_way(carries(low, rim, z=0.13), way, slides=0.05)
    assert " is 0.02 m high, " in said and " if that slides down in the hand by " in said, said


def test_after_a_grip_and_nothing_else_the_look_before_it_still_says_what_stands_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    before = carries(HELD, WALL, wide=0.0).ctx.shown
    grip = np.array([0.5, 0.25, 0.3]), g.DOWN
    after = carries(HELD, WALL, shown=before, touched=True, grip=grip)
    assert " higher than the lower side of what you hold " in over.in_the_way(after, across(0.36))
    after.ctx.grip = None  # it touched something else too, and nobody knows what stands where
    assert over.in_the_way(after, across(0.36)) == ""


TALL: Box = (0.5, 0.25, 0.25), (0.09, 0.05, 0.18), 0.0
"""Held near its top, 14 cm of it under the tool point."""


@pytest.mark.parametrize(
    ("had", "hidden", "aside"),
    [(False, False, 0.0), (True, True, 0.0), (True, True, 0.05), (True, False, 0.05)],
)
def test_what_was_measured_hangs_from_the_hand_down_to_its_foot_and_what_is_near_it_does_not(
    had: bool, hidden: bool, aside: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """But for what has swung in the hand: a look that shows all of it says how that hangs, and
    where none does, what is near it may be of it still."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    near = (0.5, 0.33, 0.2), (0.09, 0.05, 0.4), 0.0
    round_it = [((0.5 + x, 0.255, 0.165), (0.01, 0.24, 0.33), 0.0) for x in (-0.11, 0.11)]
    round_it += [((0.5, 0.255 + y, 0.165), (0.23, 0.01, 0.33), 0.0) for y in (-0.12, 0.12)]
    x, y, z = np.mgrid[0.455:0.546:0.01, 0.225:0.276:0.01, 0.18:0.341:0.01]  # no look had its foot
    upper = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    upper = upper[(np.abs(upper[:, 0] - 0.5) > 0.04) | (np.abs(upper[:, 1] - 0.25) > 0.02)]
    size = placed.Size(np.array([0.5, 0.25]), 0.0, 0.09, 0.05, 0.16, 0.18, upper, False, -2.0)
    here, others = ((0.5 + aside, 0.25, 0.25), *TALL[1:]), [near, *(round_it if hidden else [])]
    shown = carries(here, *others, wide=0.05 if had else 0.0).ctx.shown
    closed = np.array([0.5, 0.25, 0.3]), g.DOWN, -1.0 if had else 1.0
    after = carries(shown=shown, touched=not had, measured=(size,), closed=closed)
    after.ctx.grip = None if had else closed[:2]
    load = over.loaded(after)
    assert load is not None
    low = float((load.hangs @ g.matrix(g.DOWN).T)[:, 2].min())
    whole = bool(aside) and not hidden
    assert low == pytest.approx(-0.14 if whole else -0.14 + over.SEEN_M, abs=0.002)
    if not whole:
        beside = load.others[np.abs(load.others[:, 1] - 0.33) < 0.026]
        assert (float(beside[:, 2].max(initial=0.0)) > 0.35) == (not aside)


@pytest.mark.parametrize("had", [True, False])
def test_the_last_look_still_tells_most_of_it_once_the_arm_has_met_something(
    had: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether the hand held the thing in that look already or has closed on it since."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    before = carries(HELD, WALL, wide=0.05 if had else 0.0).ctx.shown
    closed = np.array([0.5, 0.25, 0.3]), g.DOWN, -1.0 if had else 1.0
    after = carries(HELD, WALL, shown=before, touched=True, closed=closed)
    assert over.loaded(after) is None and over.Free.of(after) is None
    load, last = over.loaded(after, old=True), over.Free.last(after)
    assert load is not None and last is not None
    plain = over.loaded(carries(HELD, WALL))
    assert plain is not None
    assert load.hangs.min(axis=0) == pytest.approx(plain.hangs.min(axis=0), abs=0.011)
    assert load.hangs.max(axis=0) == pytest.approx(plain.hangs.max(axis=0), abs=0.011)
    assert load.meets(across(0.36)) is not None and load.meets(across(0.5)) is None
    after.ctx.closed = None
    assert over.Free.last(after) is None, "nobody knows what it holds"


def test_what_the_hand_hides_of_a_thing_it_holds_does_not_stand_in_its_own_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    long: Box = (0.5, 0.25, 0.3), (0.36, 0.03, 0.03), 0.0
    hand = carries(long, wide=0.03)
    assert over.in_the_way(hand, across(0.4)) == ""
    turned = verbs.rotation_of(90.0, 90.0, 0.0)
    way = [*across(0.4)[:2], (np.array([0.5, -0.25, 0.4]), turned)]
    assert over.in_the_way(hand, way) == "", "not where it turns there either"
    beside: Box = (0.63, 0.0, 0.2), (0.05, 0.05, 0.4), 0.0  # where only its end comes by
    assert " is 0.40 m high, " in over.in_the_way(carries(long, beside, wide=0.03), across(0.32))
    assert over.in_the_way(carries(beside, wide=0.0), across(0.32)) == "", "the hand alone does not"


def test_what_a_flat_thing_was_lifted_off_does_not_go_with_the_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    flat: Box = (0.5, 0.25, 0.30), (0.03, 0.16, 0.01), 0.0
    under: Box = (0.5, 0.25, 0.288), (0.28, 0.28, 0.006), 0.0  # a camera takes both for one thing
    beside: Box = (0.66, 0.0, 0.2), (0.05, 0.05, 0.4), 0.0  # which only that would meet
    assert over.in_the_way(carries(flat, under, beside, wide=0.03), across(0.36)) == ""


def test_what_stands_right_beside_the_held_thing_does_not_stop_it_on_its_way_straight_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It has come up along that already, and may go on. What hangs over it is told, and that the
    looks may be wrong there."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    flat: Box = (0.5, 0.25, 0.3), (0.03, 0.16, 0.01), 0.0
    beside: Box = (0.5, 0.351, 0.3), (0.12, 0.04, 0.3), 0.0  # 1 mm from its end, and 14 cm higher
    over_it: Box = (0.5, 0.351, 0.4), (0.12, 0.06, 0.02), 0.0
    up = across(0.42)[:2]
    assert over.in_the_way(carries(flat, beside, wide=0.03), up) == ""
    said = over.in_the_way(carries(flat, over_it, wide=0.03), up)
    assert re.fullmatch(
        r"on the way up the hand, or what it holds, would meet what is at \(0\.\d+, 0\.3\d+, "
        r"0\.4[01]\d\)\. If that stands beside it and not over it, go up with `move_tool` first\.",
        said,
    ), said
    lay: Box = (0.5, 0.25, 0.27), *flat[1:]
    after = carries(flat, wide=0.03, shown=carries(lay, beside, wide=0.0).ctx.shown)
    after.ctx.touched, after.ctx.grip = True, (np.array(lay[0]), g.DOWN)
    assert over.in_the_way(after, up) == "", "nor by the look before it closed"


def test_what_the_held_thing_hangs_together_with_still_stands_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def grid(*sizes: tuple[int, int]) -> np.ndarray:
        return np.stack(np.meshgrid(*(np.arange(a, b) for a, b in sizes)), -1).reshape(-1, 3) / 100

    held, row = grid((-2, 3), (-2, 3), (-2, 3)), grid((-2, 3), (3, 40), (-2, 3))
    monkeypatch.setattr(over, "_shown", lambda look, some: held)
    level = np.array([1.0, 0.0, 0.0, 0.0])
    told = over._hangs(None, np.vstack((held, row)), np.zeros(3), level, 0.05, True)
    assert told is not None
    hangs, stands = told
    assert len(hangs) == len(held) and not stands[: len(held)].any()
    assert stands[len(held) :][row[:, 1] > 0.13].all(), "what is farther off is not of it"
    assert not stands[len(held) :][row[:, 1] < 0.1].any(), "what is near it may be"


BOARD: Box = (0.5, 0.0, 0.14), (1.2, 1.6, 0.28), 0.0
"""For what is held at z 0.30 to have stood on something before."""


def test_on_a_low_way_nothing_counts_that_hung_together_with_the_thing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A camera may part a head from its handle. So by the look before the grip the head of a pan
    stood in the way of the pan itself, where it was to be set down 10 cm on from its place."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    handle: Box = (0.5, 0.27, 0.3), (0.03, 0.2, 0.03), 0.0
    head: Box = (0.5, 0.11, 0.31), (0.16, 0.12, 0.05), 0.0
    post: Box = (0.5, -0.1, 0.2), (0.05, 0.05, 0.4), 0.0
    grip = np.array([0.5, 0.25, 0.3]), g.DOWN
    way = [(np.array([0.5, y, z]), g.DOWN) for y, z in ((0.25, 0.3), (0.25, 0.33), (0.15, 0.33))]
    way.append((np.array([0.5, 0.15, 0.3]), g.DOWN))

    def after(*things: Box) -> Any:
        before = carries(*things, BOARD, wide=0.0).ctx.shown
        return carries(wide=0.03, shown=before, touched=True, grip=grip)

    pan = after(handle, head)
    assert " higher than the lower side of what you hold " in over.in_the_way(pan, way)
    assert over.in_the_way(pan, way, low=True) == ""
    beyond = [way[0], way[1], (np.array([0.5, -0.05, 0.33]), g.DOWN)]
    assert " is 0.40 m high, " in over.in_the_way(after(handle, head, post), beyond, low=True)


def test_on_a_low_way_what_stands_right_beside_the_thing_and_is_taller_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As in a practice flight: a tool had been set down right beside something 16 cm high, hung
    together with that in the look, and with the next hop swept it off the table."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    tool: Box = (0.5, 0.25, 0.3), (0.03, 0.24, 0.03), 0.0
    beside: Box = (0.5, 0.058, 0.365), (0.16, 0.144, 0.16), 0.0
    grip = np.array([0.5, 0.25, 0.3]), g.DOWN
    ways = ((0.25, 0.3), (0.25, 0.4), (0.05, 0.4), (0.05, 0.3))
    way = [(np.array([0.5, y, z]), g.DOWN) for y, z in ways]
    before = look(tool, beside, BOARD, eyes=SIDES)
    held = carries(wide=0.03, shown=before, touched=True, grip=grip)
    said = over.in_the_way(held, way, low=True)
    assert re.search(r" is 0\.4[45] m high, \d cm higher than the lower side ", said), said
    high = [(at + 0.12 * (0 < nth < 3) * verbs._Z, turn) for nth, (at, turn) in enumerate(way)]
    said = over.in_the_way(held, high, low=True)
    assert said.startswith("on the way down the hand, or what it holds, would meet what is "), said
    aside = [(np.array([0.5, 0.5 - y, z]), g.DOWN) for y, z in ways]
    assert over.in_the_way(held, aside, low=True) == "", "away from it the way is free"


@pytest.mark.parametrize("up", [0.0, 0.2])
def test_a_thing_that_stands_reaches_down_to_the_ground_though_others_hide_its_foot(
    monkeypatch: pytest.MonkeyPatch, up: float
) -> None:
    """In practice something heavy stood among others, and of its lower half no camera saw a thing.
    So by the looks it went over what is 10 cm high, and in truth would have swept it along. What
    it stands on may be a board, too, with the table round it."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    sizes = {
        (0.5, 0.25, 0.088): (0.094, 0.05, 0.176),
        (0.52, 0.10, 0.05): (0.10, 0.08, 0.10),
        (0.40, 0.06, 0.07): (0.07, 0.07, 0.14),
        (0.62, 0.02, 0.04): (0.08, 0.08, 0.08),
    }
    things: list[Box] = [((x, y, z + up), size, 0.0) for (x, y, z), size in sizes.items()]
    if up:
        things.append(((0.45, 0.05, up / 2), (0.5, 0.8, up), 0.0))
    grip = np.array([0.5, 0.25, 0.14 + up]), g.DOWN
    held = carries(*things, z=0.14 + up, touched=True, grip=grip)
    load = over.loaded(held, low=True)
    assert load is not None
    lowest = 0.14 + up + float((g.matrix(g.DOWN) @ load.at[load.hand :].T)[2].min())
    assert lowest == pytest.approx(up, abs=0.012)
    ways = ((0.25, 0.14), (0.25, 0.17), (-0.12, 0.17), (-0.12, 0.14))
    way = [(np.array([0.5, y, z + up]), g.DOWN) for y, z in ways]
    said = over.in_the_way(held, way, low=True)
    assert re.match(
        rf"what stands at \(0\.\d\d, 0\.1\d\) is {0.1 + up:.2f} m high, [67] cm higher than the "
        r"lower side of what you hold on this way\. Go over it from z 0\.\d\d\.$",
        said,
    ), said


def test_what_sticks_out_over_what_a_camera_sees_reaches_no_lower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Something that lies on a block goes on beyond it, and past the block there is room."""
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)
    bar: Box = (0.5, 0.25, 0.115), (0.03, 0.24, 0.03), 0.0
    block: Box = (0.5, 0.25, 0.05), (0.08, 0.08, 0.10), 0.0
    grip = np.array([0.5, 0.25, 0.115]), g.DOWN
    load = over.loaded(carries(bar, block, wide=0.03, z=0.115, touched=True, grip=grip), low=True)
    assert load is not None
    own = grip[0] + load.at[load.hand :] @ g.matrix(g.DOWN).T
    beyond = own[np.abs(own[:, 1] - 0.25) > 0.07]
    assert len(beyond) and beyond[:, 2].min() > 0.07, "a camera sees through right under it"
