"""A numbered grip and a numbered place, flown: the way there, what keeps the hand from it, and the
call to send next with which each answer ends."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.movements import anew, bring, carry, named, placed, room, take
from tests.test_robolab_grips import memory
from tests.test_robolab_measure import scene
from tests.test_robolab_verbs import (
    HAND_CAMERA,
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    pixel,
)

__all__ = ["_loops_closed"]

EYES = ((0.5, 0.0, 1.2), (0.5, 0.01, 0.0)), ((1.2, -0.5, 0.8), (0.45, 0.0, 0.05))
"""One camera straight over the table, and one that sees the sides of what stands there."""
BLOCK = (0.5, -0.2, 0.03), (0.12, 0.036, 0.06), 0.0
"""What the hand takes in these flights, 4 cm wide."""
FREE = (0.5, 0.2, 0.0)
"""A point of the table with nothing round it."""


def flies(*things: Any, eyes: Any = EYES, **arm: Any) -> Pilot:
    """The open hand in the start pose, after a look at these."""
    fly = Pilot(SolvedArm("joint", **{"kilos": 0.3, "thing_mm": 36, "stands": True, **arm}))
    return looks(fly, *things, eyes=eyes)


def looks(fly: Pilot, *things: Any, eyes: Any = EYES) -> Pilot:
    fly.arm.cameras = scene(*things, eyes=eyes)
    fly.ok("wait", seconds=0.5)  # nothing comes to stand there without some time
    fly.ok("observe")
    return fly


def measures(fly: Pilot, point: Any = (0.5, -0.2, 0.06)) -> list[named.Named]:
    """The grips that the pilot is told of the thing at a point."""
    u, w = pixel(fly.arm.cameras["eye0"], point)
    said = fly.ok("measure", camera="eye0", u=u, v=w)
    numbers = [int(one) for one in re.findall(r"^Grip (\d+), ", said, re.M)]
    return [one for one in memory(fly).grips if one.number in numbers]


def asks(fly: Pilot, point: Any = FREE, **given: Any) -> str:
    """What `room` says of the surface at a point."""
    u, w = pixel(fly.arm.cameras["eye0"], point)
    return fly("room", camera="eye0", u=u, v=w, **given).summary


def rooms(fly: Pilot, point: Any = FREE, **given: Any) -> list[placed.Spot]:
    """The places that the pilot is told round a point."""
    said = asks(fly, point, **given)
    numbers = [int(one) for one in re.findall(r"^Place (\d+): ", said, re.M)]
    return [one for one in memory(fly).places if one.number in numbers]


def ready(said: str, verb: str) -> dict[str, Any]:
    """The one call of a verb that an answer has ready to send."""
    calls = re.findall(rf"`{verb}` (\{{[^}}]*\}})", said)
    assert len(calls) == 1, said
    return dict(json.loads(calls[0]))


def chain(said: str) -> list[tuple[str, dict[str, Any]]]:
    """The calls that an answer has ready to send in one chain, or none."""
    _, begins, rest = said.partition("`robot_run_verbs` ")
    steps = json.JSONDecoder().raw_decode(rest)[0]["steps"] if begins else []
    return [(one["verb"], one.get("params", {})) for one in steps]


def path(fly: Pilot) -> list[np.ndarray]:
    """Where the tool point is after each step from here on."""
    seen: list[np.ndarray] = []
    step = fly.arm._step

    def watched(target: np.ndarray) -> None:
        step(target)
        seen.append(fly.arm.point.copy())

    fly.arm._step = watched  # type: ignore[method-assign]
    return seen


def askew(fly: Pilot, angles: Any) -> float:
    """How many degrees the hand is turned off these angles."""
    return math.degrees(g.angle_between(fly.arm.tool[3:], v.rotation_of(*angles)))


def taken(*things: Any, **arm: Any) -> Pilot:
    """The block in the hand, 3 cm up."""
    fly = flies(BLOCK, *things, **arm)
    fly.ok("take", grip=measures(fly)[0].number)
    return fly


@pytest.fixture
def no_look_between(monkeypatch: pytest.MonkeyPatch) -> None:
    """No movement takes one by itself: the drawn pictures show a thing where it was before."""

    async def picture(body: Any) -> None:
        return None

    monkeypatch.setattr(anew, "picture", picture)


# ── to a grip ────────────────────────────────────────────────────────────────────────────────


def test_a_grip_is_gone_to_by_its_number_from_wherever_the_hand_is() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    before = path(fly)
    said = fly.ok("take", grip=one.number)
    assert re.match(rf"Went to grip {one.number}.*, closed on 36 mm at \(", said), said
    assert "lifted 3 cm" in said and fly.arm.grips
    assert fly.arm.point == pytest.approx(one.at + np.array([0, 0, 0.03]), abs=0.006)
    # it came straight in along the fingers, over the last 10 cm at the least
    low = [at for at in before if at[2] < one.begins[2] - 0.005]
    assert max(np.hypot(*(at - one.at)[:2]) for at in low) < 0.006


def test_a_number_that_nobody_was_told_moves_nothing() -> None:
    fly = flies(BLOCK)
    some, sent = measures(fly), len(fly.arm.sent)
    said = fly.no("take", grip=some[-1].number + 5)
    last = max(one.number for one in some)
    assert f"there is no grip {some[-1].number + 5}: `measure` names them, the last was" in said
    assert said.startswith("Not moved: ") and str(last) in said and len(fly.arm.sent) == sent


def test_what_the_pilot_names_besides_goes_before_what_the_grip_says() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    fly.ok("take", grip=one.number, z=0.045, lift_cm=5)
    assert fly.arm.point == pytest.approx([*one.at[:2], 0.095], abs=0.006)


def test_a_hand_that_is_closed_on_something_takes_nothing_else() -> None:
    fly = taken()
    u, w = pixel(fly.arm.cameras["eye0"], (0.5, -0.2, 0.06))
    sent = len(fly.arm.sent)
    said = fly.no("take", grip=1)
    assert "Set that down first" in said and len(fly.arm.sent) == sent
    assert fly.arm.grips and u and w


def test_what_a_take_has_only_weighed_the_same_grip_lifts_wherever_the_hand_was_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a practice flight something stopped the hand before the grip. It closed there and weighed,
    and the call that its answer named was refused: the hand was closed on something."""
    monkeypatch.setattr(take, "fits_lean", lambda held: False)
    fly = flies(BLOCK, kilos=0.9)
    one = measures(fly)[0]
    fly.arm.wall = lambda at: np.array([*at[:2], max(at[2], one.at[2] + 0.008)])
    said = fly.ok("take", grip=one.number)
    assert "something stopped it 0.8 cm before the point" in said and "not lifted" in said, said
    assert "Set that down first" in fly.no("take", grip=one.number, x=float(one.at[0]) + 0.05)
    assert "lifted 3 cm" in fly.ok("take", grip=one.number, lean=0)


def test_a_hand_that_is_there_already_goes_straight_in() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    fly.ok("move_tool", **dict(zip("xyz", one.begins.tolist(), strict=True)), yaw=one.angles[0])
    before = path(fly)
    said = fly.ok("take", grip=one.number)
    assert not said.startswith("Went to")
    assert max(at[2] for at in before[:5]) <= one.begins[2] + 0.002


def test_the_hand_goes_to_a_grip_the_way_round_that_turns_it_least() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    turned = v._wrapped(math.radians(one.angles[0] + 180.0))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.3, yaw=turned)
    fly.ok("take", grip=one.number)
    assert askew(fly, (turned, 90.0, 0.0)) < 3


def test_the_hand_goes_over_what_stands_between() -> None:
    wall = (0.5, -0.08, 0.14), (0.5, 0.03, 0.28), 0.0
    fly = flies(BLOCK, wall)
    one = measures(fly)[0]
    before = path(fly)
    fly.ok("take", grip=one.number)
    over = [at[2] for at in before if abs(at[1] + 0.08) < 0.05]
    assert over and min(over) > 0.28 + 0.03
    assert fly.arm.grips


def test_where_nothing_goes_to_a_grip_the_answer_says_what_is_in_the_way_and_names_another() -> (
    None
):
    fly = flies(BLOCK)
    some = measures(fly)
    # since then something came to stand right over the first of them
    first = some[0]
    x, y, _ = first.at
    roof = (float(x), float(y), 0.2), (0.05, 0.05, 0.02), 0.0
    looks(fly, BLOCK, roof)
    sent = len(fly.arm.sent)
    said = fly.no("take", grip=first.number)
    assert re.match(r"Not moved: by the looks so far .* would stand in what is .*z 0\.21", said), (
        said
    )
    assert len(fly.arm.sent) == sent
    # one of the others, or where the hand gets to none of them a new one: and that goes
    [call] = re.findall(r"`take` (\{[^}]*\})", said)
    assert json.loads(call)["grip"] in {one.number for one in memory(fly).grips} - {first.number}
    fly.ok("take", **json.loads(call))


def test_what_stops_the_hand_on_its_way_to_a_grip_is_told_by_the_looks() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    fly.arm.wall = lambda at: np.array([at[0], max(at[1], -0.1), at[2]])
    said = fly.no("take", grip=one.number)
    told = rf"^Not taken: something stopped the hand on the way to grip {one.number}, at \(.+?\)\. "
    assert re.search(told + r"By the looks nothing stands .*`observe`", said), said
    assert "closed" not in said and not fly.arm.grips


@pytest.mark.usefixtures("no_look_between")
def test_what_has_been_taken_away_is_not_looked_for_where_it_was() -> None:
    fly = taken()
    spot = rooms(fly)[0]
    fly.ok("carry", place=spot.number)
    fly.ok("set_down", place=spot.number)
    sent = len(fly.arm.sent)
    said = fly.no("take", grip=1)
    assert "what grip 1 was on is no longer there" in said and len(fly.arm.sent) == sent


def test_what_lay_under_the_thing_that_was_taken_is_there_once_a_look_has_shown_it() -> None:
    """It lies right where the other was gripped, and was told as gone as often as it was named."""
    size = (0.12, 0.036, 0.025)
    lower, upper = ((0.5, -0.2, 0.0125), size, 0.0), ((0.5, -0.2, 0.0375), size, 0.0)
    fly = flies(lower, upper)
    fly.ok("take", grip=measures(fly, (0.5, -0.2, 0.05))[0].number)
    fly.ok("carry", x=0.5, y=0.2, z=0.2)
    fly.ok("set_down", down_cm=20)
    fly.ok("move_tool", x=0.36, y=0.0, z=0.342)
    looks(fly, lower, ((0.5, 0.2, 0.0125), size, 0.0))
    fly.ok("take", grip=measures(fly, (0.5, -0.2, 0.025))[0].number)


def test_what_a_later_look_no_longer_shows_there_is_gone_too() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    looks(fly)
    assert "is no longer there" in fly.no("take", grip=one.number)
    # and one that shows it there still does not take it for gone
    looks(fly, BLOCK)
    fly.ok("take", grip=one.number)


def test_after_it_has_taken_what_has_a_place_the_answer_has_that_ready() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    spot = rooms(fly)[0]
    said = fly.ok("take", grip=one.number)
    assert ready(said, "carry") == {"place": spot.number}


# ── to a place ───────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("yaw", [0.0, 60.0, -90.0])
def test_a_thing_is_carried_over_its_place_and_stands_there_turned_as_it_goes(yaw: float) -> None:
    fly = taken()
    spot = rooms(fly, yaw=yaw)[0]
    said = fly.ok("carry", place=spot.number)
    assert ready(said, "set_down") == {"place": spot.number}
    its = placed.held(memory(fly))
    assert its is not None
    goals = placed.goals(its, spot, (yaw, 90.0, 0.0))
    goal = min(goals, key=lambda one: askew(fly, one[1]))
    assert askew(fly, goal[1]) < 3
    assert fly.arm.point[:2] == pytest.approx(goal[0][:2], abs=0.006)
    assert fly.arm.point[2] > goal[0][2] + 0.04
    said = fly.ok("set_down", place=spot.number)
    assert not fly.arm.closed
    after = placed.find(memory(fly), spot.number)
    assert isinstance(after, placed.Spot) and after.used


def test_it_is_carried_over_what_stands_between_and_not_through_it() -> None:
    wall = (0.5, 0.0, 0.1), (0.5, 0.03, 0.2), 0.0
    fly = taken(wall)
    spot = rooms(fly)[0]
    before = path(fly)
    fly.ok("carry", place=spot.number)
    its = placed.held(memory(fly))
    assert its is not None
    under = float(its.at[2])  # so far under the tool point is its lower side
    over = [at[2] - under for at in before if abs(at[1]) < 0.03]
    assert over and min(over) > 0.2


@pytest.mark.parametrize("high", [0.026, 0.032, 0.035, 0.038])
def test_a_wall_between_is_gone_over_however_high_it_is(high: float) -> None:
    """A way that was over it by just so much as is told stayed as high as it was, and was refused
    for the centimetre that it was to have besides: at 3 of these 4 heights."""
    fly = taken(((0.5, 0.0, high / 2), (0.3, 0.03, high), 0.0))
    fly.ok("carry", place=rooms(fly)[0].number)


def test_it_ends_over_the_walls_round_its_place() -> None:
    """What was held flat was not carried over a place with a rim of 5 cm round it."""
    walls = [((0.5, 0.2 + y, 0.06), (0.2, 0.01, 0.12), 0.0) for y in (-0.05, 0.05)]
    walls += [((0.5 + x, 0.2, 0.06), (0.01, 0.11, 0.12), 0.0) for x in (-0.1, 0.1)]
    fly = taken(*walls)
    spot = rooms(fly)[0]
    assert spot.height == pytest.approx(0.0, abs=0.002)
    fly.ok("carry", place=spot.number)
    its = placed.held(memory(fly))
    assert its is not None and fly.arm.point[2] - float(its.at[2]) > 0.12
    fly.ok("set_down", place=spot.number)


def test_it_ends_over_those_walls_too_where_the_thing_itself_had_stopped_the_hand() -> None:
    """Something as wide as the open hand stopped the fingertips on its top, and the hand closed
    right there. That counted as a touch after which nobody knows what stands where, so it went as
    low as it was, into the wall round its place."""
    walls = [((0.5, 0.2 + y, 0.06), (0.2, 0.01, 0.12), 0.0) for y in (-0.05, 0.05)]
    walls += [((0.5 + x, 0.2, 0.06), (0.01, 0.11, 0.12), 0.0) for x in (-0.1, 0.1)]
    fly = flies(BLOCK, *walls)
    one, spot = measures(fly)[0], rooms(fly)[0]
    stands, stops = fly.arm.wall, floor(float(one.at[2]) + 0.007)
    fly.arm.wall = lambda at: stands(stops(at))
    said = fly.ok("take", grip=one.number)
    assert "before the point, " in said, said
    fly.arm.wall = stands
    assert memory(fly).taken is not None and memory(fly).grip is not None
    fly.ok("carry", place=spot.number)
    its = placed.held(memory(fly))
    assert its is not None and fly.arm.point[2] - float(its.at[2]) > 0.12


def test_after_a_touch_on_its_way_it_still_goes_over_what_the_last_look_showed() -> None:
    """What stands where may have changed a little by then, and is still the best guess there is: it
    keeps the hand from nowhere, but the hand goes over it."""
    fly = taken(((0.5, 0.0, 0.1), (0.5, 0.03, 0.2), 0.0))
    spot = rooms(fly)[0]
    stands, fly.arm.wall = fly.arm.wall, lambda at: np.array([at[0], min(at[1], -0.16), at[2]])
    assert "Stopped at the first touch" in fly.no("carry", y=-0.1)
    assert memory(fly).taken is None
    fly.arm.wall, before = stands, path(fly)
    fly.ok("carry", place=spot.number)
    its = placed.held(memory(fly))
    assert its is not None
    over = [at[2] - float(its.at[2]) for at in before if abs(at[1]) < 0.03]
    assert over and min(over) > 0.2


def test_what_the_hand_has_met_somewhere_else_is_not_what_it_closes_on() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    stands, fly.arm.wall = fly.arm.wall, floor(0.1)
    fly.no("move_tool", x=0.45, y=0.1, z=0.05)
    fly.arm.wall = stands
    fly.ok("take", grip=one.number)
    assert memory(fly).taken is None and memory(fly).grip is None


@pytest.mark.parametrize("looked", [False, True])
def test_something_tall_is_carried_so_high_that_all_of_it_passes_over_its_neighbour(
    looked: bool,
) -> None:
    """A box of 9 by 5 by 18 cm has more points than what counted as held, so only what was between
    the pads did, and what stood near it counted as a part of it. It was carried against that."""
    box, beside = (0.09, 0.05, 0.18), ((0.5, -0.09, 0.085), (0.09, 0.05, 0.17), 0.0)
    fly = flies(((0.5, -0.2, 0.09), box, 0.0), beside, thing_mm=50)
    fly.ok("take", grip=measures(fly, (0.5, -0.2, 0.18))[0].number)
    spot = rooms(fly)[0]
    if looked:
        up = float(fly.arm.point[2] - memory(fly).closed[0][2])
        looks(fly, ((0.5, -0.2, 0.09 + up), box, 0.0), beside)
    its, before = placed.held(memory(fly)), path(fly)
    assert its is not None
    fly.ok("carry", place=spot.number)
    under = float(its.at[2])  # so far under the tool point is its lower side
    over = [at[2] - under for at in before if abs(at[1] + 0.09) < 0.045]
    assert over and min(over) > 0.17 + 0.01, min(over)


def test_what_hangs_far_down_comes_down_aslant_to_a_place_that_is_too_far_out_up_there() -> None:
    """Over what stands between it has to go so high that the arm does not reach out as far."""
    tall, beside = (0.05, 0.036, 0.26), ((0.45, -0.02, 0.12), (0.3, 0.03, 0.24), 0.0)
    fly = flies(((0.5, -0.2, 0.13), tall, 0.0), beside)
    fly.ok("take", grip=measures(fly, (0.5, -0.2, 0.26))[0].number)
    spot, its = rooms(fly, (0.62, 0.27, 0.0))[0], placed.held(memory(fly))
    assert its is not None
    under, before = float(its.at[2]), path(fly)
    said = fly.ok("carry", place=spot.number)
    assert "down aslant" in said, said
    over = [at[2] - under for at in before if abs(at[1] + 0.02) < 0.02]
    assert over and min(over) > 0.24 + 0.01, min(over)
    assert fly.arm.point[2] < max(at[2] for at in before) - bring.SLANT_M
    fly.ok("set_down", place=spot.number)


def test_no_more_than_some_other_places_are_worked_out_to_name_one_that_goes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each takes a second or more, and one answer took minutes."""
    fly, tried = taken(), list[int]()
    spots = rooms(fly, many=8)
    assert len(spots) == 8

    def none_goes(body: Any, free: Any, spot: Any, *_: Any, **__: Any) -> tuple[None, str]:
        tried.append(spot.number)
        return None, "it does not go"

    monkeypatch.setattr(bring, "_over_it", none_goes)
    monkeypatch.setattr(bring, "_by_start", lambda *_: "")
    fly.no("carry", place=spots[0].number)
    assert tried == [one.number for one in spots[: bring.OTHERS + 1]]
    tried.clear()
    monkeypatch.setattr(bring, "_holds_over", lambda body, its, spot: spot is spots[-1])
    fly.no("carry", place=spots[0].number)
    assert tried == [spots[0].number, spots[-1].number], "the arm cannot hold the hand over others"


def test_it_does_not_set_out_for_a_place_where_the_arm_gets_no_way_down() -> None:
    """One thing hung over its place so in our practice flights, and could not be set down there."""
    fly = taken()
    said = asks(fly, (0.26, 0.06, 0.0), many=1)
    low = "over that place the arm does not get straight down to z 0.02 with the hand at"
    if (stays := re.search(r"^Place (\d+): .* From here `carry` does not", said, re.M)) is None:
        assert ready_place(said) is not None, said
        said = asks(fly, (0.26, 0.06, 0.0), many=8)
        stays = re.search(r"^Place (\d+): .* From here `carry` does not", said, re.M)
    assert stays is not None and low in said, said
    before = path(fly)
    said = fly.no("carry", place=int(stays[1]))
    assert said.startswith(f"Not moved: {low}"), said
    assert not before


def ready_place(said: str) -> int | None:
    """The place for which an answer of `room` has the calls ready, if it has any."""
    return next((its["place"] for verb, its in chain(said) if verb == "carry"), None)


def test_the_first_place_that_is_named_is_one_to_which_the_hand_gets_with_what_it_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In our practice flights 10 of 18 calls that `room` had ready for what the hand held were
    refused, 5 times the same one running."""
    fly, over, refused = taken(), bring._over, list[placed.Spot]()

    def not_those(body: Any, free: Any, spot: Any, *more: Any, **last: Any) -> Any:
        if len(refused) < 2:
            refused.append(spot)
            return None, "the point is 0.03 m past the arm's reach"
        return over(body, free, spot, *more, **last)

    monkeypatch.setattr(bring, "_over", not_those)
    said = asks(fly)
    lines = re.findall(r"^Place (\d+): (.*)$", said, re.M)
    assert len(lines) == room.TOLD and ready_place(said) == int(lines[0][0]), said
    stays = "From here `carry` does not set out for it: the point is 0.03 m past the arm's reach."
    assert [stays in line for _, line in lines] == [False, True, True], said
    # those two are the nearest to the pixel
    spots = {one.number: one for one in memory(fly).places}
    far = [float(np.hypot(*(spots[int(n)].middle - FREE[:2]))) for n, _ in lines]
    assert far[0] >= max(far[1:]) - 0.001, far
    fly.ok("carry", place=int(lines[0][0]))
    fly.ok("set_down", place=int(lines[0][0]))


@pytest.mark.parametrize("home", [True, False])
def test_where_it_gets_to_none_of_them_no_call_is_ready_but_one_by_way_of_the_start_pose(
    monkeypatch: pytest.MonkeyPatch, home: bool
) -> None:
    fly, tried = taken(), list[int]()

    def none_goes(*_: Any, **__: Any) -> tuple[None, str]:
        tried.append(1)
        return None, "the point is 0.03 m past the arm's reach"

    monkeypatch.setattr(bring, "_over", none_goes)
    monkeypatch.setattr(
        bring, "_by_start", lambda *_: "By way of the start pose it goes: it" * home
    )
    said = asks(fly, many=8)
    assert len(tried) == room.SETS_OUT, "each takes a second or more"
    assert said.count("From here `carry` does not set out for it: ") == room.SETS_OUT, said
    assert not chain(said) and ("By way of the start pose it goes: it." in said) is home, said


def test_an_open_hand_is_asked_for_no_way_with_what_it_does_not_hold_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly = flies(BLOCK)
    measures(fly)

    def fails(*_: Any, **__: Any) -> None:
        raise AssertionError("nobody knows yet how it will sit in the hand")

    monkeypatch.setattr(bring, "_over", fails)
    assert [verb for verb, _ in chain(asks(fly))] == ["take", "carry", "set_down", "observe"]


def test_a_number_that_the_pilot_names_goes_before_that_of_the_place() -> None:
    fly = taken()
    spot = rooms(fly)[0]
    fly.ok("carry", place=spot.number, z=0.3)
    assert fly.arm.point[2] == pytest.approx(0.3, abs=0.006)


def test_what_nobody_has_measured_is_known_from_the_look_before_the_hand_closed() -> None:
    fly = flies(BLOCK)
    fly.ok("move_tool", x=0.5, y=-0.2, z=0.13, yaw=0)
    fly.ok("take", z=0.03)
    its = placed.held(memory(fly))
    assert its is not None and its.size.length == pytest.approx(0.12, abs=0.012)
    spot = rooms(fly)[0]
    fly.ok("carry", place=spot.number)
    fly.ok("set_down", place=spot.number)
    assert not fly.arm.closed


def test_a_hand_that_holds_nothing_carries_nothing_and_an_unknown_place_is_none() -> None:
    fly = flies(BLOCK)
    measures(fly)
    spot = rooms(fly)[0]
    assert "holds nothing" in fly.no("carry", place=spot.number)
    fly = taken()
    assert "there is no place 7: `room` names them" in fly.no("carry", place=7)


@pytest.mark.usefixtures("no_look_between")
def test_under_what_is_heavy_a_carry_leans_the_hand_by_itself() -> None:
    """`take` was told to lift it upright. What is known to hold in a hand that leans goes on so."""
    fly = flies(BLOCK, kilos=0.9)
    fly.ok("take", grip=measures(fly)[0].number, lean=0)
    spot = rooms(fly)[0]
    said = fly.ok("carry", place=spot.number)
    assert ", leaning 30 degrees " in said and "which `set_down` levels" in said, said
    assert ready(said, "set_down") == {"place": spot.number}
    fly.ok("set_down", place=spot.number)
    upright = flies(BLOCK, kilos=0.9)
    upright.ok("take", grip=measures(upright)[0].number, lean=0)
    assert "leaning" not in upright.ok("carry", place=rooms(upright)[0].number, lean=0)


def test_what_is_too_heavy_to_carry_is_hopped_to_its_place(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(carry, "fits_lean", lambda held: False)
    fly = flies(BLOCK, kilos=0.9)
    fly.ok("take", grip=measures(fly)[0].number, lean=0)
    near = rooms(fly, (0.5, -0.05, 0.0))[0]
    said = fly("carry", place=near.number).summary
    assert said.startswith("Not moved: it weighs about 0.9 kg"), said
    [(_, hop), look] = chain(said)
    assert look == ("observe", {}), "for whether it still stands"
    assert hop["x"] == pytest.approx(near.middle[0], abs=0.02)
    assert hop["y"] < -0.05  # as far on the way there as it goes at once


# ── and down there ───────────────────────────────────────────────────────────────────────────


def test_a_hand_that_is_not_over_the_place_lets_go_of_nothing_and_says_what_brings_it_there() -> (
    None
):
    fly = taken()
    spot = rooms(fly, yaw=90)[0]
    sent = len(fly.arm.sent)
    said = fly.no("set_down", place=spot.number)
    assert re.match(rf"Not let go: for place {spot.number} the hand is \d+ cm beside it: ", said)
    assert ready(said, "carry") == {"place": spot.number} and len(fly.arm.sent) == sent
    fly.ok("carry", place=spot.number)
    fly.ok("move_tool", yaw=float(np.degrees(0.0)) + 40)
    assert "degrees off" in fly.no("set_down", place=spot.number)


def test_what_is_too_light_to_be_felt_stands_by_what_was_measured() -> None:
    fly = taken(kilos=0.02, stands=False)
    spot = rooms(fly)[0]
    fly.ok("carry", place=spot.number)
    said = fly.ok("set_down", place=spot.number)
    assert "it felt no touch, but stands by what was measured" in said
    assert not fly.arm.closed


def test_where_it_has_no_room_it_is_let_go_of_where_it_was_stopped() -> None:
    fly = taken()
    spot = rooms(fly)[0]
    memory(fly).places = tuple(
        replace(one, fits=False) if one.number == spot.number else one for one in memory(fly).places
    )
    fly.ok("carry", place=spot.number)
    its = placed.held(memory(fly))
    assert its is not None
    fly.arm.wall = floor(float(its.at[2]) + 0.07)
    said = fly.ok("set_down", place=spot.number)
    assert not fly.arm.closed and f"7 cm over its height at place {spot.number}, " in said


def test_what_stops_it_far_over_a_place_where_it_has_room_is_told_and_it_is_kept() -> None:
    fly = taken()
    spot = rooms(fly)[0]
    fly.ok("carry", place=spot.number)
    its = placed.held(memory(fly))
    assert its is not None
    fly.arm.wall = floor(float(its.at[2]) + 0.07)
    said = fly.no("set_down", place=spot.number)
    assert said.startswith("Not let go: something stopped it from below") and fly.arm.closed
    assert f" and still 7 cm over its height at place {spot.number}. " in said, "it named no z"
    assert " a part of it. Go up and past that: `robot_run_verbs` {" in said


def test_a_place_where_something_stands_by_now_is_not_named_again() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    first = rooms(fly, many=3)
    said = fly.ok("take", grip=one.number)
    assert ready(said, "carry") == {"place": first[0].number}
    fly.ok("carry", place=first[0].number)
    fly.ok("set_down", place=first[0].number)
    left = [one for one in memory(fly).places if not one.used]
    assert [one.number for one in left] == [one.number for one in first[1:]]


# ── all of it in one chain ───────────────────────────────────────────────────────────────────


def test_the_calls_that_a_free_place_comes_with_bring_the_thing_there_as_they_are_written() -> None:
    fly = flies(BLOCK)
    one = measures(fly)[0]
    steps = chain(asks(fly))
    spot = memory(fly).places[0]
    assert [verb for verb, _ in steps] == ["take", "carry", "set_down", "observe"]
    assert steps[0][1] == {"grip": one.number}
    assert steps[1][1] == steps[2][1] == {"place": spot.number}
    for verb, params in steps:
        fly.ok(verb, **params)
    assert not fly.arm.closed
    its = memory(fly).taken[-1] if memory(fly).taken else None
    assert its is not None and its.stands is not None
    assert its.stands[0][:2] == pytest.approx(spot.middle, abs=0.02)


def test_what_the_hand_has_by_then_is_only_carried_there_and_set_down() -> None:
    steps = chain(asks(taken()))
    assert [verb for verb, _ in steps] == ["carry", "set_down", "observe"]


def test_nothing_is_brought_where_the_hand_has_no_room_or_nobody_knows_what_it_is() -> None:
    fly = flies(BLOCK)
    assert chain(asks(fly, length_cm=12, width_cm=4)) == []  # nobody has measured such a thing
    measures(fly)
    assert chain(asks(fly))
    # between two walls the thing has room, but the open hand has none by any of its grips
    walls = [((0.5, 0.2 + y, 0.06), (0.4, 0.02, 0.12), 0.0) for y in (-0.05, 0.05)]
    ends = [((0.5 + x, 0.2, 0.06), (0.02, 0.12, 0.12), 0.0) for x in (-0.1, 0.1)]
    looks(fly, BLOCK, *walls, *ends)
    measures(fly)
    said = asks(fly)
    assert "No room for the open hand by its grips" in said and chain(said) == [], said


def test_nothing_is_brought_beside_what_may_be_open_before_somebody_has_looked_into_it() -> None:
    sides = [((0.5, 0.2 + y, 0.075), (0.2, 0.01, 0.15), 0.0) for y in (-0.075, 0.075)]
    ends = [((0.5 + x, 0.2, 0.075), (0.01, 0.14, 0.15), 0.0) for x in (-0.095, 0.095)]
    fly = flies(BLOCK, *sides, *ends, eyes=EYES[1:])
    fly.ok("move_tool", x=0.35, y=-0.3, z=0.25)
    pose = g.pose_matrix(fly.arm.tool) @ HAND_CAMERA
    on_hand = tuple(pose[:3, 3]), tuple(pose[:3, 3] + pose[:3, 2])
    looks(fly, BLOCK, *sides, *ends, eyes=(EYES[1], on_hand))
    measures(fly)
    said = asks(fly, (0.5, 0.12, 0.1))
    assert "no picture shows a floor in it" in said and chain(said) == [], said
    assert ready(said, "look_at")


def test_what_is_to_be_looked_at_from_above_first_is_not_taken_before() -> None:
    fly = flies(BLOCK)
    measures(fly)
    kept = memory(fly).grips
    memory(fly).grips = tuple(replace(one, look="`look_at` {}") for one in kept)
    assert chain(asks(fly)) == []
    memory(fly).grips = (kept[0], *(replace(one, look="`look_at` {}") for one in kept[1:]))
    assert chain(asks(fly))[0] == ("take", {"grip": kept[0].number})


@pytest.mark.parametrize("hand", [True, False])
def test_what_is_over_a_place_is_looked_at_before_a_thing_is_brought_there(hand: bool) -> None:
    """Where the arm has to go up higher than any picture shows, that look comes before any place is
    named. With no camera on the hand nothing can look there, and the thing goes there as it is."""
    fly = flies(BLOCK, hand=hand)
    measures(fly)
    brings = ["take", "carry", "set_down", "observe"]
    assert [verb for verb, _ in chain(asks(fly))] == brings
    fly.arm.cameras = scene(BLOCK, eyes=[((-0.1, 0.2, 0.3), (0.5, 0.2, 0.0))])
    fly.ok("wait", seconds=0.5)
    fly.ok("observe")
    memory(fly).looks = ()  # as after something else was touched
    said = asks(fly)
    assert ("no look shows what is over z 0." in said) == hand, said
    assert ("Place " in said) == ("No look shows what is over z 0." in said) == (not hand), said
    first = ["look_at", "observe", "room"]
    assert [verb for verb, _ in chain(said)] == (first if hand else brings), said
    if hand:
        fly.ok("look_at", **chain(said)[0][1])


def test_what_goes_far_over_its_place_is_not_brought_there_and_what_lies_on_its_rim_is() -> None:
    long = (0.47, -0.2, 0.01), (0.36, 0.03, 0.02), 0.0
    fly = flies(long)

    def on(size: float) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
        """On something flat and so large, which it is longer than."""
        looks(fly, long, ((0.5, 0.2, 0.01), (size, size, 0.02), 0.0))
        measures(fly, (0.47, -0.2, 0.02))
        said = asks(fly, (0.5, 0.2, 0.02))
        return said, chain(said)

    said, steps = on(0.16)
    assert "level at z 0.020." in said and "sticks out over the edge" in said, said
    assert [verb for verb, _ in steps] == ["take", "carry", "set_down", "observe"]
    said, steps = on(0.1)
    assert "level at z 0.020." in said and steps == [], said
