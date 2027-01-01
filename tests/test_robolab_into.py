"""What is open to a side alone: a case with a roof, into which a hand gets level, and out again."""

from __future__ import annotations

import math
import re
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs as v
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import bring, carry, into, level, placed, space
from roboglot_robolab.movements.body import Body
from roboglot_robolab.movements.over import ARM_IN_M, Over
from tests.test_robolab_bring import chain, looks, no_look_between, path, ready
from tests.test_robolab_grips import memory
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, pixel

__all__ = ["_loops_closed", "no_look_between"]

FRONT = 0.56
"""Where the case begins that all of this is about: it is open there, towards the robot."""
BLOCK = (0.42, -0.24, 0.05), (0.06, 0.036, 0.1), 0.0
"""What goes in there, and stands in front of it."""
EYES = (
    ((-0.25, 0.1, 0.42), (0.6, 0.0, 0.05)),
    ((0.45, 0.0, 1.2), (0.45, 0.01, 0.0)),
    ((0.1, -0.7, 0.6), (0.5, 0.0, 0.05)),
)
"""One camera that looks into it, one from straight above, and one from the side."""
IN_IT = (0.65, 0.15, 0.0)


def case(
    high: float = 0.26, *, front: float = FRONT, lip: float = 0.0, deep: float = 0.18
) -> list[Any]:
    """A case that stands on the table and is open to the robot, 40 cm wide, so high inside and so
    deep, with a `lip` in front if it has one."""
    wide, y = 0.4, 0.15
    middle = front + deep / 2
    out = [
        ((middle, y, high + 0.01), (deep, wide + 0.04, 0.02), 0.0),
        ((front + deep + 0.01, y, high / 2), (0.02, wide + 0.04, high), 0.0),
        ((middle, y - wide / 2 - 0.01, high / 2), (deep, 0.02, high), 0.0),
        ((middle, y + wide / 2 + 0.01, high / 2), (deep, 0.02, high), 0.0),
    ]
    if lip:
        out.append(((front + 0.005, y, lip / 2), (0.01, wide, lip), 0.0))
    return out


def surface(*boxes: Any) -> np.ndarray:
    """Points a centimetre apart all over some boxes and the table round them."""
    along, across = np.arange(0.2, 1.0, 0.01), np.arange(-0.5, 0.5, 0.01)
    x, y = (one.reshape(-1) for one in np.meshgrid(along, across))
    out = [np.column_stack((x, y, np.zeros(len(x))))]
    for middle, size, _ in boxes:
        a, b, c = (np.linspace(-0.5, 0.5, 2 + int(one / 0.01)) * one for one in size)
        some = np.stack(np.meshgrid(a, b, c, indexing="ij"), axis=-1).reshape(-1, 3)
        half = np.array(size) / 2 - 1e-9
        out.append(some[(np.abs(some) >= half).any(axis=1)] + np.array(middle))
    return np.concatenate(out)


def thing(length: float = 0.06, width: float = 0.036, high: float = 0.1) -> np.ndarray:
    """The points of a box round a tool point that has it 5 cm over its foot, as a level hand does:
    ahead, to the left, and up."""
    axes = [np.linspace(-one / 2, one / 2, 5) for one in (length, width, high)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def load(pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The open hand with such a thing in it, how much room each part needs, and its turn."""
    parts, needs = into.of_hand()
    turn = v.rotation_of(0.0, pitch, 0.0)
    own = thing() @ matrix(turn)
    return np.vstack((parts, own)), np.append(needs, np.full(len(own), 0.005)), turn


# ── the way ──────────────────────────────────────────────────────────────────────────────────


def test_a_hand_that_leans_goes_out_to_its_wrist_and_one_from_above_to_both_sides() -> None:
    at = np.array([0.6, 0.0, 0.1])
    [out] = into.outs(at, v.rotation_of(0.0, 30.0, 0.0))
    assert out == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)
    [out] = into.outs(at, v.rotation_of(90.0, 60.0, 0.0))
    assert out == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    both = into.outs(at, v.rotation_of(0.0, 90.0, 0.0))
    assert both[0] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6), "towards the robot first"
    assert both[1] == pytest.approx(-both[0], abs=1e-6)


def test_the_way_in_is_level_from_where_nothing_hangs_over_the_hand_any_more() -> None:
    parts, needs, turn = load(30.0)
    at = np.array([0.65, 0.15, 0.05])
    way = into.finds(surface(*case()), parts, needs, at, turn)
    assert way is not None and way.up == into.UPS_M[0] and way.yaw in (180, -180)
    front, inside = way.front(at), way.inside(at)
    assert front[2] == inside[2] == pytest.approx(0.08) and front[1] == inside[1] == 0.15
    # the thing, 6 cm long, is out in front of the case, and not much farther
    assert FRONT - 0.09 < front[0] < FRONT - 0.03
    bare = into.finds(surface(), parts, needs, at, turn)
    assert bare is not None and bare.far == 0.0, "nothing hangs there at all"


def test_a_hand_that_does_not_get_under_has_no_way_in_and_over_a_lip_it_goes() -> None:
    parts, needs, turn = load(30.0)
    at = np.array([0.65, 0.15, 0.05])
    assert into.finds(surface(*case(0.13)), parts, needs, at, turn) is None
    steep = load(80.0)
    assert into.finds(surface(*case()), *steep[:2], at, steep[2]) is None
    lip = into.finds(surface(*case(lip=0.022)), parts, needs, at, turn)
    assert lip is not None and lip.up == 0.03
    assert into.finds(surface(*case(lip=0.05)), parts, needs, at, turn) is not None
    walls = case(), ((0.45, 0.15, 0.1), (0.02, 0.5, 0.2), 0.0)
    assert into.finds(surface(*walls[0], walls[1]), parts, needs, at, turn) is None, "shut in"


def test_to_which_side_a_place_is_open() -> None:
    foot = np.stack(np.meshgrid([-0.02, 0.0, 0.02], [-0.02, 0.0, 0.02]), axis=-1).reshape(-1, 2)
    its = {"foot": foot, "height": 0.0, "top": 0.1, "low": 0.26}
    middle = np.array([0.65, 0.15])
    open_ = into.opens(surface(*case()), middle=middle, **its)
    assert open_ is not None and abs(into.off(open_, 180.0)) <= 10
    # a roof on posts is open all round, and then it is the side that is nearest to the robot
    roof = into.opens(surface(case()[0]), middle=middle, **its)
    assert roof is not None and abs(into.off(roof, math.degrees(math.atan2(-0.15, -0.65)))) < 1
    shut = *case(), ((FRONT - 0.01, 0.15, 0.13), (0.02, 0.44, 0.26), 0.0)
    assert into.opens(surface(*shut), middle=middle, **its) is None
    # what stands in front of it on one side leaves the other
    low = surface(*case(), ((FRONT - 0.06, 0.15, 0.05), (0.06, 0.08, 0.1), 0.0))
    beside = into.opens(low, middle=middle, **its)
    assert beside is not None and 20 < abs(into.off(beside, 180.0)) < 70


# ── flown ────────────────────────────────────────────────────────────────────────────────────


def flies(*things: Any, **arm: Any) -> Pilot:
    fly = Pilot(SolvedArm("joint", **{"kilos": 0.2, "thing_mm": 36, "stands": True, **arm}))
    return looks(fly, *things, eyes=EYES)


def measured(fly: Pilot, point: Any = (0.39, -0.24, 0.07)) -> str:
    u, w = pixel(fly.arm.cameras["eye0"], point)
    return fly.ok("measure", camera="eye0", u=u, v=w)


def asked(fly: Pilot, point: Any = IN_IT, **given: Any) -> str:
    u, w = pixel(fly.arm.cameras["eye0"], point)
    return fly("room", camera="eye0", u=u, v=w, **given).summary


def test_the_answer_names_the_open_side_and_a_grip_that_gets_in_and_the_calls_do_it() -> None:
    fly = flies(BLOCK, *case())
    measured(fly)
    before = {one.number for one in memory(fly).grips}
    said = asked(fly)
    assert re.search(r"Something hangs over it from z 0\.2\d on, and it is open towards yaw", said)
    calls = chain(said)
    assert [verb for verb, _ in calls] == ["take", "carry", "set_down", "observe"], said
    number = calls[0][1]["grip"]
    one = next(its for its in memory(fly).grips if its.number == number)
    assert number not in before and one.angles[1] <= 60, "none that was known gets in there"
    fly.ok("take", **calls[0][1])
    seen = path(fly)
    fly.ok("carry", **calls[1][1])
    way = np.array(seen)
    inside = way[way[:, 0] > FRONT]
    assert len(inside) and np.ptp(inside[:, 2]) < 0.012, "level in"
    said = fly.ok("set_down", **calls[2][1])
    assert re.search(r"came \d+ cm level out from under what hangs there", said), said
    after = np.array(seen)[len(way) :]
    assert after[-1][0] < FRONT - 0.02 and after[after[:, 0] > FRONT][:, 2].max() < 0.2


@pytest.mark.usefixtures("no_look_between")
def test_what_is_held_so_that_it_does_not_get_in_is_put_back_and_taken_anew() -> None:
    fly = flies(BLOCK, *case())
    measured(fly)
    down = next(its for its in memory(fly).grips if its.angles[1] == 90)
    fly.ok("take", grip=down.number)
    said = asked(fly)
    calls = chain(said)
    verbs = [verb for verb, _ in calls if verb != "carry"]
    assert verbs == ["set_down", "take", "set_down", "observe"], said
    back = next(params for verb, params in calls if verb == "set_down")["place"]
    spot = next(its for its in memory(fly).places if its.number == back)
    assert spot.middle == pytest.approx(BLOCK[0][:2], abs=0.01)
    for verb, params in calls:
        fly.ok(verb, **params)
    assert fly.arm.point[0] < FRONT


def test_a_carry_to_such_a_place_names_the_calls_where_the_hand_has_the_thing_otherwise() -> None:
    fly = flies(BLOCK, *case())
    measured(fly)
    asked(fly)
    place = next(its.number for its in memory(fly).places if its.grip)
    down = next(its for its in memory(fly).grips if its.angles[1] == 90)
    assert "carry" not in fly.ok("take", grip=down.number), "which would be refused"
    said = fly.no("carry", place=place)
    assert "something hangs low over that place" in said and "at pitch 90" in said
    assert chain(said)[-3][0] == "carry" and chain(said)[-3][1] == {"place": place}, said


def test_a_hand_that_is_in_front_of_it_already_turns_there_and_goes_in() -> None:
    fronts, over = list[bring.Goes](), bring.over_place

    async def told(*given: Any) -> bring.Goes:
        fronts.append(await over(*given))
        return fronts[-1]

    fly = flies(BLOCK, *case())
    measured(fly)
    (_, takes), (_, goes), *_ = chain(asked(fly, yaw=0.0))  # or else it may go in turned otherwise
    fly.ok("take", **takes)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(bring, "over_place", told)
        fly.ok("carry", **goes)
    there = {one: fronts[0].asked[one] for one in ("x", "y", "z", "yaw")}
    fly.ok("carry", **{**there, "yaw": there["yaw"] + 30})
    said = fly.ok("carry", **goes)
    assert said.startswith("Turned there") and "level in" in said and "across" not in said, said


def test_where_the_hand_gets_to_no_grip_that_was_named_the_answer_has_one_to_which_it_does() -> (
    None
):
    its = (0.62, 0.15, 0.05), (0.06, 0.036, 0.1), 0.0
    fly = flies(its)
    measured(fly, (0.62, 0.15, 0.1))
    known = {one.number for one in memory(fly).grips}
    looks(fly, its, *case(), eyes=EYES)
    said = fly.no("take", grip=min(known))
    assert "is new and goes" in said, said
    new = ready(said, "take")["grip"]
    one = next(its for its in memory(fly).grips if its.number == new)
    assert new not in known and one.angles[1] <= 60
    fly.ok("take", grip=new)
    assert fly.arm.held


def test_where_nobody_knows_what_stands_where_a_look_goes_first() -> None:
    """`room` named a `carry` that refused and named `room`, and so on till the time was up."""
    fly = flies(BLOCK, *case())
    measured(fly)
    (_, takes), *_ = chain(asked(fly))
    fly.ok("take", **takes)
    with pytest.MonkeyPatch.context() as patched:  # as after it was put back twice without a look
        for one in ("over", "room"):
            patched.setattr(f"roboglot_robolab.movements.{one}.loaded", lambda *_, **__: None)
        calls = chain(asked(fly))
        said = fly.no("carry", **calls[1][1])
    assert [verb for verb, _ in calls] == ["observe", "carry", "set_down", "observe"]
    assert "nobody knows what stands where" in said and "`room`" not in said, said
    assert chain(said) == calls[:2]


def test_only_so_many_ways_of_the_arm_are_worked_out_for_one_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call may take a minute, and one `room` was not done by then."""
    monkeypatch.setattr("roboglot_robolab.movements.room.TAKEN", 0)
    fly = flies(BLOCK, *case())
    measured(fly)
    said = asked(fly)
    assert "No grip was found by which it gets in there" in said and "`take`" not in said, said


def test_of_grips_that_hold_as_well_that_for_which_the_hand_turns_less_goes_first() -> None:
    def grip(rate: float, yaw: float) -> Any:
        return SimpleNamespace(rate=rate, hand=matrix(v.rotation_of(yaw, 45.0, 0.0))), []

    some = [grip(0.95, 92.0), grip(0.9, -100.0), grip(0.85, 10.0), grip(0.7, 0.0)]
    first = sorted(some, key=partial(level._comes, 0.0))
    assert [one.rate for one, _ in first] == [0.85, 0.95, 0.9, 0.7]


def test_a_way_in_with_room_to_spare_counts_for_more_than_one_that_only_just_goes() -> None:
    """`carry` reckons it anew once the hand has the thing, and a little otherwise."""
    sure = list[int]()
    for high, pitches in ((0.33, (30.0, 45.0)), (0.28, (45.0,))):
        fly = flies(BLOCK, *case(high))
        measured(fly)
        its = memory(fly)
        ways = level.Level(Over((its.shown, *its.looks)), (0.0, 90.0, 0.0))
        spot = placed.Spot(1, np.array(IN_IT[:2]), 0.0, 0.0, 0.0, under=True, faces=0.0)
        for pitch in pitches:
            turn = v.rotation_of(0.0, pitch, 0.0)
            held = placed.Held(its.measured[0], np.array(BLOCK[0]), turn)
            sure.append(ways.gets_in(held, spot))
    assert sure == [2, 1, 0]


@pytest.mark.parametrize(("grips", "goes"), [(-88, True), (0, True), (-45, False), (92, False)])
def test_a_grip_counts_for_a_place_only_if_the_arm_gets_on_from_it(
    grips: float, goes: bool
) -> None:
    """The arm holds the hand in both poses. But from some of these grips on the wrist runs out of
    turn on the way, and there `carry` would refuse what `room` has promised."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.485, y=0.053, z=0.1, yaw=grips, pitch=45)
    arm = v.Arm.of(fly.run(fly.arm.get_state()))
    ctx: Any = SimpleNamespace(transport=fly.arm, dry_run=False)
    assert arm is not None
    way = into.Into(np.array([-1.0, 0.0, 0.0]), 0.12, 0.02)
    there = np.array([0.62, 0.06, 0.08]), (5.0, 45.0, 0.0), way
    assert (carry.gets_level(Body(ctx, arm, arm, True), *there) is not None) is goes
    assert Pilot(SolvedArm("joint")).ok("move_tool", x=0.62, y=0.06, z=0.1, yaw=5, pitch=45)


@pytest.mark.parametrize("met", [False, True])
def test_out_from_under_something_a_carry_goes_level_first(met: bool) -> None:
    """Also where the arm has `met` more by then than what it took: the last look has the roof."""
    fly = flies(((0.62, 0.15, 0.05), (0.06, 0.036, 0.1), 0.0), *case())
    fly.ok("move_tool", x=0.45, y=0.15, z=0.12, yaw=0, pitch=30)
    fly.ok("take", x=0.62, y=0.15, z=0.06, lift_cm=1)
    if met:
        its = memory(fly)
        its.taken = its.grip = None
    seen = path(fly)
    said = fly.ok("carry", x=0.4, y=-0.2, z=0.3)
    way = np.array(seen)
    assert re.search(r"\d+ cm level out", said), said
    assert way[way[:, 0] > FRONT][:, 2].max() < 0.09, "not up under the roof"
    aside = way[np.abs(way[:, 1] - 0.15) > 0.005][0]
    assert aside[0] < FRONT - 0.075, "past the edges of what is beside it"
    assert fly.arm.point == pytest.approx([0.4, -0.2, 0.3], abs=0.01)


@pytest.mark.usefixtures("no_look_between")
def test_where_the_arm_does_not_get_down_to_a_place_the_way_out_from_under_something_is_left() -> (
    None
):
    """The answer had no call then, and the pilot was refused four times until it went `anyway`."""

    def refuses(*_: Any) -> None:
        raise v._No("the arm does not get there")

    fly = flies(((0.62, 0.15, 0.05), (0.06, 0.036, 0.1), 0.0), *case())
    measured(fly, (0.59, 0.15, 0.07))
    asked(fly, (0.4, -0.2, 0.0))
    fly.ok("move_tool", x=0.45, y=0.15, z=0.12, yaw=0, pitch=30)
    fly.ok("take", x=0.62, y=0.15, z=0.06, lift_cm=1)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(carry, "goes_in", refuses)
        said = fly.no("carry", place=memory(fly).places[0].number)
    assert "does not get straight down to z" in said and "with the hand at pitch 30" in said, said
    before = path(fly)
    fly.ok("carry", **ready(said, "carry"))
    assert before[-1][0] < FRONT - 0.03 and max(at[2] for at in before) < 0.09, "level out"


def test_an_open_hand_draws_back_along_its_fingers_before_it_comes_level_out() -> None:
    """Else a finger that is inside of a thing takes that along. But only as far as it has room."""
    at, turn = np.array([0.65, 0.15, 0.07]), v.rotation_of(0.0, 45.0, 0.0)
    out = [into.lets_go(surface(*case(high)), None, at, turn) for high in (0.3, 0.22)]
    (high, way), (low, other) = (one for one in out if one is not None)
    assert way.yaw in (180, -180) and other.yaw in (180, -180)
    assert 0.01 < low < high <= 0.08, "less far under what hangs lower"
    steep = into.lets_go(surface(*case(0.3)), None, at, v.rotation_of(0.0, 60.0, 0.0))
    assert steep is not None and steep[0] == 0.0, "its back is right under that, and would lift it"
    assert into.lets_go(surface(), None, at, turn) is None, "nothing hangs there"


# ── what hangs over a hand ───────────────────────────────────────────────────────────────────


def over(points: np.ndarray, at: Any, turn: np.ndarray, most: float = 0.4) -> float:
    parts, needs = into.of_hand()
    return into.room_over(points, parts, needs, np.array(at), turn, most)


def test_what_stands_right_beside_a_hand_does_not_hang_over_it_and_a_board_does() -> None:
    at, down = np.array([0.6, 0.0, 0.05]), v.rotation_of(0.0, 90.0, 0.0)
    parts, needs = into.of_hand()
    side = float(((parts @ matrix(down).T)[:, 1] + needs).max())
    for off in (-0.008, -0.004, 0.0, 0.004):
        wall = ((0.6, side + off + 0.01, 0.3), (0.3, 0.02, 0.6), 0.0)
        assert over(surface(wall), at, down) == 0.4, f"a wall {1000 * off:.0f} mm off the hand"
        assert not into.is_low(surface(wall), at, down)
    low = v.rotation_of(0.0, 20.0, 0.0)
    top = 0.4 - over(surface(*case(0.4)), (0.64, 0.15, 0.05), low)  # so high the hand itself goes
    for room in (0.01, 0.05):
        its = over(surface(*case(top + room)), (0.64, 0.15, 0.05), low)
        assert its == pytest.approx(room, abs=0.008)


def under_a_roof(room: float) -> tuple[Pilot, str]:
    """What `take` says of something under a roof that leaves the hand so much room, and the arm."""
    at, turn = (0.62, 0.15, 0.06), v.rotation_of(0.0, 30.0, 0.0)
    top = 0.4 - over(surface(*case(0.4)), at, turn)
    fly = flies(((0.62, 0.15, 0.04), (0.05, 0.036, 0.08), 0.0), *case(top + room))
    fly.ok("move_tool", x=0.45, y=0.15, z=0.12, yaw=0, pitch=30)
    fly.ok("observe")
    return fly, fly.ok("take", x=at[0], y=at[1], z=at[2])


@pytest.mark.usefixtures("no_look_between")
def test_under_something_a_take_lifts_no_higher_than_there_is_room_and_names_the_way_out() -> None:
    fly, said = under_a_roof(0.03)
    assert "as far as it goes under what hangs over it" in said, said
    assert fly.arm.point[2] < 0.06 + 0.03
    out = ready(said, "carry")
    assert out["x"] < 0.62 - 0.05 and out["y"] == pytest.approx(0.15, abs=0.01), said
    fly.ok("carry", **out)
    assert fly.arm.held


def test_where_there_is_no_room_to_lift_it_is_drawn_out_as_it_stands() -> None:
    fly, said = under_a_roof(0.012)
    assert re.search(r"not lifted: by the looks so far something hangs \d cm over the hand", said)
    assert fly.arm.point[2] == pytest.approx(0.06, abs=0.004)
    fly("carry", **ready(said, "carry"))
    assert fly.arm.point[0] < FRONT and fly.arm.point[2] == pytest.approx(0.06, abs=0.004)


# ── longer than it is deep ───────────────────────────────────────────────────────────────────


def test_what_is_longer_than_it_is_deep_goes_in_by_one_end_and_sticks_out() -> None:
    long = (0.42, -0.22, 0.03), (0.17, 0.036, 0.06), 20.0
    board = (FRONT + 0.065, 0.15, 0.005), (0.13, 0.4, 0.01), 0.0
    fly = flies(long, board, *case(deep=0.13))
    measured(fly, (0.42, -0.22, 0.06))
    said = asked(fly)
    assert "by one end, the other out at the open side" in said, said
    assert re.search(r"^Place \d+: .* \d cm of it out there, for grip", said, re.M), said
    calls = chain(said)
    assert [verb for verb, _ in calls] == ["take", "carry", "set_down", "observe"], said
    spot = next(its for its in memory(fly).places if its.number == calls[1][1]["place"])
    assert FRONT + 0.02 < spot.middle[0] < FRONT + 0.05, "its middle is inside"
    for verb, params in calls:
        fly.ok(verb, **params)


def test_past_what_stands_in_front_of_it_a_place_beside_that_is_named() -> None:
    """Those nearest to the pixel have their way out past it askew, where no grip gets in."""
    post = (FRONT - 0.075, 0.15, 0.0375), (0.06, 0.08, 0.075), 0.0
    fly = flies(BLOCK, post, *case())
    measured(fly)
    calls = chain(asked(fly, (0.7, 0.15, 0.0)))
    assert [verb for verb, _ in calls] == ["take", "carry", "set_down", "observe"]
    spot = next(its for its in memory(fly).places if its.number == calls[1][1]["place"])
    assert abs(spot.middle[1] - 0.15) > 0.05, spot
    for verb, params in calls:
        fly.ok(verb, **params)
    assert fly.arm.point[0] < FRONT, "and out again"


# ── a board high over the place ──────────────────────────────────────────────────────────────

ROOF = 0.46
"""So high a board has room under it for a hand that points down with what it holds, and for the
arm behind it only from in front."""
LOW = (((0.1, -0.7, 0.3), (0.5, 0.0, 0.0)), ((0.3, 0.9, 0.3), (0.5, 0.0, 0.0)))
"""Cameras beside the table that do not see up to such a board."""


def board(low: float) -> Any:
    """A thin one that hangs so high over the table that a hand goes under it with what it holds,
    but not the arm behind a hand that comes down from above. The looks show the top of it, and how
    thick something is that hangs there nobody knows."""
    (x, y, _), (long, wide, _), _ = case(low)[0]
    return (x, y, low), (long, wide, 0.002), 0.0


def in_hand(eyes: Any = EYES, **arm: Any) -> tuple[Pilot, dict[str, Any]]:
    """The block in a hand that points down, and the call that `room` has for a place on the free
    table, over which something hangs all the same."""
    fly = Pilot(SolvedArm("joint", kilos=0.2, thing_mm=36, stands=True, **arm))
    measured(looks(fly, BLOCK, eyes=eyes), (0.42, -0.24, 0.1))
    down = next(its for its in memory(fly).grips if its.angles[1] == 90)
    fly.ok("take", grip=down.number)
    [goes] = [params for verb, params in chain(asked(fly)) if verb == "carry"]
    return fly, goes


def into_it(fly: Pilot, hangs: Any) -> float:
    """How far in a thin board the arm behind the hand is, from below or from above, metres."""
    (x, y, z), (long, wide, _), _ = hangs
    arm = space.skin(fly.arm.q)
    there = (abs(arm[:, 0] - x) < long / 2) & (abs(arm[:, 1] - y) < wide / 2)
    return float((arm[:, 3] - ARM_IN_M - abs(arm[:, 2] - z))[there].max(initial=0.0))


def deepest(fly: Pilot, hangs: Any) -> list[float]:
    """How far in the arm is after each step from here on."""
    deep, step = list[float](), fly.arm._step

    def watched(target: np.ndarray) -> None:
        step(target)
        deep.append(into_it(fly, hangs))

    fly.arm._step = watched  # type: ignore[method-assign]
    return deep


def test_where_the_arm_behind_the_hand_would_meet_a_board_over_a_place_it_goes_level_in() -> None:
    """The hand alone has room under it. In a practice flight five carries of it ended there."""
    fly, goes = in_hand()
    looks(fly, board(ROOF), eyes=EYES)
    deep = deepest(fly, board(ROOF))
    said = fly.ok("carry", **goes)
    assert "cm level in" in said, said
    fly.ok("set_down", place=goes["place"])
    assert max(deep) <= 0.01


def test_and_where_it_does_not_get_in_under_that_either_a_grip_by_which_it_does_is_asked_for() -> (
    None
):
    fly, goes = in_hand()
    looks(fly, board(0.42), eyes=EYES)
    deep = deepest(fly, board(0.42))
    said = fly.no("carry", **goes)
    assert re.search(r"over that place the arm behind the hand would stand in what stands at", said)
    calls = chain(fly("room", **ready(said, "room")).summary)
    assert [verb for verb, _ in calls][-4:] == ["take", "carry", "set_down", "observe"], calls
    for verb, params in calls:
        fly.ok(verb, **params)
    assert max(deep) <= 0.01


def test_a_carry_that_met_what_no_look_has_shown_names_the_look_that_does_and_then_goes() -> None:
    """Its answers all said to go straight up first, and under a board that met it again. And where
    the look has left the hand the arm has no way on to that place, but from the start pose it has:
    `room` named the same call again, and that named `room`."""
    fly = Pilot(SolvedArm("joint", kilos=0.2, thing_mm=36, stands=True, hand=True))
    measured(looks(fly, BLOCK, eyes=LOW), (0.42, -0.24, 0.1))
    down = next(its for its in memory(fly).grips if its.angles[1] == 90)
    fly.ok("take", grip=down.number)
    asked(fly)
    goes = {"place": memory(fly).places[0].number}
    fly.arm.wall = lambda at: at - into_it(fly, board(ROOF)) * np.array([1.0, 0.0, 0.0])
    said = fly.no("carry", **goes)
    assert re.search(r"above (or beside )?the arm, \d+( to \d+)? cm behind", said), said
    assert "no look shows" in said.lower() and "straight up" not in said
    assert said.index("sit askew") < said.index("`look_at`")
    fly.ok("look_at", **ready(said, "look_at"))
    looks(fly, board(ROOF), eyes=EYES)
    said = fly.no("carry", **goes)
    assert "By way of the start pose it goes: " in said and "`room`" not in said, said
    calls = chain(said)
    assert [verb for verb, _ in calls] == ["carry", "carry", "set_down", "observe"]
    assert calls[1][1] == goes
    answers = [fly.ok(verb, **params) for verb, params in calls]
    assert "cm level in" in answers[1], answers
