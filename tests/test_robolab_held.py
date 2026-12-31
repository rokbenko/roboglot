"""What the looks know of the thing between the pads, and what `take` says with that of a grip on
something heavy: against scenes whose shapes are known."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend.geometry import point_at
from roboglot_robolab.movements import held
from tests.test_robolab_bring import chain, flies, measures, rooms
from tests.test_robolab_measure import lying, scene
from tests.test_robolab_movements import above, stays
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import Pilot, _loops_closed

__all__ = ["_loops_closed"]

DOWN = verbs.rotation_of(0, 90, 0)
"""The hand that points straight down and closes along y, as `above` has it."""
FLAT = (0.5, -0.1, 0.02), (0.09, 0.036, 0.04), 0.0
"""Something that lies flat with upright sides, where `above` has the hand."""
BALL = (0.5, -0.1, 0.022), 0.022


def named(said: str, verb: str) -> list[dict[str, Any]]:
    """The calls of a verb that an answer writes out ready to send."""
    calls = re.findall(rf"`{verb}` (\{{[^}}]*\}})", said)
    return [json.loads(one) for one in calls if ".." not in one]


def seen(*things: Any, eyes: Any = (FRONT, ABOVE), **arm: Any) -> Pilot:
    """The open hand 8 cm over what weighs 0.9 kg, after a look at it as these things."""
    fly = above(**{"kilos": 0.9, "thing_mm": 36, "stands": True, **arm})
    return looked(fly, *things, eyes=eyes)


def looked(fly: Pilot, *things: Any, eyes: Any = (FRONT, ABOVE)) -> Pilot:
    fly.arm.cameras = scene(*things, eyes=eyes)
    fly.ok("observe")
    return fly


def between(*things: Any, at: Any = (0.5, -0.1, 0.02), gap: float = 0.036) -> held.Held | None:
    fly = looked(Pilot(), *things)
    return held.between([fly.arm.last_look], np.array(at), DOWN, gap)


# ── what is between the pads ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("off", [-0.006, 0.0, 0.006])
def test_upright_sides_are_told_from_those_that_lean_in_wherever_the_hand_drew_the_thing_to(
    off: float,
) -> None:
    box = between(FLAT, at=(0.5, -0.1 + off, 0.02))
    assert box is not None and box.upright and box.leans is not None and box.leans < 5
    ball = between(BALL, at=(0.5, -0.1 + off, 0.022), gap=0.044)
    assert ball is not None and not ball.upright and ball.leans is not None
    # from 18 to 3 mm over its middle it gets wider by 9 mm to each side
    assert ball.leans == pytest.approx(math.degrees(math.atan2(9.2, 15)), abs=5)


def test_what_is_held_under_its_widest_line_does_not_lean_in() -> None:
    """The pads cannot slide off upwards there: it is wider over them."""
    ball = between(((0.5, -0.1, 0.04), 0.04), at=(0.5, -0.1, 0.022), gap=0.071)
    assert ball is not None and ball.upright


def test_too_little_over_the_middle_of_the_pads_says_nothing_of_its_sides() -> None:
    low = between(((0.5, -0.1, 0.012), (0.09, 0.036, 0.024), 0.0))
    assert low is not None and low.leans is None and not low.upright


def test_where_it_balances_is_told_along_the_pads_and_along_the_fingers() -> None:
    bar = between(((0.56, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0))
    assert bar is not None and bar.beside is not None
    along, on = bar.beside
    assert abs(along) == pytest.approx(0.06, abs=0.005) and on == pytest.approx(0.0, abs=0.003)
    assert bar.tall_m == pytest.approx(0.04, abs=0.003)
    head = between(
        ((0.5, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0), ((0.67, -0.1, 0.02), (0.04, 0.12, 0.04), 0.0)
    )
    assert head is not None and head.beside is not None and abs(head.beside[0]) > 0.04


def test_nothing_is_known_of_what_no_look_shows_between_the_pads() -> None:
    assert between(FLAT, at=(0.5, 0.1, 0.02)) is None
    assert held.between([], np.array([0.5, -0.1, 0.02]), DOWN, 0.036) is None


# ── what `take` says of a grip on something heavy ────────────────────────────────────────────


def test_what_is_heavy_and_held_well_is_lifted_by_the_one_call_that_the_answer_names() -> None:
    fly = seen(FLAT)
    said = fly.ok("take", z=0.02)
    assert ", not lifted: it weighs about 0.9 kg, and on the way it would slide out of a " in said
    assert "back where it was, in the closed hand. Its sides stand upright here, where it " in said
    assert "`hop`" not in said and named(said, "take") == [{"lean": 30}]
    assert "lifted 5 cm, leaning 30 degrees" in fly.ok("take", lean=30)


def test_no_lean_is_named_for_sides_that_lean_in_and_the_answer_says_by_how_much() -> None:
    """In our practice flights and in a test none of 20 takes of something so heavy came up by such
    sides, and the answer had named a lean each time."""
    said = seen(BALL, thing_mm=44).ok("take", z=0.022)
    told = re.search(
        r"not lifted: it weighs about 0\.9 kg, and its sides lean in here by (\d+) degrees: by "
        r"such sides nothing so heavy has come up, in 20 takes\. It is back where it was, in ",
        said,
    )
    assert told is not None and 25 <= int(told[1]) <= 37, said
    assert "lean 30" not in said and named(said, "take") == [], said
    assert "with two upright sides. It can be set over by `hop` {" in said


def test_what_is_tall_is_to_be_laid_down_before_it_goes_over_a_wall() -> None:
    middle, top = (0.5, -0.2, 0.09), (0.5, -0.2, 0.18)

    def takes(length: float) -> str:
        fly = flies((middle, (length, 0.036, 0.18), 0.0), kilos=0.9)
        return fly.ok("take", grip=measures(fly, top)[0].number)

    said = takes(0.09)
    assert "not lifted: it weighs about 0.9 kg" in said and "`hop` {" in said, said
    assert (
        "Over a wall hardly anything so tall came by a hop. If it may lie there, `tip_over` along "
        "its longer side first, and take it by its middle then." in said
    ), said
    assert "lie there, `tip_over` first, and take " in takes(0.04)
    assert "tip_over" not in seen(FLAT).ok("take", z=0.02, x=0.53)


def test_what_is_too_heavy_is_hopped_to_its_place_if_it_has_one() -> None:
    """Without one the answer only says how a hop is written, and where to is the pilot's to say."""
    fly = flies(((0.5, -0.2, 0.09), (0.09, 0.036, 0.18), 0.0), kilos=0.9)
    [grip, *_], place = measures(fly, (0.5, -0.2, 0.18)), rooms(fly, (0.5, 0.0, 0.0))[0]
    said = fly.ok("take", grip=grip.number)
    assert f"can be set over by low hops to place {place.number}: `robot_run_verbs` " in said, said
    *hops, last = chain(said)
    assert last == ("observe", {}) and {verb for verb, _ in hops} == {"hop"} and len(hops) > 1
    assert (hops[-1][1]["x"], hops[-1][1]["y"]) == pytest.approx(place.middle, abs=0.02)


def test_a_part_with_two_upright_sides_is_named_where_a_look_shows_one() -> None:
    """A round one with a flat end: the pilot is sent there by a call that needs no thought."""
    round_ = lying(0.0, 0.0, 0.02, 0.1)
    round_ = [((x, y - 0.1, z), *more) for (x, y, z), *more in round_]
    flat = (0.575, -0.1, 0.02), (0.05, 0.036, 0.04), 0.0
    fly = seen(*round_, flat, thing_mm=40)
    said = fly.ok("take", z=0.02)
    assert re.search(r"its sides lean in here by \d+ degrees: ", said), said
    assert "Two flat, upright sides hold it, and it has such a part: `measure` {" in said, said
    [call] = named(said, "measure")
    camera = fly.arm.last_look.cameras[call["camera"]]
    x, y, _ = point_at(camera, call["u"], call["v"], float(camera.depth[call["v"], call["u"]]))
    assert 0.555 < x < 0.6 and y == pytest.approx(-0.1, abs=0.02), "with both halves of the pads"
    assert " between the pads at " in fly.ok("measure", **call)


def test_what_lies_on_it_is_told_and_its_weight_is_not_taken_for_true() -> None:
    bar, on = (
        ((0.45, -0.1, 0.025), (0.3, 0.06, 0.05), 0.0),
        ((0.4, -0.1, 0.065), (0.04, 0.03, 0.03), 0.0),
    )
    said = seen(bar, on, thing_mm=60).ok("take", z=0.03)
    assert "not lifted: it reads 0.9 kg, but that is not its weight: something lies on it, " in said
    assert "up to z 0.08" in said and named(said, "take") == [] and "`hop`" not in said, said


def test_what_lies_under_something_is_drawn_out_by_its_free_end() -> None:
    """No lift had brought such a thing out, and a pull along its own line did."""
    bar, over = (
        ((0.55, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0),
        ((0.67, -0.1, 0.07), (0.1, 0.3, 0.06), 0.0),
    )
    fly = seen(bar, over)
    said = fly.ok("take", z=0.02)
    assert re.search(
        r"not lifted: it reads 0\.9 kg, but that is not its weight: its far end goes on under "
        r"something, at \(0\.6[12]\d, -0\.\d+\)\. It is back where it was, in the closed hand\. "
        r"Draw it out along its own line: `pull` \{",
        said,
    ), said
    assert "lean" not in said and "`hop`" not in said
    [call] = named(said, "pull")
    assert call["x"] == pytest.approx(0.38, abs=0.01) and call["y"] == pytest.approx(-0.1, abs=0.01)
    assert call["by_cm"] == 12 and call["z"] >= 0.019
    fly.ok("pull", **call)
    assert fly.arm.point[:2] == pytest.approx([0.38, -0.1], abs=0.01)


def test_beside_where_it_balances_no_lean_is_named_but_the_better_place() -> None:
    fly = seen(((0.58, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0))
    said = fly.ok("take", z=0.02)
    assert "It balances 8 cm further forward, so take it there: `measure` {" in said, said
    assert named(said, "take") == [] and "`hop`" not in said
    [call] = named(said, "measure")
    camera = fly.arm.last_look.cameras[call["camera"]]
    x, _, _ = point_at(camera, call["u"], call["v"], float(camera.depth[call["v"], call["u"]]))
    assert x == pytest.approx(0.58, abs=0.02)


@pytest.mark.parametrize(
    "thing",
    [
        ((0.5, -0.1, 0.0125), (0.09, 0.036, 0.025), 0.0),  # it is thin
        ((0.5, -0.1, 0.09), (0.09, 0.036, 0.18), 0.0),  # it stands high over where it balances
    ],
)
def test_where_a_lean_would_not_hold_it_the_hop_is_named(thing: Any) -> None:
    fly = seen(thing)
    top = 2 * thing[0][2]
    said = fly.ok("take", z=max(0.02, top - 0.02))
    assert "From right here it can be set over by `hop` {" in said, said
    assert named(said, "take") == [] and "With lean 0 `take` lifts it all the same." in said, said


def test_what_does_not_come_along_with_the_pads_is_not_called_heavy() -> None:
    """The weight that it reads is what rubs between the pads: it pushes back on the way down."""
    fly = looked(stays(0.006), ((0.5, -0.1, 0.03), (0.09, 0.016, 0.06), 0.0))
    said = fly.ok("take", z=0.04)
    assert re.search(
        r"not lifted: it reads 0\.\d kg, but it did not come along: the pads slid on it, or "
        r"something holds it that no look shows\. ",
        said,
    ), said


def test_after_a_lift_that_failed_no_second_lean_is_named() -> None:
    fly = looked(stays(0.006), ((0.5, -0.1, 0.03), (0.09, 0.016, 0.06), 0.0))
    said = fly.no("take", z=0.04, lean=0)
    assert said.startswith("It does not hang free: up to "), said
    assert named(said, "take") == [] and "can be set over by `hop` {" in said, said
