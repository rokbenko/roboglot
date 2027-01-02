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
from roboglot_robolab.movements import held, take
from tests.test_robolab_bring import chain, flies, looks, measures, rooms
from tests.test_robolab_measure import lying, scene
from tests.test_robolab_movements import above, stays, tilts, tipping
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import Pilot, _loops_closed, slides

__all__ = ["_loops_closed"]

DOWN = verbs.rotation_of(0, 90, 0)
"""The hand that points straight down and closes along y, as `above` has it."""
FLAT = (0.5, -0.1, 0.02), (0.09, 0.036, 0.04), 0.0
"""Something that lies flat with upright sides, where `above` has the hand."""
BALL = (0.5, -0.1, 0.022), 0.022
TALL = (0.5, -0.2, 0.09), (0.09, 0.036, 0.18), 0.0
"""And something that stands, as high as a hand does not get down to its middle from above."""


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


def test_where_it_balances_is_told_beside_the_grip_and_under_it() -> None:
    bar = between(((0.56, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0))
    assert bar is not None and bar.beside is not None
    along, on = bar.beside
    assert abs(along) == pytest.approx(0.06, abs=0.005) and on == pytest.approx(0.0, abs=0.003)
    assert bar.tall_m == pytest.approx(0.04, abs=0.003)
    head = between(
        ((0.5, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0), ((0.67, -0.1, 0.02), (0.04, 0.12, 0.04), 0.0)
    )
    assert head is not None and head.beside is not None and abs(head.beside[0]) > 0.04


@pytest.mark.parametrize("pitch", [45, 65, 90])
def test_how_far_beside_the_grip_it_balances_is_level_however_the_fingers_come_in(
    pitch: float,
) -> None:
    """Right over that they hold it, and all that they are too high up counts as that alone: along
    slanted fingers it read as 3 cm beside, and the pilot was sent to a place that was no better."""
    tall, turn = ((0.5, -0.1, 0.09), (0.04, 0.036, 0.18), 0.0), verbs.rotation_of(0, pitch, 0)
    fly = looked(Pilot(), tall)
    box = held.between([fly.arm.last_look], np.array([0.5, -0.1, 0.16]), turn, 0.036)
    assert box is not None and box.beside is not None
    level, under = box.beside
    assert level == pytest.approx(0.0, abs=0.004) and under == pytest.approx(0.07, abs=0.006)


def test_nothing_is_known_of_what_no_look_shows_between_the_pads() -> None:
    assert between(FLAT, at=(0.5, 0.1, 0.02)) is None
    assert held.between([], np.array([0.5, -0.1, 0.02]), DOWN, 0.036) is None


# ── what `take` does with something heavy, and says of it ────────────────────────────────────


@pytest.fixture
def no_lean(monkeypatch: pytest.MonkeyPatch) -> None:
    """Something that no hand bears by leaning, by what the looks show, by whatever grip."""
    monkeypatch.setattr(take, "fits_lean", lambda *_: False)
    monkeypatch.setattr(take, "_better", lambda *_: "")


LEANS = ", heavy, so the hand leans, lifted 5 cm, leaning 30 degrees "


@pytest.mark.parametrize(
    ("thing", "z"), [(FLAT, 0.02), (((0.5, -0.1, 0.045), (0.09, 0.036, 0.09), 0.0), 0.075)]
)
def test_under_what_is_heavy_and_held_well_the_hand_leans_in_the_same_call(
    thing: Any, z: float
) -> None:
    """A box of 1 kg held so in 28 of 28 tries on our practice engine, up to 6.5 cm over where it
    balances. Before that the answer named the call for it, and each of those cost a turn."""
    said = seen(thing).ok("take", z=z)
    assert LEANS in said and "not lifted" not in said and named(said, "take") == [], said


def test_under_what_stands_tall_and_is_gripped_at_its_top_it_leans_too() -> None:
    fly = flies(TALL, kilos=0.9)
    said = fly.ok("take", grip=measures(fly, (0.5, -0.2, 0.18))[0].number)
    assert LEANS in said and named(said, "take") == [], said


def test_the_pilot_has_the_last_word_on_how_far_the_hand_leans() -> None:
    said = seen(FLAT).ok("take", z=0.02, lean=0)
    assert "heavy, so" not in said and "leaning" not in said and "lifted 3 cm" in said, said


def test_what_slid_down_as_it_was_weighed_is_held_where_the_hand_closed_before_it_leans() -> None:
    """Something of 1 kg slides down by 2 cm between the pads as it is weighed. So it stands 2 cm
    sooner as it is set back, and the arm gives way to that."""
    fly = seen(FLAT)
    stands, slid, trail = fly.arm.wall, list[Any](), tilts(fly)

    def sooner(point: np.ndarray) -> np.ndarray:
        """Once it has come up it stands 1 cm sooner, and the pads slide on it if pressed."""
        if not slid and fly.arm.grips and point[2] > 0.027:
            fly.arm.wall = stands
            slid.append(slides(fly.arm, np.array([0.0, 0.0, -1.0]), -0.03, 3.5))
            fly.arm.wall = sooner
        return np.asarray((slid[0] if slid else stands)(point))

    fly.arm.wall = sooner
    fly("take", z=0.02)
    began = next(z for z, lean, shut in trail if shut and lean > 1)
    assert slid and began == pytest.approx(0.02, abs=0.006), "and not 1 cm over that"


def test_what_did_not_come_along_is_leaned_under_too_where_nothing_is_seen_to_hold_it() -> None:
    """Pads that slide on something heavy read just as something that is held down. Here it is, so
    the lean does not bring it up either, and no second one is named."""
    fly = looked(stays(0.006), FLAT)
    said = fly.no("take", z=0.02)
    assert said.startswith("It does not hang free: up to "), said
    assert "it did not come along: the pads slid on it, or something holds it that no look" in said
    assert "pitch 60" in said and named(said, "take") == [], said


def test_what_begins_right_beside_it_does_not_keep_the_hand_from_leaning() -> None:
    """Of 168 such places in four rounds of our practice flights 76 were surely a part of the same
    thing, and 17 surely of another. Once no hand leaned there."""
    beside = (0.575, -0.1, 0.04), (0.05, 0.1, 0.08), 0.0
    said = looked(stays(0.006), FLAT, beside).no("take", z=0.02)
    assert "or it is caught, where something begins right beside it, at (" in said, said
    assert "Before that: " in said and "heavy, so the hand leans" in said, said
    assert named(said, "take") == [] and "`hop` {" in said, said


def test_pads_too_high_over_where_it_balances_are_sent_further_in_before_the_hand_leans() -> None:
    """From 7.3 cm over that a box of 1 kg slipped out in 1 of 3 tries on our practice engine, and
    from 6.5 cm in none."""
    fly = flies(TALL, kilos=0.9)
    fly.ok("move_tool", x=0.5, y=-0.2, z=0.34, yaw=0)
    said = fly.ok("take", z=0.17)
    assert "not lifted: it weighs about 0.9 kg, " in said, said
    lower = "It balances 8 cm lower than the pads have it. From deeper a finger partly under "
    assert lower in said, said
    assert named(said, "take") == [], said
    opens, takes, last = chain(said)
    assert opens == ("gripper", {"action": "open"}) and last == ("observe", {})
    assert takes[0] == "take" and takes[1]["lean"] == 30
    assert (takes[1]["x"], takes[1]["y"]) == pytest.approx((0.5, -0.2), abs=0.004)
    assert takes[1]["z"] == pytest.approx(0.14, abs=0.004), "until the palm is on it"
    fly.ok("gripper", action="open")
    assert "leaning 30 degrees" in fly.ok("take", **takes[1])


def test_under_what_is_round_and_held_by_its_middle_the_hand_leans_too() -> None:
    """It gets wider there from the upper end of the pads to their middle, which once kept the hand
    from leaning. On our practice engine bottles on their side and a power tool held so."""
    assert LEANS in seen(BALL, thing_mm=44).ok("take", z=0.022)


TIPS = "only 1[5-9] % of the pads touch it and the pads hold it with their tips alone"


def test_no_lean_is_named_where_the_pads_have_too_little_and_the_answer_says_how_little() -> None:
    said = seen(BALL, thing_mm=30).ok("take", z=0.042)
    assert re.search(
        r"not lifted: it weighs about 0\.9 kg, and so heavy it slides out of such a grip though "
        rf"the hand leans: {TIPS}\. It is back where it was, in ",
        said,
    ), said
    assert "lean 30" not in said and named(said, "take") == [], said
    assert "with two upright sides. It can be set over by `hop` {" in said


def test_another_numbered_grip_that_bears_it_is_named_by_its_number() -> None:
    """The pilot knows it already, and the thing stands where it stood: no new look is needed."""
    bar = (0.5, -0.2, 0.02), (0.3, 0.036, 0.04), 0.0
    fly = flies(bar, kilos=0.9)
    good = measures(fly, (0.5, -0.2, 0.04))[0]
    fly.ok("move_tool", x=0.37, y=-0.2, z=0.14, yaw=0)
    said = fly.ok("take", z=0.02)
    assert "though the hand leans: " in said and f"Grip {good.number} should bear that: " in said, (
        said
    )
    opens, takes, last = chain(said)
    assert opens == ("gripper", {"action": "open"}) and last == ("observe", {})
    assert takes == ("take", {"grip": good.number})
    for verb, params in (opens, takes):
        answer = fly.ok(verb, **params)
    assert LEANS in answer, answer


def test_a_numbered_grip_that_has_brought_nothing_up_is_not_named_for_it() -> None:
    bar = (0.5, -0.2, 0.02), (0.3, 0.036, 0.04), 0.0
    fly = flies(bar, kilos=0.9)
    good = measures(fly, (0.5, -0.2, 0.04))[0]
    fly.ok("move_tool", x=0.37, y=-0.2, z=0.14, yaw=0)
    verbs._MEMORIES[fly.arm.move_lock].missed = ((np.array(good.at), DOWN),)
    said = fly.ok("take", z=0.02)
    assert "though the hand leans: " in said and f"Grip {good.number} " not in said, said


def test_the_grips_on_what_the_arm_has_weighed_are_rated_by_that_wherever_it_stands_by_now() -> (
    None
):
    """By its size it was taken for lighter. And any other thing is rated by its own size still."""

    def bar(x: float, y: float) -> Any:
        return (x, y, 0.02), (0.3, 0.036, 0.04), 0.0

    fly = flies(bar(0.5, -0.2), kilos=0.9)
    before = measures(fly, (0.5, -0.2, 0.04))[0]
    assert before.rated.marks.kg < 0.4 and not before.rated.marks.leans
    assert LEANS in fly.ok("take", grip=before.number)
    fly.ok("carry", x=0.5, y=0.1, z=0.1)
    fly.ok("set_down")
    fly.ok("move_tool", z=0.3)
    looks(fly, bar(0.5, 0.1), bar(0.5, -0.2))
    after, other = (measures(fly, (0.5, y, 0.04)) for y in (0.1, -0.2))
    assert other[0].rated.marks.kg == before.rated.marks.kg and not other[0].rated.marks.leans
    assert after[0].rated.marks.kg == pytest.approx(0.9, abs=0.1) and after[0].rated.marks.leans
    assert after[0].share > 0.8, "since `take` has the hand lean"


def laid_down(said: str) -> dict[str, Any]:
    """With what `tip_over` is to lay it down, by the chain that the answer has ready for that."""
    said = said.partition("If it may lie there, lay it down first, and take it by its middle then")[
        2
    ]
    opens, up, look, (verb, params), last = chain(said)
    assert opens == ("gripper", {"action": "open"}) and look == last == ("observe", {}), said
    assert up[0] == "move_tool" and list(up[1]) == ["z"] and verb == "tip_over", said
    return params


@pytest.mark.usefixtures("no_lean")
def test_what_is_tall_is_to_be_laid_down_before_it_goes_over_a_wall() -> None:
    middle, top = (0.5, -0.2, 0.09), (0.5, -0.2, 0.18)

    def takes(length: float) -> tuple[Pilot, str]:
        fly = flies((middle, (length, 0.036, 0.18), 0.0), kilos=0.9)
        return fly, fly.ok("take", grip=measures(fly, top)[0].number)

    fly, said = takes(0.09)
    assert "not lifted: it weighs about 0.9 kg" in said and "`hop` {" in said, said
    assert "Over a wall hardly anything so tall came by a hop." in said
    call = laid_down(said)  # along its longer side, by the lower edge of the side away from here
    assert (call["x"], call["y"], call["z"]) == pytest.approx((0.545, -0.2, 0.0), abs=0.006)
    assert abs(call["yaw"]) <= 2
    for verb, params in chain(said.partition("If it may lie there")[2])[:3]:
        fly.ok(verb, **params)
    assert "Not moved:" not in fly("tip_over", **call).summary, "and it takes what it was told"
    assert laid_down(takes(0.04)[1])["z"] == pytest.approx(0.0, abs=0.006)
    assert "tip_over" not in seen(FLAT).ok("take", z=0.02, x=0.53)


@pytest.mark.usefixtures("no_lean")
def test_where_what_is_tall_has_no_room_to_fall_the_answer_says_so_and_names_no_call() -> None:
    walls = [((0.5 + x, -0.2, 0.04), (0.02, 0.3, 0.08), 0.0) for x in (-0.13, 0.13)]
    fly = flies(((0.5, -0.2, 0.09), (0.09, 0.036, 0.18), 0.0), *walls, kilos=0.9)
    said = fly.ok("take", grip=measures(fly, (0.5, -0.2, 0.18))[0].number)
    assert (
        "If it may lie there, it has to be tipped over first, but it has no room here to " in said
    )
    assert re.search(r"towards yaw -?\d+ after \d cm something stands at \(", said), said
    assert "`tip_over`" not in said, said


@pytest.mark.usefixtures("no_lean")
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
    """A round one with a flat end, taken by the top of its round: the pilot is sent to the end by a
    call that needs no thought."""
    round_ = lying(0.0, 0.0, 0.02, 0.1)
    round_ = [((x, y - 0.1, z), *more) for (x, y, z), *more in round_]
    flat = (0.575, -0.1, 0.02), (0.05, 0.036, 0.04), 0.0
    fly = seen(*round_, flat, thing_mm=28)
    said = fly.ok("take", z=0.039)
    assert "slides out of such a grip though the hand leans: " in said, said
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


@pytest.mark.usefixtures("no_lean")
def test_what_does_not_come_along_with_the_pads_is_not_called_heavy() -> None:
    """The weight that it reads is what rubs between the pads: it pushes back on the way down."""
    fly = looked(stays(0.006), ((0.5, -0.1, 0.03), (0.09, 0.016, 0.06), 0.0))
    said = fly.ok("take", z=0.04)
    assert re.search(
        r"not lifted: it reads 0\.\d kg, but it did not come along: the pads slid on it, or "
        r"something holds it that no look shows\. ",
        said,
    ), said


def test_after_a_lean_that_failed_no_second_one_is_named_and_after_a_level_lift_it_is() -> None:
    thing = (0.5, -0.1, 0.03), (0.09, 0.016, 0.06), 0.0
    said = looked(stays(0.006), thing).no("take", z=0.034, lean=0)
    assert said.startswith("It does not hang free: up to "), said
    assert named(said, "take") == [{"lean": 30}], said
    said = looked(stays(0.006), thing).no("take", z=0.034, lean=30)
    assert named(said, "take") == [] and "`take` {" not in said, said


# ── what still stands on one end as it is lifted ─────────────────────────────────────────────


BAR = (0.55, -0.1, 0.02), (0.16, 0.016, 0.04), 0.0
"""Something 16 cm long, held 3 cm from one end of it, 13 cm from the other."""


def test_it_goes_on_up_as_high_as_its_far_end_is_away_by_the_looks() -> None:
    fly = looked(tipping(free=0.13), BAR)
    said = fly.ok("take", z=0.03)
    assert re.search(r", lifted 1[23] cm, as an end of it still stood 4 cm up, carries ", said), (
        said
    )
    assert fly.arm.grips


@pytest.mark.parametrize(("free", "ends"), [(0.13, "held"), (1.0, "stands")])
def test_something_heavy_goes_on_up_so_too_in_a_hand_that_leans(free: float, ends: str) -> None:
    """It bears nearly all of it by then. And as high up as its far end is away the pads have slid
    on what still pushes, so there it ends."""
    fly = looked(tipping(free=free, kilos=0.9), BAR)
    said = fly("take", z=0.03).summary
    if ends == "held":
        assert re.search(r", lifted 1[0-3] cm, leaning .*, as an end of it still stood ", said) or (
            re.search(r", lifted 1[0-3] cm, as an end of it still stood \d cm up, leaning ", said)
        ), said
    else:
        assert "does not hang free: up to " in said and "heavy, so the hand leans" in said, said
    assert fly.arm.point[2] < 0.18, "and not as high as something light goes"


def test_it_goes_on_up_no_higher_than_what_hangs_over_it() -> None:
    """A board over its far end, as in a shelf: that would come up against it."""
    bar = (0.6, -0.1, 0.02), (0.3, 0.016, 0.04), 0.0
    board = (0.72, -0.1, 0.2), (0.12, 0.3, 0.02), 0.0
    fly = looked(tipping(free=1.0), bar, board)
    said = fly.no("take", z=0.03, lean=0)
    assert "It does not hang free: up to " in said, said
    assert 0.09 < fly.arm.point[2] < 0.19, said
    fly = looked(tipping(free=1.0), bar)
    fly.no("take", z=0.03, lean=0)
    assert fly.arm.point[2] > 0.2


def test_what_the_looks_show_to_be_held_down_is_not_drawn_up() -> None:
    bar = (0.5, -0.1, 0.02), (0.3, 0.016, 0.04), 0.0
    over = (0.62, -0.1, 0.08), (0.12, 0.12, 0.08), 0.0
    fly = looked(tipping(free=1.0), bar, over)
    said = fly.no("take", x=0.42, z=0.03, lean=0)
    assert "something lies on it" in said or "goes on under something" in said, said
    assert fly.arm.point[2] < 0.1, said
