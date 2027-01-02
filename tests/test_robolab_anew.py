"""What `take` says where nothing came of it: why, with the numbers of the looks before, and where
the thing is by now, by the look that it takes once the hand is out of the way."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab.farend.geometry import point_at
from roboglot_robolab.movements.body import Body
from tests.test_robolab_held import FLAT, looked, named, seen
from tests.test_robolab_measure import scene
from tests.test_robolab_movements import above, stays
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import Loses, Pilot, _loops_closed

__all__ = ["_loops_closed"]

EYES = FRONT, ABOVE


def shows(fly: Pilot, said: str) -> np.ndarray:
    """The point on which the one `measure` of an answer is, which has to go as it is written."""
    [call] = named(said, "measure")
    camera = fly.arm.last_look.cameras[call["camera"]]
    deep = float(camera.depth[call["v"], call["u"]])
    assert " between the pads at " in fly.ok("measure", **call)
    return np.asarray(point_at(camera, call["u"], call["v"], deep))


def loses(*things: Any, over: float = 0.02, **arm: Any) -> Pilot:
    """A hand that has nothing any more so far over the ground, 8 cm above what it has looked at."""
    fly = Pilot(Loses("joint", **{"kilos": 0.4, "thing_mm": 36, "stands": True, **arm}))
    fly.arm.above = 0.02 + over  # type: ignore[attr-defined]
    fly.ok("move_tool", x=0.5, y=-0.1, z=0.12)
    return looked(fly, *things)


def then(fly: Pilot, *things: Any) -> None:
    """What the cameras show from when the fingers shut on: something has moved by that."""

    cameras = scene(*things, eyes=EYES)

    async def beside() -> None:
        if fly.arm.closed:
            fly.arm.cameras = cameras

    fly.arm.beside = beside


def test_what_stands_beside_the_place_where_it_closed_on_nothing_is_named_to_be_measured() -> None:
    fly = looked(above(thing_mm=0), ((0.545, -0.1, 0.02), (0.06, 0.036, 0.04), 0.0))
    said = fly.no("take", z=0.02)
    assert re.match(
        r"Nothing hangs in the hand: closed on nothing at \(0\.500, -0\.100, 0\.02\d\), so it did "
        r"not lift\. By the looks so far nothing stood between the pads there\. The hand is open "
        r"and 10 cm from there, took \d\.\d s\. The nearest thing there now is at \(0\.54\d, "
        r"-0\.10\d\), its top at z 0\.0[34]\d: `measure` \{[^}]*\}\. Tool point ",
        said,
    ), said
    assert shows(fly, said) == pytest.approx([0.545, -0.1, 0.04], abs=0.012)


def test_a_point_that_was_not_deep_enough_is_told_by_how_much_and_the_next_look_is_a_new_one() -> (
    None
):
    fly = looked(above(thing_mm=0), FLAT)
    said = fly.no("take", z=0.055)
    assert "frames captured from " in fly.ok("observe"), "the pilot has not seen those pictures"
    assert "By the looks so far it begins only 15 mm past that point. The hand is open " in said
    assert shows(fly, said) == pytest.approx([0.5, -0.1, 0.04], abs=0.012)


@pytest.mark.parametrize(
    ("to", "went"),
    [
        ((0.5, -0.1, 0.02), r"It still is at \(0\.50\d, -0\.10\d\), its top"),
        (
            (0.5, -0.15, 0.02),
            r"It is no longer seen there\. The nearest thing of its size is 5 cm right of there, "
            r"at \(0\.50\d, -0\.1[45]\d\), its top",
        ),
    ],
)
def test_where_the_thing_is_after_it_slid_out_is_told_and_named(to: Any, went: str) -> None:
    fly = loses(FLAT)
    then(fly, (to, *FLAT[1:]))
    said = fly.no("take", z=0.02)
    assert re.match(
        r"Nothing hangs in the hand: closed on 36 mm at \(0\.500, -0\.100, 0\.02\d\), its fingers "
        r"ran shut \d cm further up\. The hand is open and 1\d cm from there, took \d\.\d s\. "
        + went,
        said,
    ), said
    assert shows(fly, said)[:2] == pytest.approx(to[:2], abs=0.02)


def test_the_thing_itself_is_named_and_not_another_that_is_nearer_now() -> None:
    fly = loses(FLAT)
    then(fly, ((0.5, -0.18, 0.02), *FLAT[1:]), ((0.5, -0.06, 0.03), (0.03, 0.03, 0.06), 0.0))
    said = fly.no("take", z=0.02)
    assert "nearest thing of its size is 8 cm right of there, at (0.50" in said, said
    assert shows(fly, said)[1] == pytest.approx(-0.18, abs=0.02)


def test_how_little_the_pads_had_and_where_it_balances_say_why_it_slid_out() -> None:
    big = (0.5, -0.1, 0.05), 0.05
    said = loses(big, over=0.08, thing_mm=52).no("take", z=0.086)
    few = r"only [12]\d % of the pads touch it and the pads hold it with their tips alone"
    assert re.search(rf"\. By the looks so far {few}[, ]", said), said
    fly = loses(((0.58, -0.1, 0.02), (0.3, 0.036, 0.04), 0.0))
    said = fly.no("take", z=0.02)
    assert ". By the looks so far it balances 8 cm further forward. The hand is open " in said, said
    assert shows(fly, said)[0] == pytest.approx(0.58, abs=0.02), "and there it is to be measured"


def test_a_grip_that_reaches_little_over_it_and_what_it_weighs_are_reasons_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly, stands, stood = seen(FLAT), Body.still, [0, 0]

    async def still(body: Body) -> np.ndarray:
        stood.pop()
        if not stood:
            fly.arm.kilos, fly.arm.thing_mm = 0.0, 0.0
        return await stands(body)

    monkeypatch.setattr(Body, "still", still)
    said = fly.no("take", z=0.034, lean=0)
    assert re.search(
        r", it slipped out after the lift, 4 cm further up\. By the looks so far it reached [4-7] "
        r"mm back from the tool point there, and under 15 it often slips out, and it weighs about "
        r"0\.9 kg and balances [12] cm lower than the pads had it\. The hand is open and ",
        said,
    ), said


def test_the_second_grip_there_names_another_part_that_has_two_upright_sides() -> None:
    bar = (0.5, -0.1, 0.02), (0.2, 0.036, 0.04), 0.0
    fly = loses(bar)
    assert "another part" not in fly.no("take", z=0.02)
    fly.arm.kilos, fly.arm.thing_mm = 0.4, 36
    said = fly.no("take", x=0.5, y=-0.1, z=0.02)
    assert "That makes 2 grips here, " in said and "has another part with two upright sides" in said
    assert abs(shows(fly, said)[0] - 0.5) > 0.015


def test_where_no_look_shows_anything_there_the_answer_looks_at_the_place_from_above() -> None:
    """With the camera on the hand, by a call that goes as it is written."""
    fly = above(thing_mm=0, hand=True)
    fly.ok("observe")
    said = fly.no("take", z=0.04)
    assert ". Look what is there now: `robot_run_verbs` {" in said, said
    [steps] = re.findall(r'"steps": (\[.*?\}\])', said)
    assert steps.endswith('{"verb": "observe"}]') and '"verb": "look_at"' in steps
    [asked] = named(said.replace('"params": {', "`look_at` {").replace("}}, {", "}` {"), "look_at")
    fly.ok("look_at", **asked)
    assert [asked["x"], asked["y"]] == pytest.approx([0.5, -0.1], abs=0.005)


def test_what_lies_on_it_goes_first_and_what_balances_beside_the_hand_is_set_down() -> None:
    bar, on = (
        ((0.5, -0.1, 0.025), (0.3, 0.06, 0.05), 0.0),
        ((0.42, -0.1, 0.065), (0.04, 0.03, 0.03), 0.0),
    )
    fly = looked(stays(0.00125), bar, on)
    fly.arm.thing_mm = 60
    said = fly.no("take", z=0.03, lean=0)
    assert " Something lies on it, up to z 0.0" in said and "goes first. Put it down and " in said
    beside = (0.58, -0.1, 0.03), (0.3, 0.016, 0.06), 0.0
    said = looked(stays(0.00125), beside).no("take", z=0.04, lean=0)
    assert " It balances 8 cm further forward, and that side of it still stands. Took " in said, (
        said
    )
    assert said.count("`") == 2 and '`robot_run_verbs` {"steps": [{"verb": "set_down"}, ' in said
