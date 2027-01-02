"""How something hangs in the hand by a look that the movement takes itself, and what `take` and
`carry` say of it: against scenes whose shapes are known."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.movements import hangs, placed, tilts
from tests.test_robolab_held import DOWN, FLAT, looked
from tests.test_robolab_measure import scene
from tests.test_robolab_movements import above
from tests.test_robolab_over import ABOVE, FRONT
from tests.test_robolab_verbs import Pilot, _loops_closed

__all__ = ["_loops_closed"]

EYES = FRONT, ABOVE
BAR = (0.58, -0.1, 0.02), (0.22, 0.036, 0.04), 0.0
"""Something 22 cm long that `above` has the hand over 3 cm from its one end."""


def bar(slant: float, long: float = 0.22) -> list[tuple[np.ndarray, float]]:
    """The same as it hangs, so many degrees off level, from the tool point: balls in a row."""
    down = math.radians(slant)
    way = np.array([math.cos(down), 0.0, -math.sin(down)])
    return [(way * at, 0.018) for at in np.linspace(-0.012, long - 0.048, round(long / 0.016))]


def hung(monkeypatch: pytest.MonkeyPatch, fly: Pilot, its: Sequence[Any], *more: Any) -> None:
    """From when the hand has closed on it the cameras show it hang so from the tool point."""
    looks = fly.arm.look

    async def look() -> Any:
        if fly.arm.closed:
            here = [(fly.arm.point + off, wide) for off, wide in its]
            fly.arm.cameras = scene(*here, *more, eyes=EYES)
        return await looks()

    monkeypatch.setattr(fly.arm, "look", look)


def over_it(*things: Any, **arm: Any) -> Pilot:
    fly = above(**{"kilos": 0.4, "thing_mm": 36, "stands": True, **arm})
    return looked(fly, *(things or [BAR]))


@pytest.mark.parametrize(
    ("slant", "told"),
    [
        (4, r"\. (Its lowest point is [34] cm under the tool point\. )?Tool"),
        (
            40,
            r"\. It hangs (39|4[01]) degrees off level: its lower end is 1[234] cm under the tool "
            r"point and 1[234] cm forward\. Tool",
        ),
        (84, r"\. It hangs straight down: its lower end is (19|20) cm under the tool point\. Tool"),
    ],
)
def test_how_something_long_hangs_is_told_after_it_was_taken_and_carried(
    monkeypatch: pytest.MonkeyPatch, slant: float, told: str
) -> None:
    fly = over_it()
    hung(monkeypatch, fly, bar(slant))
    said = fly.ok("take", z=0.02, lift_cm=20)
    assert re.search(r"lifted 20 cm, carries about 0\.4 kg, took \d\.\d s" + told, said), said
    said = fly.ok("carry", y=0.1, z=0.32)
    assert re.search(r"carries about 0\.4 kg" + told, said), said


def test_a_look_that_shows_a_part_of_it_or_more_than_it_says_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly = over_it()
    hung(monkeypatch, fly, bar(40, long=0.1))
    said = fly.ok("take", z=0.02, lift_cm=20)
    assert " s. Tool point " in said, said
    fly = over_it(FLAT)
    hung(monkeypatch, fly, bar(40))
    assert " s. Tool point " in fly.ok("take", z=0.02, lift_cm=20)


def test_nothing_is_said_where_no_look_has_shown_it_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly = above(kilos=0.4, thing_mm=36, stands=True)
    hung(monkeypatch, fly, bar(40))
    assert " s. Tool point " in fly.ok("take", z=0.02, lift_cm=20)


def test_how_low_something_tall_reaches_tells_how_high_the_hand_is_once_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly = over_it(((0.5, -0.1, 0.05), (0.05, 0.036, 0.1), 0.0))
    down = np.arange(0.0, 0.07, 0.01)
    hung(monkeypatch, fly, [(np.array([0.0, 0.0, -z]), 0.022) for z in down])
    said = fly.ok("take", z=0.08, lift_cm=10)
    assert re.search(r" s\. Its lowest point is [89] cm under the tool point\. Tool ", said), said


def test_a_way_is_reckoned_by_how_it_hangs_once_it_has_swung(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level it would go over what stands there, and as it hangs its lower end does not."""
    wall = (0.63, 0.1, 0.05), (0.04, 0.3, 0.1), 0.0
    fly = over_it(BAR, wall)
    hung(monkeypatch, fly, bar(4), wall)
    fly.ok("take", z=0.02, lift_cm=18)
    memory = verbs._MEMORIES[fly.arm.move_lock]
    assert memory.touched and memory.grip is not None, "what the look before showed goes on"
    assert re.search(r"(19|20) cm across", fly.ok("carry", y=0.1))
    fly = over_it(BAR, wall)
    hung(monkeypatch, fly, bar(40), wall)
    fly.ok("take", z=0.02, lift_cm=18)
    said = fly.no("carry", y=0.1)
    assert said.startswith("Not moved: "), said


SHORT = (0.55, -0.1, 0.015), (0.13, 0.08, 0.03), 0.0
"""And something that is not slim enough to have a slant, 1.5 cm from whose one end the hand is."""


def board(slant: float) -> list[tuple[np.ndarray, float]]:
    """The same as it hangs, turned by so many degrees about the line on which the pads close."""
    down = math.radians(slant)
    way, across = np.array([math.cos(down), 0.0, -math.sin(down)]), np.array([0.0, 1.0, 0.0])
    off = np.linspace(-0.025, 0.025, 5)
    return [(way * a + across * b, 0.015) for a in np.linspace(0.0, 0.1, 9) for b in off]


@pytest.mark.parametrize(("slant", "goes"), [(0, True), (35, False)])
def test_what_is_short_goes_by_how_it_hangs_as_well(
    monkeypatch: pytest.MonkeyPatch, slant: float, goes: bool
) -> None:
    """In a practice flight a dish that had turned about its rim hung twice as low as it was carried
    for, and pushed a box off the table."""
    wall = (0.58, 0.1, 0.05), (0.04, 0.3, 0.1), 0.0
    fly = over_it(SHORT, wall, thing_mm=80)
    hung(monkeypatch, fly, board(slant), wall)
    fly.ok("take", z=0.015, lift_cm=14)
    memory = verbs._MEMORIES[fly.arm.move_lock]
    assert memory.touched is goes, "the look that shows it turned is the last one from then on"
    if goes:
        assert "20 cm across" in fly.ok("carry", y=0.1)
    else:
        assert fly.no("carry", y=0.1).startswith("Not moved: ")


@pytest.mark.parametrize("many", [1, 2])
def test_of_what_a_look_shows_by_a_point_or_two_alone_nothing_is_told(many: int) -> None:
    """In a practice flight it was an error instead, four times running."""
    some = np.array([[0.5, 0.0, 0.2], [0.5, 0.01, 0.2]])[:many]
    its = hangs.Hangs(some, some[:0], np.array([0.5, 0.0, 0.25]), DOWN)
    assert its.slant is None and not its.whole((0.2, 0.05, 0.05))


def test_the_slant_of_what_is_short_or_stout_is_not_told() -> None:
    rows = np.linspace(-0.05, 0.05, 21)
    one = np.array([[0.7 * a, b, -0.7 * a] for a in rows for b in np.linspace(-0.03, 0.03, 9)])
    its = hangs.Hangs(one, one[:0], np.zeros(3), DOWN)
    assert its.slant is None
    assert its.low == pytest.approx([0.035, 0.0, -0.039], abs=0.004)
    assert its.words == "Its lowest point is 4 cm under the tool point."


@pytest.mark.parametrize(
    ("long", "high", "opens", "turned", "said"),
    [
        (
            0.1,
            0.09,
            True,
            30,
            "60 degrees off upright: where it is to stand, `stand_up` {} ",
        ),
        (
            0.08,
            0.09,
            True,
            0,
            "90 degrees off upright, and the hand holds it too near to its ",
        ),
        (
            0.16,
            0.09,
            True,
            0,
            "90 degrees off upright, and the hand holds it too near to its ",
        ),
        (0.06, 0.16, False, 40, "40 degrees off how it was: where it is to stand, `stand_up` {} "),
        (0.06, 0.16, False, 10, ""),
        (0.16, 0.06, False, 40, ""),
        (0.06, 0.02, False, 40, ""),
    ],
    ids=[
        "it lay open",
        "the hand would end level and in the ground",
        "it would have 1 mm of room, which a look does not tell",
        "it stood",
        "hardly",
        "it lay closed, and may be to lie",
        "it is low",
    ],
)
def test_what_hangs_askew_is_told_with_the_call_that_turns_it_upright(
    long: float, high: float, opens: bool, turned: float, said: str
) -> None:
    at, up = np.array([0.5, 0.0, 0.05]), np.array([-1.0, 0.0, 0.0]) if opens else None
    own = np.array([[x, 0.0, z] for x in (0.5 - long / 2, 0.5 + long / 2) for z in (0.0, high)])
    size = placed.Size(np.array([0.5, 0.0]), 0.0, long, 0.05, 0.0, high, own, False, 0.0, up)
    by = g.matrix(g.turned([0.0, 1.0, 0.0], math.radians(turned)))
    told = hangs.askew(tilts.Hung(placed.Held(size, at, DOWN), by, np.zeros(3)), at, DOWN)
    assert told.startswith(f"It hangs {said}") if said else not told, told
