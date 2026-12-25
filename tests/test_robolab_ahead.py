"""What `ahead.py` says of the ground behind a thing, in scenes whose things are known."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend import geometry as g
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.wirecodec import State
from roboglot_robolab.movements.ahead import Ahead, Strip
from roboglot_robolab.transport import Seen
from tests.test_robolab_measure import Box, scene
from tests.test_robolab_over import ABOVE, FRONT

TALL: Box = (0.5, -0.045, 0.09), (0.05, 0.09, 0.18), 0.0
"""It stands with its far lower edge on y 0, and the hand comes from where y is less."""
EDGE, WAY = np.array([0.5, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
BEGINS, UP = np.array([0.5, -0.14, 0.13]), np.array([0.0, 0.0, 1.0])


def stands(on: float, high: float, x: float = 0.5, low: float = 0.0) -> Box:
    """A block 4 cm deep and 6 cm wide so far behind that edge."""
    return (x, on + 0.02, low + high / 2), (0.06, 0.04, high), 0.0


def asked(
    *things: Any,
    eyes: Sequence[Any] = (FRONT, ABOVE),
    up: float = 0.0,
    far: float | None = None,
    slope: float = 0.0,
    **memory: Any,
) -> tuple[Ahead, Strip] | None:
    """What a look says of the ground behind the tall one, with all of it `up` so far."""
    at = BEGINS + up * UP
    tool = g.base_for_point(at, g.DOWN, g.pad_forward(1.0))
    q = kinematics.inverse(tool, kinematics.START_RAD)
    assert isinstance(q, kinematics.Solved)
    seen = Seen(State(0.0, 0, np.array(tool), q.q, 1.0), scene(*things, eyes=eyes))
    arm = verbs.Arm(0.0, at, g.DOWN, at, g.DOWN, 1.0, False, q.q)
    body: Any = SimpleNamespace(ctx=verbs._Memory(**{"shown": seen, **memory}), arm=arm)
    thing = Ahead.of(body, at, WAY, 0.14, up)
    if thing is None:
        return None
    return thing, thing.strip(EDGE + up * UP, WAY, far or thing.high, slope)


@pytest.fixture(autouse=True)
def _its_own_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verbs, "_memory", lambda ctx: ctx)


def test_where_nothing_stands_and_the_table_goes_on_there_is_nothing_to_say() -> None:
    found = asked(TALL)
    assert found is not None
    thing, place = found
    assert thing.high == pytest.approx(0.18, abs=0.01)
    assert thing.ground == pytest.approx(0.0, abs=0.004)
    assert thing.near(EDGE, WAY)[:2] == pytest.approx([0.5, -0.09], abs=0.012)
    assert (place.met, place.ends, place.wrong) == (None, None, "")
    assert place.unseen < 0.3


@pytest.mark.parametrize(("on", "high"), [(0.02, 0.05), (0.06, 0.1), (0.12, 0.3)])
def test_what_stands_behind_it_is_told_with_its_place_and_height(on: float, high: float) -> None:
    found = asked(TALL, stands(on, high))
    assert found is not None
    _, place = found
    assert place.met is not None
    assert place.on == pytest.approx(on, abs=0.012)
    assert place.met[:2] == pytest.approx([0.5, on], abs=0.04)
    assert place.top == pytest.approx(high, abs=0.01)
    assert place.ends is None
    near = ", another thing or more of it" if on == 0.02 else ""
    assert re.fullmatch(
        rf"after \d+ cm something stands at \(0\.\d\d, 0\.\d\d\), up to z 0\.\d\d{near}",
        place.wrong,
    )


def test_what_begins_right_at_its_side_may_be_more_of_it() -> None:
    """What one look shows of a thing ends at a crease, so the narrow end of one that lay was told
    as something that stands 1 cm behind it, and it was not tipped over for that."""
    body = (0.5, -0.045, 0.034), (0.07, 0.09, 0.068), 0.0
    end = (0.5, 0.022, 0.015), (0.03, 0.044, 0.03), 0.0
    found = asked(body, end)
    assert found is not None
    _, place = found
    assert re.fullmatch(
        r"after 1 cm something stands at \(0\.\d\d, 0\.0[12]\), up to z 0\.03, another thing or "
        r"more of it",
        place.wrong,
    ), place.wrong


@pytest.mark.parametrize(
    "beside",
    [
        stands(0.06, 0.1, x=0.57),
        stands(0.2, 0.1),
        stands(0.06, 0.015),
        ((0.5, 0.1, 0.26), (0.06, 0.06, 0.02), 0.0),
    ],
    ids=["to its side", "farther than it is high", "too low", "over it, on nothing"],
)
def test_what_is_not_in_the_way_is_not_told(beside: Box) -> None:
    found = asked(TALL, beside)
    assert found is not None
    assert found[1].met is None


def test_what_is_low_for_how_far_it_is_does_not_count_where_that_does_no_harm() -> None:
    low = stands(0.13, 0.03)
    found, harmless = asked(TALL, low), asked(TALL, low, slope=math.tan(math.radians(15)))
    assert found is not None and harmless is not None
    assert found[1].met is not None and harmless[1].met is None


@pytest.mark.parametrize("on", [0.03, 0.08, 0.13])
def test_where_the_ground_ends_is_told_though_the_thing_hides_some_of_it(on: float) -> None:
    """All of it on something 10 cm high, which ends so far behind the edge."""
    ground: Box = (0.5, on - 0.4, 0.05), (0.8, 0.8, 0.1), 0.0
    tall: Box = (0.5, -0.045, 0.19), TALL[1], 0.0
    found = asked(ground, tall, up=0.1)
    assert found is not None
    thing, place = found
    assert thing.ground == pytest.approx(0.1, abs=0.004)
    assert thing.high == pytest.approx(0.18, abs=0.01)
    assert place.ends == pytest.approx(on, abs=0.03)
    assert place.met is None
    assert place.wrong == f"after {100 * place.ends:.0f} cm the ground ends"


def test_from_one_side_alone_it_says_how_much_nobody_has_seen() -> None:
    """A low eye on the hand's side: what is behind the thing is in its shadow."""
    low = ((0.5, -0.7, 0.12), (0.5, 0.0, 0.08))
    found = asked(TALL, stands(0.06, 0.05), eyes=(low,))
    assert found is not None
    _, place = found
    assert place.met is None and place.unseen > 0.8


def test_looks_that_no_longer_hold_or_show_nothing_there_say_nothing() -> None:
    assert asked(TALL, touched=True) is None
    assert asked(TALL, touched=True, grip=(np.array([0.3, 0.3, 0.3]), g.DOWN)) is not None
    assert asked(stands(0.3, 0.1)) is None, "nothing stands on the way to that edge"
    assert asked(TALL, shown=None) is None
