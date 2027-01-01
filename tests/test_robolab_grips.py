"""Every way to close on a thing, rated, and those that the pilot is told by number: on shapes whose
best grips are known, as points and as two cameras see them."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.movements import grips as g
from roboglot_robolab.movements import named
from tests.test_robolab_verbs import Pilot, _loops_closed, pixel

__all__ = ["_loops_closed"]


def box(at: Any, size: Any, yaw: float = 0.0, step: float = 0.003) -> np.ndarray:
    """The top and the four sides of a box on a table: `at` is the middle of its foot."""
    (long, wide, high), out = size, []
    s, t = np.arange(-long / 2, long / 2 + 1e-6, step), np.arange(-wide / 2, wide / 2 + 1e-6, step)
    z = np.arange(0.0, high + 1e-6, step)
    out.append(np.stack(np.meshgrid(s, t, [high]), axis=-1).reshape(-1, 3))
    for side in (-1, 1):
        out.append(np.stack(np.meshgrid(s, [side * wide / 2], z), axis=-1).reshape(-1, 3))
        out.append(np.stack(np.meshgrid([side * long / 2], t, z), axis=-1).reshape(-1, 3))
    c, d = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    turn = np.array([[c, -d, 0.0], [d, c, 0.0], [0.0, 0.0, 1.0]])
    return np.concatenate(out) @ turn.T + np.array(at)


def study(own: np.ndarray, *rest: np.ndarray, kg: float | None = None) -> g.Study:
    """A thing on a table that is seen for 20 cm round it."""
    x, y = own[:, 0].mean(), own[:, 1].mean()
    a = np.arange(-0.2, 0.2, 0.005)
    table = np.stack(np.meshgrid(x + a, y + a, [0.0]), axis=-1).reshape(-1, 3)
    return g.Study(g.Cloud(own, np.concatenate((table, *rest)), 0.0), kg)


FROM_ABOVE = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
"""A hand that points straight down and closes from the left and the right."""


def across(one: g.Rated, yaw: float) -> float:
    """How many degrees the way in which the pads close is off square to a yaw."""
    a = math.radians(yaw)
    return math.degrees(math.asin(abs(one.hand[:2, 1] @ [math.cos(a), math.sin(a)])))


@pytest.mark.parametrize("yaw", [0.0, 35.0, -70.0])
def test_a_long_box_is_best_held_across_its_middle(yaw: float) -> None:
    one = study(box((0.5, 0.0, 0.0), (0.16, 0.04, 0.03), yaw)).down()[0]
    assert across(one, yaw) <= 6.0 and one.hand[2, 0] == pytest.approx(-1.0)
    assert one.at[:2] == pytest.approx([0.5, 0.0], abs=0.012)
    assert one.marks.wide == pytest.approx(0.04, abs=0.007)
    assert one.rate > 0.85


def test_no_finger_is_put_where_something_stands() -> None:
    own, wall = box((0.5, 0.0, 0.0), (0.05, 0.05, 0.06)), box((0.5, 0.043, 0.0), (0.2, 0.02, 0.1))
    alone, beside = study(own).down(), study(own, wall).down()
    assert any(across(one, 0.0) < 10 for one in alone)  # a finger to its left goes there
    assert across(beside[0], 90.0) < 10 and not any(across(one, 0.0) < 10 for one in beside)


def test_over_a_corner_little_of_the_pads_touches_and_that_holds_worse() -> None:
    its = study(box((0.5, 0.0, 0.0), (0.05, 0.05, 0.06), 45.0))
    flat = its.down()[0]
    over = its.given(np.array([0.475, 0.0, 0.04]), FROM_ABOVE)
    assert min(across(flat, 45.0), across(flat, -45.0)) < 10 and flat.marks.touches > 0.9
    assert over is not None and over.marks.touches < 0.3 and over.marks.widens > 0.03
    assert flat.marks.widens < 0.015 and over.rate < flat.rate - 0.2


def test_what_the_tips_alone_hold_holds_worse() -> None:
    head, neck = box((0.5, 0.0, 0.0), (0.05, 0.05, 0.05)), box((0.5, 0.0, 0.05), (0.02, 0.02, 0.02))
    its = study(np.concatenate((head, neck)))
    tips, deep = (its.given(np.array([0.5, 0.0, z]), FROM_ABOVE) for z in (0.055, 0.03))
    assert tips is not None and deep is not None
    assert tips.marks.tips > 0.004 > deep.marks.tips and tips.rate < deep.rate


def test_what_is_too_wide_is_held_by_its_wall() -> None:
    sides = [
        box((0.5 + x, y, 0.0), size)
        for x, y, size in (
            (0.0, 0.08, (0.17, 0.006, 0.08)),
            (0.0, -0.08, (0.17, 0.006, 0.08)),
            (0.082, 0.0, (0.006, 0.16, 0.08)),
            (-0.082, 0.0, (0.006, 0.16, 0.08)),
        )
    ]
    one = study(np.concatenate(sides)).down()[0]
    assert one.marks.wide < 0.02
    assert max(abs(one.at[:2] - [0.5, 0.0])) == pytest.approx(0.08, abs=0.012)


def test_a_long_thing_balances_nearer_to_its_wide_end_and_is_held_there() -> None:
    head, stick = (
        box((0.6, 0.0, 0.0), (0.05, 0.10, 0.03)),
        box((0.47, 0.0, 0.0), (0.21, 0.03, 0.03)),
    )
    its = study(np.concatenate((head, stick)), kg=0.6)
    true = (0.05 * 0.10 * 0.6 + 0.21 * 0.03 * 0.47) / (0.05 * 0.10 + 0.21 * 0.03)
    assert its.middle[:2] == pytest.approx([true, 0.0], abs=0.02)
    assert its.down()[0].at[0] == pytest.approx(its.middle[0], abs=0.02)


def test_under_a_roof_a_level_hand_goes_where_one_from_above_does_not() -> None:
    own = box((0.6, 0.0, 0.10), (0.05, 0.04, 0.06))
    floor = box((0.65, 0.0, 0.0), (0.2, 0.4, 0.10))
    roof = box((0.65, 0.0, 0.24), (0.2, 0.4, 0.01))
    its = g.Study(g.Cloud(own, np.concatenate((floor, roof)), 0.10))
    assert not its.down()
    best = its.leaning(0.0)
    assert best and best[0].hand[0, 0] > 0.6 and best[0].marks.tilts > 35


def test_only_those_that_go_are_looked_at_more_closely() -> None:
    its = study(box((0.5, 0.0, 0.0), (0.05, 0.04, 0.12)))
    left = its.leaning(0.0, lambda some: [one for one in some if one.hand[1, 0] > 0.2])
    assert left and all(one.hand[1, 0] > 0 for one in left)


def test_a_grip_that_is_named_is_rated_as_one_that_was_found() -> None:
    its = study(box((0.5, 0.0, 0.0), (0.16, 0.04, 0.03)))
    found = its.down()[0]
    again = its.given(found.at, found.hand)
    assert again is not None and again.rate == pytest.approx(found.rate, abs=0.05)
    beside = its.given(found.at + np.array([0.0, 0.1, 0.0]), found.hand)
    assert beside is None or beside.rate < found.rate
    assert its.given(found.at + np.array([0.0, 0.5, 0.0]), found.hand) is None


def test_each_mark_takes_from_a_grip_and_none_from_a_perfect_one() -> None:
    good = g.Marks(1.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.2)
    assert good.holds > 0.9 and set(g.worst(good).values()) == {0.0}
    worse = dict(touches=0.2, tips=0.01, widens=0.04, wide=0.083, off=0.02, beside=0.08, tilts=60.0)
    for name, value in worse.items():
        bad = replace(good, **{name: value})
        assert bad.holds < good.holds, name
        costs = g.worst(bad)
        assert min(costs, key=lambda one: costs[one]) == name
    assert replace(good, kg=1.0).holds < good.holds


def test_a_long_thing_of_which_only_a_few_points_are_seen_balances_in_their_middle() -> None:
    """So far apart that no slice has more than two of them, as at the foot of a wall."""
    own = np.column_stack((np.arange(0.4, 0.6, 0.02), np.zeros(10), np.full(10, 0.03)))
    at, kg = g.balance(g.Cloud(own, np.empty((0, 3)), 0.0))
    assert at[:2] == pytest.approx([0.49, 0.0], abs=0.01) and 0.0 < kg < 0.3


def test_of_grips_about_as_good_the_one_nearer_to_where_it_balances_comes_first() -> None:
    """A hand that leans under something heavy bears it only from near there. But from 4 cm deep on
    the palm stands on the thing."""
    some = study(box((0.5, 0.0, 0.0), (0.09, 0.04, 0.17))).down()
    assert 0.17 - some[0].at[2] == pytest.approx(g.ENOUGH_M, abs=0.006)
    assert some[0].rate >= max(one.rate for one in some) - 0.05
    higher = replace(some[0], marks=replace(some[0].marks, high=some[0].marks.high + 0.02))
    assert higher.rate == some[0].rate and higher.order == pytest.approx(some[0].order - 0.03)
    assert g.best([higher, some[0]])[0] is some[0]


def test_alike_grips_are_one_and_the_best_of_them_stays() -> None:
    some = study(box((0.5, 0.0, 0.0), (0.05, 0.05, 0.05))).down()
    out = g.best(some)
    assert out[0].order == max(one.order for one in some) and len(out) < len(some)
    assert not any(g.alike(a, b) for i, a in enumerate(out) for b in out[:i])


# ── by number ────────────────────────────────────────────────────────────────────────────────


def told(fly: Pilot, point: Any = (0.5, 0.1, 0.05)) -> str:
    at = pixel(fly.arm.cameras["top"], point)
    return fly.ok("measure", camera="top", u=at[0], v=at[1])


def memory(fly: Pilot) -> Any:
    return verbs._MEMORIES[fly.arm.move_lock]


def test_a_measured_thing_comes_with_grips_by_number_and_the_call_that_takes_the_first() -> None:
    fly = Pilot()
    fly.ok("observe")
    said = told(fly)
    numbers = [int(n) for n in re.findall(r"^Grip (\d+), (?:good|fair|poor): ", said, re.M)]
    assert numbers == list(range(1, len(numbers) + 1)) and numbers
    assert '`take` {"grip": 1} goes there and in by itself.' in said
    assert "With the hand at yaw" not in said  # the same grips without a number
    one = named.find(memory(fly), 1)
    assert isinstance(one, named.Named)
    assert one.at[:2] == pytest.approx([0.5, 0.1], abs=0.012)
    assert one.begins == pytest.approx(one.at + np.array([0.0, 0.0, 0.1]), abs=0.001)
    assert one.foot_m == pytest.approx(one.at[2], abs=0.001)


def test_the_same_grip_keeps_its_number_and_another_things_go_on_from_there() -> None:
    fly = Pilot()
    fly.ok("observe")
    first = told(fly)
    assert told(fly) == first
    last = max(one.number for one in memory(fly).grips)
    assert [one.number for one in memory(fly).grips] == list(range(1, last + 1))
    assert named.find(memory(fly), last + 1) == (
        f"there is no grip {last + 1}: `measure` names them, the last was {last}"
    )


def test_a_grip_that_nobody_has_given_is_none() -> None:
    assert named.find(SimpleNamespace(grips=()), 4) == "there is no grip 4: `measure` names them"


# ── what is not seen whole ───────────────────────────────────────────────────────────────────


def long_thing(**its: Any) -> Any:
    """A thing 30 cm long along yaw 0, up to 5 cm high, whose end ahead may go on by 12 cm more."""
    sides = [SimpleNamespace(hidden=hidden) for hidden in (0.12, 0.0, 0.0, 0.0)]
    about = dict(middle=np.array([0.5, 0.1]), top=0.05, yaw=0.0, length=0.3, width=0.03)
    shown = dict(points=np.array([[0.5, 0.1, 0.05]]), rest=np.empty((0, 3)))  # nothing over it
    return SimpleNamespace(**(about | dict(sides=sides) | shown | its))


def rated(rate: float) -> Any:
    marks = g.Marks(1.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.2)
    return SimpleNamespace(marks=marks, rate=rate)


def told_of(thing: Any, rate: float = 0.95) -> str:
    """What is said of a thing of which one grip is known, from the start pose of a flight."""
    fly = Pilot()
    fly.ok("observe")
    seen = memory(fly).shown
    at = np.array([0.5, 0.1, 0.03])
    one = named.Named(4, at, (90.0, 90.0, 0.0), at + np.array([0, 0, 0.1]), rated(rate), 0.0, 0.03)
    return "\n".join(named.words([one], (seen,), thing))


def test_where_a_long_thing_may_go_on_it_is_looked_at_before_it_is_taken() -> None:
    said = told_of(long_thing())
    assert said.startswith("Grip 4, fair: 30 mm between the pads at ")  # it may balance elsewhere
    assert "`take`" not in said and "where it balances is not known" in said
    call = re.search(r'`look_at` \{"x": ([\d.]+), "y": ([\d.]+), .*"distance": ([\d.]+)\}', said)
    assert call is not None
    # all of it is to be in the picture, with what may be hidden beyond its end
    assert float(call[1]) == pytest.approx(0.56, abs=0.002) and float(call[2]) == 0.1
    assert 0.3 <= float(call[3]) <= 0.5


@pytest.mark.parametrize("its", [dict(sides=[]), dict(length=0.02)])
def test_what_is_seen_whole_or_short_is_taken_at_once(its: dict[str, Any]) -> None:
    said = told_of(long_thing(**its))
    assert "Grip 4, good: " in said and '`take` {"grip": 4} goes there' in said
