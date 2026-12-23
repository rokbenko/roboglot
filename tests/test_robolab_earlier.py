"""What the looks before the last one add to it, and when they do not count: drawn scenes, and the
stand-in arm of `test_robolab_verbs.py`."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.farend.wirecodec import Camera
from roboglot_robolab.movements import measure
from roboglot_robolab.movements.earlier import Earlier
from roboglot_robolab.movements.own import Own
from tests.test_robolab_measure import SHOULDER, Box, scene, straight_down
from tests.test_robolab_verbs import (
    THIN,
    FakeArm,
    Pilot,
    SolvedArm,
    _loops_closed,
    floor,
    pixel,
)

__all__ = ["_loops_closed"]

BOX: Box = (0.5, 0.0, 0.05), (0.12, 0.05, 0.1), 0.0
FAR = (0.95, -0.35, 0.5), (0.5, 0.0, 0.0)
"""A camera on the other side of the box than the one over the shoulder."""


def before(*looks: dict[str, Camera], own: Own | None = None) -> list[Earlier]:
    """These looks as the ones before the last, the newest first, with the arm beside the scene."""
    arm = own or straight_down(0)
    return [Earlier(camera, arm, n) for n, look in enumerate(looks, 1) for camera in look.values()]


def grown(now: dict[str, Camera], *args: Any) -> measure.Thing:
    thing = measure.grow(now, "eye0", *pixel(now["eye0"], (0.5, 0.0, 0.1)), None, *args)
    assert isinstance(thing, measure.Thing), thing
    return thing


def test_a_look_from_the_far_side_adds_what_the_last_one_could_not_see() -> None:
    now, far = scene(BOX, eyes=(SHOULDER,)), scene(BOX, eyes=(FAR,))
    alone, both = grown(now), grown(now, before(far))
    assert max(side.hidden for side in alone.sides) > 0.03
    assert all(side.hidden < 0.004 for side in both.sides)
    assert (both.length, both.width) == pytest.approx((0.12, 0.05), abs=0.003)
    assert (alone.looks, both.looks) == (1, 2) and not both.moved
    assert "Seen in 2 looks." in measure.words(both) and "look" not in measure.words(alone)


def test_what_only_an_earlier_look_shows_beside_a_thing_is_in_a_fingers_way() -> None:
    post = (0.5, -0.05, 0.04), (0.08, 0.02, 0.08), 0.0  # 15 mm behind the box, which hides it
    eye = (0.5, 0.6, 0.35), (0.5, 0.0, 0.05)
    now, far = scene(BOX, post, eyes=(eye,)), scene(BOX, post, eyes=(FAR,))
    for looks, top in (((), None), ((before(far),), pytest.approx(0.08, abs=0.001))):
        (grip,) = grown(now, *looks).grips
        assert grip.size == pytest.approx(0.05, abs=0.003) and grip.left is None
        assert grip.right is not None and grip.right.top == top


@pytest.mark.parametrize("then", [((0.5, 0.03, 0.05), (0.12, 0.05, 0.1), 0.0), None])
def test_a_look_in_which_the_thing_stood_elsewhere_or_not_at_all_does_not_count(
    then: Box | None,
) -> None:
    now = scene(BOX, eyes=(SHOULDER,))
    alone, both = grown(now), grown(now, before(scene(*([then] if then else []), eyes=(FAR,))))
    assert both.moved and both.looks == 1
    assert [side.hidden for side in both.sides] == [side.hidden for side in alone.sides]
    said = measure.words(both)
    assert "Something has moved here since an earlier look, which does not count." in said
    # nor does one before it, whatever that shows
    older = grown(now, before(scene(eyes=(FAR,)), scene(BOX, eyes=(FAR,))))
    assert older.moved and older.looks == 1


def test_the_hand_that_stood_over_the_thing_in_an_earlier_look_is_not_there_now() -> None:
    fingers = [((0.5, y, 0.16), (0.02, 0.012, 0.09), 0.0) for y in (-0.048, 0.048)]
    now, far = scene(BOX, eyes=(SHOULDER,)), scene(BOX, *fingers, eyes=(FAR,))
    mount = np.eye(4)
    mount[:3, :3], mount[:3, 3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], (0.5, 0.0, 0.29)
    over = Own(np.array([(0.5, 0.0, 0.6), (0.5, 0.0, 0.43)]), mount, 0.16, holds=False)
    known, unknown = (grown(now, before(far, own=own)) for own in (over, None))
    assert (known.looks, known.moved) == (2, False) and (unknown.looks, unknown.moved) == (1, True)
    assert known.top == pytest.approx(0.1, abs=0.001) and known.on is None


def test_a_look_that_shows_nothing_new_is_left_out() -> None:
    now = scene(BOX, eyes=(SHOULDER, FAR))
    assert grown(now, before(scene(BOX, eyes=(FAR,)), now)).looks == 1


# ── which looks are kept ─────────────────────────────────────────────────────────────────────


def kept(fly: Pilot) -> tuple[Any, ...]:
    return verbs._MEMORIES[fly.arm.move_lock].looks


def test_looks_are_kept_over_free_moves_and_none_after_something_was_touched() -> None:
    fly = Pilot(FakeArm(thing_mm=40))
    fly.ok("observe")
    assert not kept(fly)
    fly.ok("move_tool", y=0.1)
    fly.ok("observe")
    (first,) = kept(fly)
    assert first.state.t == 0 and first.cameras
    assert all(one.depth.size and not one.rgb.size for one in first.cameras.values())
    fly.ok("observe")
    assert kept(fly) == (first,), "no time has passed, so it is the same look"
    fly.ok("gripper", action="close")
    assert not kept(fly)
    fly.ok("observe")
    assert not kept(fly), "what was seen before the grip does not come back"
    fly.ok("move_tool", y=0.0)
    fly.ok("observe")
    assert len(kept(fly)) == 1
    fly.arm.wall = floor(0.2)
    fly.no("move_tool", z=0.1)
    assert not kept(fly), "the arm ran into something"
    fly.ok("observe")
    assert not kept(fly)


def test_what_presses_on_something_leaves_no_look_that_counts() -> None:
    fly = Pilot(FakeArm())
    fly.ok("observe")
    fly.ok("move_tool", y=0.1)
    fly.ok("observe")
    assert kept(fly)
    fly("press", z=0.25)
    assert not kept(fly)


def test_no_more_looks_are_kept_than_so_many() -> None:
    fly = Pilot(FakeArm())
    for i in range(verbs.LOOKS + 3):
        fly.ok("move_tool", y=0.02 * (i % 2))
        fly.ok("observe")
    assert len(kept(fly)) == verbs.LOOKS
    times = [seen.state.t for seen in kept(fly)]
    assert times == sorted(times, reverse=True)


def test_a_pilot_that_goes_round_a_thing_and_looks_again_measures_both_sides() -> None:
    fly = Pilot(FakeArm())
    now, far = (replace(scene(BOX, eyes=(eye,))["eye0"], name="top") for eye in (SHOULDER, FAR))
    fly.arm.cameras = {"top": far}
    fly.ok("observe")
    fly.ok("move_tool", y=0.1)
    fly.arm.cameras = {"top": now}
    fly.ok("observe")
    u, w = pixel(now, (0.5, 0.0, 0.1))
    said = fly.ok("measure", camera="top", u=u, v=w)
    assert "Seen in 2 looks." in said and "Hidden" not in said


@pytest.mark.parametrize(("wrist", "ours"), [(THIN, True), ((0.0, 0.0, 0.0), False)])
def test_a_look_knows_something_thin_in_the_hand_for_its_own(
    wrist: tuple[float, ...], ours: bool
) -> None:
    """RoboLab's own fingers read shut on it, as on nothing, and its wrist alone tells the two."""
    fly = Pilot(SolvedArm("joint", thing_mm=1, wrist=wrist))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.18)
    fly("gripper", action="close")
    fly.ok("observe")
    own = Own.of(fly.arm.last_look)
    hangs = np.array([(x, 0.0, z) for x in (0.45, 0.5, 0.55) for z in (0.11, 0.13, 0.15)])
    assert own is not None and own.has(hangs).tolist() == [ours] * len(hangs)


@pytest.mark.parametrize(
    ("thick_mm", "reads_mm", "wrist", "ours"),
    [(5, 1, THIN, True), (5, 1, (0.0, 0.0, 0.0), False), (36, 36, (0.0, 0.0, 0.0), True)],
)
def test_what_the_hand_holds_over_a_thing_does_not_stand_on_it(
    thick_mm: float, reads_mm: float, wrist: tuple[float, ...], ours: bool
) -> None:
    """RoboLab's own fingers read shut on a plate of 5 mm, and its wrist alone tells that it is
    there. With a wrist that tells nothing it is a thing like others."""
    held = (0.5, 0.0, 0.153), (0.1, thick_mm / 1000, 0.1), 0.0
    now = replace(scene(BOX, held, eyes=(SHOULDER,))["eye0"], name="top")
    fly = Pilot(SolvedArm("joint", thing_mm=reads_mm, wrist=wrist))
    fly.ok("move_tool", x=0.5, y=0.0, z=0.18)
    fly("gripper", action="close")
    fly.arm.cameras = {"top": now}
    fly.ok("observe")
    u, w = pixel(now, (0.5, 0.021, 0.1))
    said = fly.ok("measure", camera="top", u=u, v=w)
    assert "top z 0.100, stands on z 0.000." in said, said
    assert ("Something stands on it" in said) is not ours, said
