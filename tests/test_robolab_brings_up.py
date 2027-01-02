"""What `measure` says of a closed thing that is too wide for the hand: which call brings it up on
its side, where that goes, and nothing of a rim that it has not."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs
from roboglot_robolab.movements import measure
from tests.test_robolab_measure import scene
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, pixel

__all__ = ["_loops_closed"]

EYES = ((0.95, 0.45, 0.55), (0.5, 0.0, 0.0)), ((0.5, -0.05, 0.75), (0.5, 0.0, 0.0))
"""One camera from across the table, and one from above that sees down between things."""
LIES = (0.5, 0.0, 0.025), (0.16, 0.12, 0.05), 0.0
"""Something closed, too wide for the hand from above and 5 cm high."""
RIM = "to hold it by a rim, a wall or a handle, point at that"


def walls(*places: tuple[float, float, float, float], high: float = 0.2) -> list[Any]:
    """Upright things round it, each by its middle and how long and wide it is."""
    return [((x, y, high / 2), (long, wide, high), 0.0) for x, y, long, wide in places]


def crate(long: float, wide: float, high: float, thick: float = 0.004) -> list[Any]:
    """The same, but open on top."""
    sides = [(0.0, s * (wide - thick) / 2, long, thick) for s in (-1, 1)]
    sides += [(s * (long - thick) / 2, 0.0, thick, wide) for s in (-1, 1)]
    floor = (0.5, 0.0, thick / 2), (long, wide, thick), 0.0
    return [floor, *walls(*((0.5 + x, y, a, b) for x, y, a, b in sides), high=high)]


def asked(*things: Any, at: Any = (0.5, 0.0, 0.05), found: bool = False) -> tuple[Pilot, str]:
    """A pilot who has looked at these, and what `measure` says of what is seen at a point. `found`:
    whether every grip on it is looked for, which takes its time."""
    fly = Pilot(SolvedArm("joint"))
    fly.ok("move_tool", x=0.4, y=-0.2, z=0.45)
    fly.arm.cameras = scene(*things, eyes=EYES)
    fly.ok("observe")
    with pytest.MonkeyPatch.context() as patch:
        if not found:
            patch.setattr(measure, "numbered", lambda *_: [])
        u, w = pixel(fly.arm.cameras["eye1"], at)
        return fly, fly.ok("measure", camera="eye1", u=u, v=w)


def the_call(said: str) -> dict[str, Any]:
    """The one call that the answer has ready."""
    assert said.count("` {") == 1, said
    return dict(json.JSONDecoder().raw_decode(said.partition("`tip_over` ")[2])[0])


def test_the_answer_on_something_closed_too_wide_and_low_ends_in_the_call_that_brings_it_up() -> (
    None
):
    fly, said = asked(LIES, found=True)
    assert "It is too wide for the hand as it lies, and 50 mm high: on its side the pads " in said
    assert RIM not in said and "Grip " not in said, "a corner of it is no grip"
    assert not verbs._MEMORIES[fly.arm.move_lock].grips, "nor does `room` name one"
    call = the_call(said)
    # over a long side
    assert abs(call["yaw"]) == 90 and call["y"] == pytest.approx(0.06 * call["yaw"] / 90, abs=0.004)
    assert (call["x"], call["z"]) == pytest.approx((0.5, 0.0), abs=0.004)
    assert " the pads close on that. To take it, `tip_over` {" in said
    assert re.search(r"\} brings it up so\. Then look, and `measure` it as it stands\.\n", said)
    assert "Not moved" not in fly("tip_over", **call).summary, "and it takes what it was told"


def test_what_just_goes_between_the_pads_is_brought_up_too_where_it_has_room_for_that() -> None:
    """Wide as they open they close on it, but hardly get down on both sides of it. That is told
    after the call, and it is all that is said where no call goes."""
    thing = (0.5, 0.0, 0.02), (0.12, 0.082, 0.04), 0.0
    said = asked(thing, at=(0.5, 0.0, 0.04))[1]
    assert abs(the_call(said)["yaw"]) == 90
    assert " As it lies they close on it only wide open, at yaw 0.\n" in said
    beside = (0.5, 0.084, 0.45, 0.02), (0.5, -0.084, 0.45, 0.02)
    ends = (0.602, 0.0, 0.02, 0.14), (0.398, 0.0, 0.02, 0.14)
    said = asked(thing, *walls(*beside, *ends, high=0.08), at=(0.5, 0.0, 0.04))[1]
    assert "tip_over" not in said and "too wide for the hand as it lies" not in said
    assert "straight down at yaw 0 both fingers would come down on what stands" in said


def test_what_stands_beside_it_leaves_it_the_ways_that_go() -> None:
    """Over the side where a wall stands it has no room to fall, and over the one across from that
    the hand has none behind it."""
    call = the_call(asked(LIES, *walls((0.5, 0.09, 0.4, 0.02)))[1])
    assert abs((call["yaw"] + 90) % 180 - 90) < 2, call


def test_what_stands_right_against_it_is_not_its_height() -> None:
    """Something tall at its short end: the same call, and the hand pushes no higher than it is."""
    fly, said = asked(LIES, *walls((0.592, 0.0, 0.02, 0.1)))
    call, path = the_call(said), list[Any]()
    assert abs(call["yaw"]) == 90 and call["x"] == pytest.approx(0.5, abs=0.006)

    def passes(point: Any) -> Any:
        path.append(point)
        return point

    fly.arm.wall = passes
    fly("tip_over", **call)
    assert min(at[2] for at in path) - verbs.TIP_M == pytest.approx(0.033, abs=0.006)


def test_where_no_way_goes_the_answer_says_what_stands_there_and_names_no_call() -> None:
    beside = walls((0.5, 0.105, 0.45, 0.02), (0.5, -0.105, 0.45, 0.02))
    said = asked(LIES, *beside, *walls((0.625, 0, 0.02, 0.19), (0.375, 0, 0.02, 0.19)))[1]
    assert "on its side the pads would close on that, but it has no room here to go over" in said
    assert re.search(r"after \d cm something stands at \(.*\), up to z 0\.20", said), said
    assert "`push` can bring it to a freer place." in said
    assert "tip_over" not in said and RIM not in said


def test_what_is_too_flat_or_too_wide_every_way_is_said_so_and_no_rim_is_sent_for() -> None:
    board = asked(((0.5, 0.0, 0.0075), (0.2, 0.15, 0.015), 0.0), at=(0.5, 0.0, 0.015))[1]
    assert "too wide for the hand as it lies, and 15 mm high, too flat to be tipped up" in board
    cube = asked(((0.5, 0.0, 0.05), (0.1, 0.1, 0.1), 0.0), at=(0.5, 0.0, 0.1))[1]
    assert "\nNo side of it goes between the fingers.\n" in cube
    for said in (board, cube):
        assert "tip_over" not in said and RIM not in said


@pytest.mark.parametrize("deep", [0.05, 0.02])
def test_something_open_is_held_by_its_walls_as_before(deep: float) -> None:
    """From wherever it is pointed at: on its floor, and on a wall."""
    for at in ((0.5, 0.0, 0.004), (0.5, 0.058, deep)):
        said = asked(*crate(0.16, 0.12, deep), at=at)[1]
        assert "tip_over" not in said and "too wide for the hand as it lies" not in said, said
        assert "a rim, a wall or a handle" in said


def test_what_one_picture_cuts_off_and_another_has_whole_is_seen_whole() -> None:
    cameras = scene(LIES, eyes=(EYES[0], ((0.5, 0.0, 0.2), (0.5, 0.001, 0.0))))
    column, row = pixel(cameras["eye0"], (0.5, 0.0, 0.05))
    thing = measure.grow(cameras, "eye0", column, row)
    assert isinstance(thing, measure.Thing) and not thing.cut and thing.whole
    assert measure._shut(thing)
