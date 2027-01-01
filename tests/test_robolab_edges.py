"""The grips over the edges of something flat that leans, and how it is drawn out by one: on boards
whose slope and place are known, as points, and in the hand of the stand-in arm."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("roboglot_robolab")

from roboglot_robolab import verbs as v
from roboglot_robolab.farend import kinematics
from roboglot_robolab.farend.geometry import matrix
from roboglot_robolab.movements import bring, edges, named, over, placed
from roboglot_robolab.movements import grips as g
from tests.test_robolab_bring import BLOCK, asks, chain, flies, measures
from tests.test_robolab_grips import FROM_ABOVE, memory, study
from tests.test_robolab_measure import SHOULDER, box_open_above
from tests.test_robolab_verbs import Pilot, SolvedArm, _loops_closed, pixel

__all__ = ["_loops_closed"]

LONG, WIDE, THICK = 0.34, 0.15, 0.02
"""A board."""
FOOT = np.array([0.35, 0.0, 0.0])
"""Where it stands on the ground, with the middle of its low end."""


def ways(lean: float, yaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up along the length of a board that leans, across it, and square to it."""
    a, b = math.radians(lean), math.radians(yaw)
    up = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
    across = np.array([-math.sin(b), math.cos(b), 0.0])
    return up, across, np.cross(up, across)


def board(lean: float, yaw: float = 0.0, grooves: bool = False, step: float = 0.004) -> np.ndarray:
    """What is seen of a board that goes up towards a yaw: its upper face, with a groove of 3 mm
    every 2 cm if it is to have some, and the edge of its high end."""
    up, across, normal = ways(lean, yaw)
    a, b = np.arange(0.0, LONG + 1e-6, step), np.arange(-WIDE / 2, WIDE / 2 + 1e-6, step)
    a, b = (one.reshape(-1) for one in np.meshgrid(a, b))
    deep = 0.003 * ((a % 0.02 < 0.005) | (b % 0.02 < 0.005)) * grooves
    face = np.outer(a, up) + np.outer(b, across) + np.outer(THICK - deep, normal)
    c = np.arange(0.0, THICK, step)
    c, d = (one.reshape(-1) for one in np.meshgrid(c, np.unique(b)))
    end = LONG * up + np.outer(c, normal) + np.outer(d, across)
    return np.concatenate((face, end)) + FOOT


def wall(at: np.ndarray, across: np.ndarray, high: float, wide: float = 0.12) -> np.ndarray:
    """An upright wall 1 cm thick from the ground up, its middle there and its length across."""
    s, t = np.arange(-wide, wide, 0.005), np.arange(-0.005, 0.005, 0.004)
    z = np.arange(0.0, high, 0.005)
    s, t, z = (one.reshape(-1) for one in np.meshgrid(s, t, z))
    out = np.outer(s, across) + np.outer(t, np.cross(across, [0.0, 0.0, 1.0]))
    return np.asarray(out + np.outer(z, [0.0, 0.0, 1.0]) + at * [1.0, 1.0, 0.0])


def crate(lean: float, yaw: float, so_far: float = 0.2, back: bool = True) -> np.ndarray:
    """What that board leans out of: the wall that it leans on, so far up along it, and the one
    behind its low end."""
    up, across, _ = ways(lean, yaw)
    on = FOOT + so_far * up
    walls = [wall(on, across, on[2] - 0.003)]
    if back:
        walls.append(wall(FOOT - 0.03 * np.cross(across, [0.0, 0.0, 1.0]), across, on[2]))
    return np.concatenate(walls)


def best(lean: float, yaw: float = 0.0, **its: Any) -> edges.Edge:
    own, rest = board(lean, yaw), crate(lean, yaw, **its)
    return edges.grips(study(own, rest, kg=0.5), own, rest)[0]


# ── the face ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("lean, yaw", [(20.0, 0.0), (45.0, 130.0), (60.0, -40.0)])
@pytest.mark.parametrize("grooves", [False, True])
def test_the_face_of_what_leans_is_found_with_its_slope(
    lean: float, yaw: float, grooves: bool
) -> None:
    face, (up, _, normal) = edges.face_of(board(lean, yaw, grooves)), ways(lean, yaw)
    assert face is not None and face.leans == pytest.approx(lean, abs=1.0)
    assert face.normal @ normal > math.cos(math.radians(1.5))
    assert face.up @ up > math.cos(math.radians(1.5))
    assert abs(face.along @ up) > math.cos(math.radians(3.0))
    assert face.length == pytest.approx(LONG, abs=0.015)
    assert face.width == pytest.approx(WIDE, abs=0.015)
    assert face.thick == pytest.approx(THICK, abs=0.006)


@pytest.mark.parametrize("lean", [0.0, 6.0, 84.0])
def test_what_is_near_to_level_or_to_upright_has_no_such_grips(lean: float) -> None:
    own = board(lean)
    assert edges.face_of(own) is None
    assert not edges.grips(study(own), own, np.empty((0, 3)))


def test_a_heap_with_no_face_that_most_of_it_is_on_has_none() -> None:
    own = np.random.default_rng(3).uniform([0.4, -0.1, 0.0], [0.6, 0.1, 0.15], (2000, 3))
    assert edges.face_of(own) is None


# ── the grips ────────────────────────────────────────────────────────────────────────────────


def test_what_is_left_over_of_its_own_side_is_not_what_it_leans_on() -> None:
    """Of a side that is seen aslant a row of pixels goes on up to its top end, beside what was
    measured."""
    (up, across, normal), own = ways(30.0, 0.0), board(30.0)
    a, c = np.meshgrid(np.arange(0.0, LONG, 0.003), np.arange(0.0, THICK, 0.006))
    side = np.outer(a.reshape(-1), up) + np.outer(c.reshape(-1), normal)
    rest = np.concatenate((crate(30.0, 0.0), FOOT + side + (WIDE / 2 + 0.003) * across))
    one = edges.grips(study(own, rest, kg=0.5), own, rest)[0]
    assert one.on is not None and (one.on - FOOT) @ up == pytest.approx(0.2, abs=0.012)


def test_what_it_leans_in_may_be_wide() -> None:
    """Its other wall is farther off than what is looked at round the thing, but a look shows it."""
    own, near = board(20.0), crate(20.0, 0.0, back=False)
    far = wall(FOOT - [0.35, 0.0, 0.0], np.array([0.0, 1.0, 0.0]), 0.07)
    alone, seen = (
        edges.grips(study(own, near, kg=0.5), own, near, all_)[0]
        for all_ in (near, np.concatenate((near, far)))
    )
    assert alone.on is None and seen.on is not None
    assert seen.rate > alone.rate


def test_each_way_in_has_its_turn() -> None:
    """To many of them the arm gets not at all, and only so many are tried."""
    own, rest = board(30.0), crate(30.0, 0.0)
    some = edges.grips(study(own, rest, kg=0.5), own, rest)
    assert some[0].order == max(one.order for one in some)
    fingers = [tuple(np.round(one.hand[:, 0], 2)) for one in some]
    many = len(set(fingers))
    assert many >= 8 and len(set(fingers[:many])) == many


@pytest.mark.parametrize("lean, yaw", [(20.0, 0.0), (35.0, 130.0), (55.0, -40.0)])
def test_the_hand_goes_in_down_the_slope_over_the_end_that_sticks_out(
    lean: float, yaw: float
) -> None:
    one, (up, _, normal) = best(lean, yaw), ways(lean, yaw)
    assert abs(one.hand[:, 1] @ normal) > math.cos(math.radians(8.0))  # the pads lie flat on it
    assert one.hand[:, 0] @ -up > math.cos(math.radians(30.0))
    end = FOOT + LONG * up + THICK / 2 * normal
    assert 0.015 < (end - one.at) @ up < 0.045 and abs((end - one.at) @ normal) < 0.008
    assert one.marks.wide == pytest.approx(THICK, abs=0.008)
    assert one.rate > 0.6 and one.marks.tilts == 0.0


def test_such_a_grip_has_to_bear_only_what_pulls_down_along_the_slope() -> None:
    """What it leans on bears the rest, so its lever arm is counted across its slope alone."""
    low, steep = best(20.0), best(55.0)
    assert low.marks.kg == pytest.approx(0.5 * math.sin(math.radians(20.0)), abs=0.02)
    assert steep.marks.kg == pytest.approx(0.5 * math.sin(math.radians(55.0)), abs=0.02)
    assert low.marks.beside < 0.03  # though the hand is 15 cm from where it balances


@pytest.mark.parametrize("so_far", [0.12, 0.2])
def test_it_is_known_where_it_leans_and_how_high_that_is(so_far: float) -> None:
    one, (up, _, _) = best(30.0, so_far=so_far), ways(30.0, 0.0)
    assert one.on is not None
    assert (one.on - FOOT) @ up == pytest.approx(so_far, abs=0.012)
    assert one.rim == pytest.approx(so_far * math.sin(math.radians(30.0)), abs=0.008)
    assert one.below == pytest.approx((one.at - FOOT) @ up, abs=0.01)


def test_what_leans_on_a_wall_with_its_top_is_in_nothing() -> None:
    """So it is lifted off as all else is, and a grip on it has all of it to bear."""
    own, rest = board(60.0), crate(60.0, 0.0, LONG - 0.005, back=False)
    some = edges.grips(study(own, rest, kg=0.5), own, rest)
    assert some and all(one.on is None and edges.by_cm(one) == 0 for one in some)
    assert all(one.marks.kg == 0.5 and one.marks.tilts > 20 for one in some)
    assert edges.by_cm(study(board(0.0)).down()[0]) == 0


def test_what_leans_on_a_rim_from_outside_is_in_nothing() -> None:
    inside, outside = (best(30.0, back=back) for back in (True, False))
    assert edges.by_cm(inside) > 20 and outside.on is None
    assert outside.marks.tilts > 20 > inside.marks.tilts


@pytest.mark.parametrize("lean, yaw", [(20.0, 0.0), (35.0, 130.0), (55.0, -40.0)])
def test_it_comes_out_leaning_on_the_same_point_until_it_hangs(lean: float, yaw: float) -> None:
    """So the rim and the ground bear it while it turns, and the pads have little to hold."""
    one, (up, _, _) = best(lean, yaw), ways(lean, yaw)
    turn = v.rotation_of(yaw + 180.0, lean, 90.0)
    its = edges.Held(one, one.at, turn, up)
    assert one.on is not None and its.is_in and abs(its.low[2]) < 0.02
    where, _, radians = its.out(80.0, least=True)((one.at, turn, None))
    assert math.degrees(radians) == pytest.approx(80.0 - lean, abs=1.5)
    level = np.array([up[0], up[1], 0.0]) / math.hypot(up[0], up[1])
    leant, highest = [], 0.0
    for share in np.linspace(0.0, 1.0, 21):
        at, now = where(float(share))
        goes = matrix(now) @ matrix(turn).T @ up  # the way up along it, as the hand is turned then
        low = at - one.below * goes
        assert goes @ np.cross(level, [0.0, 0.0, 1.0]) == pytest.approx(0.0, abs=0.01)
        if low[2] < its.low[2] + 0.004:  # it still goes along the ground
            off = one.on - low
            leant.append(float(np.linalg.norm(off - (off @ goes) * goes)))
        highest = float(low[2])
    assert len(leant) > 4 and max(leant) - min(leant) < 0.002
    assert highest == pytest.approx(one.rim + edges.OVER_M, abs=0.004)
    end = edges.Held(one, *where(1.0), matrix(where(1.0)[1]) @ matrix(turn).T @ up)
    assert not end.is_in and end.up[2] == pytest.approx(math.sin(math.radians(80.0)), abs=0.01)


def test_a_finger_with_no_room_under_it_goes_in_elsewhere() -> None:
    """Its end lies on something: a hand over that has a finger in it."""
    own, (up, across, normal) = board(30.0), ways(30.0, 0.0)
    end = FOOT + (LONG - 0.02) * up - 0.03 * normal
    some = np.random.default_rng(1).uniform(-1, 1, (4000, 3)) * [0.03, 0.12, 0.02]
    block = np.concatenate((crate(30.0, 0.0), end + some @ np.stack((up, across, normal))))
    free, kept = (edges.grips(study(own, it), own, it) for it in (crate(30.0, 0.0), block))
    near = [[float((end - one.at) @ up) < 0.05 for one in some] for some in (free, kept)]
    assert near[0][0] and not any(near[1])


def test_a_grip_that_closes_aslant_on_the_face_slides_off_it() -> None:
    """From above and from end to end the pads come down on the slope with an edge of theirs. From
    side to side they lie along the face, if it is so narrow."""
    one = best(40.0)
    along = np.column_stack(([0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    assert one.slides(g.Rated(one.at, along, one.marks))
    assert not one.slides(g.Rated(one.at, FROM_ABOVE, one.marks))
    assert not one.slides(one)


# ── by number, and in the hand ───────────────────────────────────────────────────────────────


UP = 30.0
"""How far off level the board leans that the hand has below."""


def edge(at: Any, hand: np.ndarray, up: np.ndarray, within: bool = True) -> edges.Edge:
    """A grip over the end of a board that goes up so, 30 cm of it under there. It leans on a wall
    12 cm up along it, and is in what that is of, or not."""
    face, at = edges.face_of(board(UP)), np.array(at, dtype=float)
    assert face is not None
    across = np.array([-up[1], up[0], 0.0]) / math.hypot(up[0], up[1])
    middle = at - (0.3 - face.half(face.up)) * up
    face = replace(face, at=middle, normal=np.cross(up, across), along=up, width=0.15)
    marks, on = g.Marks(1.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.2), at - 0.18 * up
    rim = (on, float(on[2])) if within else (None, 0.0)
    return edges.Edge(at, hand, marks, face, 0.036, 0.0, *rim)


def measured(at: np.ndarray) -> placed.Size:
    """The face of a board that goes up so, 30 cm of it under there and 4 cm over that."""
    up, across, normal = ways(UP, 180.0)
    some = np.stack(np.meshgrid(np.arange(-0.3, 0.04, 0.01), np.arange(-0.1, 0.1, 0.01)), axis=-1)
    own = at + some.reshape(-1, 2) @ np.stack((up, across)) + 0.008 * normal
    return placed.Size(own.mean(axis=0)[:2], 180.0, 0.3, 0.2, 0.0, 0.2, own, False, 0.0)


def holds(*, by_edge: bool = True) -> tuple[Pilot, edges.Edge]:
    """The hand closed on a board over its end, which goes up by 30 degrees towards the robot."""
    fly, (up, _, _) = Pilot(SolvedArm("joint", thing_mm=20)), ways(UP, 180.0)
    fly.ok("move_tool", x=0.5, y=0.0, z=0.2, yaw=0, pitch=UP, roll=90)
    fly.ok("gripper", action="close")
    turn = fly.arm.tool[3:].copy()
    one = edge(fly.arm.point, matrix(turn), up)
    its = named.Named(1, one.at, (0.0, UP, 90.0), one.at + 0.1 * up, one, 0.0, 0.03)
    if not by_edge:
        its = replace(its, rated=g.Rated(one.at, one.hand, one.marks))
    of = memory(fly)
    of.grips, of.closed = (its,), (fly.arm.point.copy(), turn, 1.0)
    of.measured = (measured(fly.arm.point),)
    return fly, one


def slope(fly: Pilot) -> float:
    """How steep the board is that the hand has, degrees: as steep as its fingers point down."""
    return math.degrees(math.asin(-float(matrix(fly.arm.tool[3:])[2, 0])))


def test_what_is_held_over_its_edge_comes_up_over_what_it_leans_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fly, one = holds()
    monkeypatch.setattr(bring, "next_place", lambda memory: 3)
    said = fly.ok("pull", by_cm=60)
    assert slope(fly) == pytest.approx(edges.STEEP_DEG[0], abs=2.0)
    low = fly.arm.point[2] - one.below  # where it hangs straight down by then
    assert low == pytest.approx(one.rim + edges.OVER_M, abs=0.01)
    went = re.search(r"The hand went (\d+) cm up over what it leans on, turned with it by 30", said)
    assert went is not None and int(went[1]) == pytest.approx(edges.by_cm(one), abs=4)
    assert said.partition(" Tool point")[0].endswith(
        "That is over what it leaned on. Let go of on that end it tips over, to the side of the "
        'hand. `carry` {"place": 3} brings it there.'
    )


def test_what_has_come_out_is_carried_and_set_down_as_it_hangs_then() -> None:
    """Turned back to how it leaned, something heavy slides out of the hand."""
    fly, one = holds()
    of = memory(fly)
    was = of.measured[0]
    of.places = (placed.Spot(1, np.array([0.45, -0.3]), 0.0, None, 1.0, was),)
    fly.ok("pull", by_cm=60)
    its, at, turn = placed.held(of), fly.arm.point, fly.arm.tool[3:]
    assert its is not None and its.size is of.measured[0] is of.places[0].of is not was
    low = at + one.below * matrix(turn)[:, 0]  # the fingers point down along it
    assert its.size.foot == pytest.approx(float(low[2]), abs=0.02)
    assert its.size.middle == pytest.approx(low[:2] - [LONG / 2, 0.0], abs=0.02)
    (to, angles), *_ = placed.goals(its, of.places[0], v.angles_of(turn))
    assert v.angle_between(v.rotation_of(*angles), turn) < 0.02  # as steep as it is
    assert to[:2] - of.places[0].middle == pytest.approx(at[:2] - its.size.middle, abs=0.01)
    assert to[2] == pytest.approx(at[2] - its.size.foot, abs=0.01)


def test_an_answer_draws_it_on_until_its_low_end_is_out() -> None:
    fly, _ = holds()
    said = fly.ok("pull", by_cm=10)
    call = re.search(r"Its low end still is in what it leans on: `pull` (\{.*?\}) draws it", said)
    assert call is not None, said
    assert UP + 5 < slope(fly) < edges.STEEP_DEG[0] - 5  # the hand turns all along the way
    more = json.loads(call[1])
    assert 15 < more["by_cm"] < 50
    assert "That is over what it leaned on." in fly.ok("pull", **more)
    assert slope(fly) == pytest.approx(edges.STEEP_DEG[0], abs=2.0)


def test_where_the_arm_gets_no_steeper_it_comes_out_less_steep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The simulated arm gets nearly everywhere, so here one that points no farther down."""
    fly, follow = holds()[0], kinematics.follow

    def stiff(poses: Any, seed: Any) -> Any:
        if float(matrix(np.array(poses)[-1, 3:])[2, 0]) < -math.sin(math.radians(55.0)):
            return kinematics.Unreachable("the arm cannot tilt the fingers that far")
        return follow(poses, seed)

    monkeypatch.setattr(kinematics, "follow", stiff)
    fly.ok("pull", by_cm=60)
    assert slope(fly) == pytest.approx(edges.STEEP_DEG[1], abs=2.0)


def test_by_another_grip_it_is_drawn_as_before() -> None:
    fly, _ = holds(by_edge=False)
    assert "no look since something was last touched shows the length" in fly.no("pull", by_cm=12)


def test_a_grip_over_an_edge_is_taken_drawn_out_and_brought_by_the_calls_that_are_named() -> None:
    fly = flies(BLOCK)
    one, (up, _, _) = measures(fly)[0], ways(UP, 180.0)
    memory(fly).grips = (replace(one, rated=(rated := edge(one.at, one.rated.hand, up))),)
    steps = chain(found := asks(fly))
    # let go of on its low end it tips over, and needs all of its length there
    assert "34 by 15 cm once it lies and 6 high" in found, found
    assert steps[:2] == [
        ("take", {"grip": one.number}),
        ("pull", {"by_cm": edges.by_cm(rated)}),
    ]
    assert [verb for verb, _ in steps[2:4]] == ["carry", "set_down"]
    said = fly.ok("take", **steps[0][1])
    call = re.search(r"Its low end still is in what it leans on: `pull` (\{.*?\}) draws it", said)
    assert call is not None and "`carry`" not in said, said
    assert json.loads(call[1])["by_cm"] == pytest.approx(edges.by_cm(rated), abs=3)


def test_of_a_flat_thing_that_is_held_over_its_edge_all_points_are_known() -> None:
    """One of 34 x 20 cm has 680 of them, more than any other has of which so much is believed."""
    fly, _ = holds()
    of = memory(fly)
    its, own = over.Measured.of(of), of.measured[0].points
    assert its is not None and over.MOST < len(own) < min(len(its.own), over.STANDING)
    of.grips = ()
    assert over.Measured.of(of) is None


# ── what is said of them ─────────────────────────────────────────────────────────────────────


def told(within: bool) -> str:
    fly, (up, _, _) = Pilot(), ways(UP, 180.0)
    fly.ok("observe")
    one = edge((0.5, 0.0, 0.2), matrix(v.rotation_of(0.0, UP, 90.0)), up, within)
    its = named.Named(4, one.at, (0.0, UP, 90.0), one.at + 0.1 * up, one, 0.0, 0.03)
    sides = [SimpleNamespace(hidden=hidden) for hidden in (0.12, 0.0, 0.0, 0.0)]
    about = dict(middle=np.array([0.5, 0.1]), top=0.2, yaw=0.0, length=0.3, width=0.15, sides=sides)
    return "\n".join(named.words([its], (memory(fly).shown,), SimpleNamespace(**about)))


def test_a_grip_over_an_edge_is_called_so_and_taken_at_once() -> None:
    """Though an end of the thing is hidden: that is in what it leans on, and shows from nowhere."""
    said = told(within=True)
    assert said.startswith("Grip 4, good: 20 mm between the pads at (0.500, 0.000, 0.200), yaw 0, ")
    assert ", pitch 30, roll 90, over its edge.\n" in said
    assert "By that it is drawn up over what it leans on" in said
    assert said.endswith('`take` {"grip": 4}.')


def test_of_what_only_leans_on_a_wall_no_answer_says_that_it_is_drawn_up() -> None:
    said = told(within=False)
    assert "drawn up" not in said and said.endswith('over its edge: `take` {"grip": 4}.')


def test_what_leans_a_little_is_gripped_over_its_edge_however_wide_it_is() -> None:
    """Both ways it is too wide for a hand from above, and so low that it looks as if it lay. What
    lies so is brought up on its side first."""
    (up, _, normal), level = ways(15.0, 75.0), ways(0.0, 75.0)[0]
    foot, high = np.array([0.43, -0.1, 0.006]), 0.05
    middle = foot + 0.15 * up + 0.01 * normal
    leans = (tuple(middle), (0.3, 0.2, 0.02), 75.0, 15.0)
    wall = foot + (high - 0.006) / math.sin(math.radians(15.0)) * up
    box = box_open_above((wall - 0.12 * level)[:2], (0.24, 0.23, high), 75.0)
    fly = flies(*box, leans, eyes=(SHOULDER,))
    u, w = pixel(fly.arm.cameras["eye0"], middle + 0.03 * up + 0.01 * normal)
    said = fly.ok("measure", camera="eye0", u=u, v=w)
    assert "Its top is 15 degrees off level" in said and "over its edge" in said, said
    assert "between the fingers" not in said and "too wide" not in said
