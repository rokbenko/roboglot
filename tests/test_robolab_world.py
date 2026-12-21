"""The small tabletop world behind `robolab:mock`: what it does like a simulator, held to numbers.

The hand in these tests is flown by scripts that read where things stand from the world itself. The
tools a pilot has may not do either, and nothing here is shown to one: a script is how a test makes
sure that a good grasp holds, a bad one does not, and the table stops a hand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from roboglot_robolab.farend import geometry
from roboglot_robolab.farend.play import STEP_S, World
from roboglot_robolab.farend.tabletop import TASKS, Body, Task, a_bar, a_cylinder, a_tray

OPEN, CLOSED = 0.0, 1.0


def facing_down(yaw: float = 0.0) -> np.ndarray:
    """The hand pointing down, its pads parting along y turned by `yaw`."""
    return geometry.multiply(geometry.turned((0.0, 0.0, 1.0), yaw), geometry.DOWN)


def fly(
    world: World,
    point: Sequence[float],
    *,
    yaw: float = 0.0,
    grip: float = OPEN,
    seconds: float = 1.0,
    settle: float = 0.8,
) -> None:
    """Take the pads' midpoint straight to `point`, and wait there."""
    ahead = geometry.pad_forward(world.closure)
    goal = geometry.base_for_point(np.asarray(point, dtype=float), facing_down(yaw), ahead)
    for pose in geometry.segment(world.tool, goal, max(1, round(seconds / STEP_S))):
        world.step([*pose, grip])
    for _ in range(round(settle / STEP_S)):
        world.step([*goal, grip])


def squeeze(world: World, grip: float, seconds: float = 0.8) -> None:
    """Close or open where the hand is."""
    hold = world.tool.copy()
    for _ in range(round(seconds / STEP_S)):
        world.step([*hold, grip])


def carry(world: World, name: str, to: Sequence[float], *, yaw: float = 0.0) -> None:
    """Grip a thing from above, and let it go with its middle over `to`, `to[2]` up."""
    at = world.things[name].at.copy()
    fly(world, [at[0], at[1], 0.20], yaw=yaw)
    fly(world, [at[0], at[1], at[2]], yaw=yaw)
    squeeze(world, CLOSED)
    fly(world, [at[0], at[1], 0.22], yaw=yaw, grip=CLOSED)
    fly(world, [to[0], to[1], 0.22], yaw=yaw, grip=CLOSED)
    fly(world, [to[0], to[1], to[2]], yaw=yaw, grip=CLOSED)
    squeeze(world, OPEN)


def on_the_table(*things: Body, done: object = None) -> World:
    """A world with these things where their own `at` and `turn` say, and nothing else."""
    task = Task(
        "of a test", "Nothing.", 60.0, tuple(lambda t=t: t for t in things), lambda _: False
    )
    places = [(t.at.copy(), t.turn.copy()) for t in things]
    world = World(task)
    for thing, (at, turn) in zip(things, places, strict=True):
        thing.put(at, turn)
    return world


def placed(body: Body, x: float, y: float, yaw: float = 0.0) -> Body:
    """The body standing on the table there."""
    c, s = math.cos(yaw), math.sin(yaw)
    body.put(np.array([x, y, 0.0]), np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
    body.put(np.array([x, y, -body.low]))
    return body


BLUE = (0.2, 0.3, 0.8)


def test_a_scripted_grasp_puts_the_thing_in_the_tray_and_the_world_says_so() -> None:
    world = World("one-in-the-tray", run=2)
    tray = world.things["tray"].at
    assert not world.success
    carry(world, "teal cylinder", [tray[0], tray[1], 0.05])
    assert world.success and world.over
    assert world.things["teal cylinder"].on == {"tray"}
    assert world.held == ()


def test_what_is_held_reads_as_its_width_and_moves_with_the_hand() -> None:
    world = on_the_table(placed(a_bar("bar", BLUE, (0.05, 0.04, 0.05)), 0.45, 0.0))
    fly(world, [0.45, 0.0, 0.03])
    squeeze(world, CLOSED)
    assert world.held == ("bar",)
    assert geometry.pad_gap(world.closure) == pytest.approx(0.04, abs=5e-4)
    fly(world, [0.50, 0.10, 0.20], grip=CLOSED)
    bar = world.things["bar"].at
    assert bar == pytest.approx([0.50, 0.10, 0.20], abs=0.012)


def test_a_grasp_far_out_of_line_closes_on_nothing_and_leaves_the_thing_on_the_table() -> None:
    world = on_the_table(placed(a_bar("bar", BLUE, (0.04, 0.04, 0.05)), 0.45, 0.0, math.pi / 5))
    fly(world, [0.45, 0.0, 0.03])
    squeeze(world, CLOSED)
    assert world.held == ()
    assert world.closure == pytest.approx(1.0)
    fly(world, [0.45, 0.0, 0.20], grip=CLOSED)
    assert world.things["bar"].low == pytest.approx(0.0, abs=1e-6)


def test_the_table_stops_the_fingers_and_the_reading_is_short() -> None:
    world = World("one-in-the-tray")
    tray = world.things["tray"].at
    away = [tray[0], -0.45 if tray[1] > 0 else 0.45]
    fly(world, [*away, 0.10])
    fly(world, [*away, -0.05])
    tip = world.tool[2] - geometry.pad_forward(0.0) - 0.020
    assert tip == pytest.approx(0.0, abs=5e-4)


def test_run_k_is_the_same_layout_every_time_and_another_one_than_the_next() -> None:
    for name in TASKS:
        first, again, other = (World(name, seed=3, run=r) for r in (4, 4, 5))
        for thing, same, moved in zip(
            first.things.values(), again.things.values(), other.things.values(), strict=True
        ):
            assert np.array_equal(thing.at, same.at) and np.array_equal(thing.turn, same.turn)
            assert not np.allclose(thing.at, moved.at)


def test_nothing_falls_through_what_it_is_let_go_over() -> None:
    tray = placed(a_tray("tray", BLUE, (0.24, 0.18, 0.036), wall=0.008, base=0.006), 0.5, 0.0)
    peg = placed(a_cylinder("peg", BLUE, 0.02, 0.05), 0.4, 0.25)
    world = on_the_table(tray, peg)
    carry(world, "peg", [0.5, 0.0, 0.12])
    assert peg.on == {"tray"}
    assert peg.low == pytest.approx(0.006, abs=1e-6)
