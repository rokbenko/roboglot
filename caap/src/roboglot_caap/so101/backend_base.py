"""The one interface between a program's skills and the arm (`RobotBackend`).

In CaaP a backend sent one goal a control tick and blocked until the tick had passed. Under
Roboglot the policy loop owns the arm and its pace, and asks the program for a chunk of goals at a
time (`roboglot_caap.runner.program.ProgramRunner`), so a backend now gathers goals rather than
sending them: `set_joints` adds one tick's goal to the chunk being built and returns at once, and
only a read with goals gathered sends them, as one chunk, and waits for the reading that follows
it. `hold` is ticks with nothing sent at all, which the loop counts as a wait rather than as goals.
`now` counts the ticks, the gathered ones included, and never sends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from roboglot_caap.so101.senses import Reading
from roboglot_caap.so101.types import Arm, Detection


@runtime_checkable
class RobotBackend(Protocol):
    """What `roboglot_caap.so101.skills.Skills` drives: the runner's barrier
    (`roboglot_caap.runner.barrier.Barrier`), and a test's fake.

    All joint values are degrees (gripper 0 closed .. 100 open) in the order of
    roboglot_caap.so101.types.JOINTS. Used from one thread only, the program's."""

    name: str
    rate_hz: float
    """The program's rate: how many goals a second the chunks carry, one a tick."""

    def get_joints(self) -> Arm:
        """The arm's latest reading of every joint, after the goals gathered so far went out."""
        ...

    def reading(self) -> Reading:
        """The same reading whole: its tick, the goals sent, the frames and how long the arm has
        stood still (`Reading`)."""
        ...

    def set_joints(self, target: Mapping[str, float]) -> None:
        """Gather one tick's goal into the chunk being built. Sends nothing, and waits for
        nothing but the loop's first request of the episode."""
        ...

    def hold(self, seconds: float) -> None:
        """Send whatever was gathered, then nothing for `seconds` after its last goal, at least a
        tick: the arm holds the goals it last had."""
        ...

    def now(self) -> float:
        """The arm's time in seconds: the latest reading's tick and the ticks gathered since,
        over the rate."""
        ...

    def detect_cube(self) -> Detection | None:
        """The cube in the base frame, seen with the arm at rest at the LOOK pose."""
        ...

    def refine_cube(self, hover_z: float) -> Detection | None:
        """The cube seen from a hover `hover_z` metres above the last detection."""
        ...

    def cube_in_bowl(self) -> bool: ...

    def is_holding(self) -> bool:
        """Whether the jaws hold something, judged once they have been left alone a moment."""
        ...

    def status(self) -> dict[str, Any]:
        """{"ok": bool, "errors": [str]}. Never a key that says the step cap cut a goal: the
        loop's cap is no fault, and a program that stopped on it would stop on every fast move."""
        ...

    def close(self) -> None: ...
