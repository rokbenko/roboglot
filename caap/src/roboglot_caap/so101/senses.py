"""What a program's skills learn about the world beyond the arm's own joints, and the reading they
learn it from.

The skills read the joints themselves, off the policy loop's observations. Where the cube is,
whether it is in the bowl and whether the jaws hold it come from a `Senses`, which the program's
runner is given (`roboglot_caap.runner.program.ProgramRunner`): the dry run answers from its
world's own truth, and holds by CaaP's simulator's rule. Nothing answers from a camera yet.

The contract, which the runner keeps and a `Senses` may rely on:

- **One call per skill call, in CaaP's order.** `look()` calls `detect_cube` once, `refine_cube()`
  calls `refine_cube` once, `cube_in_bowl()` calls `cube_in_bowl` once and `is_holding()` calls
  `is_holding` once, where CaaP's skills called the backend's method of the same name, and nothing
  else calls them. So a world that draws noise for a detection draws it in the order CaaP's
  simulator did, for the same program.
- **On the program's thread, with the arm waiting.** Every call is made on the runner's program
  thread while the policy loop waits for the program's next answer. On a lockstep clock that costs
  the arm no time; on the arm's it holds the arm still for as long as the call takes, so a call
  returns in well under a tick. One call at a time, never two at once, across every episode of
  the runner, and none once the program's episode has ended, so a program the runner has stopped
  asks nothing of a world the next episode is using.
- **A still arm for a frame.** `detect_cube`, `refine_cube` and `cube_in_bowl` are handed a reading
  taken after the arm's readings stood still for more than `STILL_S`, with nothing sent meanwhile,
  so a frame from it is one of an arm at rest. `is_holding` is handed a reading taken once the
  readings have stood still, with nothing sent, for `roboglot_lerobot.real.SETTLE_GAP_S`, a tick
  at 10 Hz, or once `JAWS_SETTLE_S` (`roboglot_caap.so101.skills`) has gone by waiting for that,
  so nothing was sent to the jaws between it and the reading before it.
- **A reading is the arm's, at one tick** (`Reading`). Its `sent` is the goals the loop sent at
  the latest tick that sent any, after the travel clip and the step cap, which is what the servos
  hold, and never what the program asked for.

A `Senses` raises only for a fault of its own: whatever it raises reaches the program as the
skill's error, as CaaP's backend's did.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from roboglot_caap.so101.types import Detection

STILL_DEG = 0.5
"""How far a joint may move and still count as standing still, in degrees (the gripper in its 0 to
100). The policy loop's stall bound (`roboglot_lerobot.verbs.STALL_DEG`), which a test holds it
to: the skills send no move smaller than this, because the loop counts a second of goals that move
the arm less than this as a stall, and a reading that moved less than it is an arm at rest."""
STILL_S = 0.5
"""How long the readings have to have stood still, with nothing sent, before a detection reads a
frame: an arm still swinging from its last move blurs it, and a servo still settling moves the
camera that rides on it."""


@dataclass(frozen=True)
class Reading:
    """The arm at one tick of the policy loop, as the runner hands it to the skills and to a
    `Senses`.

    `tick` is the loop's tick it was read at, counted from the segment's first, and `t` the same
    in seconds of the arm's time (`tick` over the program's rate). `joints` is every joint read
    then, in degrees, the gripper 0 (closed) to 100 (open), by the names of
    `roboglot_caap.so101.types.JOINTS`. `sent` is what the loop sent at the latest tick that sent
    anything, after the travel clip and the step cap, by the same names: the goals the servos hold.
    It is empty before the segment's first send, and names only the joints that send named.
    `frames` is each camera's newest frame, under the camera's name, taken with this reading, and
    empty for an arm with no camera. `still_s` is how long the readings up to this one have stood
    still: every joint within `STILL_DEG` of where it read when the stillness began, with nothing
    sent since. `gripper` is the gripper's recent readings as `(t, opening)`, oldest first, this
    one last, for a rule that asks whether the jaws have settled."""

    tick: int
    t: float
    joints: Mapping[str, float]
    sent: Mapping[str, float] = field(default_factory=dict)
    frames: Mapping[str, Any] = field(default_factory=dict)
    still_s: float = 0.0
    gripper: tuple[tuple[float, float], ...] = ()


@runtime_checkable
class Senses(Protocol):
    """What the skills learn about the world, beyond the joints, from a `Reading` (the module's
    contract says when each is called, and with which reading)."""

    def detect_cube(self, reading: Reading) -> Detection | None:
        """The cube in the base frame as the arm sees it from `reading`, or None when it sees no
        cube. `look()` calls it with the arm at the LOOK pose."""
        ...

    def refine_cube(self, hover_z: float, reading: Reading) -> Detection | None:
        """The cube as the arm sees it hovering `hover_z` metres above the last detection, or
        None. CaaP's simulator answered with its last detection from the LOOK pose, since a
        camera on the arm cannot see the cube under the jaws."""
        ...

    def cube_in_bowl(self, reading: Reading) -> bool:
        """Whether the cube is inside the bowl. `cube_in_bowl()` calls it with the arm at the
        bowl's check pose."""
        ...

    def is_holding(self, reading: Reading) -> bool:
        """Whether the jaws hold the cube. On the arm this is the rule in
        `roboglot_caap.so101.holding`, from the gripper's readings and `sent`."""
        ...


__all__ = ["STILL_DEG", "STILL_S", "Reading", "Senses"]
