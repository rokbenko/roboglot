"""The arm's own rule for whether the jaws hold something, for the `Senses` the arm will have.

No camera says whether the cube is between the jaws, so the arm infers it, as Roboglot's backend
does (`LeRobotReal._holding`): the gripper has stopped moving, it stopped strictly inside the band
a held thing leaves it in (`HOLD_MIN` to `HOLD_MAX`), and it was told to go tighter than it got.
The backend asks the last of those of the goal a verb asked for, which is where it differs: the
step cap cuts every send of a close to a few degrees, and a gripper the cap is still holding back
reads where the cap let it get to, mid way, with the asked goal shut. Where it moves less than
`GRIPPER_SETTLE` a tick, as it does under a small cap at a fast rate, that is a settled gripper
told to close, and the backend's rule takes it for a grasp.

This rule asks the goal the loop sent instead (`Reading.sent`), after the cap: where the servo is
told to be. A gripper free to close follows its sends and reads at the last one, so only jaws
stopped on something read open of it, by the cap where the cap cut the send and by all that was
left of the close where it did not. The asked goal is never read.
"""

from __future__ import annotations

from roboglot_caap.so101.senses import Reading
from roboglot_lerobot.real import GRIPPER_SETTLE, HOLD_MAX, HOLD_MIN, SETTLE_GAP_S

HOLD_GAP = GRIPPER_SETTLE / 2
"""How much further shut than the jaws read the goal they were sent has to be, for jaws stopped on
something. Such jaws read open of their goal by the step the cap let the last send take and by no
more, since each send is cut to within that step of the reading: `speed_cap(step, rate)`, the
whole step at 10 Hz, and a degree at 50 Hz under the default step of five. So the gap has to be
less than any such step a grasp is to be seen under, and more than a gripper at its goal wanders
about it: half of `GRIPPER_SETTLE`. Under a cap whose step is smaller than this the jaws squeeze
by less, and no grasp is seen."""


def holding(reading: Reading) -> bool:
    """Whether the jaws hold something at `reading`: the gripper has settled, its two latest
    readings at least `SETTLE_GAP_S` apart within `GRIPPER_SETTLE` of each other, it reads
    strictly between `HOLD_MIN` and `HOLD_MAX`, and the goal last sent to it is more than
    `HOLD_GAP` further shut than it reads. A reading with no gripper goal sent yet holds nothing:
    nothing has told the jaws to close. The program runner's backend asks it of a reading taken
    once the readings have stood still, with nothing sent, for `SETTLE_GAP_S`, or once it has
    waited `JAWS_SETTLE_S` for that (`roboglot_caap.runner.barrier.Barrier.is_holding`), so the
    jaws were sent nothing between the two readings it compares, and a gripper still on its way
    to its last goal has had that long to get there."""
    sent = reading.sent.get("gripper")
    if sent is None or not reading.gripper:
        return False
    at, latest = reading.gripper[-1]
    earlier = [opening for t, opening in reading.gripper if at - t >= SETTLE_GAP_S]
    if not earlier or abs(latest - earlier[-1]) > GRIPPER_SETTLE:
        return False
    return HOLD_MIN < latest < HOLD_MAX and latest - float(sent) > HOLD_GAP


__all__ = ["HOLD_GAP", "holding"]
