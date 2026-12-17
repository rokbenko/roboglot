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

HOLD_GAP = GRIPPER_SETTLE
"""How much further shut than the jaws read the goal they hold has to be, for jaws stopped on
something: more than a settled gripper wanders between two readings, so a gripper that has reached
its goal and wobbles about it is never one pressing on something."""


def holding(reading: Reading) -> bool:
    """Whether the jaws hold something at `reading`: the gripper has settled, its two latest
    readings at least `SETTLE_GAP_S` apart within `GRIPPER_SETTLE` of each other, it reads
    strictly between `HOLD_MIN` and `HOLD_MAX`, and the goal last sent to it is more than
    `HOLD_GAP` further shut than it reads. A reading with no gripper goal sent yet holds nothing:
    nothing has told the jaws to close."""
    sent = reading.sent.get("gripper")
    if sent is None or not reading.gripper:
        return False
    at, latest = reading.gripper[-1]
    earlier = [opening for t, opening in reading.gripper if at - t >= SETTLE_GAP_S]
    if not earlier or abs(latest - earlier[-1]) > GRIPPER_SETTLE:
        return False
    return HOLD_MIN < latest < HOLD_MAX and latest - float(sent) > HOLD_GAP


__all__ = ["HOLD_GAP", "holding"]
