"""What an arm with no camera senses, from its cell: the `Senses` its program's skills are given,
on the arm and in the check before it (`roboglot_caap.check`).

No camera finds the cube yet, so a detection is the cell's detection spot, as CaaP's real backend
answered with its taught fixed spot (caap/backend_real.py 857-866 and 920-942 at 733c0ba): only
with every arm joint within `LOOK_TOLERANCE_DEG` of the cell's LOOK pose, and then the spot's x
and y, its yaw where the cell gives one and 0 where it does not, at a confidence of 0.5, wherever
the cube is. A refinement is that detection again, since a camera that rides on the arm sees
little from above the cube. Whether the jaws hold something is the arm's own rule on the
gripper's readings (`roboglot_caap.so101.holding`), imported with this module, so that a server
has it loaded from its start and loads none of what a program plays with later. Whether the cube
is in the bowl is no camera's answer either: the skills built on a cell's inputs answer
`cube_in_bowl()` from the grip history and ask nothing here (`roboglot_caap.cell.skills_inputs`),
so a call here is a fault.
"""

from __future__ import annotations

import threading

from roboglot_caap.cell.read import ARM, Cell, Spot
from roboglot_caap.so101.holding import holding
from roboglot_caap.so101.senses import Reading
from roboglot_caap.so101.types import Detection

LOOK_TOLERANCE_DEG = 6.0
"""How far each arm joint may read from the LOOK pose for a detection: CaaP's
(caap/backend_real.py 67)."""

CONF = 0.5
"""The confidence a detection from a spot says of itself: CaaP's for its fixed spot (line 866)."""


class CellSenses:
    """The `Senses` of the arm whose cell is `cell` (the module's docstring): its detection spot
    and LOOK pose, and the arm's rule for a grasp. One for every episode of a runner, which calls
    it one call at a time."""

    def __init__(self, cell: Cell) -> None:
        self.spot: Spot = cell.detection
        self.look: dict[str, float] = {joint: float(cell.poses["look"][joint]) for joint in ARM}
        self._last: Detection | None = None
        self._lock = threading.Lock()

    def detect_cube(self, reading: Reading) -> Detection | None:
        """The detection spot, with the arm at the LOOK pose, else None. Only a detection at the
        LOOK pose is kept for `refine_cube`, as CaaP's backend kept only that one."""
        at_look = all(
            abs(float(reading.joints[joint]) - pose) <= LOOK_TOLERANCE_DEG
            for joint, pose in self.look.items()
        )
        if not at_look:
            return None
        spot = self.spot
        found = Detection(x=spot.x, y=spot.y, yaw_deg=spot.yaw_deg or 0.0, conf=CONF)
        with self._lock:
            self._last = found
        return found

    def refine_cube(self, hover_z: float, reading: Reading) -> Detection | None:
        """The last detection at the LOOK pose again (CaaP's `refine_cube`, line 962), None before
        the first."""
        with self._lock:
            return self._last

    def cube_in_bowl(self, reading: Reading) -> bool:
        """Never asked on a cell: the skills answer from the grip history."""
        raise RuntimeError(
            "no camera checks the bowl on this arm: cube_in_bowl() answers from the grip history "
            "(scene.bowl_check: grip), and asks the senses nothing"
        )

    def is_holding(self, reading: Reading) -> bool:
        """The arm's own rule for a grasp (`roboglot_caap.so101.holding.holding`)."""
        return holding(reading)


__all__ = ["CONF", "LOOK_TOLERANCE_DEG", "CellSenses"]
