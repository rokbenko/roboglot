"""The thin tools: each does one thing the pilot asked for, or refuses and says why.

THE CONTRACT (lane C builds this). `robolab_verbs()` returns them by name and `conditions()` the
named preconditions, as every adapter's do; `__init__.py` builds the manifest from both.

| Tool | What it does | Moves? |
|---|---|---|
| `observe` | pictures from every camera, the state line, simulated seconds left | no |
| `locate` | pixels of a named camera to points in the robot's frame, from its depth | no |
| `zoom` | sets a close-up window that the next `observe` adds as one more picture | no |
| `report_state` | the tool point, its orientation, the gripper's reading, seconds left | no |
| `move_tool` | one straight move of the fingertip point to a pose the pilot chose | yes |
| `move_tool_path` | up to six such waypoints, with open or close on arrival | yes |
| `gripper` | open or close, then the reading after it settles | yes |
| `wait` | lets the scene settle for a stated time | yes (time) |
| `stop` | the core verb: holds where it is | yes |
"""

from __future__ import annotations

from roboglot.transport.base import RobotState
from roboglot.verbs.core import CORE
from roboglot.verbs.registry import Precondition, Verb


def robolab_verbs() -> dict[str, Verb]:
    return {name: CORE[name] for name in ("observe", "report_state")}


def _episode_running(state: RobotState) -> str | None:
    from roboglot_robolab.transport import EPISODE_OVER

    return EPISODE_OVER if state.extras.get("over") else None


def conditions() -> dict[str, Precondition]:
    return {"episode_running": _episode_running}
