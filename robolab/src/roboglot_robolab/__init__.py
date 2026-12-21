"""The robolab adapter: the simulated DROID Franka of NVIDIA's RoboLab-120, as a Roboglot robot.

Not one of the robots in Roboglot's catalogue and in no extra but its own: a benchmark's arm, which
exists only while RoboLab's process runs it. Roboglot starts no simulator. RoboLab runs in its own
Python with this package's far end beside it (`farend/`, `bridge/robolab/`), and this adapter
speaks to that over loopback.

Two backends. `sim` is RoboLab. `mock` is the same transport and the same far end over a small
tabletop world, for the suite and for a rehearsal with no GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from roboglot.adapters.base import AdapterError
from roboglot.adapters.manifest import (
    Datasheet,
    Frame,
    RobotManifest,
    SafetyAuthority,
    verb_spec,
)
from roboglot.verbs.core import CORE
from roboglot.verbs.registry import Precondition, Verb
from roboglot_robolab.verbs import conditions as _conditions
from roboglot_robolab.verbs import robolab_verbs

__version__ = "0.37.0"
"""Kept in step with Roboglot's own version by scripts/set_version.py. It lives here rather
than being read from the core, because this file is all an adapter's sdist contains."""

BACKENDS = ("mock", "sim")
DEFAULT_ID = "droid-01"
STATUS = "a benchmark's simulated arm: mock rehearsed, sim not run yet"
SUMMARY = "the simulated DROID Franka of NVIDIA's RoboLab-120"
EXTRA = "roboglot[robolab]"


def describe(backend: str, robot_id: str | None = None) -> RobotManifest:
    """Lane A completes this."""
    own = robolab_verbs()
    return RobotManifest(
        id=robot_id or DEFAULT_ID,
        vendor="Franka Robotics",
        model="DROID Franka (RoboLab)",
        embodiment="arm",
        mobility="none",
        intents=["pose", "gripper"],
        sensors=["camera", "joint_state"],
        verbs=[
            verb_spec(own["observe"], core=True),
            verb_spec(own["report_state"], core=True),
            verb_spec(CORE["stop"], core=True),
        ],
        safety_authority=SafetyAuthority(native="none", deadman=False, heartbeat_hz=2.0),
        frame=Frame(reference="base"),
        backend=backend,
        blurb="a simulated Franka arm with a two-finger gripper at a table",
        datasheet=Datasheet(manipulator="gripper", arms=1, tethered=True),
    )


def implementations() -> dict[str, Verb]:
    return robolab_verbs()


def conditions() -> dict[str, Precondition]:
    return _conditions()


def make(
    backend: str,
    *,
    robot_id: str | None = None,
    address: str | None = None,
    camera_url: str | Sequence[str] | None = None,
    token: str | None = None,
    rest_pose: dict[str, float] | None = None,
) -> Any:
    """Lane A completes this."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown robolab backend {backend!r}; choose one of {BACKENDS}")
    raise AdapterError("robolab is being built: lane A")
