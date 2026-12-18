"""The SO-101 follower of a dry run: the arm package's `FakeFollower` with CaaP's servo under it.

`FakeFollower` is the follower `lerobot:mock` drives: the surface Roboglot's real backend touches,
over an arm in memory in which a goal lands by the next read. This one changes only how a goal
lands (`_drive` and `_grip`). A goal goes into the joint's goal register, and the joint moves
toward it only as the world steps (`step`), by CaaP's servo (caap/backend_sim.py 298-308 at
733c0ba): a first-order lag of time constant `Servo.lag_s`, then a rate limit, `Servo.arm_deg_s`
for the arm's joints and `Servo.jaws_pct_s` for the jaws, on steps of `Servo.step_s`. So the
reading trails the goal as a servo's does, and the step cap, which `FakeFollower.send_action`
takes from the reading as LeRobot takes it on the arm, is counted from where the joint is and not
from where it was last told to go.

Where the world says the jaws have something between them, they stop on it (`jaw_stop`): at the
gripper's reading where the jaws stand that thing's width apart, which the world finds on the
chain's jaw gap. CaaP's simulator stopped its lagged gripper there in the same way (line 308).

It counts the sends the cap cut (`cut_sends`). Roboglot's loop counts none: on the arm a cut send
is how the cap slows a move, and a dry run at CaaP's speed has to show that none was cut.

Left as `FakeFollower` has them: the calibration the backend reads the travel off, torque per
motor, the bus, the connect and the disconnect.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from roboglot_caap.so101 import chain
from roboglot_caap.so101.kinematics import JointMap
from roboglot_lerobot.arms import ARMS, ROBOT_TYPE
from roboglot_lerobot.fake_follower import FakeFollower
from roboglot_lerobot.follower import GRIPPER, FollowerConfig
from roboglot_lerobot.mock import MOCK_TEMPERATURE_C
from roboglot_lerobot.verbs import JOINTS

LAG_S = 0.08
"""CaaP's servo lag (config/so101.yaml `sim.lag_tau_s`, backend_sim.py 85)."""
STEP_S = 0.02
"""CaaP's control tick, on which its simulator stepped the servo (`SimBackend.dt`, line 73)."""
ARM_DEG_S = 240.0
"""CaaP's servo speed limit for the arm (config/so101.yaml `sim.rate_limit_deg_s`, line 86)."""
JAWS_PCT_S = 1.6 * 450.0
"""CaaP's for the jaws: 1.6 times the planner's 450 percent a second (backend_sim.py 132-133)."""


@dataclass(frozen=True)
class Servo:
    """How a goal lands, CaaP's numbers by default: each `step_s`, a joint moves the share of
    the way to its goal that a first-order lag of `lag_s` moves it, and never faster than
    `arm_deg_s` (the arm) or `jaws_pct_s` (the gripper, in its 0 to 100)."""

    lag_s: float = LAG_S
    step_s: float = STEP_S
    arm_deg_s: float = ARM_DEG_S
    jaws_pct_s: float = JAWS_PCT_S

    def __post_init__(self) -> None:
        for name in ("lag_s", "step_s", "arm_deg_s", "jaws_pct_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"the servo's {name} must be a number above 0, not {value!r}")

    @property
    def share(self) -> float:
        """The share of the way to its goal a joint moves in one step, before the rate limit:
        CaaP's `1 - exp(-dt / tau)` (backend_sim.py 130)."""
        return 1.0 - math.exp(-self.step_s / max(self.lag_s, 1e-6))


def chain_stops(joint_map: JointMap | None = None) -> dict[str, tuple[float, float]]:
    """Where each joint stops, in degrees and the gripper's 0 to 100: the chain's ranges, which
    CaaP's simulator clamped every target into (backend_sim.py 304)."""
    ranges = chain.joint_ranges()
    to_real = (joint_map or JointMap(grip_lo_rad=ranges[5, 0], grip_hi_rad=ranges[5, 1])).to_real
    lo, hi = to_real(ranges[:, 0]), to_real(ranges[:, 1])
    return {joint: (float(lo[i]), float(hi[i])) for i, joint in enumerate(JOINTS)}


def travel_for(stops: Mapping[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """The travel a calibration gives a joint with these stops: the same either side of zero, as
    LeRobot's degrees formula makes every calibrated travel, and wide enough to hold both stops.
    Only the wrist's roll is wider than its stops, and only at its low end."""
    return {joint: (-max(-lo, hi), max(-lo, hi)) for joint, (lo, hi) in stops.items()}


class SimulatedFollower(FakeFollower):
    """`FakeFollower` whose goals land through `servo` as the world steps it.

    Built at `start`, which is where every joint reads and what its goal register holds until
    the first send. `stops` are where the servo stops each joint, the chain's ranges by default,
    and the calibration's travel is the narrowest one either side of zero that holds them.

    `goals` is each joint's goal register. `jaw_stop` is the gripper's reading the jaws stop at,
    set by the world while it says something is between them, and None otherwise. `cut_sends` is
    how many sends the step cap cut."""

    def __init__(
        self,
        config: FollowerConfig,
        *,
        start: Mapping[str, float],
        servo: Servo | None = None,
        stops: Mapping[str, tuple[float, float]] | None = None,
        motor_ids: Mapping[str, int] | None = None,
    ) -> None:
        self.stops = dict(stops if stops is not None else chain_stops())
        super().__init__(
            config,
            travel=travel_for(self.stops),
            pose=start,
            object_at=None,
            near_deg=0.0,
            grip_deg=0.0,
            temperature_c=MOCK_TEMPERATURE_C,
            motor_ids=motor_ids if motor_ids is not None else ARMS[ROBOT_TYPE].motor_ids,
        )
        self.servo = servo or Servo()
        self.goals: dict[str, float] = dict(self.positions)
        self.jaw_stop: float | None = None
        self.cut_sends = 0
        self._counted = 0
        """How many sends had been made when the last cut one was counted, so a send whose
        every joint the cap cut counts once."""
        self._share = self.servo.share
        self._most = {
            joint: (self.servo.jaws_pct_s if joint == GRIPPER else self.servo.arm_deg_s)
            * self.servo.step_s
            for joint in JOINTS
        }

    def place(self, pose: Mapping[str, float]) -> None:
        """Put the joints named at `pose` with their goals there too, as a person who sets the
        arm down where it is to hold still. For a test, and for nothing a program does."""
        for joint, angle in pose.items():
            self.positions[joint] = float(angle)
            self.goals[joint] = float(angle)

    def _drive(self, joint: str, goal: float) -> None:
        """One joint's goal into its register, stopped at the joint's stop as a servo's own
        limit stops it, and not when the joint is limp, stuck or has just slipped, as
        `FakeFollower` has it. The send is counted first if the cap cut this joint's goal."""
        self._count_cut(joint)
        if not self.torque[joint] or joint in self.stuck:
            return
        if joint in self._sagged:
            self._sagged.discard(joint)
            return
        lo, hi = self.stops[joint]
        goal = min(hi, max(lo, goal))
        if joint == GRIPPER:
            self._grip(goal)
            return
        self.goals[joint] = goal

    def _grip(self, goal: float) -> None:
        """The gripper's goal into its register. Where the jaws stop is the world's to say, as
        they close (`jaw_stop`), and not the goal's."""
        self.goals[GRIPPER] = goal

    def _count_cut(self, joint: str) -> None:
        """Count the send being made if the cap cut `joint`'s goal: LeRobot's own test, the goal
        asked more than the cap from the reading (`follower.ensure_safe_goal_position`)."""
        sent = len(self.actions)
        if self._counted == sent:
            return
        cap = self.config.max_relative_target
        if cap is None:
            return
        limit = cap[joint] if isinstance(cap, dict) else cap
        asked = self.actions[-1][joint] - self.positions[joint]
        if asked > limit or asked < -limit:
            self.cut_sends += 1
            self._counted = sent

    def step(self) -> dict[str, float]:
        """One step of the servo: every joint with torque on and not stuck moves `Servo.share`
        of the way to its goal, at most its rate limit, and the gripper no further shut than
        `jaw_stop`. Returns the goals it moved toward, which CaaP's grasp rule reads."""
        for joint in JOINTS:
            if not self.torque[joint] or joint in self.stuck:
                continue
            at = self.positions[joint]
            most = self._most[joint]
            at += min(most, max(-most, (self.goals[joint] - at) * self._share))
            if joint == GRIPPER and self.jaw_stop is not None:
                at = max(at, self.jaw_stop)
            self.positions[joint] = at
        return dict(self.goals)

    def reading(self) -> np.ndarray:
        """Every joint as it reads now, in `JOINTS` order: degrees, and the gripper's 0 to 100."""
        return np.array([self.positions[joint] for joint in JOINTS], dtype=np.float64)


def follower_config(max_step_deg: float, robot_id: str = "arm-01") -> FollowerConfig:
    """The config the real backend would build this follower with (`LeRobotReal._config_kwargs`):
    no port, torque kept on a disconnect, no cameras, and the cap a float."""
    return FollowerConfig(
        disable_torque_on_disconnect=False,
        max_relative_target=float(max_step_deg),
        port="",
        id=robot_id,
        use_degrees=ARMS[ROBOT_TYPE].use_degrees,
        cameras={},
    )


__all__ = [
    "ARM_DEG_S",
    "JAWS_PCT_S",
    "LAG_S",
    "STEP_S",
    "Servo",
    "SimulatedFollower",
    "chain_stops",
    "follower_config",
    "travel_for",
]
