"""The only API an LLM-written policy may call.

THE DOCSTRINGS IN THIS FILE ARE THE PROMPT: they are extracted by `skills_docs()` and shown to the
coder and to the live agent. Keep them short, precise and in the units below. Signatures are frozen;
S2 fills in the bodies (Skills runs inside the parent process; the sandbox proxies calls to it).

Units: metres, degrees, seconds. Base frame: x forward, y left, z up. The gripper is 0 (closed) to
100 (open). A policy file holds a PARAMS dict (numbers only) and `def run(s) -> str` that returns
"done" or "failed: <reason>".

This module is imported by every sandbox child process, so it stays light: no numpy, mujoco or yaml
at import time. The class is backend-agnostic: it only uses the RobotBackend methods, the config,
the poses and a kinematics object (roboglot_caap.so101.kinematics or anything with the same
functions).

Under Roboglot the skills run on its policy loop, which asks for a chunk of goals at a time at the
program's rate, and the timing CaaP's skills kept at a 50 Hz tick changes where the loop needs it
to, and nowhere else:

- every plan is still made and refused on CaaP's 20 ms grid (`PLAN_DT`), and what goes out is the
  plan sampled at the program's rate, ending on its last row;
- a timed move's goals are made at the program's rate, on the same minimum-jerk profile;
- a hold sends nothing, where CaaP sent the last goal again each tick, and a move that would move
  no joint `STILL_DEG` sends nothing either, since the loop counts a second of goals that do not
  move the arm as a stall;
- a move whose goals creep, a slow one or the slow ends of any, holds the ticks of the goals that
  would make such a second instead of sending them (`Skills._paced`), and keeps its time;
- a gripper move goes out a round at a time, and stops at the first round that finds the jaws
  stopped against something, its target sent in place of the rest (`Skills._in_rounds`), so a
  slow close ends at the cube and not on a stall;
- a move ends by sending its target again while the loop's step cap cut its last goal short and
  the arm went where it was sent, and a gripper move waits for the jaws to stop
  (`Skills._finish`), where CaaP stopped a plan on the first goal its safety layer clamped;
- detection, the bowl's check and holding come from the backend, which reads them off a reading
  taken with the arm at rest (`roboglot_caap.so101.senses`); on an arm whose configuration says
  `scene.bowl_check: grip`, the bowl's check comes from the grip history instead, as CaaP's real
  backend's did with no camera on the bowl (caap/backend_real.py 967-1051 at 733c0ba).

The planner, the configuration and the poses are the arm's, and the skills fill in nothing a
caller leaves out: a key of the configuration they read, or a pose they move to, that is not
there is a ValueError naming it, never one of CaaP's values. `cube_task()` names CaaP's own, for
its cube task, and an arm's cell names its own (`roboglot_caap.cell.skills_inputs`)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from roboglot_caap.so101.senses import STILL_DEG
from roboglot_caap.so101.types import JOINTS, Detection, PlanResult, SafetyStop

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

WaypointT = tuple[float, float, float, float, float, int]
"""(x, y, z, yaw_deg, t_arrive_s, grip): t_arrive_s is cumulative from now; grip 0=open 1=closed."""

SKILL_NAMES: tuple[str, ...] = (
    "look",
    "detect_cube",
    "refine_cube",
    "bowl_pose",
    "spot",
    "tcp",
    "gripper",
    "plan",
    "execute",
    "move_to",
    "open_gripper",
    "close_gripper",
    "is_holding",
    "go_home",
    "cube_in_bowl",
    "status",
    "recover",
    "log",
    "mark",
)
"""Whitelist of methods the sandbox will forward from a policy to a Skills instance."""

# CaaP's own cube task's poses, which cube_task() names: degrees in JOINTS order, gripper 0-100,
# found by a pose search in CaaP's repository on Menagerie's description of the arm. No arm's
# skills read them unless named: an arm's poses are its cell's.
#   home   arm raised and folded, gripper open, camera sees little (the safe start and end pose)
#   look   camera 24 cm above the table, looking down at the spawn box (x 0.15-0.25, y 0.02-0.10)
#   bowl   tip 10 cm above the bowl centre (0.22, -0.08), approach axis 20 deg off vertical
#   check  camera 24 cm above the bowl, looking into it
DEFAULT_POSES: dict[str, list[float]] = {
    "home": [0.0, -60.0, 25.0, 85.0, -75.0, 100.0],
    "look": [-19.3, -61.3, 21.8, 87.0, -88.8, 100.0],
    "bowl": [25.6, -22.3, 18.1, 74.2, 119.8, 100.0],
    "check": [14.2, -59.3, 20.5, 87.0, -60.0, 100.0],
}

LOOK_SETTLE_S = 0.4  # image settle time after arriving at the LOOK pose
JAWS_SETTLE_S = 1.5  # the longest extra wait for real jaws to stand still after a gripper command
HOVER_SETTLE_S = 0.25
PLAN_DT = 0.02
"""CaaP's control tick, the grid every plan is made and checked on, whatever rate its goals go out
at: so a plan is refused, too_fast included, exactly where CaaP's was."""
ROUND_S = 0.2
"""How long one round of a move's target sent again lasts (`Skills._finish`), and one round of a
gripper move's goals (`Skills._in_rounds`), two goals at the least: short enough that a round sent
to an arm stopped against something stays well inside the second of still goals the policy loop
calls a stall."""
SENT_EPS = 1e-6
"""How far a goal the loop sent may be from the one asked for and still be it: the float
arithmetic of the step cap's sum, and never a cut."""
STALL_S = 1.0
"""The policy loop's `STALL_S` (`roboglot_lerobot.policy.loop`), which a test holds this to, and
which this module does not import, since every sandbox child imports it and it stays light: a
second of ticks that sent goals with no joint reading `STILL_DEG` from where it was ends a
`manipulate` segment as a stall."""
PACE_HOLD_S = 2.0
"""The longest a move holds the arm between two of its goals while it creeps (`Skills._paced`),
well inside the policy loop's patience for a chunk."""
FULL_TURN_DEG = 360.0
"""The yaw period that is none: a full turn of the jaws is the same pose, so the planner may end a
yaw a turn away from the one given, where that needs less wrist roll inside the limits, and never
at any other yaw. An arm's configuration gives it for a grasp where the side the jaws close from
matters, or the side the camera looks from."""
DEFAULT_YAW_PERIOD_DEG = 180.0
"""The yaw period where an arm's configuration leaves `control.yaw_period_deg` out: jaws turned
half a turn close on the same two faces, so a half turn is right for any object's faces. It also
keeps the wrist's turn to about a quarter turn at the most, wherever its travel allows; with none,
a program could ask for a half turn on its first move out of home. A quarter turn still takes
1.875 x 90 / the arm's top speed at the least, about 3.4 s at 50 degrees a second, so a shorter
move is refused too_fast, as it should be."""
YAW_PERIODS = (90.0, 180.0, FULL_TURN_DEG)
"""The yaw periods an arm's configuration may give (`control.yaw_period_deg`): 90 for an object
square or round seen from above, as CaaP's cube task gives for its cube; 180, the default, for any
other; and a full turn for none (`FULL_TURN_DEG`)."""
BOWL_CHECKS = ("senses", "grip")
"""How `cube_in_bowl()` answers (`scene.bowl_check`): "senses" moves to the CHECK pose and asks
the backend, CaaP's simulator's way and the default; "grip" moves nothing and answers from the
grip history, the way of an arm with no camera on the bowl."""
BOWL_HALF_LEAST_M = 0.02
"""The least half width of the square about the bowl's centre that a release has to be inside to
count as over the bowl: CaaP's floor under half the width inside the walls less half a cube
(backend_real.py 1049-1050)."""


class EpisodeTimeout(RuntimeError):
    """The episode used up its time budget (robot time since the first motion)."""


# ----------------------------------------------------------------------------------- config
def config_folder(config_dir: str | Path | None = None) -> Traversable:
    """The folder the YAML is read from: the one a caller names, or else this package's own config/,
    read through importlib.resources so it is found wherever the package is installed."""
    if config_dir:
        return Path(config_dir)
    from importlib.resources import files

    return files("roboglot_caap.so101") / "config"


def load_config(config_dir: str | Path | None = None) -> dict[str, Any]:
    """config/so101.yaml and config/task_pick_place.yaml merged into one dict (their keys are
    disjoint), from config_folder(config_dir). A fresh dict each call."""
    import yaml

    base = config_folder(config_dir)
    merged: dict[str, Any] = {}
    for name in ("so101.yaml", "task_pick_place.yaml"):
        path = base / name
        if path.is_file():
            merged.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return merged


def load_poses(config_dir: str | Path | None = None) -> dict[str, Any]:
    """config/poses.yaml as {name: [6 numbers] | None}, from config_folder(config_dir). The
    package's own folder holds none, so nothing is taught there and every pose is a code
    default."""
    import yaml

    path = config_folder(config_dir) / "poses.yaml"
    if not path.is_file():
        return {}
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def cube_task() -> dict[str, Any]:
    """CaaP's own cube task's arm values, by name: the package's configuration (`load_config`),
    its poses (`DEFAULT_POSES`, with any the package's folder has taught in their place:
    `load_poses`, which finds none), and the process-wide planner built from that configuration
    (`roboglot_caap.so101.kinematics.default`), as the `kinematics`, `config` and `poses` that
    `Skills` and the program runner take. For CaaP's seed program, its dry run and the tests: an
    arm's values are its own, and nothing reads these for a caller that leaves its own out."""
    from roboglot_caap.so101 import kinematics

    taught = {name: pose for name, pose in load_poses().items() if pose is not None}
    poses = {name: list(pose) for name, pose in DEFAULT_POSES.items()} | taught
    return {"kinematics": kinematics.default(), "config": load_config(), "poses": poses}


def _sigma(u: float) -> float:
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _fmt(values: Sequence[float]) -> str:
    return "(" + ", ".join(f"{v:.3f}" for v in values) + ")"


# ---- reading the arm's configuration: every key as given, and one left out is a ValueError ----
def _section(within: Mapping[str, Any], key: str, parent: str = "") -> Mapping[str, Any]:
    name = f"{parent}.{key}" if parent else key
    value = within.get(key)
    if value is None:
        raise ValueError(f"the arm's configuration has no {name}")
    if not isinstance(value, Mapping):
        raise ValueError(f"the arm's configuration has {name} {value!r}, where keys belong")
    return value


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"the arm's configuration has {name} {value!r}, where a number belongs")
    return float(value)


def _number(within: Mapping[str, Any], key: str, parent: str) -> float:
    if within.get(key) is None:
        raise ValueError(f"the arm's configuration has no {parent}.{key}")
    return _real(within[key], f"{parent}.{key}")


def _pair(value: Any, name: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        raise ValueError(f"the arm's configuration has {name} {value!r}, where two numbers belong")
    if len(value) != 2:
        raise ValueError(f"the arm's configuration has {name} {value!r}, where two numbers belong")
    return _real(value[0], name), _real(value[1], name)


def _span(within: Mapping[str, Any], key: str, parent: str) -> tuple[float, float]:
    if within.get(key) is None:
        raise ValueError(f"the arm's configuration has no {parent}.{key}")
    lo, hi = _pair(within[key], f"{parent}.{key}")
    if lo > hi:
        raise ValueError(f"the arm's configuration has {parent}.{key} from {lo:g} down to {hi:g}")
    return lo, hi


def _yaw_period(control: Mapping[str, Any]) -> float:
    """`control.yaw_period_deg`, `DEFAULT_YAW_PERIOD_DEG` where it is left out. Null is refused,
    not taken for the default: it once meant none, which is a full turn now."""
    if "yaw_period_deg" not in control:
        return DEFAULT_YAW_PERIOD_DEG
    value = control["yaw_period_deg"]
    period = None if value is None else _real(value, "control.yaw_period_deg")
    if period is None or period not in YAW_PERIODS:
        *most, last = (f"{p:g}" for p in YAW_PERIODS)
        raise ValueError(
            f"the arm's configuration has control.yaw_period_deg {value!r}, where "
            f"{', '.join(most)} or {last} belongs: {FULL_TURN_DEG:g} for the yaw a program gives, "
            f"and {DEFAULT_YAW_PERIOD_DEG:g} where it is left out"
        )
    return period


def _spots(value: Any) -> dict[str, tuple[float, float, float]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"the arm's configuration has scene.spots {value!r}, where names belong")
    spots: dict[str, tuple[float, float, float]] = {}
    for name, place in value.items():
        at = f"scene.spots.{name}"
        if isinstance(place, (str, bytes, Mapping)) or not isinstance(place, Sequence):
            raise ValueError(f"the arm's configuration has {at} {place!r}, where [x, y, z] belongs")
        if len(place) != 3:
            raise ValueError(f"the arm's configuration has {at} {place!r}, where [x, y, z] belongs")
        spots[str(name)] = (_real(place[0], at), _real(place[1], at), _real(place[2], at))
    return spots


class Skills:
    """Robot skills. All motions are validated and rate-limited; a refused motion never moves the
    arm."""

    def __init__(
        self,
        backend: Any,
        kinematics: Any,
        config: Mapping[str, Any],
        poses: Mapping[str, Any],
        *,
        safety: Any = None,
        speed_scale: float | None = None,
        episode_timeout_s: float | None = None,
    ) -> None:
        """backend: a RobotBackend, whose rate_hz is the rate the goals go out at. kinematics:
        a planner, roboglot_caap.so101.kinematics.Kinematics or an object with the same
        plan_waypoints/fk functions and gripper_vmax_pct_s, the jaws' top speed, which every
        move of the jaws keeps to. config: so101.yaml + task yaml merged, as load_config() reads
        them. poses: by name, six joints each (a list in JOINTS order or a mapping by joint), or
        five with the gripper as it was last opened. The three are the arm's: cube_task() names
        CaaP's own. Every key below is read as given, and one left out is a ValueError naming it:

        - control: vmax_deg_s, speed_scale (unless `speed_scale` is given), plan_margin_deg, and
          yaw_period_deg (`YAW_PERIODS`), a half turn where it is left out
          (`DEFAULT_YAW_PERIOD_DEG`);
        - limits: each joint's [low, high]; workspace: x, y and z, each [low, high];
        - scene: bowl_xy, null for a table with no bowl; spots, {name: [x, y, z]}, which may be
          left out for none; bowl_check (`BOWL_CHECKS`), "senses" if left out;
        - objects, for a bowl_check of "grip" on a table with a bowl: cube.size_m and
          bowl.inner_xy_m.

        safety: optional object with check(target_joints_dict); it may raise SafetyStop. One
        instance per episode: telemetry() accumulates."""
        self.backend = backend
        self.kin = kinematics
        self.cfg: Mapping[str, Any] = config
        self._poses_raw: Mapping[str, Any] = poses
        self.safety = safety
        control = _section(config, "control")
        self.vmax = _number(control, "vmax_deg_s", "control")
        self.speed_scale = (
            float(speed_scale)
            if speed_scale is not None
            else _number(control, "speed_scale", "control")
        )
        margin = _number(control, "plan_margin_deg", "control")
        self.yaw_period_deg = _yaw_period(control)
        limits = _section(config, "limits")
        self.limits: dict[str, list[float]] = {}
        for name in JOINTS:
            lo, hi = _span(limits, name, "limits")
            m = 0.0 if name == "gripper" else margin
            self.limits[name] = [lo + m, hi - m]
        workspace = _section(config, "workspace")
        self.workspace = {axis: list(_span(workspace, axis, "workspace")) for axis in "xyz"}
        scene = _section(config, "scene")
        if "bowl_xy" not in scene:
            raise ValueError("the arm's configuration has no scene.bowl_xy, which is null for none")
        bowl = scene["bowl_xy"]
        self._bowl_xy = None if bowl is None else _pair(bowl, "scene.bowl_xy")
        self._spots = _spots(scene.get("spots"))
        self._bowl_check = scene.get("bowl_check", "senses")
        if self._bowl_check not in BOWL_CHECKS:
            raise ValueError(
                f"the arm's configuration has scene.bowl_check {self._bowl_check!r}, where "
                f"{' or '.join(BOWL_CHECKS)} belongs"
            )
        self._bowl_half: tuple[float, float] | None = None
        if self._bowl_check == "grip" and self._bowl_xy is not None:
            objects = _section(config, "objects")
            cube = _number(_section(objects, "cube", "objects"), "size_m", "objects.cube")
            bowl_object = _section(objects, "bowl", "objects")
            if "inner_xy_m" not in bowl_object:
                raise ValueError("the arm's configuration has no objects.bowl.inner_xy_m")
            along_x, along_y = _pair(bowl_object["inner_xy_m"], "objects.bowl.inner_xy_m")
            self._bowl_half = (
                max(along_x / 2.0 - cube / 2.0, BOWL_HALF_LEAST_M),
                max(along_y / 2.0 - cube / 2.0, BOWL_HALF_LEAST_M),
            )
        jaws = getattr(kinematics, "gripper_vmax_pct_s", None)
        if isinstance(jaws, bool) or not isinstance(jaws, (int, float)):
            raise ValueError("the arm's planner gives no gripper_vmax_pct_s, the jaws' top speed")
        if not (math.isfinite(jaws) and jaws > 0):
            raise ValueError(f"the planner's gripper_vmax_pct_s is {jaws!r}, not a speed above 0")
        self.jaws_pct_s = float(jaws)
        self.rate_hz = float(backend.rate_hz)
        self.period = 1.0 / self.rate_hz
        self.plan_dt = PLAN_DT
        self._round = max(2, math.ceil(ROUND_S * self.rate_hz - 1e-9))
        self._jaws_ticks = math.ceil(JAWS_SETTLE_S * self.rate_hz - 1e-9)
        # half the loop's stall second, less the tick a reading trails its goal by: how many
        # goals in a row may leave every joint within STILL_DEG of the goal counted from
        self._still_limit = max(0, math.floor(STALL_S * self.rate_hz / 2 + 1e-9) - 1)
        self._pace_ticks = max(1, math.floor(PACE_HOLD_S * self.rate_hz + 1e-9))
        self.episode_timeout_s = episode_timeout_s

        self._plans: dict[int, Any] = {}
        self._next_plan = 1
        self._det: Detection | None = None
        self._open_pct = 100.0
        self._last_cmd: list[float] | None = None
        self._t0: float | None = None
        self._motion_s = 0.0
        self._floor_s = 0.0
        self._marks: dict[str, float] = {}
        self._log_lines: list[str] = []
        self._refusals: list[str] = []
        self._recoveries = 0
        self._stopped = False
        self._timed_out = False
        self._grasp_opening: float | None = None
        self._n_plans = 0
        self._n_exec = 0
        self._catch_ups = 0
        self._anchor: list[float] | None = None
        self._still_sends = 0
        self._moves_made: list[dict[str, Any]] = []
        # the grip history, for a bowl_check of "grip" (`_track_grip`)
        self._held_seen = False
        self._holding_prev = False
        self._release_xy: tuple[float, float] | None = None
        self._jaws_read: float | None = None
        self._held_open: float | None = None
        self._release_at: float | None = None
        self._bowl_said = False

    # ---- internals -------------------------------------------------------------------------
    def _now(self) -> float:
        return float(self.backend.now())

    def _elapsed(self) -> float:
        return 0.0 if self._t0 is None else self._now() - self._t0

    def _note(self, msg: str) -> None:
        self._log_lines.append(f"[t={self._elapsed():.2f}s] {str(msg)[:400]}")

    def _observed(self) -> list[float]:
        obs = self.backend.get_joints()
        return [float(obs[j]) for j in JOINTS]

    def _pose(self, name: str) -> list[float]:
        """The arm's pose `name`, six joints, the gripper as it was last opened for a pose of
        five. A pose the arm's poses leave out or leave null, or a joint a pose by joint leaves
        out, is a ValueError: nothing is filled in, from CaaP's poses or from 0."""
        raw = self._poses_raw.get(name) if self._poses_raw else None
        if raw is None:
            given = ", ".join(str(k) for k, v in (self._poses_raw or {}).items() if v is not None)
            raise ValueError(f"the arm has no {name} pose; its poses are: {given or 'none'}")
        if isinstance(raw, Mapping):
            missing = [j for j in JOINTS[:5] if j not in raw]
            if missing:
                raise ValueError(f"the arm's {name} pose gives no {', '.join(missing)}")
            vals = [float(raw[j]) for j in JOINTS if j in raw]
        else:
            vals = [float(v) for v in raw]
        if len(vals) == 5:
            vals.append(self._open_pct)
        if len(vals) != 6:
            raise ValueError(
                f"pose {name!r} must hold 6 numbers (see roboglot_caap.so101.types.JOINTS)"
            )
        return vals

    def _send(self, target: Sequence[float]) -> None:
        """One tick's goal: safety hook, backend.set_joints (gathers it, sends nothing),
        bookkeeping."""
        if self._stopped:
            raise SafetyStop("the arm was stopped earlier in this episode; no more motion")
        if self._timed_out:
            raise EpisodeTimeout("episode time budget used up")
        if self._t0 is None:
            self._t0 = self._now()
        arm = {j: float(v) for j, v in zip(JOINTS, target, strict=False)}
        before = self._now()
        try:
            if self.safety is not None:
                self.safety.check(arm)
            self.backend.set_joints(arm)
        except SafetyStop:
            self._stopped = True
            raise
        self._motion_s += self._now() - before
        self._last_cmd = [float(v) for v in target]
        self._count(self._last_cmd)
        if (
            self._holding_prev
            and self._release_at is not None
            and self._last_cmd[5] >= self._release_at
        ):
            # the first goal that squeezes no more what the jaws were seen holding: they let go
            x, y, _, _ = self.kin.fk(self._last_cmd)
            self._release_xy = (float(x), float(y))
            self._holding_prev = False
        if self.episode_timeout_s is not None and self._elapsed() > self.episode_timeout_s:
            self._timed_out = True
            raise EpisodeTimeout(f"episode time budget of {self.episode_timeout_s:.0f} s used up")

    def _reading(self) -> Any:
        """The backend's reading, with the grip history brought up to it (`_track_grip`)."""
        reading = self.backend.reading()
        self._track_grip(reading)
        return reading

    def _track_grip(self, reading: Any) -> None:
        """For a bowl_check of "grip": remember that the jaws held something, and where they let
        go of it, as CaaP's real backend did tick by tick (caap/backend_real.py 967-985), at each
        reading the skills take, by the arm's own rule for a grasp
        (`roboglot_caap.so101.holding`).

        A reading of jaws holding starts a hold, or keeps it, at the opening the jaws read, which
        is the object's, and clears the last release, since only the last one counts. The hold
        ends in a release at the first goal sent that squeezes the object no more: one that is
        not `HOLD_GAP` tighter than its opening, where the arm's rule stops calling it a grasp
        (`_send`). CaaP's release was a goal past 25, where its own rule stopped; this rule stops
        elsewhere, so the release is taken where it does. A reading of jaws not holding ends the
        hold with no release only where the jaws read tighter than the object held them, by
        more than a settled gripper wanders (`GRIPPER_SETTLE`): it slipped out. Any other such
        reading, of jaws on their way or of a goal that came within `HOLD_GAP` of a jaws'
        reading a little tighter than the hold's, leaves the hold standing, so no reading taken
        while the jaws open can lose the release."""
        if self._bowl_check != "grip":
            return
        # here, not above: the sandbox's child imports this module and never asks a grasp, and a
        # server or a check has both loaded from its start, with the cell's senses
        from roboglot_caap.so101.holding import holding
        from roboglot_lerobot.real import GRIPPER_SETTLE

        if reading.gripper:
            self._jaws_read = float(reading.gripper[-1][1])
        if holding(reading):
            self._seen_holding(True)
        elif (
            self._holding_prev
            and self._held_open is not None
            and self._jaws_read is not None
            and self._jaws_read < self._held_open - GRIPPER_SETTLE
        ):
            self._holding_prev = False

    def _seen_holding(self, held: bool) -> None:
        """Jaws seen holding (`held`) start a hold or keep it, at the opening the jaws last read
        (`_track_grip`); jaws seen not holding end it with no release. `is_holding()` says which
        as the arm's rule answers once the jaws have settled."""
        if held:
            from roboglot_caap.so101.holding import HOLD_GAP

            self._held_seen = self._holding_prev = True
            self._release_xy = None
            self._held_open = self._jaws_read
            self._release_at = None if self._jaws_read is None else self._jaws_read - HOLD_GAP
        else:
            self._holding_prev = False

    def _moved(self, skill: str, began: float, goal: Sequence[float] | None) -> None:
        """Keep one move a skill made, for whoever prints them (`telemetry()["moves"]`): which
        skill, when it began and how long it took in the arm's time, and where its last goal puts
        the jaws, None for a move that sent none."""
        to = None
        if goal is not None:
            x, y, z, yaw = self.kin.fk([float(v) for v in goal])
            to = [round(float(x), 4), round(float(y), 4), round(float(z), 4), round(float(yaw), 1)]
        start = began if self._t0 is None else self._t0
        self._moves_made.append(
            {
                "skill": skill,
                "t": round(max(0.0, began - start), 3),
                "s": round(self._now() - began, 3),
                "to": to,
                "gripper": None if goal is None else round(float(goal[5]), 1),
            }
        )

    def _count(self, goal: Sequence[float]) -> None:
        """Count a goal sent as the policy loop counts the reading it leads to: one that puts some
        joint more than `STILL_DEG` from the goal counted from starts the count again from it, and
        any other is one more still goal (`_paced`)."""
        anchor = self._anchor
        if anchor is None or any(abs(g - a) > STILL_DEG for g, a in zip(goal, anchor, strict=True)):
            self._anchor, self._still_sends = list(goal), 0
        else:
            self._still_sends += 1

    def _hold(self, seconds: float) -> None:
        """Hold the arm for `seconds`, a tick at the least, with nothing sent: the policy loop
        counts a wait as no goals, where a goal sent again each tick would be a second of goals
        that do not move the arm, a stall."""
        if seconds <= 0:
            return
        if self._stopped:
            raise SafetyStop("the arm was stopped earlier in this episode; no more motion")
        if self._t0 is None:
            self._t0 = self._now()
        before = self._now()
        self.backend.hold(float(seconds))
        self._motion_s += self._now() - before
        if self.episode_timeout_s is not None and self._elapsed() > self.episode_timeout_s:
            self._timed_out = True
            raise EpisodeTimeout(f"episode time budget of {self.episode_timeout_s:.0f} s used up")

    def _ramp(self, cur: Sequence[float], tgt: Sequence[float], total: float) -> list[list[float]]:
        """A minimum-jerk move from `cur` to `tgt` over `total` seconds, a goal a tick at the
        program's rate, the last one `tgt`."""
        n = max(1, math.ceil(total * self.rate_hz - 1e-9))
        return [
            [c + _sigma(k / n) * (t - c) for c, t in zip(cur, tgt, strict=False)]
            for k in range(1, n + 1)
        ]

    def _paced(self, rows: Sequence[Sequence[float]]) -> None:
        """Send a move's goals, a tick each, where a goal that would creep is a tick held instead.

        The policy loop ends a segment on a second of ticks that sent goals with no joint reading
        more than `STILL_DEG` from where it was (`STALL_S`), and a slow move, or the slow start
        and end of any minimum-jerk one, is such a second however far it goes in all. So once
        half that second, less the tick a reading trails its goal by, of goals that leave every
        joint within `STILL_DEG` of the goal counted from (`_count`) has gone out, the next such
        goal is not sent, and its tick is held, which stops the loop's count rather than adding
        to it. Half, since the loop counts from a reading and these from a goal, so one second of
        the loop's can take in the ends of two of these halves. The goal that goes past
        `STILL_DEG` starts the count again. The move keeps its ticks, so it ends when it was asked
        to, and its last goal always goes out, as does one after `PACE_HOLD_S` of holding, so a
        creeping move still sends that often. A held goal leaves the arm within `STILL_DEG` of
        the one counted from, so it stands at most twice that from where the move would have it,
        and only while it creeps."""
        reading = self._reading()
        here = [float(reading.joints[j]) for j in JOINTS]
        anchor = self._anchor
        if anchor is None or any(abs(h - a) > STILL_DEG for h, a in zip(here, anchor, strict=True)):
            self._anchor, self._still_sends = here, 0  # the loop counts from the reading too
        held = 0
        last = len(rows) - 1
        for k, row in enumerate(rows):
            goal = [float(v) for v in row]
            anchor = self._anchor
            creeps = (
                anchor is not None
                and self._still_sends >= self._still_limit
                and all(abs(g - a) <= STILL_DEG for g, a in zip(goal, anchor, strict=True))
            )
            if creeps and k < last and held < self._pace_ticks:
                held += 1
                continue
            if held:
                self._hold(held * self.period)
                held = 0
            self._send(goal)

    def _moves(self, rows: Sequence[Sequence[float]]) -> bool:
        """Whether `rows` would move the arm: some row puts some joint `STILL_DEG` or more from
        where it reads and from the goal its servo holds. The policy loop counts a second of goals
        that move the arm less than that as a stall, so a move that moves it less is not sent."""
        reading = self._reading()
        here = [float(reading.joints[j]) for j in JOINTS]
        held = [float(reading.sent.get(j, here[i])) for i, j in enumerate(JOINTS)]
        return any(
            min(abs(float(row[i]) - here[i]), abs(float(row[i]) - held[i])) >= STILL_DEG
            for row in rows
            for i in range(len(JOINTS))
        )

    def _finish(self, target: Sequence[float], *, jaws: bool = False, again: bool = True) -> None:
        """End a move whose goals have been gathered: they go out, and while the last goal the
        loop sent fell short of `target`, the step cap having cut it, and the arm went where
        that goal sent it, `target` goes out again, a round (`ROUND_S`) at a time. So a move ends
        at its target, or where something stopped the arm, and never because the cap cut a goal;
        one whose last goal went out whole is over, with the servos holding its target. An arm
        that went less than half the way the loop's goals sent it in a round has stopped against
        something: the measure is the cap's own step, so a small cap is told from a stop as well
        as a large one. `again` False sends nothing more, for a move that sent nothing. A gripper
        move that `_in_rounds` ended before its last goal falls short of `target` too, and its
        target goes out the same way: the squeeze a close ends on.

        `jaws` also waits, with nothing sent, until the jaws stand still, for `JAWS_SETTLE_S` at
        the most: a real gripper arrives well after its goal, and a lift that starts on time
        would start before the cube is squeezed, and is_holding() would say yes while empty jaws
        are still closing."""
        goal = [float(v) for v in target]
        previous: list[float] | None = None
        waited = 0
        while True:
            reading = self._reading()
            here = [float(reading.joints[j]) for j in JOINTS]
            sent = reading.sent
            cut = again and any(
                j not in sent or abs(float(sent[j]) - goal[i]) > SENT_EPS
                for i, j in enumerate(JOINTS)
            )
            if previous is not None:
                moved = max(abs(a - b) for a, b in zip(here, previous, strict=True))
                if cut:
                    told = max(
                        (
                            abs(float(sent[j]) - previous[i])
                            for i, j in enumerate(JOINTS)
                            if j in sent
                        ),
                        default=0.0,
                    )
                    if told <= SENT_EPS or moved < told / 2:
                        return  # against whatever stopped it
                elif moved < STILL_DEG:
                    return  # at rest
            previous = here
            if cut:
                self._catch_ups += 1
                for _ in range(self._round):
                    self._send(goal)
            elif jaws and waited < self._jaws_ticks:
                waited += 1
                self._hold(self.period)
            else:
                return

    def _move_joints(
        self, target: Sequence[float], duration: float, settle_s: float = 0.0, *, skill: str
    ) -> None:
        """Joint-space minimum-jerk move from the observed joints, for `skill`. The duration is
        stretched when the speed limit (vmax * speed scale, and the jaws' top speed) would be
        exceeded."""
        began = self._now()
        cur = self._observed()
        tgt = [float(v) for v in target]
        v_lim = max(self.vmax * self.speed_scale, 1e-6)
        arm_delta = max(abs(tgt[j] - cur[j]) for j in range(5))
        grip_delta = abs(tgt[5] - cur[5])
        # minimum-jerk peak speed is 1.875 * delta / T
        need = max(1.875 * arm_delta / v_lim, 1.875 * grip_delta / self.jaws_pct_s)
        total = max(float(duration), need * 1.02, self.period)
        self._floor_s += max(
            1.875 * arm_delta / max(self.vmax, 1e-6), 1.875 * grip_delta / self.jaws_pct_s
        )
        if total > float(duration) + 0.05:
            self._note(f"move stretched from {duration:.2f} s to {total:.2f} s (speed limit)")
        rows = self._ramp(cur, tgt, total)
        sent = self._moves(rows)
        if sent:
            self._paced(rows)
            self._finish(tgt)
        self._hold(settle_s)
        self._moved(skill, began, tgt if sent else None)

    def _move_gripper(self, pct: float, duration: float) -> None:
        cur = self._cmd_or_observed()
        tgt = list(cur)
        tgt[5] = max(0.0, min(100.0, float(pct)))
        # arm joints stay exactly where they are commanded
        delta = abs(tgt[5] - cur[5])
        total = max(float(duration), 1.875 * delta / self.jaws_pct_s * 1.02, self.period)
        self._floor_s += 1.875 * delta / self.jaws_pct_s
        rows = self._ramp(cur, tgt, total)
        moved = self._moves(rows)
        if moved:
            self._in_rounds(rows)
        self._finish(tgt, jaws=True, again=moved)

    def _in_rounds(self, rows: Sequence[Sequence[float]]) -> None:
        """Send a gripper move's goals as `_paced` sends a move's, the creeping ones held, but a
        round (`ROUND_S`) at a time, and stop at the first round that finds the jaws stopped
        against something: `_finish`'s test, of jaws that went less than half the way the loop's
        last goal sent them. The rest of the move is not sent, and `_finish`, which sends its
        target in its place, ends it there.

        A close's goals go on past where the cube stops the jaws, and the policy loop counts each
        tick that sends one, with no joint moving, toward its stall (`STALL_S`): sent whole, a
        slow close that meets the cube a second before its end ends the segment on every grasp.
        In rounds, what goes out after the jaws stop is a round or two of the move and
        `_finish`'s round of its target, whatever the move's duration. A round is judged only
        where the loop sent the jaws twice `STILL_DEG` or more from where they read: closer, a
        servo's deadband and its reading's noise could pass for a stop. Each round's reading
        costs the move a tick with nothing sent, as each of `_finish`'s rounds does, so a move
        ends a tick later for each round but its last. Its goals keep the ramp's steps, and the
        jaws, given a tick to catch up, stand no farther from each as it goes out than they would
        sent whole, so the step cap cuts none that it would not cut then."""
        jaws = JOINTS[5]
        reading = self.backend.reading()
        here = [float(reading.joints[j]) for j in JOINTS]
        anchor = self._anchor
        if anchor is None or any(abs(h - a) > STILL_DEG for h, a in zip(here, anchor, strict=True)):
            self._anchor, self._still_sends = here, 0  # the loop counts from the reading too
        was = here[5]
        held = sent = 0
        last = len(rows) - 1
        for k, row in enumerate(rows):
            if sent == self._round and k < last:
                sent = 0
                reading = self.backend.reading()
                now = float(reading.joints[jaws])
                told = abs(float(reading.sent.get(jaws, was)) - was)
                if told >= 2 * STILL_DEG and abs(now - was) < told / 2:
                    return  # against whatever stopped them
                was = now
            goal = [float(v) for v in row]
            anchor = self._anchor
            creeps = (
                anchor is not None
                and self._still_sends >= self._still_limit
                and all(abs(g - a) <= STILL_DEG for g, a in zip(goal, anchor, strict=True))
            )
            if creeps and k < last and held < self._pace_ticks:
                held += 1
                continue
            if held:
                self._hold(held * self.period)
                held = 0
            self._send(goal)
            sent += 1

    def _cmd_or_observed(self) -> list[float]:
        return list(self._last_cmd) if self._last_cmd is not None else self._observed()

    def _plan_one(
        self, waypoints: Sequence[Sequence[float]], open_pct: float | None = None
    ) -> PlanResult:
        start = self._observed()
        # keep squeezing: the command on a held cube is tighter than what is observed
        if self._last_cmd is not None:
            start[5] = min(float(start[5]), float(self._last_cmd[5]))
        wps = [tuple(float(v) for v in w) for w in waypoints]
        res, traj = self.kin.plan_waypoints(
            wps,
            start,
            self.limits,
            self.vmax,
            self.speed_scale,
            self.plan_dt,
            workspace=self.workspace,
            open_pct=self._open_pct if open_pct is None else open_pct,
            closed_pct=0.0 if open_pct is None else open_pct,
            # the yaw given, or one a period away that needs the least wrist roll
            yaw_period_deg=self.yaw_period_deg,
        )
        self._n_plans += 1
        if not res.ok or traj is None:
            self._refusals.append(f"{res.reason}@{res.step}")
            self._note(f"plan refused: {res}")
            return res
        pid = self._next_plan
        self._next_plan += 1
        self._plans[pid] = traj
        return replace(res, id=pid)

    def _sampled(self, traj: Any) -> list[list[float]]:
        """A plan's goals at the program's rate: the plan at every period from its start, on
        straight lines between its own rows (`PLAN_DT` apart), and its last row last, which is
        where the plan was checked to arrive, so it always goes out whatever the rate."""
        rows = traj.q_deg
        n = len(rows)
        if n == 0:
            return []
        dt = float(traj.dt)
        start = [float(v) for v in traj.start_deg]
        duration = n * dt
        out: list[list[float]] = []
        for k in range(1, max(1, math.ceil(duration * self.rate_hz - 1e-9)) + 1):
            x = min(k * self.period, duration) / dt
            i = math.floor(x + 1e-9)  # the plan's row i is at i * dt, its start at 0
            below = start if i == 0 else [float(v) for v in rows[min(i, n) - 1]]
            f = x - i
            if f <= 1e-9 or i >= n:
                out.append(below)
                continue
            above = [float(v) for v in rows[i]]
            out.append([a + f * (b - a) for a, b in zip(below, above, strict=True)])
        return out

    def _fly(self, x: float, y: float, z: float, yaw_deg: float, duration: float) -> bool:
        """Cartesian move that grows its duration until the speed check passes (for skills that
        must not fail on timing: refine_cube). Keeps the gripper as it is."""
        grip = self._cmd_or_observed()[5]
        for factor in (1.0, 1.4, 2.0, 2.8, 4.0):
            res = self._plan_one([(x, y, z, yaw_deg, duration * factor, 0)], open_pct=grip)
            if res.ok:
                return self.execute(res)
            if res.reason != "too_fast":
                return False
        return False

    # ---- sensing ---------------------------------------------------------------------------
    def look(self, duration: float = 1.0) -> bool:
        """Move to the taught LOOK pose (the camera looks down at the work area), let the image
        settle and detect the cube. Call this before detect_cube(). True if the cube was found.
        The move is stretched beyond `duration` when the speed limit needs it."""
        pose = self._pose("look")
        self._move_joints(pose, duration, settle_s=LOOK_SETTLE_S, skill="look")
        det = self.backend.detect_cube()
        self._det = det
        if det is None:
            self._note("look: no cube found")
        else:
            self._note(f"look: cube at {_fmt((det.x, det.y))} yaw {det.yaw_deg:.1f}")
        return det is not None

    def detect_cube(self) -> tuple[float, float, float] | None:
        """(x, y, yaw_deg) of the cube from the last look(), or None. Never call it while moving."""
        d = self._det
        return None if d is None else (float(d.x), float(d.y), float(d.yaw_deg))

    def refine_cube(self, hover_z: float = 0.05) -> tuple[float, float, float] | None:
        """Hover hover_z metres above the last detection and return the best (x, y, yaw_deg) for
        the grasp, or None. The estimate still comes from the LOOK-pose detection (the camera rides
        on the arm, so there is no closed-loop correction): expect about 5 mm of error, grasp with
        the jaws open wide and tune x_off / y_off from the feedback. hover_z is the height of the
        gripper tip above the table; the arm stays at the hover pose."""
        d = self._det
        if d is None:
            self._note("refine_cube: no detection yet; call look() first")
            return None
        if not self._fly(d.x, d.y, float(hover_z), d.yaw_deg, 1.0):
            self._note("refine_cube: the hover move was refused")
            return None
        self._hold(HOVER_SETTLE_S)
        new = self.backend.refine_cube(float(hover_z))
        if new is None:
            self._note("refine_cube: cube not visible from the hover pose")
            return None
        self._det = new
        self._note(f"refine_cube: cube at {_fmt((new.x, new.y))} yaw {new.yaw_deg:.1f}")
        return float(new.x), float(new.y), float(new.yaw_deg)

    def bowl_pose(self) -> tuple[float, float]:
        """(x, y) of the bowl centre. Fixed by configuration. An error on a table with no bowl."""
        if self._bowl_xy is None:
            raise ValueError("bowl_pose: this arm's table has no bowl")
        return float(self._bowl_xy[0]), float(self._bowl_xy[1])

    def spot(self, name: str) -> tuple[float, float, float]:
        """(x, y, z) of a named spot on the table, fixed by configuration: z is the table's height
        there, which a grasp height is measured from. An error for a name the table has not."""
        found = self._spots.get(str(name))
        if found is None:
            known = ", ".join(sorted(self._spots)) or "none"
            raise ValueError(f"spot: this arm's table has no spot {name!r}; its spots: {known}")
        return found

    def tcp(self) -> tuple[float, float, float, float]:
        """Current gripper tip pose (x, y, z, yaw_deg)."""
        x, y, z, yaw = self.kin.fk(self._observed())
        return float(x), float(y), float(z), float(yaw)

    def gripper(self) -> float:
        """Current gripper opening, 0 closed to 100 open."""
        return float(self._observed()[5])

    # ---- motion: timed waypoints with minimum-jerk timing ----------------------------------
    def plan(self, waypoints: list[WaypointT]) -> PlanResult:
        """Validate a path WITHOUT moving. Each waypoint is (x, y, z, yaw_deg, t_arrive_s, grip);
        t_arrive_s is cumulative from now; grip 0=open, 1=closed. Check `.ok`. If refused, read
        `.reason` ('unreachable' | 'too_fast' | 'joint_limit' | 'workspace'), `.step` (waypoint
        index) and `.joint`, then repair: move the target, give it more time, or change the yaw.
        (x, y, z) is the gripper tip: z is its height above the table (z = 0) and the gripper
        points down. yaw_deg turns the jaws (0 = they close along y). It is taken modulo the arm's
        yaw period, and the equivalent that needs the least wrist roll is used: a half turn, as
        jaws turned half a turn close on the same two faces, unless the arm's configuration gives
        90 for an object square or round seen from above (a cube) or 360, a full turn, for none.
        Grasp a cube at its detected yaw."""
        return self._plan_one(waypoints)

    def execute(self, plan: PlanResult) -> bool:
        """Run a plan returned by plan(). True if it finished without a safety stop."""
        traj = self._plans.get(getattr(plan, "id", -1))
        if not getattr(plan, "ok", False) or traj is None:
            self._note("execute: not a valid plan (check plan.ok first)")
            return False
        cur = self._observed()
        drift = max(abs(cur[j] - float(traj.start_deg[j])) for j in range(5))
        if drift > 4.0:
            self._note(f"execute: the arm moved {drift:.1f} deg since plan(); call plan() again")
            return False
        self._n_exec += 1
        rows = self._sampled(traj)
        began = self._now()
        try:
            sent = bool(rows) and self._moves(rows)
            if sent:
                self._paced(rows)
                self._finish(rows[-1])
        except SafetyStop as exc:
            self._note(f"execute: safety stop ({exc})")
            return False
        self._floor_s += float(getattr(traj, "floor_s", 0.0))
        self._moved("execute", began, rows[-1] if sent else None)
        return True

    # ---- assistive shortcuts -----------------------------------------------------------------
    def move_to(
        self, x: float, y: float, z: float, yaw_deg: float = 0.0, duration: float = 1.0
    ) -> bool:
        """plan() + execute() of one waypoint, keeping the gripper as it is. False if refused."""
        res = self._plan_one([(x, y, z, yaw_deg, duration, 0)], open_pct=self._cmd_or_observed()[5])
        return self.execute(res) if res.ok else False

    def open_gripper(self, width: float = 100.0, duration: float = 0.3) -> None:
        """Open the gripper to `width` (0-100)."""
        width = max(0.0, min(100.0, float(width)))
        self._open_pct = width
        began, before = self._now(), self._last_cmd
        self._move_gripper(width, duration)
        self._hold(0.1)
        self._moved("open_gripper", began, None if self._last_cmd is before else self._last_cmd)

    def close_gripper(self, force_pct: float = 60.0, duration: float = 0.4) -> float:
        """Close until contact or the force limit. Returns the final opening: a small value means
        the gripper closed on nothing."""
        set_force = getattr(self.backend, "set_grip_force", None)
        if callable(set_force):
            set_force(float(force_pct))
        began, before = self._now(), self._last_cmd
        self._move_gripper(0.0, duration)
        self._hold(0.15)
        opening = self._observed()[5]
        if self._grasp_opening is None:
            self._grasp_opening = opening
        self._note(f"close_gripper: opening {opening:.1f}")
        self._moved("close_gripper", began, None if self._last_cmd is before else self._last_cmd)
        return float(opening)

    def is_holding(self) -> bool:
        """True if the gripper is closed on an object (opening above a minimum, arm not stalled)."""
        held = bool(self.backend.is_holding())
        if self._bowl_check == "grip":
            self._seen_holding(held)
        return held

    def go_home(self, duration: float = 1.0) -> None:
        """Move to the taught HOME pose with the gripper open. Stretched beyond `duration` when
        the speed limit needs it."""
        pose = self._pose("home")
        pose[5] = 100.0  # "with the gripper open"
        self._move_joints(pose, duration, settle_s=0.1, skill="go_home")

    # ---- checks, recovery, logging -----------------------------------------------------------
    def cube_in_bowl(self) -> bool:
        """True if the cube is inside the bowl. Moves to the bowl check pose if needed (about 1 s);
        if the arm was at home it goes back there afterwards, otherwise it stays at the check
        pose. On an arm with no camera on the bowl nothing moves, and the answer comes from the
        grip history: held, then let go over the bowl."""
        if self._bowl_check == "grip":
            return self._bowl_by_grip()
        pose = self._pose("check")
        home = self._pose("home")
        start = self._observed()
        was_home = max(abs(home[j] - start[j]) for j in range(5)) <= 6.0
        if max(abs(pose[j] - start[j]) for j in range(5)) > 3.0:
            self._move_joints(pose, 1.0, settle_s=0.3, skill="cube_in_bowl")
        else:
            self._hold(0.3)
        result = bool(self.backend.cube_in_bowl())
        self._note(f"cube_in_bowl: {result}")
        if was_home:
            self._move_joints(start, 1.0, settle_s=0.1, skill="cube_in_bowl")
        return result

    def _bowl_by_grip(self) -> bool:
        """cube_in_bowl() on an arm with no camera on the bowl: the grip history, which says the
        jaws held something and let go of it with the jaws' tip over the bowl, inside the bowl's
        walls less half a cube along x and along y (`BOWL_HALF_LEAST_M` at the least), as CaaP's
        `released_over_bowl` did (caap/backend_real.py 1037-1052). Nothing moves and nothing is
        asked. The tip is the one the goal that let go sent the arm to, where CaaP took the one
        it read at that tick: the two differ by the servo's error, which is nothing in a check,
        and open_gripper() holds the arm still while the jaws open. A cube that slipped out where
        no reading saw the jaws close past it, or rolled off the bowl's rim, is not seen: so the
        log says once that the answer is inferred, as CaaP's notice did."""
        if not self._bowl_said:
            self._bowl_said = True
            self._note(
                "cube_in_bowl: inferred from the grip history (held, then let go over the bowl); "
                "no camera checks the bowl"
            )
        bowl, half, released = self._bowl_xy, self._bowl_half, self._release_xy
        if bowl is None or half is None:
            self._note("cube_in_bowl: False, this arm's table has no bowl")
            return False
        result = (
            self._held_seen
            and released is not None
            and abs(released[0] - bowl[0]) <= half[0]
            and abs(released[1] - bowl[1]) <= half[1]
        )
        self._note(f"cube_in_bowl: {result}")
        return result

    def status(self) -> dict[str, Any]:
        """{"ok": bool, "errors": [...]}. Call after a motion if something looks wrong."""
        st = dict(self.backend.status() or {})
        errors = [str(e) for e in st.get("errors", [])]
        if self._stopped:
            errors.append("safety stop")
        out: dict[str, Any] = {"ok": bool(st.get("ok", True)) and not errors, "errors": errors}
        if "track_err_deg" in st:
            out["track_err_deg"] = round(float(st["track_err_deg"]), 2)
        return out

    def recover(self) -> bool:
        """Hold, clear servo errors and re-home. Use once, then continue or fail."""
        self._recoveries += 1
        self._note("recover: hold, clear errors, re-home")
        if self._stopped:
            return False
        clear = getattr(self.backend, "clear_errors", None)
        if callable(clear):
            clear()
        self._hold(0.2)
        self.go_home(2.0)
        return bool(self.status()["ok"])

    def log(self, msg: str) -> None:
        """Record a message in the run log."""
        self._note(str(msg))

    def mark(self, segment: str) -> None:
        """Mark the start of a segment: detect, approach, grasp, lift, transport, release, home."""
        if self._t0 is None:
            self._t0 = self._now()
        self._marks[str(segment)] = round(self._elapsed(), 3)

    # ---- not part of the policy API (SKILL_NAMES) --------------------------------------------
    def telemetry(self) -> dict[str, Any]:
        """What the host and the runners read after an episode: marks {segment: seconds since the
        first motion}, log lines, refusals ["too_fast@3"], motion_s (time inside motion calls),
        wall_s (robot seconds from the first motion to the last), floor_s (physical minimum of the
        motions made, at vmax), recoveries, grasp_opening, safety_stop and timed_out flags,
        catch_ups (rounds of a move's target sent again after its last goal fell short of it),
        and moves, each move a skill made (`_moved`)."""
        return {
            "marks": dict(self._marks),
            "log": list(self._log_lines),
            "refusals": list(self._refusals),
            "motion_s": round(self._motion_s, 3),
            "wall_s": round(self._elapsed(), 3),
            "floor_s": round(self._floor_s, 3),
            "recoveries": self._recoveries,
            "grasp_opening": self._grasp_opening,
            "safety_stop": self._stopped,
            "timed_out": self._timed_out,
            "plans": self._n_plans,
            "catch_ups": self._catch_ups,
            "moves": [dict(move) for move in self._moves_made],
        }


def skills_docs() -> str:
    """Render the public API as text for prompts: one signature line plus the docstring each."""
    lines: list[str] = []
    for name in SKILL_NAMES:
        fn = getattr(Skills, name)
        sig = str(inspect.signature(fn)).replace("(self, ", "(").replace("(self)", "()")
        doc = inspect.getdoc(fn) or ""
        lines.append(f"s.{name}{sig}\n    " + doc.replace("\n", "\n    "))
    return "\n".join(lines)
