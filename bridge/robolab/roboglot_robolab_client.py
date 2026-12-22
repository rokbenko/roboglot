"""RoboLab's inference client for Roboglot's far end: the half that meets the simulator.

`run.py`, beside this file, hands it to RoboLab's own evaluation loop, which asks it for one action
a control step as it asks any policy. It answers with the next row of what the pilot sent last, and
when that is played out it stands in the far end's `next_targets` until the pilot has decided. The
loop stands with it, so simulated time passes only while the pilot's own move plays.

**What the arm is commanded.** Nothing before the pilot's first move: RoboLab asks for an action
before it steps, so an episode's first command is the first row the pilot sent, and until then the
simulation stands where RoboLab's reset left it. After that, the pilot's rows, one a step. Once the
pilot has ended its episode the row commanded last is commanded again at every step, until RoboLab's
own loop ends the episode. A pilot that ended without a move has the arm held at the reading the
episode began with, which is where it already stands. Where that reading is no number it is zeros
until one is, which is what RoboLab's loop commands an environment without a policy.

**What a watcher can tell.** The far end is told of every step, also of those at which there is
nothing to ask it: the rows of a move, and the hold after the pilot's `end`. RoboLab's docs speak
of 1 to 2 steps a second (`docs/environment_run.md`), at which holding a long task out takes the
better part of an hour. The far end's `status` counts on through both, and stands still when the
simulator does. No step passes while RoboLab loads a task, resets an episode or writes one down,
and the far end's phase is `idle` or `over` then.

**When an episode begins.** At the first action asked for once the one before is over, which
`fly` in `run.py` says. RoboLab's resets are neither: it resets the environment twice before it asks
for anything, and this client while the reading after the last step is still to be told
(`robolab/eval/episode.py`).

**What is read.** The arm's own terms (`proprio_obs`), the cameras' (`image_obs`), the instruction's
default wording and the pose of the robot's root: no other observation, no object's state, and
nothing of how the episode is judged. A picture leaves the GPU only when the pilot asks to look.

**Which frame each of them is in**, from RoboLab at 364f1b88 and Isaac Lab 2.2.0. Everything on the
wire is in the robot-root frame.

- `ee_pos` and `ee_quat` are in it already: `robolab/robots/droid.py` takes `base_link`'s world pose
  through `subtract_frame_transforms` with the root's. `docs/frames.md` says so too, and that a
  Cartesian action is read in the same frame.
- `<camera>_pos` is env-local, the world less the environment's origin, and `<camera>_quat` is in
  the world, as OpenGL looks (`robolab/core/observations/observation_utils.py`).
- The root is at the environment's origin and not turned: `DroidCfg` starts it at position zero with
  the identity rotation. `docs/frames.md` calls that a coincidence of this robot and says to read
  the root and not to assume it, so it is read at the start of every episode and every camera goes
  through it.
- The wrist camera's own two terms are not used. Isaac Lab writes a tiled camera's pose down when it
  makes the camera, and again only where `update_latest_camera_pose` is set, which RoboLab leaves
  off (`isaaclab/sensors/camera/tiled_camera.py`), so they stay at the pose the arm had then. The
  camera is fixed to `base_link`, so its pose is worked out from `base_link`'s own reading and the
  mount in its config.

**A reading that is no number** crosses as it is, and is never what the arm is commanded.

It loads the far end from this checkout by path and imports nothing of Roboglot, whose own Python is
newer than the simulator's: numpy and RoboLab are all it needs, from Python 3.11 on.

What was read is not what was measured: none of this has met the simulator yet. Each episode writes
two lines on stdout that say what Gate 0 has to see, `say` below.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

if __name__ == "__main__":
    # No program. It says so here, before what only the simulator's Python has, because every file
    # under `bridge/` is asked for its --help on a Python with nothing installed.
    if "--help" not in sys.argv[1:]:
        raise SystemExit("run.py, beside this file, is the program: this is what it hands RoboLab")
    sys.stdout.write(f"{__doc__}")
    raise SystemExit(0)

import numpy as np

# RoboLab's, and not this repository's own folder of that name
from robolab.core.task.instruction import instruction_text
from robolab.core.utils.isaaclab_compat import quat_isaaclab_to_wxyz
from robolab.eval.base_client import InferenceClient

CHECKOUT = Path(__file__).resolve().parents[2]
"""This repository, wherever it was put on the simulator's machine."""
FAREND_PARENT = CHECKOUT / "robolab" / "src" / "roboglot_robolab"

if TYPE_CHECKING:
    from roboglot_robolab.farend import geometry
    from roboglot_robolab.farend.server import FarEnd, write_ready
    from roboglot_robolab.farend.wirecodec import TARGET_WIDTH, Camera, CameraSpec, State
else:
    # On the path only while it loads: `mock.py` and `transport.py` lie beside `farend/`, and left
    # there they would answer for any module of those names the simulator's own code asks for.
    sys.path.insert(0, str(FAREND_PARENT))
    try:
        from farend import geometry
        from farend.server import FarEnd, write_ready
        from farend.wirecodec import TARGET_WIDTH, Camera, CameraSpec, State
    finally:
        sys.path.remove(str(FAREND_PARENT))

logger = logging.getLogger("roboglot_robolab.client")

STEP_S = 8 / 120
"""One control step: both of RoboLab's registrations for this robot say physics at 120 Hz and one
action every 8 steps of it. Each environment is held to it as it is bound."""
GRIPPER_BODY = "base_link"
"""The body whose pose `ee_pos` and `ee_quat` are, and which `abs_ik` commands."""
LOOKS_SAID = 2
"""How many of an episode's looks are written about on stdout: one before the arm has moved, and
one that is likely to come after it has."""


def say(kind: str, **facts: Any) -> None:
    """One line of the engine's own output for whoever checks it: `[roboglot] {"kind": ...}`."""
    sys.stdout.write(f"[roboglot] {json.dumps({'kind': kind, **facts})}\n")
    sys.stdout.flush()


# ── the cameras ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RigCamera:
    """One of RoboLab's cameras: what the far end offers it as, and what carries it."""

    spec: CameraSpec
    mount: np.ndarray | None = None
    """Its pose on `base_link`, `[x, y, z, qw, qx, qy, qz]`, as OpenGL looks. None for a camera
    that stands in the scene, whose own terms are true."""


def rig_of(camera_classes: Iterable[type]) -> list[RigCamera]:
    """The cameras of RoboLab's camera classes, in their order. Every one has to render depth."""
    rig: list[RigCamera] = []
    for made in camera_classes:
        for name, config in vars(made()).items():
            if not hasattr(config, "data_types"):
                continue
            if "depth" not in config.data_types:
                raise ValueError(f"{name} renders {config.data_types} and no depth")
            spec = CameraSpec(name, int(config.width), int(config.height))
            rig.append(RigCamera(spec, _mount(name, config)))
    if not rig:
        raise ValueError("RoboLab's camera classes hold no camera")
    return rig


def _mount(name: str, config: Any) -> np.ndarray | None:
    carrier = str(config.prim_path).split("/")[-2]
    if carrier == "{ENV_REGEX_NS}":
        return None
    if carrier != GRIPPER_BODY:
        raise ValueError(f"{name} hangs on {carrier}, whose pose no observation gives")
    if config.offset.convention != "opengl":
        raise ValueError(f"{name}'s mount is given in the {config.offset.convention} convention")
    return np.array([*config.offset.pos, *config.offset.rot], dtype=np.float64)


# ── the client ───────────────────────────────────────────────────────────────────────────────


@dataclass
class _Episode:
    """One episode, from its first action to the word that it is over."""

    root: np.ndarray
    """The robot's root: its place less the environment's origin, and its rotation in the world."""
    steps: int = 0
    """The control steps commanded so far, which is also how many had been played at a reading."""
    targets: np.ndarray = field(default_factory=lambda: np.empty((0, TARGET_WIDTH)))
    at: int = 0
    """How many of `targets` have been commanded."""
    trace: list[np.ndarray] = field(default_factory=list)
    """The reading after each of those, but for the last one's until it is there."""
    held: np.ndarray | None = None
    """What the arm is commanded once the pilot has ended: the row it sent last, or the one that
    asks the arm to stay as it was first read."""
    ended: bool = False
    """The pilot has ended it, or the far end has closed."""
    looks: int = 0


class RoboglotClient(InferenceClient):
    """One environment's worth of RoboLab's client interface over one far end, which outlives it:
    RoboLab makes a client per task."""

    open_loop_horizon = None
    """Every chunk is played to its end, as the base class spells it."""

    def __init__(
        self,
        far: FarEnd,
        rig: Sequence[RigCamera],
        *,
        action_space: str,
        step_s: float = STEP_S,
    ) -> None:
        super().__init__()
        self.far = far
        self.rig = tuple(rig)
        self.action_space = action_space
        self.step_s = step_s
        self._env: Any = None
        self._time_limit_s = 0.0
        self._episode: _Episode | None = None

    # ── what this repository's episode runner says ───────────────────────────────────────────

    def bind(self, env: Any, env_cfg: Any) -> None:
        """The environment the next episode is in, held to what the far end told its pilots."""
        if env.num_envs != 1:
            raise ValueError(f"one environment at a time is flown, and this has {env.num_envs}")
        step_s = float(env.step_dt)
        if abs(step_s - self.step_s) > 1e-6:
            raise ValueError(
                f"a control step here lasts {step_s:.6f} s, and the far end has said "
                f"{self.step_s:.6f}: RoboLab's registration is not the one STEP_S was read from"
            )
        if env_cfg.scene.lazy_sensor_update:
            raise ValueError(
                "the scene reads its sensors lazily, so RoboLab's depth would stay empty: the "
                "registration did not take lazy_sensor_update=False"
            )
        self._env = env
        self._time_limit_s = int(env.max_episode_length) * step_s

    def over(self, obs: Mapping[str, Any] | None = None) -> None:
        """RoboLab's loop has ended the episode. `obs` is the observation after its last step,
        which the loop shows no policy, or None where an error cut the episode short."""
        episode, self._episode = self._episode, None
        if episode is None:
            return
        state = self._read(obs, episode.steps) if obs is not None else None
        trace = episode.trace
        if state is not None and episode.at > len(trace):
            trace = [*trace, state.row()]
        self.far.over(state, np.array(trace) if trace else None)

    # ── what RoboLab's loop calls ────────────────────────────────────────────────────────────

    def infer(self, obs: Any, instruction: Any, *, env_id: int = 0) -> dict[str, Any]:
        """The row to command now, `{"action": (8,), "viz": None}`. Returns when there is one,
        which between two of the pilot's moves is as long as the pilot thinks."""
        if env_id != 0:
            raise ValueError(f"environment 0 alone is flown, not {env_id}")
        episode = self._episode or self._begin(instruction)
        state = self._read(obs, episode.steps)
        if episode.at > len(episode.trace):
            episode.trace.append(state.row())
        if not episode.ended and episode.at == len(episode.targets):
            self._ask(episode, obs, state)
        else:
            self.far.stepped(state)
        row = self._next_row(episode, state)
        episode.steps += 1
        return {"action": row.astype(np.float32), "viz": None}

    def close(self) -> None:
        """The task is done. Its environment is let go of, so that RoboLab can take it down."""
        self.over()
        self._env = None
        super().close()

    def _extract_observation(self, raw_obs: Any, *, env_id: int = 0) -> dict:
        raise NotImplementedError(_UNUSED)

    def _pack_request(self, extracted_obs: dict, instruction: Any) -> Any:
        raise NotImplementedError(_UNUSED)

    def _query_server(self, request: Any) -> Any:
        raise NotImplementedError(_UNUSED)

    def _unpack_response(self, response: Any) -> np.ndarray:
        raise NotImplementedError(_UNUSED)

    # ── one episode ──────────────────────────────────────────────────────────────────────────

    def _begin(self, instruction: Any) -> _Episode:
        if self._env is None:
            raise RuntimeError("no environment is bound: run.py's `fly` binds one per episode")
        # read once here, by its name, so that RoboLab's row says the pilot was given `default`
        words = instruction_text(instruction)
        run = self._eval_episode_idx
        episode = self._episode = _Episode(root=self._root())
        number = self.far.begin(words, self._time_limit_s, run=run)
        say(
            "episode",
            episode=number,
            run=run,
            step_s=self.step_s,
            time_limit_s=self._time_limit_s,
            root=episode.root.round(6).tolist(),
        )
        return episode

    def _ask(self, episode: _Episode, obs: Any, state: State) -> None:
        """Answers the pilot for the rows just played, and waits for the next."""
        trace = np.array(episode.trace) if episode.trace else None
        targets = self.far.next_targets(state, partial(self._look, episode, obs, state), trace)
        episode.ended = targets is None
        episode.targets = np.empty((0, TARGET_WIDTH)) if targets is None else targets
        episode.at = 0
        episode.trace = []

    def _next_row(self, episode: _Episode, state: State) -> np.ndarray:
        if not episode.ended:
            episode.held = episode.targets[episode.at]
            episode.at += 1
        elif episode.held is None and state.readable:
            episode.held = self._holding(state)
        return np.zeros(TARGET_WIDTH) if episode.held is None else episode.held

    def _holding(self, state: State) -> np.ndarray:
        """The row that asks the arm to stay as this reading has it."""
        arm = state.tool if self.action_space == "abs_ik" else state.q
        return np.append(arm, 1.0 if state.gripper > 0.5 else 0.0)

    # ── what is read ─────────────────────────────────────────────────────────────────────────

    def _read(self, obs: Mapping[str, Any], steps: int) -> State:
        terms = obs["proprio_obs"]
        place, turn, joints, gripper = (
            self._to_numpy(terms[name]).astype(np.float64)
            for name in ("ee_pos", "ee_quat", "arm_joint_pos", "gripper_pos")
        )
        return State(
            t=steps * self.step_s,
            steps=steps,
            tool=np.concatenate((place, turn)),
            q=joints,
            gripper=float(gripper[0]),
        )

    def _root(self) -> np.ndarray:
        scene = self._env.scene
        body = scene["robot"].data
        place = self._to_numpy(body.root_pos_w) - self._to_numpy(scene.env_origins)
        turn = self._to_numpy(quat_isaaclab_to_wxyz(body.root_quat_w))
        return np.concatenate((place, turn)).astype(np.float64)

    def _look(
        self, episode: _Episode, obs: Any, state: State, names: Sequence[str] | None
    ) -> list[Camera]:
        """The far end's `Look`: these cameras off the GPU, or all of them."""
        images = obs["image_obs"]
        wanted = [c for c in self.rig if names is None or c.spec.name in names]
        seen = [self._camera(camera, images, episode.root, state) for camera in wanted]
        episode.looks += 1
        if episode.looks <= LOOKS_SAID:
            for camera, picture in zip(wanted, seen, strict=True):
                self._say_camera(camera, picture, images, episode.root)
        return seen

    def _camera(self, camera: RigCamera, images: Any, root: np.ndarray, state: State) -> Camera:
        name = camera.spec.name
        depth = self._to_numpy(images[f"{name}_depth"])[..., 0]
        return Camera(
            name=name,
            rgb=self._to_numpy(images[name]),
            # RoboLab answers zeros until the renderer has drawn once, and nothing is ever at the
            # lens itself, so a zero is no reading
            depth=np.where(depth > 0, depth, np.inf).astype(np.float32),
            k=self._to_numpy(images[f"{name}_K"]).astype(np.float64),
            pose=(
                self._pose_by_terms(name, images, root)
                if camera.mount is None
                else _pose_on(state.tool, camera.mount)
            ),
        )

    def _pose_by_terms(self, name: str, images: Any, root: np.ndarray) -> np.ndarray:
        """A camera's pose in the robot-root frame by RoboLab's own two terms."""
        place = self._to_numpy(images[f"{name}_pos"]).astype(np.float64)
        turn = self._to_numpy(images[f"{name}_quat"]).astype(np.float64)
        try:
            back = geometry.conjugate(geometry.unit(root[3:]))
            return geometry.camera_from_opengl(
                geometry.matrix(back) @ (place - root[:3]), geometry.multiply(back, turn)
            )
        except ValueError:
            return np.full((4, 4), math.nan)

    def _say_camera(
        self, camera: RigCamera, picture: Camera, images: Any, root: np.ndarray
    ) -> None:
        """What Gate 0 has to see of a camera: its lens, whether there is depth, and for one the
        arm carries how far RoboLab's own terms are from where it was worked out to be."""
        hit = picture.depth[np.isfinite(picture.depth)]
        facts: dict[str, Any] = {
            "name": picture.name,
            "size": [camera.spec.width, camera.spec.height],
            "k": picture.k.round(3).tolist(),
            "position": picture.pose[:3, 3].round(4).tolist(),
            "depth_share": round(hit.size / max(1, picture.depth.size), 4),
            "depth_m": [round(float(hit.min()), 4), round(float(hit.max()), 4)] if hit.size else [],
        }
        if camera.mount is not None:
            theirs = self._pose_by_terms(picture.name, images, root)
            facts["term_off_m"] = round(
                float(np.linalg.norm(theirs[:3, 3] - picture.pose[:3, 3])), 4
            )
        say("camera", **facts)


def _pose_on(carrier: np.ndarray, mount: np.ndarray) -> np.ndarray:
    """The pose of a camera that hangs by `mount` on a body whose pose is `carrier`."""
    try:
        return geometry.camera_from_opengl(
            carrier[:3] + geometry.matrix(carrier[3:]) @ mount[:3],
            geometry.multiply(geometry.unit(carrier[3:]), geometry.unit(mount[3:])),
        )
    except ValueError:
        return np.full((4, 4), math.nan)


_UNUSED = "RoboglotClient answers `infer` itself: the far end is asked for targets and not queried"


__all__ = [
    "CHECKOUT",
    "STEP_S",
    "FarEnd",
    "RigCamera",
    "RoboglotClient",
    "rig_of",
    "say",
    "write_ready",
]
