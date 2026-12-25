"""RoboLab's half of the far end without RoboLab: `bridge/robolab/`, held to stand-ins.

None of it has met the simulator yet. The stand-ins have the names, the signatures, the shapes and
the order of calls of RoboLab at 364f1b88, written from reading it, so that a call made too early
or a term read in the wrong shape fails here. `ROBOLAB_SRC=<a checkout of RoboLab>` holds them to
its source once more, by reading it and never by importing it.

The stand-ins follow robolab/eval/base_client.py, episode.py and runner.py, and in a few lines
robolab/core and robolab/registrations, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES,
Apache-2.0, some lines word for word.

What flies in these tests is the far end itself, under RoboLab's loop as the stand-in has it, with a
pilot on a socket. The robot stops a little short of where it is told, in joints as in poses, so
what was commanded and what was read are never the same number. The same file runs under the
simulator's own Python, where there is no Roboglot: `ROBOGLOT_PY311=<python 3.11 with numpy and
pytest>` runs it there too."""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import importlib
import importlib.util
import inspect
import json
import os
import runpy
import socket
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.support import HANG_S, until

REPO = Path(__file__).resolve().parents[1]
BRIDGE = REPO / "bridge" / "robolab"

TASK, OTHER_TASK = "OneTask", "OtherTask"
WORDS = {"default": "do the thing", "vague": "do it", "specific": "do exactly the thing"}
STEP_S = 8 / 120

SHOULDER, WRIST = "over_shoulder_left_camera", "wrist_cam"
RIGHT = "over_shoulder_right_camera"
WIDE, HIGH = 16, 9
"""The pictures here are an eightieth as wide as RoboLab's, which are 1280 by 720."""
SHOULDER_AT = ((0.05, 0.57, 0.66), (-0.393, -0.195, 0.399, 0.805))
RIGHT_AT = ((0.05, -0.57, 0.66), (0.805, 0.399, -0.195, -0.393))
WRIST_ON = ((0.011, -0.031, -0.074), (-0.420, 0.570, 0.576, -0.409))
"""Where RoboLab puts its cameras, in its environment's frame and on the gripper's base."""
VIEWS = {"wrist,left": [SHOULDER, WRIST], "wrist,left,right": [SHOULDER, RIGHT, WRIST]}
"""What `--views` takes, and the cameras each has, in the order of RoboLab's presets. The first is
RoboLab's own default."""
TWO, THREE = VIEWS
BASE_LINK = "{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85/base_link"

DOWN = (0.7071067811865476, 0.0, 0.7071067811865476, 0.0)
START = np.array([0.45, 0.02, 0.35, *DOWN])
START_Q = np.array([0.1, -0.6, 0.2, -2.2, 0.3, 1.6, 0.4])
SHORT = np.array([0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.0])
SHORT_Q = 0.002
"""How far from where it was told the arm stops: a pose, and each joint."""
SPACES = ("joint", "abs_ik")
"""What the arm is commanded, RoboLab's own default first."""

RATE_LIMITER = "/app/runLoops/main/rateLimitEnabled"
HANG_DETECTOR = "/app/hangDetector/enabled"
"""Kit's own names for the two settings, written out here so that a slip in run.py's shows."""

OURS = ("farend", "roboglot_robolab_client", "roboglot_robolab_run")
"""What the bridge's files are imported as."""


# ── poses, worked out here and not by the far end's own geometry ─────────────────────────────


def rotation(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """A quaternion's matrix by Rodrigues' formula."""
    w, *u = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.stack([v + 2 * np.cross(u, np.cross(u, v) + w * v) for v in np.eye(3)], axis=1)


def after(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """The quaternion of `b` and then `a`."""
    w, x, y, z = a
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]]) @ np.array(b)


def placed(at: Sequence[float] | np.ndarray, turn: Sequence[float] | np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation(turn), at
    return out


LOOKS_AHEAD = np.diag([1.0, -1.0, -1.0, 1.0])
"""From a camera's axes as OpenGL has them, x right, y up and looking back along z, to the wire's:
x right, y down, z ahead."""


def hand(q: np.ndarray) -> np.ndarray:
    """Where the arm here has its hand with these joints. It is made up, and no arm's: the first
    three move it a metre a radian, and the last turns it."""
    *moved, _, _, _, turned = q - START_Q
    half = np.array([np.cos(turned / 2), 0.0, np.sin(turned / 2), 0.0])
    return np.concatenate((START[:3] + moved, after(START[3:], half)))


def rows(
    count: int, *, closed: float = 0.0, ahead: float = 0.0, space: str = SPACES[0]
) -> np.ndarray:
    """A chunk of targets, the first number of each a hundredth on from the one before."""
    start = START_Q if space == "joint" else START
    first = start[0] + ahead + 0.01 * np.arange(1, count + 1)
    return np.column_stack([first, np.tile([*start[1:], closed], (count, 1))])


# ── stand-ins for RoboLab, each under the name and with the signature it has there ───────────


class OnTheCard:
    """A batched tensor as RoboLab's terms hold it: no array until it is copied off the card, and
    each copy is written down by name."""

    def __init__(self, values: Any, name: str, copied: list[str], here: bool = False) -> None:
        self.values = np.asarray(values)
        self.name = name
        self.copied = copied
        self.here = here

    def __getitem__(self, at: Any) -> OnTheCard:
        return OnTheCard(self.values[at], self.name, self.copied, self.here)

    def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise TypeError("can't convert cuda:0 device type tensor to numpy")

    def detach(self) -> OnTheCard:
        return self

    def cpu(self) -> OnTheCard:
        self.copied.append(self.name)
        return OnTheCard(self.values.copy(), self.name, self.copied, here=True)

    def numpy(self) -> np.ndarray:
        assert self.here, f"{self.name} is still on the card"
        return self.values


class TrackedInstructionFields(dict):
    """An instruction's wordings, and which of them were read."""

    def __init__(self, fields: dict[str, str]) -> None:
        super().__init__(fields)
        self._used: set[str] = set()

    def __getitem__(self, key: str) -> str:
        self._used.add(key)
        return dict.__getitem__(self, key)

    def items(self) -> Any:
        self._used.update(self)
        return dict.items(self)

    def values(self) -> Any:
        self._used.update(self)
        return dict.values(self)

    @property
    def instruction_fields(self) -> list[str]:
        return list(self)

    @property
    def instruction_fields_used(self) -> list[str]:
        return [key for key in self if key in self._used]


def instruction_text(instruction: Any) -> str:
    if isinstance(instruction, str):
        return instruction
    return instruction["default" if "default" in instruction else next(iter(instruction))]


def quat_isaaclab_to_wxyz(value: Any, *, uses_xyzw: bool | None = None) -> Any:
    return value


class InferenceClient(ABC):
    open_loop_horizon: int | None = 1

    def __init__(self) -> None:
        self._chunks: dict[int, Any] = {}
        self._counters: dict[int, int] = {}
        self._eval_episode_idx: int = 0
        self._prepared_episode_idx: int | None = None

    def prepare_episode(self, episode_idx: int, available_context: Any) -> None:
        if self._prepared_episode_idx is not None:
            if self._prepared_episode_idx == episode_idx:
                return
            raise RuntimeError("cannot prepare another episode before resetting the policy client")
        self.begin_episode(episode_idx)
        asked = self.requested_context_fields(tuple(available_context), episode_idx=episode_idx)
        assert not asked, "it takes what it was given ahead of the episode through add_context"
        self._prepared_episode_idx = episode_idx

    def begin_episode(self, episode_idx: int) -> None:
        self._eval_episode_idx = episode_idx

    def requested_context_fields(self, available_fields: Any, *, episode_idx: int) -> Any:
        return ()

    def infer(self, obs: Any, instruction: Any, *, env_id: int = 0) -> dict:
        raise AssertionError("the base class's own infer asks the four hooks")

    def infer_batch(self, obs: Any, instruction: Any, *, env_ids: list[int]) -> dict[int, dict]:
        return {env_id: self.infer(obs, instruction, env_id=env_id) for env_id in env_ids}

    def reset(self, *, env_id: int | None = None) -> None:
        if env_id is None:
            self._prepared_episode_idx = None

    def close(self) -> None:
        return None

    @abstractmethod
    def _extract_observation(self, raw_obs: Any, *, env_id: int = 0) -> dict: ...

    @abstractmethod
    def _pack_request(self, extracted_obs: dict, instruction: Any) -> Any: ...

    @abstractmethod
    def _query_server(self, request: Any) -> Any: ...

    @abstractmethod
    def _unpack_response(self, response: Any) -> np.ndarray: ...

    @staticmethod
    def _to_numpy(value: Any, env_id: int = 0) -> np.ndarray:
        if hasattr(value, "detach"):
            return value[env_id].detach().cpu().numpy()
        array = np.asarray(value)
        return array[env_id] if array.ndim > 0 else array


def run_episode(
    env,
    env_cfg,
    episode,
    client,
    *,
    headless=False,
    save_videos=True,
    video_mode="all",
    enable_gt_state=False,
):
    """RoboLab's own call for call, but for its videos, its timing and what it draws."""
    obs, _ = env.reset()
    obs, _ = env.reset()
    max_steps = env.max_episode_length
    instruction = TrackedInstructionFields(env_cfg.instruction)
    client.prepare_episode(episode, instruction)
    env.recorder_manager.set_hdf5_file(f"run_{episode}.hdf5")
    for env_id in range(env.num_envs):
        env.recorder_manager.set_episode_index(env_id, env_ids=[env_id])
    try:
        for _ in range(max_steps):
            actions = np.zeros((env.num_envs, env.action_manager.total_action_dim), np.float32)
            active_env_ids = list(env.active_env_ids)
            rets = client.infer_batch(obs, instruction, env_ids=active_env_ids)
            if set(rets) != set(active_env_ids):
                raise ValueError("Policy must return one result for every active environment")
            for env_id in sorted(rets):
                assert rets[env_id]["action"].shape == actions[env_id].shape
                actions[env_id] = rets[env_id]["action"]
                assert rets[env_id]["viz"] is None, "it is drawn in a window"
            obs, _, _, _, _ = env.step(actions)
            if env.all_terminated:
                break
    finally:
        # RoboLab logs what this raises and goes on, which would hide it here
        client.reset()
    env_results = env.get_env_results()
    for result in env_results:
        result["instruction_fields"] = instruction.instruction_fields
        result["instruction_fields_used"] = instruction.instruction_fields_used
    return env_results, [], {}


def run_evaluation(args, *, policy, client_factory, episode_runner=None):
    """RoboLab's own call for call, but for what it prints and its choice of what is left to run."""
    import robolab.constants
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.eval.summarize import summarize_run

    if episode_runner is None:
        episode_runner = run_episode
    output_dir = os.path.join(robolab.constants.PACKAGE_DIR, "output", args.output_folder_name)
    os.makedirs(output_dir, exist_ok=True)
    for task_env in get_envs(task=args.task):
        env, env_cfg = create_env(
            task_env,
            device=args.device,
            seed=args.seed,
            num_envs=args.num_envs,
            instruction_type=args.instruction_type,
            policy=policy,
            renderer=args.renderer,
            rendering_mode=args.rendering_type,
            events=args.init_pose_noise,
        )
        client = None
        try:
            client = client_factory(args)
            for run_idx in range(args.run_index_offset, args.run_index_offset + args.num_runs):
                has_gui = env.sim.has_gui
                env.run_index = run_idx
                env_results, _, _ = episode_runner(
                    env=env,
                    env_cfg=env_cfg,
                    episode=run_idx,
                    client=client,
                    save_videos=args.video_mode != "none",
                    video_mode=args.video_mode,
                    headless=not has_gui(),
                    enable_gt_state=args.enable_gt_state,
                )
                summarize_run(output_dir, task_env, run_idx, policy, env_results)
                env.reset_eval_state()
        finally:
            try:
                if client is not None:
                    client.close()
            finally:
                env.close()


DEFAULT_TASK_SUBFOLDERS = ["benchmark"]


def add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    unit = _unit_interval
    parser.add_argument("--num-envs", "--num_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", nargs="+", default=None)
    parser.add_argument("--tag", nargs="+", default=None)
    parser.add_argument("--task-dirs", "--task_dirs", nargs="+", default=DEFAULT_TASK_SUBFOLDERS)
    parser.add_argument("--num-runs", "--num_runs", type=int, default=1)
    parser.add_argument("--run-index-offset", "--run_index_offset", type=int, default=0)
    parser.add_argument(
        "--num-episodes-adaptive", "--num_episodes_adaptive", type=int, default=None
    )
    parser.add_argument("--ci-pp-width", "--ci_pp_width", type=unit, default=0.14)
    parser.add_argument(
        "--enable-subtask",
        "--enable_subtask",
        dest="enable_subtask",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--disable-subtask", "--disable_subtask", dest="enable_subtask", action="store_false"
    )
    parser.add_argument("--enable-gt-state", "--enable_gt_state", action="store_true")
    parser.add_argument("--output-folder-name", "--output_folder_name", type=str, default=None)
    parser.add_argument("--instruction-type", "--instruction_type", nargs="+", default=None)
    parser.add_argument(
        "--video-mode",
        "--video_mode",
        type=str,
        default="all",
        choices=["all", "viewport", "sensor", "none"],
    )
    parser.add_argument(
        "--renderer", type=str, default="realtime", choices=["realtime", "pathtracing"]
    )
    parser.add_argument(
        "--rendering-type",
        "--rendering_type",
        type=str,
        default=None,
        choices=["performance", "balanced", "quality"],
    )
    parser.add_argument(
        "--init-pose-noise", "--init_pose_noise", type=float, nargs="+", default=None
    )
    parser.add_argument("--init-pose-objects", "--init_pose_objects", nargs="+", default=None)
    parser.add_argument(
        "--init-pose-workspace", "--init_pose_workspace", type=float, nargs=4, default=None
    )


_unit_interval = float


def config_class(name: str, **fields: Any) -> type:
    """A class as Isaac Lab's `configclass` makes one: each instance has its own copy of what the
    class was given, and copies it as it is made."""

    def __init__(self: Any) -> None:
        for field, value in fields.items():
            setattr(self, field, copy.deepcopy(value))

    return type(name, (), {"__init__": __init__})


def camera(prim_path: str, at: Any = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0))) -> SimpleNamespace:
    pos, rot = at
    return SimpleNamespace(
        prim_path=prim_path,
        height=HIGH,
        width=WIDE,
        data_types=["rgb"],
        offset=SimpleNamespace(pos=pos, rot=rot, convention="opengl"),
    )


def with_depth(camera_cfg_cls):
    given = vars(camera_cfg_cls())
    for config in given.values():
        config.data_types = [*config.data_types, "depth"]
    return config_class(f"{camera_cfg_cls.__name__}WithDepth", **given)


def auto_register_droid_envs(
    task_dirs=DEFAULT_TASK_SUBFOLDERS,
    lighting_intensity=None,
    task=None,
    cameras=None,
    randomize_background=False,
    background_seed=None,
    viewport_camera=None,
    lazy_sensor_update=True,
    object_state_obs=False,
    lighting_selection=None,
):
    from robolab.core.environments.factory import auto_discover_and_create_cfgs

    auto_discover_and_create_cfgs(
        **_the_scene(task, cameras), actions_cfg="joint", lazy_sensor_update=lazy_sensor_update
    )


def auto_register_droid_abs_ik_envs(
    task_dirs=DEFAULT_TASK_SUBFOLDERS,
    task=None,
    cameras=None,
    randomize_background=False,
    background_seed=None,
    env_postfix="",
    lighting_selection=None,
):
    from robolab.core.environments.factory import auto_discover_and_create_cfgs

    auto_discover_and_create_cfgs(**_the_scene(task, cameras), actions_cfg="abs_ik")


def _the_scene(task: str | list[str], cameras: list[type]) -> dict[str, Any]:
    """What both registrations make of a list of cameras. The wrist's is on the robot already, and
    is known from the others by being that very class."""
    from robolab.robots.droid import DroidCfg, WristCameraCfg

    viewport = config_class("Viewport", viewport=camera("{ENV_REGEX_NS}/viewport"))
    return {
        "tasks": [task] if isinstance(task, str) else task,
        "observations_cfg": {k: v for made in cameras for k, v in vars(made()).items()},
        "robot_cfg": DroidCfg,
        "camera_cfg": [*(c for c in cameras if c is not WristCameraCfg), viewport],
    }


class Unread(dict):
    """An observation that is nobody's business on this side of the wire."""

    def __getitem__(self, key: str) -> Any:
        raise AssertionError(f"{key} was read")

    get = items = values = __getitem__


class Env:
    """What RoboLab's loop and the bridge touch of an environment, and a robot in it that goes where
    it is told but for `SHORT`."""

    num_envs = 1
    device = "cuda:0"

    def __init__(self, world: RoboLab, made: dict[str, Any]) -> None:
        self.world = world
        self.space = made["actions_cfg"]
        self.step_dt = STEP_S
        self.max_episode_length = world.limit
        self.lasts = world.lasts
        self.put_back_at = world.put_back_at
        self.copied: list[str] = []
        """Every term that left the card, as `group/term`."""
        self.commanded: list[np.ndarray] = []
        self.limited: list[Any] = []
        """What Kit's limiter was set to at each step."""
        self.resets = 0
        self.run_index = -1
        self.frozen = False
        self.sim = SimpleNamespace(has_gui=lambda: False)
        self.action_manager = SimpleNamespace(total_action_dim=8)
        self.recorder_manager = SimpleNamespace(
            set_hdf5_file=lambda filename: None, set_episode_index=lambda index, env_ids: None
        )
        self.scene = _Scene(robot=SimpleNamespace(data=SimpleNamespace()))
        self.scene.env_origins = self._card("scene/env_origins", world.origin)
        body = self.scene["robot"].data
        body.root_pos_w = self._card("scene/root_pos_w", world.origin + world.root[:3])
        body.root_quat_w = self._card("scene/root_quat_w", world.root[3:])
        body.joint_pos = np.array([[*START_Q, *np.zeros(6)]], dtype=np.float32)

        self.observed = made["observations_cfg"]
        in_the_scene = {k: v for c in made["camera_cfg"] for k, v in vars(c()).items()}
        assert WRIST not in in_the_scene, "it would be made before the arm it hangs on"
        renders = {**in_the_scene, **vars(made["robot_cfg"]())}
        contact = SimpleNamespace(cfg=SimpleNamespace())  # a sensor that draws nothing
        cameras = {name: SimpleNamespace(cfg=config) for name, config in renders.items()}
        self.scene.sensors = {"contact": contact, **cameras}
        lazy = made.get("lazy_sensor_update", True)
        self.has_depth = {k for k, v in renders.items() if "depth" in v.data_types and not lazy}
        # Where each camera is, the place in the environment's frame and the turn in the world's.
        # Isaac Lab writes it down as it makes the camera, and for these never again.
        root, start, (on, turned) = placed(world.root[:3], world.root[3:]), START, WRIST_ON
        carried = root @ placed(start[:3], start[3:]) @ np.array([*on, 1.0])
        self.cameras_at = {
            SHOULDER: SHOULDER_AT,
            RIGHT: RIGHT_AT,
            WRIST: (carried[:3], after(world.root[3:], after(start[3:], turned))),
        }
        self._start()

    def _start(self) -> None:
        self.steps = 0
        self.tool, self.q, self.closure = START, START_Q, self.world.closure

    def _card(self, name: str, values: Any) -> OnTheCard:
        batch = np.asarray(values)[None]
        if batch.dtype != np.uint8:
            batch = batch.astype(np.float32)
        return OnTheCard(batch, name, self.copied)

    def reset(self) -> tuple[Any, dict]:
        self.resets += 1
        self._start()
        return self._observe(), {}

    def step(self, action: np.ndarray) -> tuple[Any, None, None, None, dict]:
        assert action.shape == (1, 8) and action.dtype == np.float32
        if self.world.given is not None:
            assert self.world.given.acquire(timeout=HANG_S), "it hung for as long as a test may"
        if self.steps + 1 == self.world.breaks_at:
            raise RuntimeError("the physics is gone")
        self.commanded.append(action[0].copy())
        self.limited.append(self.world.settings.get(RATE_LIMITER))
        told = action[0].astype(np.float64)
        if self.space == "abs_ik":
            self.tool = told[:7] + SHORT
        else:
            self.q = told[:7] + SHORT_Q
            self.tool = hand(self.q)
        self.closure = 0.75 if told[7] > 0.5 else 0.0
        self.steps += 1
        if self.steps == self.put_back_at:
            # `RobolabEnv._reset_idx` resets everything, its count of the steps too, and the loop
            # that is stepping it hears nothing of that
            self.put_back_at = 0
            self._start()
        self.frozen = self.steps >= min(self.lasts, self.max_episode_length)
        return self._observe(), None, None, None, {}

    def _observe(self) -> dict[str, Any]:
        unread = np.nan if self.steps in self.world.blind else 0.0
        proprio = {
            "arm_joint_pos": self.q + unread,
            "gripper_pos": np.array([self.closure + unread]),
            "ee_pos": self.tool[:3] + unread,
            "ee_quat": self.tool[3:] + unread,
        }
        image: dict[str, Any] = {}
        for name, config in self.observed.items():
            shape = (config.height, config.width)
            image[name] = np.full((*shape, 3), self.steps % 256, dtype=np.uint8)
            image[name][-1, -1] += 1  # each of one single colour, they would be no pictures
            if "depth" not in config.data_types:
                continue
            depth = np.full((*shape, 1), 0.5 + 0.01 * self.steps if name in self.has_depth else 0.0)
            depth[0, :2, 0] = 0.0, np.inf  # nothing drawn there yet, and nothing hit
            place, turn = self.cameras_at[name]
            image[f"{name}_depth"] = depth
            image[f"{name}_pos"] = np.array(place)
            image[f"{name}_quat"] = np.array(turn) / np.linalg.norm(turn)
            image[f"{name}_K"] = np.array([[10.0, 0, WIDE / 2], [0, 11.0, HIGH / 2], [0, 0, 1]])
        if self.steps in self.world.unseen:
            image.clear()
        self.obs_buf = {
            "image_obs": {k: self._card(f"image_obs/{k}", v) for k, v in image.items()},
            "proprio_obs": {k: self._card(f"proprio_obs/{k}", v) for k, v in proprio.items()},
            "viewport_cam": Unread(),
            "object_state_obs": Unread(),
            "gt_state": Unread(),
        }
        return self.obs_buf

    @property
    def active_env_ids(self) -> list[int]:
        return [] if self.frozen else [0]

    @property
    def all_terminated(self) -> bool:
        return self.frozen

    def get_env_results(self) -> list[dict]:
        success, step = (self.steps == self.lasts, self.steps) if self.frozen else (None, None)
        return [{"env_id": 0, "success": success, "step": step}]

    def reset_eval_state(self) -> None:
        self.frozen = False

    def close(self) -> None:
        self.world.closed.append("env")


class _Scene(dict):
    env_origins: OnTheCard
    sensors: dict[str, SimpleNamespace]


class RoboLab:
    """The stand-ins as Python's modules, what a test sets of them first, and what they saw."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.lasts = 10_000
        """The step that ends an episode, as if its task were done."""
        self.limit = 10_000
        self.breaks_at = 0
        """The step at which the simulator raises."""
        self.put_back_at = 0
        """The step, 1 or 2, whose end of the episode RoboLab takes for a slip of the physics."""
        self.blind: Sequence[int] = ()
        """The steps after which no reading is a number."""
        self.unseen: Sequence[int] = ()
        """The steps after which RoboLab has no picture to give."""
        self.given: threading.Semaphore | None = None
        """The steps the simulator has left before it hangs, where a test gives it them."""
        self.closure = 0.0
        """How far the gripper is closed as an episode begins."""
        self.root = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.origin = np.zeros(3)
        self.refuses: Exception | None = None
        """What the factory raises when it is asked to register."""
        self.no_launch: Exception | None = None
        self.at_loading: Callable[[], Any] = lambda: None
        """Asked as each environment is made, and its answers are `while_loading`."""
        self.while_loading: list[Any] = []

        self.settings: dict[str, Any] = {}
        """Kit's."""
        self.registered: dict[str, dict[str, Any]] = {}
        self.envs: list[Env] = []
        self.launched: list[dict[str, Any]] = []
        self.command_lines: list[list[str]] = []
        """What stood on the command line where Isaac Lab's launcher reads it for itself."""
        self.closed: list[str] = []
        self.running: list[Flight | Program] = []
        self.modules = self._as_modules()

    def factory(self, task_dir=None, **kwargs):
        if self.refuses is not None:
            raise self.refuses
        self.registered.update(dict.fromkeys(kwargs["tasks"], kwargs))

    def create_env(
        self,
        scene,
        device="cuda:0",
        seed=0,
        num_envs=1,
        env_spacing=None,
        eye=None,
        lookat=None,
        use_fabric=True,
        events=None,
        instruction_type=None,
        policy=None,
        renderer="realtime",
        rendering_mode=None,
    ):
        # Isaac Sim 5.0 does this each time it is told the length of a frame, where its own loop
        # runner is not loaded, and it is told with every environment
        self.settings[RATE_LIMITER] = True
        self.while_loading.append(self.at_loading())
        made = self.registered[scene]
        self.envs.append(Env(self, made))
        lazy = made.get("lazy_sensor_update", True)
        return self.envs[-1], SimpleNamespace(
            instruction=dict(WORDS), scene=SimpleNamespace(lazy_sensor_update=lazy)
        )

    def summarize_run(
        self, folder: str, task_env: str, run_idx: int, policy: str, env_results: list[dict]
    ) -> None:
        with open(os.path.join(folder, "episode_results.jsonl"), "a", encoding="utf-8") as f:
            for result in env_results:
                row = {"env_name": task_env, "episode": run_idx, "policy": policy, **result}
                f.write(json.dumps(row) + "\n")

    def _as_modules(self) -> dict[str, ModuleType]:
        world = self
        wrist = camera(f"{BASE_LINK}/wrist_cam", WRIST_ON)
        left, right = (
            config_class(made, **{name: camera(f"{{ENV_REGEX_NS}}/{name}", at)})
            for made, name, at in (
                ("OverShoulderLeftCameraCfg", SHOULDER, SHOULDER_AT),
                ("OverShoulderRightCameraCfg", RIGHT, RIGHT_AT),
            )
        )
        wrist_class = config_class("WristCameraCfg", wrist_cam=wrist)
        droid_class = config_class("DroidCfg", wrist_cam=wrist)

        class App:
            def close(self) -> None:
                world.closed.append("app")  # from which Isaac Sim 5.0 may never come back

        class AppLauncher:
            def __init__(self, launcher_args: argparse.Namespace) -> None:
                if world.no_launch is not None:
                    raise world.no_launch
                world.launched.append(dict(vars(launcher_args)))
                for word in launcher_args.kit_args.split():
                    setting, value = word.removeprefix("--").split("=")
                    world.settings[setting] = {"true": True, "false": False}[value]
                self.app = App()

            @staticmethod
            def add_app_launcher_args(parser: argparse.ArgumentParser) -> None:
                world.command_lines.append(list(sys.argv))
                parser.add_argument("--headless", action="store_true", default=False)
                parser.add_argument("--enable_cameras", action="store_true", default=False)
                parser.add_argument("--device", type=str, default="cuda:0")
                parser.add_argument("--kit_args", type=str, default="")

        settings = SimpleNamespace(get=self.settings.get, set_bool=self.settings.__setitem__)
        held: dict[str, dict[str, Any]] = {
            "cv2": {},
            "carb.settings": {"get_settings": lambda: settings},
            "isaaclab.app": {"AppLauncher": AppLauncher},
            "robolab.constants": {
                "PACKAGE_DIR": str(self.folder / "RoboLab"),
                "TASK_DIR": str(self.folder / "RoboLab" / "robolab" / "tasks"),
                "ENABLE_SUBTASK_PROGRESS_CHECKING": None,
                "set_output_dir": lambda path: None,
            },
            "robolab.core.environments.factory": {
                "auto_discover_and_create_cfgs": self.factory,
                "get_envs": lambda task=None, env=None, tag=None: list(task or self.registered),
            },
            "robolab.core.environments.runtime": {"create_env": self.create_env},
            "robolab.core.task.instruction": {"instruction_text": instruction_text},
            "robolab.core.utils.isaaclab_compat": {"quat_isaaclab_to_wxyz": quat_isaaclab_to_wxyz},
            "robolab.eval.base_client": {"InferenceClient": InferenceClient},
            "robolab.eval.episode": {"run_episode": run_episode},
            "robolab.eval.runner": {
                "add_common_eval_args": add_common_eval_args,
                "run_evaluation": run_evaluation,
            },
            "robolab.eval.summarize": {"summarize_run": self.summarize_run},
            "robolab.registrations.droid.auto_env_registrations_abs_ik": {
                "auto_register_droid_abs_ik_envs": auto_register_droid_abs_ik_envs
            },
            "robolab.registrations.droid.auto_env_registrations_jointpos": {
                "auto_register_droid_envs": auto_register_droid_envs
            },
            "robolab.registrations.droid.camera_presets": {
                "WRIST_LEFT": [left, wrist_class],
                "WRIST_LEFT_RIGHT": [left, right, wrist_class],
            },
            "robolab.robots.droid": {
                "_WRIST_CAM": wrist,
                "WristCameraCfg": wrist_class,
                "DroidCfg": droid_class,
            },
            "robolab.variations.camera": {"with_depth": with_depth},
        }
        made: dict[str, ModuleType] = {}
        for whole, contents in held.items():
            parts = whole.split(".")
            for depth in range(1, len(parts) + 1):
                name = ".".join(parts[:depth])
                if name not in made:
                    made[name] = ModuleType(name)
                    made[name].__path__ = []  # so that Python takes it for a package
                    if depth > 1:
                        setattr(made[".".join(parts[: depth - 1])], parts[depth - 1], made[name])
            vars(made[whole]).update(contents)
        origin = self.folder / "RoboLab" / "robolab" / "__init__.py"
        made["robolab"].__spec__ = ModuleSpec("robolab", None, origin=str(origin))
        return made

    # ── the bridge's own files, over these ───────────────────────────────────────────────────

    def load(self) -> None:
        """Imports the bridge as its own process would."""
        self.client: Any = importlib.import_module("roboglot_robolab_client")
        spec = importlib.util.spec_from_file_location("roboglot_robolab_run", BRIDGE / "run.py")
        assert spec is not None and spec.loader is not None
        self.run: Any = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.run)
        # by the name the simulator's process has for it: the client has just loaded it by path
        if self.client is not None:
            from farend import server
            from farend import wirecodec as wire
        self.server, self.wire = server, wire

    def fly(self, **kwargs: Any) -> Flight:
        return Flight(self, **kwargs)


class Running(threading.Thread):
    """Something the engine does, on a thread of its own."""

    def __init__(self, what: Callable[[], Any]) -> None:
        super().__init__(name="engine", daemon=True)
        self.what = what
        self.came: Any = None
        self.failed: BaseException | None = None
        self.start()

    def run(self) -> None:
        try:
            self.came = self.what()
        except BaseException as e:
            self.failed = e

    def done(self) -> Any:
        """What came of it, once it has ended."""
        self.join(HANG_S)
        assert not self.is_alive(), "the engine is still standing somewhere"
        if self.failed is not None:
            raise self.failed
        return self.came


class Pilot:
    """The other end of the wire, a request at a time."""

    def __init__(self, wire: Any, port: int, role: str = "pilot") -> None:
        self.wire = wire
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=HANG_S)
        self.id = 0
        self.welcome = self.ask("hello", wire=wire.WIRE, role=role, who="a test")

    def ask(self, kind: str, arrays: Any = None, **header: Any) -> Any:
        self.id += 1
        self.sock.sendall(self.wire.encode(kind, self.id, header, arrays))
        answer = self.wire.receive(self.sock)
        assert answer is not None and answer.id == self.id, answer
        return answer

    def status(self) -> Any:
        return self.wire.Status.from_header(self.ask("status").header)

    def sees(self, episode: int) -> Any:
        """The status once the engine stands waiting in this episode."""
        found: list[Any] = []

        def there() -> bool:
            found.append(self.status())
            return found[-1].waiting and found[-1].episode == episode

        until(there, HANG_S, what=f"episode {episode} did not begin")
        return found[-1]

    def act(self, episode: int, targets: Any) -> SimpleNamespace:
        answer = self.ask("act", {"targets": np.array(targets, np.float64)}, episode=episode)
        assert answer.kind == "played", answer
        return SimpleNamespace(
            count=answer.header["played"],
            over=answer.header["over"],
            state=answer.array("state", (17,)),
            trace=answer.array("trace", (None, 17)),
        )

    def look(self, episode: int, cameras: list[str] | None = None) -> dict[str, Any]:
        answer = self.ask("observe", episode=episode, cameras=cameras)
        assert answer.kind == "observation", answer
        return {seen.name: seen for seen in self.wire.cameras_in(answer)}

    def end(self, episode: int) -> None:
        assert self.ask("end", episode=episode, why="done").kind == "ended"

    def close(self) -> None:
        self.sock.close()


class Flight:
    """RoboLab's loop over one task's runs through `fly`, and a pilot beside it."""

    def __init__(
        self,
        world: RoboLab,
        *,
        runs: Sequence[int] = (0,),
        action_space: str = SPACES[0],
        views: str = TWO,
    ) -> None:
        cameras = world.run.register(action_space, views, task=[TASK], task_dirs=["benchmark"])
        self.world = world
        self.env, self.env_cfg = world.create_env(TASK)
        self.log = world.folder / "farend.jsonl"
        rig = world.client.rig_of(cameras)
        self.far = world.client.FarEnd(
            engine="robolab",
            action_space=action_space,
            step_s=world.client.STEP_S,
            cameras=[one.spec for one in rig],
            log=self.log,
        )
        self.client = world.client.RoboglotClient(self.far, rig, action_space=action_space)
        self.far.start()
        world.running.append(self)
        self.pilot = Pilot(world.wire, self.far.port)
        self.engine = Running(lambda: [self._run(run) for run in runs])

    def _run(self, run: int) -> Any:
        played = self.world.run.fly(
            env=self.env,
            env_cfg=self.env_cfg,
            episode=run,
            client=self.client,
            save_videos=True,
            video_mode="all",
            headless=True,
            enable_gt_state=False,
        )
        self.env.reset_eval_state()
        return played

    def done(self) -> Any:
        return self.engine.done()

    def logged(self, *kinds: str) -> list[dict[str, Any]]:
        lines = self.log.read_text(encoding="utf-8").splitlines()
        return [row for row in map(json.loads, lines) if row["kind"] in kinds]

    def stop(self) -> None:
        self.env.lasts = 0
        if self.world.given is not None:
            self.world.given.release(self.world.limit)
        self.pilot.close()
        self.far.close()
        self.engine.join(HANG_S)


class Left(BaseException):
    """The process would have ended here, with this code."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


class Program:
    """`run.py` from its command line to its exit code, and a pilot for whom it listens."""

    def __init__(self, world: RoboLab, monkeypatch: pytest.MonkeyPatch, *words: str) -> None:
        self.world = world
        # git is asked in tests of its own, below
        at = {"path": "", "commit": "abc123", "changed": True}
        monkeypatch.setattr(world.run, "commit_of", lambda folder, said_in: at)
        self.ready = world.folder / "ready.json"
        self.results = world.folder / "results"
        self.log = world.folder / "farend.jsonl"
        self.pilot: Pilot | None = None
        self.ready.write_text('{"port": 1, "pid": 1}', encoding="utf-8")
        world.at_loading = self.ready.exists
        files = ("--output-dir", self.results, "--ready-file", self.ready, "--farend-log", self.log)
        monkeypatch.setattr(sys, "argv", ["run.py", *words, *map(str, files)])
        world.running.append(self)
        self.engine = Running(self._main)

    def _main(self) -> int:
        try:
            return self.world.run.main()
        except Left as left:
            return left.code

    def connect(self) -> Pilot:
        # the file an engine before this one left is gone before Isaac Sim is started
        until(lambda: self.world.launched or not self.engine.is_alive(), HANG_S)
        said: dict[str, Any] = {}

        def told() -> bool:
            # Windows may refuse to open the file for the moment in which it is put in its place
            with contextlib.suppress(OSError):
                said.update(json.loads(self.ready.read_text(encoding="utf-8")))
            return bool(said) or not self.engine.is_alive()

        until(told, HANG_S, what="it never said that it listens")
        assert said["pid"] == os.getpid()
        self.pilot = Pilot(self.world.wire, said["port"])
        return self.pilot

    def rows(self) -> list[dict[str, Any]]:
        path = self.results / "episode_results.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        return [json.loads(line) for line in lines]

    def stop(self) -> None:
        """Where a test failed on the way, whatever is left to run is ended an episode at a time."""
        self.world.lasts = 0
        for env in self.world.envs:
            env.lasts = 0
        if self.pilot is not None:
            with contextlib.suppress(Exception):  # the far end may be gone between two of these
                while self.engine.is_alive():
                    self.pilot.ask("end", episode=self.pilot.status().episode, why="it is over")
                    self.engine.join(0.02)
            self.pilot.close()
        self.engine.join(HANG_S)


def ours() -> list[str]:
    return [name for name in sys.modules if name.split(".")[0] in OURS]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[RoboLab]:
    made = RoboLab(tmp_path)
    for name, module in made.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ours():
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(BRIDGE))
    made.load()
    # its threads look up ten times as often, and it leaves its peers a shorter goodbye
    monkeypatch.setattr(made.server, "TICK_S", 0.02)
    monkeypatch.setattr(made.server, "CLOSING_S", 0.05)
    monkeypatch.setattr(made.server, "LEAVE_S", HANG_S)

    def leave(code: int) -> None:
        left = [t.name for t in threading.enumerate() if t.name.startswith("farend")]
        made.closed.append(f"the process, with {left}")
        raise Left(code)

    system = ModuleType("os")
    vars(system).update({**vars(os), "_exit": leave})
    monkeypatch.setattr(made.run, "os", system)
    try:
        yield made
    finally:
        for one in made.running:
            one.stop()
        for name in ours():
            del sys.modules[name]


def said(capsys: pytest.CaptureFixture[str], kind: str) -> list[dict[str, Any]]:
    """The engine's own lines of this kind on stdout."""
    marked = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[robog")]
    lines = [json.loads(line.removeprefix("[roboglot] ")) for line in marked]
    return [line for line in lines if line["kind"] == kind]


# ── an episode ───────────────────────────────────────────────────────────────────────────────


def test_an_episode_begins_once_though_robolab_resets_twice(world: RoboLab) -> None:
    """Both resets come before the first action asked for, and the client's own reset after the
    last, so none of the three may be taken for a new episode."""
    world.lasts = 3
    flight = world.fly(runs=(4, 5))
    for number, run in ((1, 4), (2, 5)):
        status = flight.pilot.sees(number)
        assert (status.run, status.instruction, status.steps) == (run, WORDS["default"], 0)
        assert flight.pilot.act(number, rows(9)).over
    flight.done()
    assert flight.env.resets == 4
    logged = flight.logged("begin", "over")
    assert [row["kind"] for row in logged] == ["begin", "over"] * 2
    assert [(row["steps"], row["held"]) for row in logged[1::2]] == [(3, 0)] * 2


def test_nothing_is_commanded_before_the_pilots_first_move_and_then_exactly_that(
    world: RoboLab,
) -> None:
    flight = world.fly()
    flight.pilot.sees(1)
    flight.pilot.look(1)
    assert flight.env.commanded == []
    first = rows(1, closed=1.0, ahead=0.05)
    flight.pilot.act(1, first)
    np.testing.assert_array_equal(flight.env.commanded, first.astype(np.float32))


@pytest.mark.parametrize("space", SPACES)
def test_a_chunk_is_played_a_row_a_step_and_every_reading_comes_back(
    world: RoboLab, space: str
) -> None:
    flight = world.fly(action_space=space)
    flight.pilot.sees(1)
    sent = np.concatenate((rows(3, space=space), rows(2, closed=1.0, ahead=0.03, space=space)))
    if space == "joint":
        joints = sent[:, :7] + SHORT_Q
        tools = np.array([hand(q) for q in joints])
    else:
        joints, tools = np.tile(START_Q, (5, 1)), sent[:, :7] + SHORT
    played = flight.pilot.act(1, sent)
    assert (played.count, played.over) == (5, False)
    np.testing.assert_array_equal(flight.env.commanded, sent.astype(np.float32))
    np.testing.assert_allclose(played.trace[:, 0], np.arange(1, 6) * STEP_S)
    assert played.trace[:, 1].tolist() == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(played.trace[:, 2:9], tools, atol=1e-6)
    np.testing.assert_allclose(played.trace[:, 9:16], joints, atol=1e-6)
    assert played.trace[:, 16].tolist() == [0, 0, 0, 0.75, 0.75]
    np.testing.assert_array_equal(played.state, played.trace[-1])
    # and the next chunk goes on from there
    assert flight.pilot.act(1, rows(2, space=space)).trace[:, 1].tolist() == [6, 7]


def test_after_the_pilots_end_its_last_command_is_held_to_robolabs_own_end(world: RoboLab) -> None:
    world.lasts = 7
    flight = world.fly()
    flight.pilot.sees(1)
    sent = rows(2, closed=1.0)
    flight.pilot.act(1, sent)
    flight.pilot.end(1)
    flight.done()
    expected = np.concatenate((sent, np.tile(sent[-1], (5, 1)))).astype(np.float32)
    np.testing.assert_array_equal(flight.env.commanded, expected)
    (over,) = flight.logged("over")
    assert (over["steps"], over["ended_by_pilot"]) == (7, True)


def test_a_hold_is_counted_step_by_step(world: RoboLab) -> None:
    """RoboLab plays an episode its pilot has ended to the time limit, which may take it an hour,
    and `status` is all that a watcher can tell that from a simulator that hangs by."""
    world.lasts, world.given = 350, threading.Semaphore(2)
    flight = world.fly()
    flight.pilot.sees(1)
    flight.pilot.act(1, rows(2))
    flight.pilot.end(1)
    for steps in (102, 202, 302):
        world.given.release(100)
        until(lambda now=steps: flight.pilot.status().steps == now, HANG_S, what="it stood still")
        status = flight.pilot.status()
        assert status.t == pytest.approx(steps * STEP_S)
        assert (status.phase, status.ended_by_pilot, status.waiting) == ("running", True, False)
        assert status.pilot, "the seat is the pilot's for as long as it stays"
    world.given.release(48)
    flight.done()
    (over,) = flight.logged("over")
    assert (over["steps"], over["ended_by_pilot"], over["held"]) == (350, True, 348)


def test_a_simulator_that_hangs_stands_still_in_the_status(world: RoboLab) -> None:
    """In the middle of a move, and in the hold after the pilot's end."""
    world.given = threading.Semaphore(4)
    flight = world.fly()
    with contextlib.closing(Pilot(world.wire, flight.far.port, "watch")) as watcher:

        def stands_at(steps: int) -> None:
            until(lambda: watcher.status().steps == steps, HANG_S, what=f"it never got to {steps}")
            stood = watcher.status()
            assert not stood.waiting, "nobody keeps it but the simulator"
            assert [watcher.status() for _ in range(20)] == [stood] * 20

        flight.pilot.sees(1)
        move = Running(lambda: flight.pilot.act(1, rows(9)))
        stands_at(4)
        world.given.release(5)
        assert move.done().count == 9
        flight.pilot.end(1)
        stands_at(9)
        world.given.release(1)
        stands_at(10)


@pytest.mark.parametrize(
    "action_space, stood, closure, closed",
    [("joint", START_Q, 0.7, 1.0), ("abs_ik", START, 0.2, 0.0)],
    ids=["joint, closed", "abs_ik, open"],
)
def test_a_pilot_that_never_moved_leaves_the_arm_where_it_stood(
    world: RoboLab, action_space: str, stood: np.ndarray, closure: float, closed: float
) -> None:
    """Held at the reading the episode began with, and not at each new one: the arm stops short of
    every command, so that would be a slow slide."""
    world.lasts, world.closure = 6, closure
    flight = world.fly(action_space=action_space)
    flight.pilot.sees(1)
    flight.pilot.end(1)
    flight.done()
    held = np.tile([*stood, closed], (6, 1))
    np.testing.assert_allclose(flight.env.commanded, held, atol=1e-6)


def test_the_reading_after_the_step_that_ended_the_episode_reaches_the_pilot(
    world: RoboLab,
) -> None:
    """RoboLab's loop shows a policy no observation after its last step, so this one is fetched."""
    world.lasts = 3
    flight = world.fly()
    flight.pilot.sees(1)
    sent = rows(5)
    played = flight.pilot.act(1, sent)
    assert (played.count, played.over) == (3, True)
    assert played.trace[:, 1].tolist() == [1, 2, 3]
    np.testing.assert_allclose(played.state[9:16], sent[2, :7] + SHORT_Q, atol=1e-6)


def test_the_time_limit_is_the_environments_own(world: RoboLab) -> None:
    world.limit = 6
    flight = world.fly()
    assert flight.pilot.sees(1).time_limit_s == pytest.approx(6 * STEP_S)
    assert flight.pilot.act(1, rows(20)).count == 6
    flight.done()


def test_a_reset_in_the_middle_is_read_as_it_is_and_the_time_goes_on(world: RoboLab) -> None:
    """RoboLab resets an episode that ends at its first or second step and plays on, for as many
    steps as its loop had left (`RobolabEnv._reset_idx`). The arm is back at its start then, and
    the environment counts from 0 again, so its own time-out never comes and nobody judges it."""
    world.put_back_at, world.limit = 2, 12
    flight = world.fly()
    flight.pilot.sees(1)
    played = flight.pilot.act(1, rows(2, closed=1.0))
    assert (played.count, played.over, played.state[1]) == (2, False, 2)
    np.testing.assert_allclose(played.state[2:9], START, atol=1e-6)
    np.testing.assert_allclose(played.state[9:], [*START_Q, 0.0], atol=1e-6)
    seen = flight.pilot.look(1)[WRIST]
    assert (seen.rgb[:-1] == 0).all(), "a picture from before it"
    there = placed(START[:3], START[3:]) @ placed(*WRIST_ON) @ LOOKS_AHEAD
    np.testing.assert_allclose(seen.pose, there, atol=1e-5)

    sent = rows(3)
    played = flight.pilot.act(1, sent)
    np.testing.assert_allclose(played.trace[:, 0], np.arange(3, 6) * STEP_S)
    assert played.trace[:, 1].tolist() == [3, 4, 5]
    np.testing.assert_allclose(played.trace[:, 9:16], sent[:, :7] + SHORT_Q, atol=1e-6)
    status = flight.pilot.status()
    assert status.time_limit_s - status.t == pytest.approx(7 * STEP_S)
    played = flight.pilot.act(1, rows(20))
    assert (played.count, played.over) == (7, True), "the time that was left is not what was played"
    (((result,), _, _),) = flight.done()
    assert (result["success"], result["step"]) == (None, None), "RoboLab has no verdict then"


def test_a_reading_that_is_no_number_crosses_and_is_never_commanded(world: RoboLab) -> None:
    world.lasts, world.blind = 8, (2, 3)
    flight = world.fly()
    flight.pilot.sees(1)
    sent = rows(3)
    played = flight.pilot.act(1, sent)
    assert played.trace[:, 1].tolist() == [1, 2, 3] and np.isfinite(played.trace[0]).all()
    assert np.isnan(played.trace[1:, 2:]).all()
    seen = flight.pilot.look(1)
    assert np.isnan(seen[WRIST].pose).all(), "it hangs on a gripper that is nowhere"
    assert np.isfinite(seen[SHOULDER].pose).all()
    flight.pilot.end(1)
    flight.done()
    held = np.tile(sent[-1], (5, 1)).astype(np.float32)
    np.testing.assert_array_equal(flight.env.commanded[3:], held)


@pytest.mark.parametrize(
    "blind, then", [((0,), [SHORT_Q] * 7), (range(9), [0.0] * 7)], ids=["at first", "ever"]
)
def test_an_arm_that_cannot_be_read_is_commanded_zeros_until_it_can(
    world: RoboLab, blind: Sequence[int], then: list[float]
) -> None:
    """And is held where that reading has it, not sent on to zero."""
    world.lasts, world.blind = 4, blind
    flight = world.fly()
    flight.pilot.sees(1)
    flight.pilot.end(1)
    flight.done()
    expected = [[0.0] * 8, *[[*then, 0.0]] * 3]
    np.testing.assert_allclose(flight.env.commanded, expected, atol=1e-6)


# ── the cameras ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("views", VIEWS)
def test_a_picture_leaves_the_card_only_when_the_pilot_asks_for_it(
    world: RoboLab, views: str
) -> None:
    flight, names = world.fly(views=views), VIEWS[views]

    def pictures() -> set[str]:
        """Whose have been copied since this was last asked. Nothing but the arm's own terms may
        have been copied beside them."""
        copied = {name.split("/")[-1] for name in flight.env.copied if name.startswith("image")}
        others = {name for name in flight.env.copied if not name.startswith("image")}
        assert others <= {
            *(f"proprio_obs/{term}" for term in ("ee_pos", "ee_quat", "arm_joint_pos")),
            "proprio_obs/gripper_pos",
            *(f"scene/{term}" for term in ("env_origins", "root_pos_w", "root_quat_w")),
        }
        flight.env.copied.clear()
        return {name for name in copied if name in names or name.endswith("_depth")}

    flight.pilot.sees(1)
    assert pictures() == set()
    assert list(flight.pilot.look(1, [WRIST])) == [WRIST]
    assert pictures() == {WRIST, f"{WRIST}_depth"}
    flight.pilot.act(1, rows(9))
    assert pictures() == set()
    assert list(flight.pilot.look(1)) == names
    assert pictures() == {*names, *(f"{name}_depth" for name in names)}


def test_a_picture_is_of_now_and_a_pixel_that_was_never_drawn_is_no_distance(
    world: RoboLab,
) -> None:
    flight = world.fly()
    flight.pilot.sees(1)
    flight.pilot.act(1, rows(4))
    for name, seen in flight.pilot.look(1).items():
        assert (seen.rgb.shape, seen.depth.shape) == ((HIGH, WIDE, 3), (HIGH, WIDE)), name
        assert (seen.rgb[:-1] == 4).all()
        assert np.isinf(seen.depth[0, :2]).all(), "a zero is what RoboLab has before the first draw"
        np.testing.assert_allclose(seen.depth.reshape(-1)[2:], 0.54)
        np.testing.assert_allclose(seen.k, [[10, 0, WIDE / 2], [0, 11, HIGH / 2], [0, 0, 1]])
    offered = [(c["name"], c["width"], c["height"]) for c in flight.pilot.welcome.header["cameras"]]
    assert offered == [(SHOULDER, WIDE, HIGH), (WRIST, WIDE, HIGH)]


@pytest.fixture
def elsewhere(world: RoboLab) -> RoboLab:
    """The robot stands off its environment's origin and turned, and the environment off the
    world's. RoboLab's own does neither, which is why a mix-up of the frames would not show."""
    world.origin = np.array([5.0, -3.0, 0.5])
    world.root = np.array([0.3, -0.2, 0.1, np.cos(0.35), 0.0, 0.0, np.sin(0.35)])
    return world


def test_a_standing_cameras_pose_is_in_the_robots_own_frame(elsewhere: RoboLab) -> None:
    flight = elsewhere.fly(views=THREE)
    flight.pilot.sees(1)
    root = placed(elsewhere.root[:3], elsewhere.root[3:])
    seen = flight.pilot.look(1)
    for name, at in ((SHOULDER, SHOULDER_AT), (RIGHT, RIGHT_AT)):
        expected = np.linalg.inv(root) @ placed(*at) @ LOOKS_AHEAD
        np.testing.assert_allclose(seen[name].pose, expected, atol=1e-5, err_msg=name)


def test_the_wrist_cameras_pose_goes_with_the_gripper_though_robolabs_own_does_not(
    elsewhere: RoboLab, capsys: pytest.CaptureFixture[str]
) -> None:
    flight = elsewhere.fly()
    flight.pilot.sees(1)

    def worked_out(tool: np.ndarray) -> np.ndarray:
        return placed(tool[:3], tool[3:]) @ placed(*WRIST_ON) @ LOOKS_AHEAD

    before = flight.pilot.look(1)[WRIST].pose
    np.testing.assert_allclose(before, worked_out(START), atol=1e-5)
    turned = np.append(START_Q + np.array([0.05, 0.08, -0.05, 0.0, 0.0, 0.0, -0.4]), 0.0)
    tool = flight.pilot.act(1, [turned]).state[2:9]
    seen = flight.pilot.look(1)[WRIST].pose
    np.testing.assert_allclose(seen, worked_out(tool), atol=1e-5)
    assert np.linalg.norm(seen[:3, 3] - before[:3, 3]) > 0.05, "it has not moved"
    flight.pilot.look(1)

    lines = said(capsys, "camera")
    assert [line["name"] for line in lines] == [SHOULDER, WRIST] * 2, "the first two looks alone"
    # Gate 0 reads here whether RoboLab's own terms stay behind
    assert [line["term_off_m"] for line in lines if line["name"] == WRIST] == pytest.approx(
        [0.0, np.linalg.norm(seen[:3, 3] - before[:3, 3])], abs=1e-3
    )
    assert lines[0]["depth_share"] == pytest.approx(1 - 2 / (WIDE * HIGH), abs=1e-3)
    assert lines[0]["depth_m"] == [0.5, 0.5]


def test_what_the_episode_line_says_is_what_gate_0_checks(
    elsewhere: RoboLab, capsys: pytest.CaptureFixture[str]
) -> None:
    elsewhere.limit = 30
    flight = elsewhere.fly(runs=(2,))
    flight.pilot.sees(1)
    (line,) = said(capsys, "episode")
    assert (line["episode"], line["run"]) == (1, 2)
    assert line["time_limit_s"] == pytest.approx(30 * STEP_S)
    np.testing.assert_allclose(line["root"], elsewhere.root, atol=1e-5)


@pytest.mark.parametrize(
    "change, why",
    [
        ({"data_types": ["rgb"]}, "no depth"),
        ({"prim_path": "{ENV_REGEX_NS}/robot/elbow/cam"}, "elbow, whose pose no observation gives"),
        ({"prim_path": f"{BASE_LINK}/cam", "convention": "ros"}, "ros convention"),
        (None, "hold no camera"),
    ],
)
def test_a_camera_the_far_end_cannot_offer_is_refused(
    world: RoboLab, change: dict[str, Any] | None, why: str
) -> None:
    fields = {}
    if change is not None:
        change = dict(change)
        one = fields["cam"] = camera("{ENV_REGEX_NS}/cam")
        one.data_types = ["rgb", "depth"]
        one.offset.convention = change.pop("convention", "opengl")
        vars(one).update(change)
    with pytest.raises(ValueError, match=why):
        world.client.rig_of([config_class("Cameras", **fields)])


# ── around RoboLab's own episode ─────────────────────────────────────────────────────────────


def test_what_robolab_returns_is_passed_on_and_says_which_wording_was_read(world: RoboLab) -> None:
    world.lasts = 2
    flight = world.fly()
    flight.pilot.sees(1)
    flight.pilot.act(1, rows(2))
    (((result,), messages, timing),) = flight.done()
    assert (result["success"], result["step"], messages, timing) == (True, 2, [], {})
    assert result["instruction_fields_used"] == ["default"]


@pytest.mark.parametrize(
    "where, value, why",
    [
        ("num_envs", 2, "one environment at a time is flown, and this has 2"),
        ("step_dt", 1 / 60, "a control step here lasts 0.016667 s, and the far end has said 0.066"),
        ("lazy", True, "reads its sensors lazily"),
    ],
)
def test_an_environment_that_is_not_what_was_promised_is_refused_before_it_is_flown(
    world: RoboLab, where: str, value: Any, why: str
) -> None:
    flight = world.fly()
    flight.pilot.sees(1)
    other, cfg = world.create_env(TASK)
    if where == "lazy":
        cfg.scene.lazy_sensor_update = value
    else:
        setattr(other, where, value)
    # on a thread of its own, since an environment that was taken would stand waiting for a pilot
    asked = Running(lambda: world.run.fly(env=other, env_cfg=cfg, episode=0, client=flight.client))
    with pytest.raises(ValueError, match=why):
        asked.done()
    assert other.resets == 0


def test_the_simulators_ground_truth_is_refused(world: RoboLab) -> None:
    with pytest.raises(ValueError, match="never put before the pilot"):
        world.run.fly(env=None, env_cfg=None, client=None, enable_gt_state=True)


def test_an_episode_robolab_has_judged_is_kept_though_the_pilot_cannot_be_told(
    world: RoboLab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    world.lasts = 2
    flight = world.fly()

    def fails(obs: Any = None) -> None:
        raise OSError("the wire is cut")

    flight.pilot.sees(1)
    monkeypatch.setattr(flight.client, "over", fails)
    flight.pilot.sock.sendall(
        world.wire.encode("act", 99, {"episode": 1}, {"targets": rows(2).astype(np.float64)})
    )
    (((result,), _, _),) = flight.done()
    assert result["step"] == 2 and "the wire is cut" in caplog.text


def test_a_client_that_was_bound_to_no_environment_says_who_binds_one(world: RoboLab) -> None:
    client = world.client.RoboglotClient(None, [], action_space="joint")
    with pytest.raises(RuntimeError, match=r"run\.py's `fly` binds one"):
        client.infer({}, "do the thing")
    with pytest.raises(ValueError, match="environment 0 alone"):
        client.infer({}, "do the thing", env_id=1)


# ── what is registered ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("views", VIEWS)
@pytest.mark.parametrize("action_space", SPACES)
def test_every_camera_renders_depth_and_the_sensors_are_read_at_every_step(
    world: RoboLab, action_space: str, views: str
) -> None:
    from robolab.core.environments import factory

    stock, names = factory.auto_discover_and_create_cfgs, VIEWS[views]
    cameras = world.run.register(action_space, views, task=[TASK], task_dirs=["benchmark"])
    made = world.registered[TASK]
    assert (made["actions_cfg"], made["lazy_sensor_update"]) == (action_space, False)
    assert [one.spec.name for one in world.client.rig_of(cameras)] == names
    # the picture for RoboLab's own videos stays as it was, and nothing else is in the scene
    standing = [[name] for name in names if name != WRIST]
    assert [list(vars(one())) for one in made["camera_cfg"]] == [*standing, ["viewport"]]
    assert made["camera_cfg"][-1]().viewport.data_types == ["rgb"]
    env, _ = world.create_env(TASK)
    assert env.has_depth == set(names)
    assert factory.auto_discover_and_create_cfgs == stock


def test_the_factory_is_robolabs_own_again_after_a_registration_that_failed(
    world: RoboLab,
) -> None:
    from robolab.core.environments import factory

    stock, world.refuses = factory.auto_discover_and_create_cfgs, KeyError("no such task")
    with pytest.raises(KeyError):
        world.run.register("abs_ik", TWO, task=[TASK], task_dirs=["benchmark"])
    assert factory.auto_discover_and_create_cfgs == stock


def test_a_robolab_whose_wrist_camera_cannot_be_given_depth_so_is_refused(world: RoboLab) -> None:
    droid = world.modules["robolab.robots.droid"]
    droid.DroidCfg = config_class("DroidCfg", wrist_cam=copy.deepcopy(droid._WRIST_CAM))
    with pytest.raises(RuntimeError, match="DroidCfg no longer copies the wrist camera's config"):
        world.run.register("joint", TWO, task=[TASK], task_dirs=["benchmark"])


# ── the program ──────────────────────────────────────────────────────────────────────────────


def test_a_whole_evaluation_from_the_command_line_to_the_exit_code(
    world: RoboLab, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    world.lasts = 4
    program = Program(
        world,
        monkeypatch,
        *("--task", TASK, OTHER_TASK, "--num-runs", "2", "--run-index-offset", "3"),
    )
    pilot = program.connect()
    welcome = pilot.welcome.header
    assert (welcome["engine"], welcome["action_space"]) == ("robolab", "joint")
    assert welcome["step_s"] == pytest.approx(STEP_S)
    assert welcome["versions"]["robolab"] == "abc123 with changes"
    # one far end for both tasks, whose pilot stays connected from the first to the last
    for number, run in ((1, 3), (2, 4), (3, 3), (4, 4)):
        assert pilot.sees(number).run == run
        assert pilot.act(number, rows(9)).over
    pilot.close()
    program.pilot = None
    assert program.engine.done() == 0

    assert [(r["env_name"], r["episode"], r["policy"], r["success"]) for r in program.rows()] == [
        (task, run, "roboglot", True) for task in (TASK, OTHER_TASK) for run in (3, 4)
    ]
    assert world.while_loading == [False, True], "told to connect before the first scene stood"
    # each environment is let go of, and the far end is closed before the process ends with all of
    # Isaac Sim in it. Nobody closes that, since it may hang there for good
    assert world.closed == ["env", "env", "the process, with []"]
    assert world.modules["robolab.constants"].ENABLE_SUBTASK_PROGRESS_CHECKING is True

    (launched,) = world.launched
    assert launched["headless"] and launched["enable_cameras"]
    assert launched["kit_args"].split() == [f"--{RATE_LIMITER}=false", f"--{HANG_DETECTOR}=false"]
    assert world.command_lines == [["run.py"]], "Kit reads the command line too"
    # Isaac Sim switches its limiter on with every environment
    assert [env.limited for env in world.envs] == [[False] * 8] * 2
    out = capsys.readouterr().out.splitlines()
    lines = [json.loads(line.partition(" ")[2]) for line in out if line.startswith("[roboglot]")]
    assert [line["kind"] for line in lines] == ["plan", "listening", *["kit", "episode"] * 4]
    found = [(line["rate_limiter"], line["hang_detector"]) for line in lines[2::2]]
    assert found == [(True, False), (False, False)] * 2


@pytest.mark.parametrize("words", [(), ("--action-space", "abs_ik")], ids=SPACES)
def test_the_arm_is_commanded_in_joints_unless_poses_are_asked_for(
    world: RoboLab, monkeypatch: pytest.MonkeyPatch, words: Sequence[str]
) -> None:
    """What RoboLab registers, what the pilot is told and what the client holds have to be one and
    the same: the numbers of a pose, taken for joints, would fold the arm up."""
    space, stood = ("abs_ik", START) if words else ("joint", START_Q)
    world.lasts = 2
    program = Program(world, monkeypatch, "--task", TASK, *words)
    pilot = program.connect()
    assert pilot.welcome.header["action_space"] == space
    assert world.registered[TASK]["actions_cfg"] == space
    pilot.sees(1)
    pilot.end(1)
    pilot.close()
    program.pilot = None
    assert program.engine.done() == 0
    held = np.tile([*stood, 0.0], (2, 1))
    np.testing.assert_allclose(world.envs[0].commanded, held, atol=1e-6)


@pytest.mark.parametrize("words", [(), ("--views", THREE)], ids=VIEWS)
def test_the_pilot_has_robolabs_default_two_views_unless_a_third_is_asked_for(
    world: RoboLab,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    words: Sequence[str],
) -> None:
    views = THREE if words else TWO
    world.lasts = 1
    program = Program(world, monkeypatch, "--task", TASK, *words)
    pilot = program.connect()
    assert [camera["name"] for camera in pilot.welcome.header["cameras"]] == VIEWS[views]
    pilot.sees(1)
    assert list(pilot.look(1)) == VIEWS[views]
    pilot.end(1)
    pilot.close()
    program.pilot = None
    assert program.engine.done() == 0
    (planned,) = said(capsys, "plan")
    assert planned["views"] == views


@pytest.mark.parametrize(
    ("words", "views"), [((), TWO), (("--views", TWO), TWO), (("--views", THREE), THREE)]
)
def test_measuring_the_card_draws_what_a_run_with_the_same_views_draws(
    world: RoboLab, monkeypatch: pytest.MonkeyPatch, words: tuple[str, ...], views: str
) -> None:
    """`setup_box.sh measure` brings a program of its own, which makes a scene and steps it with
    nobody deciding. Its numbers count for a run where both draw the same."""
    script = (BRIDGE / "setup_box.sh").read_text(encoding="utf-8")
    program = script.split("measure_py() {\n  cat << 'EOF'\n")[1].split("\nEOF\n")[0]
    here = world.folder / "measure"
    here.mkdir()
    (here / "measure.py").write_text(program, encoding="utf-8")
    (here / "go").touch()  # nobody else is waited for
    task = Path(world.modules["robolab.constants"].TASK_DIR, "benchmark", "one.py")
    task.parent.mkdir(parents=True)
    task.touch()

    def leave(code: int) -> None:
        raise Left(code)

    def zeros(shape: tuple[int, ...], device: str) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    monkeypatch.setattr(os, "_exit", leave)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(zeros=zeros))
    flags = ["--headless", "--slot", "0", "--steps", "3", *words]
    monkeypatch.setattr(sys, "argv", ["measure.py", *flags])
    with pytest.raises(Left) as left:
        runpy.run_path(str(here / "measure.py"), run_name="__main__")
    assert left.value.code == 0

    said = (here / "result.0").read_text(encoding="utf-8")
    drew = ast.literal_eval(said.partition("drawing ")[2])
    assert drew == {**{k: ["rgb", "depth"] for k in VIEWS[views]}, "viewport": ["rgb"]}
    [env] = world.envs
    assert env.has_depth == set(VIEWS[views])
    copied = [f"image_obs/{name}" for name in VIEWS[views]]
    assert [env.copied.count(name) for name in copied] == [3] * len(copied)

    world.run.register("joint", views, task=[TASK], task_dirs=["benchmark"])
    flown = world.create_env(TASK)[0]
    assert {k: v.cfg for k, v in flown.scene.sensors.items() if k != "contact"} == {
        k: v.cfg for k, v in env.scene.sensors.items() if k != "contact"
    }


@pytest.mark.parametrize("where", ["in the simulator", "at the start"])
def test_an_error_ends_the_engine_with_1_and_without_closing_isaac_sim(
    world: RoboLab,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    """Closing it ends the process on the spot, and with 0, which a runner would take for done."""
    if where == "at the start":
        world.no_launch = RuntimeError("no graphics card")
        program = Program(world, monkeypatch, "--task", TASK)
        assert program.engine.done() == 1
        assert "no graphics card" in capsys.readouterr().err
        assert not program.ready.exists(), "the one an engine before this left says it listens"
        return
    world.breaks_at = 3
    program = Program(world, monkeypatch, "--task", TASK)
    pilot = program.connect()
    pilot.sees(1)
    played = pilot.act(1, rows(5))
    assert (played.count, played.over) == (2, True), "what was played before it broke"
    assert played.trace[:, 1].tolist() == [1, 2]
    pilot.close()
    program.pilot = None
    assert program.engine.done() == 1
    assert "the physics is gone" in capsys.readouterr().err
    assert (program.rows(), world.closed) == ([], ["env", "the process, with []"])


@pytest.mark.parametrize("gives_up", [True, False], ids=["and gives up", "and tries again"])
def test_a_pilot_that_sees_nothing_costs_the_engine_and_leaves_no_row(
    world: RoboLab,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    gives_up: bool,
) -> None:
    """RoboLab would step on without a picture to the time limit, and judge that a failure."""
    world.lasts, world.unseen = 40, range(2, 10_000)
    program = Program(world, monkeypatch, "--task", TASK)
    pilot = program.connect()
    pilot.sees(1)
    assert set(pilot.look(1)) == {SHOULDER, WRIST}
    pilot.act(1, rows(2))
    for _ in range(1 if gives_up else 3):
        answer = pilot.ask("observe", episode=1, cameras=None)
        assert answer.kind == "refused"
        assert answer.header["why"].startswith("no picture: ")
    if gives_up:
        pilot.end(1)
    pilot.close()
    program.pilot = None
    assert program.engine.done() == 1
    assert (len(world.envs[0].commanded), program.rows()) == (2, [])
    assert ("ended the episode after a look" if gives_up else "3 looks") in capsys.readouterr().err


PLAIN = ("--task", TASK, "--output-dir", "out")


def test_robolab_is_told_what_was_given_and_nothing_else(world: RoboLab) -> None:
    def told(*words: str) -> dict[str, Any]:
        given = world.run.robolab_words(world.run._flags([*PLAIN, *words]))
        return vars(world.run._robolab_parser().parse_args(given))

    stock = vars(world.run._robolab_parser().parse_args(["--task", TASK]))
    folder = str(Path("out").resolve())
    assert told() == {**stock, "output_folder_name": folder}
    words = ("--num-runs", "10", "--run-index-offset", "4", "--seed", "7")
    assert told(*words, "--init-pose-noise", "0.05", "20") == {
        **told(),
        "num_runs": 10,
        "run_index_offset": 4,
        "seed": 7,
        "init_pose_noise": [0.05, 20.0],
    }
    # RoboLab makes a randomization event even of nothing
    assert told("--init-pose-noise", "0") == told()


@pytest.mark.parametrize(
    "words, why",
    [
        (["--enable-gt-state"], "unrecognized arguments: --enable-gt-state"),
        (["--num-envs", "2"], "unrecognized arguments: --num-envs 2"),
        (["--num-runs", "0"], "--num-runs is at least 1, not 0"),
        (["--run-index-offset", "-1"], "--run-index-offset is at least 0, not -1"),
        (["--seed", "-1"], "--seed is at least 0, not -1"),
        (["--port", "70000"], "--port is 0 to 65535, not 70000"),
        (["--init-pose-noise", "-0.1"], "neither below 0"),
        (["--init-pose-noise", "nan"], "neither below 0"),
        (["--init-pose-noise", "0.1", "20", "3"], "takes X [YAW_DEG]"),
        (["--action-space", "velocity"], "invalid choice: 'velocity'"),
        (["--views", "wrist,right"], "invalid choice: 'wrist,right'"),
    ],
)
def test_what_it_does_not_take_is_refused_before_anything_starts(
    world: RoboLab, capsys: pytest.CaptureFixture[str], words: list[str], why: str
) -> None:
    with pytest.raises(SystemExit) as refused:
        world.run.main([*PLAIN, *words])
    assert refused.value.code == 2 and why in capsys.readouterr().err
    assert world.launched == []


def test_a_run_has_to_be_told_its_task_and_its_folder(
    world: RoboLab, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        world.run.main([])
    assert refused.value.code == 2
    assert "are required: --task, --output-dir" in capsys.readouterr().err


@pytest.mark.parametrize("path", [[], [str(REPO)]], ids=["none", "this repository's own folder"])
def test_a_python_without_robolab_is_told_where_to_find_one(
    world: RoboLab, monkeypatch: pytest.MonkeyPatch, path: list[str]
) -> None:
    """This repository has a folder called `robolab` too, which Python takes for a package where it
    finds nothing better."""
    for name in [name for name in sys.modules if name.split(".")[0] == "robolab"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", path)
    with pytest.raises(SystemExit, match=r"there is no RoboLab for .* its checkout with --robolab"):
        world.run.main(list(PLAIN))
    assert world.launched == []


ERRANDS = [f"Errand{n:03}Task" for n in range(120, 0, -1)]
"""As many made-up tasks as the benchmark has, in an order that no sorting would give."""


def list_tasks(checkout: Path, names: Sequence[str], aside: Sequence[str] = ()) -> None:
    """Writes RoboLab's list of its tasks as far as it is read: these are the benchmark's, and
    those `aside` lie in another folder."""
    listed = [
        {"task_name": name, "filename": f"{folder}/{name.lower()}.py"}
        for folder, some in (("test_tasks", aside), ("benchmark", names))
        for name in some
    ]
    path = checkout / "robolab" / "tasks" / "_metadata" / "task_metadata.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(listed), encoding="utf-8")


@pytest.mark.parametrize(
    "names, found",
    [
        (ERRANDS[1:], r"names 119 tasks of the benchmark, and it has 120\. RoboLab at"),
        (
            [*ERRANDS, "ErrandTask"],
            r"names 121 tasks of the benchmark, and it has 120\. RoboLab at",
        ),
        ([*ERRANDS[1:], ERRANDS[1]], f"names 120 .*; more than once: {ERRANDS[1]}\\. RoboLab at"),
    ],
    ids=["one short", "one over", "one twice"],
)
def test_a_list_of_tasks_that_is_not_the_benchmarks_is_refused(
    world: RoboLab, capsys: pytest.CaptureFixture[str], names: list[str], found: str
) -> None:
    list_tasks(world.folder / "RoboLab", names, aside=["ErrandAsideTask"])
    with pytest.raises(SystemExit, match=found):
        world.run.main(["--list-tasks"])
    assert capsys.readouterr().out == "", "a part would be taken for the whole"


def test_a_robolab_whose_list_of_tasks_cannot_be_read_is_refused(world: RoboLab) -> None:
    with pytest.raises(SystemExit, match=r"cannot be read, .*task_metadata\.json: FileNotFound"):
        world.run.main(["--list-tasks"])
    with pytest.raises(SystemExit, match=r"no checkout of RoboLab: it has no robolab/__init__\.py"):
        world.run.main(["--list-tasks", "--robolab", str(world.folder)])


def test_every_setting_that_differs_is_told_in_the_programs_docstring(world: RoboLab) -> None:
    told = " ".join(world.run.__doc__.split())
    assert "all of it" in told
    for said_there in (
        RATE_LIMITER,
        HANG_DETECTOR,
        "`lazy_sensor_update=False`",
        "`<camera>_depth`",
        "--init-pose-noise",
        "--output-dir",
        "auto_env_registrations_abs_ik.py",
        f"`--views {THREE}`",
    ):
        assert said_there in told, said_there
    names = [word.partition("=")[0].removeprefix("--") for word in world.run.KIT_ARGS]
    assert names == [RATE_LIMITER, HANG_DETECTOR], "a setting this test does not know of"


# ── in processes of their own ────────────────────────────────────────────────────────────────

QUIET_GIT = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
"""None of the machine's own settings for git, which may allow or sign what these tests do."""


def git(folder: Path, *words: str, check: bool = True, **env: str) -> str:
    who = ("-c", "user.name=a test", "-c", "user.email=test@example.invalid")
    ran = subprocess.run(
        ["git", "-C", str(folder), *who, *words],
        env={**os.environ, **QUIET_GIT, **env},
        capture_output=True,
        text=True,
        timeout=HANG_S,
        check=check,
    )
    return (ran.stdout + ran.stderr).strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A RoboLab of two modules with a commit of its own: as much as a dry run asks of one."""
    root = tmp_path / "checkout"
    (root / "robolab" / "eval").mkdir(parents=True)
    runner = "\n".join(
        (
            "import argparse",
            "DEFAULT_TASK_SUBFOLDERS = ['benchmark']",
            "_unit_interval = float",
            inspect.getsource(add_common_eval_args),
        )
    )
    for name, text in (("__init__.py", ""), ("eval/__init__.py", ""), ("eval/runner.py", runner)):
        (root / "robolab" / name).write_text(
            f"from __future__ import annotations\n{text}", encoding="utf-8"
        )
    git(root, "init", "--quiet")
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "--message", "as it is")
    return root


def test_the_benchmarks_tasks_are_listed_with_nothing_installed_or_imported(tmp_path: Path) -> None:
    list_tasks(tmp_path, ERRANDS, aside=["ErrandAsideTask"])
    package = tmp_path / "robolab" / "__init__.py"
    package.write_text("raise SystemExit('RoboLab was imported')", encoding="utf-8")
    asked = [sys.executable, "-I", "-S", str(BRIDGE / "run.py"), "--list-tasks"]
    ran = subprocess.run(
        [*asked, "--robolab", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=HANG_S,
        check=False,
    )
    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout.splitlines() == ERRANDS


def test_a_dry_run_prints_what_would_run_and_starts_nothing(checkout: Path, tmp_path: Path) -> None:
    """In a process of its own that has no Isaac Lab at all, so a start would show, and has another
    RoboLab than the one that is named."""
    another = tmp_path / "another"
    (another / "robolab").mkdir(parents=True)
    (another / "robolab" / "__init__.py").write_text("raise SystemExit('the other one')", "utf-8")
    ran = subprocess.run(
        [
            sys.executable,
            str(BRIDGE / "run.py"),
            *("--task", TASK, "--num-runs", "10", "--output-dir", str(tmp_path / "out")),
            *("--port", "4100", "--device", "cuda:1", "--dry-run-config"),
            *("--robolab", str(checkout)),
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(another)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    planned = json.loads(ran.stdout)
    assert planned["robolab"]["commit"] == git(checkout, "rev-parse", "HEAD")
    assert planned["robolab"]["changed"] is False
    assert planned["roboglot"]["path"] == str(REPO)
    assert (planned["policy"], planned["action_space"]) == ("roboglot", "joint")
    assert planned["views"] == TWO
    flown = planned["robolab_args"]
    assert (flown["task"], flown["num_runs"], flown["num_envs"]) == ([TASK], 10, 1)
    assert flown["enable_gt_state"] is False and flown["init_pose_noise"] is None
    assert planned["launcher"]["device"] == "cuda:1" and planned["launcher"]["headless"] is True
    assert planned["far_end"]["port"] == 4100
    assert not (tmp_path / "out").exists()


def test_the_commit_it_names_is_the_checkouts_and_says_where_that_was_changed(
    world: RoboLab, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = git(checkout, "rev-parse", "HEAD")
    source = checkout / "robolab" / "__init__.py"
    (checkout / "output").mkdir()
    (checkout / "output" / "a run.jsonl").write_text("{}", encoding="utf-8")
    index = checkout / ".git" / "index"
    os.utime(source, (1e9, 1e9))  # which makes git want to write its index again
    before = index.read_bytes()
    found = world.run.commit_of(checkout, "ROBOLAB_COMMIT")
    assert found == {"path": str(checkout), "commit": head, "changed": False}
    assert index.read_bytes() == before, "the checkout was written to"

    source.write_text("a change\n", encoding="utf-8")
    assert world.run.commit_of(checkout, "ROBOLAB_COMMIT")["changed"] is True

    # a folder inside a checkout is not at that checkout's commit
    inside = world.run.commit_of(checkout / "robolab", "ROBOLAB_COMMIT")
    assert inside["commit"] is None and "lies inside the repository" in inside["why"]
    monkeypatch.setenv("ROBOLAB_COMMIT", "abc123")
    inside = world.run.commit_of(checkout / "robolab", "ROBOLAB_COMMIT")
    assert (inside["commit"], inside["from"]) == ("abc123", "ROBOLAB_COMMIT")
    assert world.run.commit_of(checkout, "ROBOLAB_COMMIT")["commit"] == head, "git knows better"


def test_a_checkout_that_is_somebody_elses_is_still_read(
    world: RoboLab, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout mounted into a container belongs to the machine's user and not to the container's,
    and git refuses it. Its own switch for its tests has it take any owner for another."""
    head = git(checkout, "rev-parse", "HEAD")
    other = {"GIT_TEST_ASSUME_DIFFERENT_OWNER": "1"}
    refusal = git(checkout, "rev-parse", "HEAD", check=False, **other)
    assert "dubious ownership" in refusal, "git did not refuse it, so this shows nothing"
    monkeypatch.setenv(*next(iter(other.items())))
    assert world.run.commit_of(checkout, "ROBOLAB_COMMIT")["commit"] == head


@pytest.mark.parametrize("name", ["run.py", "roboglot_robolab_client.py"])
def test_it_answers_help_with_nothing_installed(name: str) -> None:
    """CI asks it of every file under `bridge/`. `-S` leaves out whatever is installed here."""
    asked = [sys.executable, "-I", "-S", str(BRIDGE / name), "--help"]
    ran = subprocess.run(asked, capture_output=True, text=True, timeout=HANG_S, check=False)
    assert ran.returncode == 0, ran.stderr
    assert "run.py" in ran.stdout and ran.stderr == ""


def test_loading_the_far_end_leaves_the_import_path_as_it_was(world: RoboLab) -> None:
    """`mock.py` and `transport.py` lie beside `farend/`, and would answer for any module of those
    names that the simulator's own code asks for."""
    for name in ours():
        del sys.modules[name]
    before = list(sys.path)
    again = importlib.import_module("roboglot_robolab_client")
    assert sys.path == before
    assert Path(again.FarEnd.__init__.__code__.co_filename).parent == again.FAREND_PARENT / "farend"


# ── the stand-ins, held to RoboLab's source ──────────────────────────────────────────────────


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    """A file's functions by name, and its classes' as `Class.name`."""
    found: dict[str, ast.FunctionDef] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node
        elif isinstance(node, ast.ClassDef):
            found |= {f"{node.name}.{f.name}": f for f in node.body if hasattr(f, "args")}
    return found


def _signature(function: ast.FunctionDef) -> str:
    """Its arguments with their defaults, without what they are said to be."""
    arguments = copy.deepcopy(function.args)
    for one in ast.walk(arguments):
        if isinstance(one, ast.arg):
            one.annotation = None
    return ast.unparse(arguments)


def _calls(function: ast.FunctionDef, *on: str) -> list[ast.Call]:
    """The calls of these names, or of anything of theirs, in the order they are written."""
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
    calls.sort(key=lambda call: (call.lineno, call.col_offset))
    return [call for call in calls if ast.unparse(call.func).split(".")[0] in on]


def _set(where: ast.AST) -> dict[str, str]:
    """What each name is set to in there, or in the call that makes the environments."""
    found = {}
    for node in ast.walk(where):
        if isinstance(node, ast.Assign):
            found[ast.unparse(node.targets[0])] = ast.unparse(node.value)
        elif isinstance(node, ast.Call) and ast.unparse(node.func).startswith("auto_discover"):
            found |= {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
    return found


def _flags(function: ast.FunctionDef) -> list[tuple[list[str], dict[str, str]]]:
    """Each flag, and all that decides what it takes and what it is where it is not given."""
    told = ("dest", "action", "nargs", "default", "choices")
    return [
        (
            [ast.literal_eval(name) for name in call.args],
            {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg in told},
        )
        for call in _calls(function, "parser")
    ]


@pytest.mark.skipif(not os.environ.get("ROBOLAB_SRC"), reason="ROBOLAB_SRC names no RoboLab")
def test_robolabs_list_of_its_tasks_names_what_its_benchmarks_files_define(world: RoboLab) -> None:
    """`--task` is matched with the name of a task's class, and a checkout may hold a list that is
    older than its files."""
    checkout = Path(os.environ["ROBOLAB_SRC"])
    defined = [
        node.name
        for path in (checkout / "robolab" / "tasks" / "benchmark").rglob("*.py")
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and "Task" in map(ast.unparse, node.bases)
    ]
    assert sorted(world.run.benchmark_tasks(checkout)) == sorted(defined)


@pytest.mark.skipif(not os.environ.get("ROBOLAB_SRC"), reason="ROBOLAB_SRC names no RoboLab")
def test_the_stand_ins_are_what_robolabs_source_says() -> None:
    source = Path(os.environ["ROBOLAB_SRC"]) / "robolab"
    here = _functions(Path(__file__))
    registrations = "registrations/droid/auto_env_registrations"
    there = {
        name: function
        for file in (
            "core/environments/factory.py",
            "core/environments/runtime.py",
            "core/task/instruction.py",
            "core/utils/isaaclab_compat.py",
            "eval/base_client.py",
            "eval/episode.py",
            "eval/runner.py",
            f"{registrations}_abs_ik.py",
            f"{registrations}_jointpos.py",
            "variations/camera.py",
        )
        for name, function in _functions(source / file).items()
    }
    same = [name for name in here if name in there and "__init__" not in name]
    assert len(same) >= 25, same
    for name in same:
        assert _signature(here[name]) == _signature(there[name]), name
    for method, stock in (
        ("RoboLab.create_env", "create_env"),
        ("RoboLab.factory", "auto_discover_and_create_cfgs"),
    ):
        assert _signature(here[method]) == f"self, {_signature(there[stock])}", stock
    assert _flags(here["add_common_eval_args"]) == _flags(there["add_common_eval_args"])

    def order(name: str, *on: str) -> tuple[list[str], list[str]]:
        both = [_calls(where[name], *on) for where in (here, there)]
        return tuple([ast.unparse(call.func) for call in calls] for calls in both)  # type: ignore[return-value]

    ours_, theirs = order("run_episode", "env", "client")
    assert ours_ == theirs and theirs[:3] == ["env.reset", "env.reset", "client.prepare_episode"]
    on = ("create_env", "client_factory", "episode_runner", "summarize_run", "env", "client")
    ours_, theirs = order("run_evaluation", *on)
    assert ours_ == theirs and "episode_runner" in theirs
    for call in ("create_env", "episode_runner"):
        mine, stock_ = (
            [k.arg for k in _calls(where["run_evaluation"], call)[0].keywords]
            for where in (here, there)
        )
        assert mine == stock_, call

    # the control step, and the import that `eager_sensors` steps into
    for name in ("auto_register_droid_envs", "auto_register_droid_abs_ik_envs"):
        text = ast.unparse(there[name])
        assert "dt=1 / (60 * 2)" in text and "decimation=8" in text, name
        assert "factory import auto_discover_and_create_cfgs" in text, name

    # the cameras, where they are, and the presets that name them
    droid, cameras, presets = (
        ast.parse((source / file).read_text(encoding="utf-8"))
        for file in (
            "robots/droid.py",
            "variations/camera.py",
            "registrations/droid/camera_presets.py",
        )
    )
    offsets = {}
    for node in (node for tree in (droid, cameras) for node in ast.walk(tree)):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "TiledCameraCfg":
            given = {k.arg: k.value for k in node.keywords}
            offsets[ast.literal_eval(given["prim_path"])] = given["offset"]
    for path, (pos, rot) in (
        (f"{{ENV_REGEX_NS}}/{SHOULDER}", SHOULDER_AT),
        (f"{{ENV_REGEX_NS}}/{RIGHT}", RIGHT_AT),
        (f"{BASE_LINK}/{WRIST}", WRIST_ON),
    ):
        offset = {k.arg: ast.literal_eval(k.value) for k in offsets[path].keywords}
        assert offset == {"pos": pos, "rot": rot, "convention": "opengl"}, path
    named = {SHOULDER: "OverShoulderLeftCameraCfg", RIGHT: "OverShoulderRightCameraCfg"}
    held = {node.name: _set(node) for node in cameras.body if isinstance(node, ast.ClassDef)}
    assert all(name in held[made] for name, made in named.items())
    lists = _set(presets)
    for names, preset in ((VIEWS[TWO], "WRIST_LEFT"), (VIEWS[THREE], "WRIST_LEFT_RIGHT")):
        listed = ", ".join(named.get(name, "WristCameraCfg") for name in names)
        assert lists[preset] == f"[{listed}]", preset

    # the observation's own names
    text = (source / "core/observations/observation_utils.py").read_text(encoding="utf-8")
    for term in ('{camera_name}_depth"', '("pos", camera_pos)', '("quat", camera_quat)'):
        assert term in text, term
    assert '("K", camera_intrinsics)' in text
    text = ast.unparse(droid)
    for term in ("arm_joint_pos", "gripper_pos", "ee_pos", "ee_quat"):
        assert f"{term} = ObsTerm(func={term}" in text, term


@pytest.mark.skipif(not os.environ.get("ROBOLAB_SRC"), reason="ROBOLAB_SRC names no RoboLab")
def test_robolabs_two_ways_to_command_the_arm_differ_in_nothing_else() -> None:
    """The same cameras, observations, robot, light, background and control step, and the same
    gripper: open below a half and closed above it, read as a share of the same angle."""
    source = Path(os.environ["ROBOLAB_SRC"]) / "robolab"
    registrations = source / "registrations" / "droid"
    joint, poses = (
        _set(_functions(registrations / f"auto_env_registrations_{file}.py")[name])
        for file, name in (
            ("jointpos", "auto_register_droid_envs"),
            ("abs_ik", "auto_register_droid_abs_ik_envs"),
        )
    )
    # the one that takes the camera of RoboLab's videos as an argument has the other's by default
    assert joint.pop("viewport_camera") == "EgocentricMirroredCameraCfg"
    joint = {
        k: v.replace("viewport_camera", "EgocentricMirroredCameraCfg") for k, v in joint.items()
    }
    given = {k for k in joint.keys() | poses.keys() if joint.get(k) != poses.get(k)}
    assert given == {"actions_cfg", "env_postfix", "lazy_sensor_update", "object_state_obs"}
    assert {"observations_cfg", "robot_cfg", "camera_cfg", "contact_gripper"} <= poses.keys()
    assert (joint["actions_cfg"], poses["actions_cfg"]) == (
        "DroidJointPositionActionCfg()",
        "DroidIKActionCfg()",
    )

    droid = ast.parse((source / "robots" / "droid.py").read_text(encoding="utf-8"))
    actions = {node.name: _set(node) for node in droid.body if isinstance(node, ast.ClassDef)}
    joint, poses = actions["DroidJointPositionActionCfg"], actions["DroidIKActionCfg"]
    assert joint["finger_joint"] == poses["finger_joint"]
    # neither scales what it is told, nor adds the pose the arm starts in
    assert "scale" not in joint["body"] and "use_default_offset=False" in joint["body"]
    assert "scale=1.0" in poses["arm_action"]


# ── on the simulator's Python ────────────────────────────────────────────────────────────────


@pytest.mark.skipif(not os.environ.get("ROBOGLOT_PY311"), reason="ROBOGLOT_PY311 names no Python")
def test_the_bridge_runs_on_the_simulators_python(tmp_path: Path) -> None:
    """Every test above once more, on a Python 3.11 with numpy, pytest and no Roboglot."""
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("ROBOGLOT_PY311", "PYTHONPATH")}
    ran = subprocess.run(
        [
            os.environ["ROBOGLOT_PY311"],
            *("-W", "error::SyntaxWarning", "-m", "pytest", "--noconftest"),
            *("-c", str(ini), f"--rootdir={tmp_path}", "-p", "no:cacheprovider"),
            f"--basetemp={tmp_path / 'py311'}",
            str(Path(__file__).resolve()),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
        check=False,
    )
    assert ran.returncode == 0, ran.stdout[-6000:] + ran.stderr[-2000:]
    assert " passed" in ran.stdout and "failed" not in ran.stdout, ran.stdout[-2000:]
