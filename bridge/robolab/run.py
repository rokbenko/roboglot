#!/usr/bin/env python3
"""RoboLab's own evaluation, flown through Roboglot's far end.

    python bridge/robolab/run.py --task T --num-runs 10 --output-dir D --ready-file F

Run it with the Python that runs RoboLab. It starts Isaac Sim, registers the tasks as RoboLab's own
runners do, opens the far end, and hands over to RoboLab's `run_evaluation`, which makes the
environments, plays the episodes, judges them and writes every record. `F` appears, whole, once a
pilot may connect, which is when the first task's scene stands: `{"port": P, "pid": N}`. A run that
has its row in `D/episode_results.jsonl` is skipped, so an engine that died is started again with
the same words. It ends with 0 once every run has a row, and with 1 on any error.

`--dry-run-config` prints what it would run as JSON, RoboLab's commit included, and starts nothing.
`--list-tasks` prints the names of the benchmark's 120 tasks, one a line, as RoboLab's checkout has
them written down, and starts nothing either: any Python from 3.11 on answers it, with nothing
installed. `--robolab DIR` names that checkout where this Python would find none by itself.

**What differs from a default RoboLab run**, `policies/pi0_family/run.py --headless` with a task and
a number of runs. This is all of it, because each of these is told to the benchmark's organizers:

- **The policy** is `roboglot_robolab_client.py`, and the rows and `env_cfg.json` call it
  `roboglot`. The simulation stands still while it waits for the pilot, as it does while RoboLab
  waits for any policy, and RoboLab's `timing` counts that wait as `policy_inference`.
- **Depth** is rendered by the two cameras of RoboLab's default preset, the left over-shoulder one
  and the wrist's, so its observation gains `<camera>_depth`, `_pos`, `_quat` and `_K` for each.
  Where the cameras are, their lenses and their pictures' size are RoboLab's.
- **A third camera** is in the scene where `--views wrist,left,right` is given, the right
  over-shoulder one, by RoboLab's own preset for those three (`WRIST_LEFT_RIGHT`). It renders depth
  like the other two, and RoboLab's video of what the policy sees shows it beside them.
- **Sensors are read at every physics step** (`lazy_sensor_update=False`) and not when they are
  asked for, the contact sensors among them, since RoboLab's depth stays empty without a window
  otherwise. Its own `policies/volo/registration.py` does the same.
- **Kit's limit on frames a second is off** (`/app/runLoops/main/rateLimitEnabled`). It changes how
  long a step takes on the wall's clock and nothing in the simulation.
- **Kit's hang detector is off** (`/app/hangDetector/enabled`), since this process stands still for
  as long as a pilot thinks.
- **Kit is not given this program's flags**, where RoboLab's runners leave it theirs to ignore.
- **The results** go to `--output-dir` and not to a folder under RoboLab's `output/`.
- **Objects start somewhere else** where `--init-pose-noise`, RoboLab's own flag, is given and is
  not zero. It is for practice: an official run goes without it.
- **The arm is commanded in absolute poses** where `--action-space abs_ik` is given, by RoboLab's
  own registration for that (`auto_env_registrations_abs_ik.py`). Without it the arm is commanded
  in joint positions, by the registration `pi0_family/run.py` uses, and nothing differs there.

Physics, tasks, scenes, initial poses, lighting, success and subtask checks, time limits, the seed,
the instructions, the renderer, the videos and the recordings are RoboLab's own, one environment at
a time is its default, and its export of the simulator's ground truth is never on. Nothing in its
checkout is written to: RoboLab has no argument for the wrist camera's depth, so that is set in this
process's memory, and so are the sensors of its registration for absolute poses.

Written against RoboLab at 364f1b88, Isaac Lab 2.2.0 and Isaac Sim 5.0 by reading them. It has not
run inside them yet. Like everything under `bridge/`, it imports nothing of Roboglot.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
import platform
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, NoReturn

CHECKOUT = Path(__file__).resolve().parents[2]
READ_AT = "364f1b88"
"""The commit of RoboLab this was written against."""
TASKS = 120
"""How many tasks the benchmark has, by its name, RoboLab-120."""
TASK_LIST = Path("robolab", "tasks", "_metadata", "task_metadata.json")
"""RoboLab's own list of its tasks, which its `generate_task_metadata.py` writes."""
POLICY = "roboglot"
"""What RoboLab's rows call the policy."""
ENGINE = "robolab"
"""What the far end calls this engine in its welcome."""
RATE_LIMITER = "/app/runLoops/main/rateLimitEnabled"
"""Isaac Sim's base app starts with it off, but the headless one Isaac Lab starts leaves it to Kit,
and Isaac Sim 5.0 switches it on at one frame per control step each time an environment is made,
where Isaac Sim's own loop runner is not loaded (`set_simulation_dt` in `isaacsim.core.api`). So it
is switched off as Kit starts and again before every episode."""
HANG_DETECTOR = "/app/hangDetector/enabled"
"""On, at 120 seconds, in Isaac Lab's app with a window (`apps/isaaclab.python.kit`). The headless
app says nothing of it, and a pilot thinks for longer than that."""
KIT_ARGS = (f"--{RATE_LIMITER}=false", f"--{HANG_DETECTOR}=false")
VIEWS = {"wrist,left": "WRIST_LEFT", "wrist,left,right": "WRIST_LEFT_RIGHT"}
"""What `--views` takes, and the preset it names in RoboLab's `camera_presets.py`, whose default is
the first. Isaac Lab renders every camera in the scene once a control step, whether anyone asks for
its picture or not, so a third one costs its time at every step of an episode."""
GIT_S = 60.0
"""How long git may take over one question. RoboLab's checkout has gigabytes of assets, and a first
look at them through a container's mount can be slow."""

logger = logging.getLogger("roboglot_robolab.run")


# ── what is to be run ────────────────────────────────────────────────────────────────────────


def _flags(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="RoboLab's own evaluation, flown through Roboglot's far end.",
        allow_abbrev=False,
    )
    flies = "--list-tasks" not in (sys.argv[1:] if argv is None else argv)
    parser.add_argument("--task", nargs="+", required=flies, help="tasks, by RoboLab's names")
    parser.add_argument("--output-dir", type=Path, required=flies, metavar="D")
    parser.add_argument("--num-runs", type=int, metavar="N", help="episodes of each task")
    parser.add_argument("--run-index-offset", type=int, metavar="K", help="the first run's index")
    parser.add_argument("--seed", type=int, metavar="S")
    parser.add_argument(
        "--init-pose-noise",
        type=float,
        nargs="+",
        metavar="X",
        help="X [YAW_DEG], for practice: move the objects by up to so much",
    )
    parser.add_argument(
        "--action-space",
        choices=("joint", "abs_ik"),
        default="joint",
        help="what the arm is commanded: joint positions, RoboLab's default and ours, or poses",
    )
    parser.add_argument(
        "--views",
        choices=tuple(VIEWS),
        default=next(iter(VIEWS)),
        help="the cameras: RoboLab's default two, or the right over-shoulder one as well",
    )
    parser.add_argument("--port", type=int, default=0, help="0, the default, takes a free one")
    parser.add_argument("--ready-file", type=Path, metavar="F")
    parser.add_argument("--farend-log", type=Path, metavar="L")
    parser.add_argument("--device", help="Isaac Lab's own flag: the GPU, such as cuda:1")
    parser.add_argument(
        "--robolab", type=Path, metavar="DIR", help="RoboLab's checkout, if not found without it"
    )
    parser.add_argument(
        "--dry-run-config", action="store_true", help="print what would run, and start nothing"
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help=f"print the names of the benchmark's {TASKS} tasks, one a line, and start nothing",
    )
    args = parser.parse_args(argv)
    for name, least in (("num_runs", 1), ("run_index_offset", 0), ("seed", 0)):
        value = getattr(args, name)
        if value is not None and value < least:
            parser.error(f"--{name.replace('_', '-')} is at least {least}, not {value}")
    if not 0 <= args.port <= 65535:
        parser.error(f"--port is 0 to 65535, not {args.port}")
    noise = args.init_pose_noise
    if noise and (len(noise) > 2 or not all(0 <= n < math.inf for n in noise)):
        parser.error("--init-pose-noise takes X [YAW_DEG], neither below 0")
    return args


def robolab_words(args: argparse.Namespace) -> list[str]:
    """The same run in RoboLab's own flags. What was not given is not here either, so it stays what
    RoboLab makes of it."""
    # RoboLab joins this name to its own output folder, and a whole path wins over what it joins
    words = ["--task", *args.task, "--num-envs", "1"]
    words += ["--output-folder-name", str(args.output_dir.resolve())]
    for name in ("num_runs", "run_index_offset", "seed"):
        value = getattr(args, name)
        if value is not None:
            words += [f"--{name.replace('_', '-')}", str(value)]
    if args.init_pose_noise and any(args.init_pose_noise):
        words += ["--init-pose-noise", *(str(n) for n in args.init_pose_noise)]
    return words


def launcher(args: argparse.Namespace) -> dict[str, Any]:
    """What Isaac Lab's launcher is told beyond its own defaults."""
    said = {"headless": True, "enable_cameras": True, "kit_args": " ".join(KIT_ARGS)}
    return {**said, "device": args.device} if args.device else said


def plan(args: argparse.Namespace) -> dict[str, Any]:
    """Everything that decides what would run, for a person and for the record."""
    words = robolab_words(args)
    robolab = _robolab_root()
    return {
        "robolab": {**commit_of(robolab, "ROBOLAB_COMMIT"), "read_at": READ_AT},
        "roboglot": commit_of(CHECKOUT, "ROBOGLOT_COMMIT"),
        "policy": POLICY,
        "action_space": args.action_space,
        "views": args.views,
        "argv": words,
        "robolab_args": vars(_robolab_parser().parse_args(words)),
        "launcher": launcher(args),
        "far_end": {
            "port": args.port,
            "ready_file": str(args.ready_file) if args.ready_file else None,
            "log": str(args.farend_log) if args.farend_log else None,
        },
    }


def _robolab_parser() -> argparse.ArgumentParser:
    from robolab.eval.runner import add_common_eval_args

    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_common_eval_args(parser)
    return parser


def _robolab_root(told: Path | None = None) -> Path:
    """RoboLab's checkout, by where this Python would import it from. That is `told`, from here on,
    where one was."""
    if told is not None:
        if not (told / "robolab" / "__init__.py").is_file():
            raise SystemExit(f"{told} is no checkout of RoboLab: it has no robolab/__init__.py")
        sys.path.insert(0, str(told.resolve()))
    spec = importlib.util.find_spec("robolab")
    # This repository has a folder of the same name, which Python takes for an empty package where
    # it finds no better one. Such a package has no file of its own.
    if spec is None or not spec.origin:
        raise SystemExit(
            f"there is no RoboLab for {sys.executable} to import: run this with the Python of its "
            "own environment, or name its checkout with --robolab"
        )
    return Path(spec.origin).resolve().parents[1]


def benchmark_tasks(robolab: Path) -> list[str]:
    """The benchmark's tasks by the names `--task` takes, in the order of RoboLab's own list of
    them, which is by name.

    A RoboLab that is given no `--task` has no order to copy. It takes the files under
    `tasks/benchmark` as a walk of that folder meets them (`_discover_tasks_in_subdirs` in
    `robolab/core/environments/factory.py`), and that is up to the file system."""
    path = robolab / TASK_LIST
    try:
        listed = json.loads(path.read_text(encoding="utf-8"))
        names = [e["task_name"] for e in listed if e["filename"].startswith("benchmark/")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise SystemExit(f"RoboLab's list of its tasks cannot be read, {path}: {e!r}") from e
    twice = sorted({name for name in names if names.count(name) > 1})
    if len(names) != TASKS or twice:
        raise SystemExit(
            f"{path} names {len(names)} tasks of the benchmark, and it has {TASKS}"
            + (f"; more than once: {', '.join(twice)}" if twice else "")
            + f". RoboLab at {READ_AT} names each once: is this checkout another, or changed?"
        )
    return names


def commit_of(folder: Path, said_in: str) -> dict[str, Any]:
    """What git says `folder` is at, and whether anything tracked in it was changed. A copy with no
    history of its own, as RoboLab's container image carries, is at what the environment variable
    `said_in` says, or at nothing known."""
    found: dict[str, Any] = {"path": str(folder), "commit": None, "changed": None}
    with tempfile.TemporaryDirectory(prefix="roboglot-git-") as scratch:
        # A checkout mounted into a container belongs to another user, and git will not read it
        # until a configuration that is not the checkout's own says it may.
        trusting = Path(scratch) / "gitconfig"
        trusting.write_text(
            "[include]\n\tpath = ~/.gitconfig\n[safe]\n\tdirectory = *\n", encoding="utf-8"
        )
        # and without the optional lock, `status` does not write its index back into the checkout
        env = {**os.environ, "GIT_CONFIG_GLOBAL": str(trusting), "GIT_OPTIONAL_LOCKS": "0"}

        def git(*words: str) -> str:
            ran = subprocess.run(
                ["git", "-C", str(folder), *words],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=GIT_S,
                check=True,
            )
            return ran.stdout.strip()

        try:
            top = Path(git("rev-parse", "--show-toplevel")).resolve()
            if top != folder.resolve():
                raise ValueError(f"it lies inside the repository {top} and is none itself")
            found["commit"] = git("rev-parse", "HEAD")
            found["changed"] = bool(git("status", "--porcelain", "--untracked-files=no"))
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            found["why"] = (getattr(e, "stderr", None) or str(e)).strip()[:300]
    if found["commit"] is None and os.environ.get(said_in):
        found["commit"], found["from"] = os.environ[said_in], said_in
    return found


# ── the tasks, with depth ────────────────────────────────────────────────────────────────────


def depth_cameras(views: str) -> list[type]:
    """RoboLab's camera preset for these views, each of its cameras rendering depth too.

    What stands in the scene goes through RoboLab's own `with_depth`. The wrist's cannot:
    that makes a new class, and RoboLab's registrations know the wrist's camera from the scene's by
    its being `WristCameraCfg` itself, and would make any other before the arm it hangs on. That
    class and the robot's config both copy one object when they are made, so that object is given
    depth here, before either is."""
    from robolab.registrations.droid import camera_presets
    from robolab.robots import droid
    from robolab.variations.camera import with_depth

    shared = droid._WRIST_CAM
    if "depth" not in shared.data_types:
        shared.data_types = [*shared.data_types, "depth"]
    for holder in (droid.WristCameraCfg, droid.DroidCfg):
        if "depth" not in holder().wrist_cam.data_types:
            raise RuntimeError(
                f"RoboLab's {holder.__name__} no longer copies the wrist camera's config when it "
                f"is made, as it did at {READ_AT}: give it depth another way"
            )
    preset = getattr(camera_presets, VIEWS[views])
    return [one if one is droid.WristCameraCfg else with_depth(one) for one in preset]


@contextlib.contextmanager
def eager_sensors() -> Iterator[None]:
    """While it holds, what RoboLab registers reads its sensors at every physics step.

    Its registration for absolute poses has no argument for that. It calls the same factory as the
    one for joint positions, whose argument ends up there, so the call is given it on its way."""
    from robolab.core.environments import factory

    stock = factory.auto_discover_and_create_cfgs

    def eager(*args: Any, **kwargs: Any) -> Any:
        return stock(*args, **{**kwargs, "lazy_sensor_update": False})

    factory.auto_discover_and_create_cfgs = eager
    try:
        yield
    finally:
        factory.auto_discover_and_create_cfgs = stock


def register(action_space: str, views: str, *, task: Any, task_dirs: Any) -> list[type]:
    """Registers the tasks through RoboLab's own registration for this action space, and returns
    the camera classes they were registered with."""
    cameras = depth_cameras(views)
    if action_space == "joint":
        from robolab.registrations.droid.auto_env_registrations_jointpos import (
            auto_register_droid_envs,
        )

        auto_register_droid_envs(
            task_dirs=task_dirs, task=task, cameras=cameras, lazy_sensor_update=False
        )
    else:
        from robolab.registrations.droid.auto_env_registrations_abs_ik import (
            auto_register_droid_abs_ik_envs,
        )

        with eager_sensors():
            auto_register_droid_abs_ik_envs(task_dirs=task_dirs, task=task, cameras=cameras)
    return cameras


# ── the episodes ─────────────────────────────────────────────────────────────────────────────


def free_running() -> dict[str, Any]:
    """Takes Kit's limit on frames a second off again, and returns what the settings were."""
    import carb.settings

    settings = carb.settings.get_settings()
    found = {
        "rate_limiter": settings.get(RATE_LIMITER),
        "hang_detector": settings.get(HANG_DETECTOR),
    }
    settings.set_bool(RATE_LIMITER, False)
    return found


def fly(
    *, env: Any, env_cfg: Any, client: Any, enable_gt_state: bool = False, **stock: Any
) -> tuple:
    """RoboLab's `run_episode`, called as it would have been and with its answer passed on. Around
    it the client learns which environment it is in, and the far end that the episode is over."""
    from roboglot_robolab_client import say
    from robolab.eval.episode import run_episode

    if enable_gt_state:
        raise ValueError("the simulator's ground truth is never put before the pilot")
    say("kit", run=stock.get("episode"), **free_running())
    client.bind(env, env_cfg)
    last = None
    try:
        played = run_episode(
            env=env, env_cfg=env_cfg, client=client, enable_gt_state=enable_gt_state, **stock
        )
        last = getattr(env, "obs_buf", None)
        return played
    finally:
        try:
            client.over(last)
        except Exception:
            # An episode RoboLab has judged keeps its row, whatever goes wrong in telling the pilot
            logger.exception("the far end was not told that the episode is over")


# ── the program ──────────────────────────────────────────────────────────────────────────────


def _launch(args: argparse.Namespace) -> tuple[Any, argparse.Namespace]:
    """Isaac Sim, started, and RoboLab's arguments as its own runners would hold them."""
    import cv2  # noqa: F401  RoboLab's runners import it before isaaclab, and say to keep it so
    from isaaclab.app import AppLauncher

    # Both the launcher and Kit read the command line for themselves
    sys.argv = sys.argv[:1]
    parser = _robolab_parser()
    AppLauncher.add_app_launcher_args(parser)
    launch = parser.parse_args(robolab_words(args))
    for name, value in launcher(args).items():
        setattr(launch, name, value)
    return AppLauncher(launch).app, launch


def _evaluate(args: argparse.Namespace, launch: argparse.Namespace) -> None:
    """Every run, over one far end that is open from the first to the last."""
    import roboglot_robolab_client as bridge
    import robolab.constants
    from robolab.eval.runner import run_evaluation

    planned = plan(args)
    bridge.say("plan", **planned)
    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = launch.enable_subtask
    cameras = register(args.action_space, args.views, task=launch.task, task_dirs=launch.task_dirs)
    rig = bridge.rig_of(cameras)
    far = bridge.FarEnd(
        engine=ENGINE,
        action_space=args.action_space,
        step_s=bridge.STEP_S,
        cameras=[camera.spec for camera in rig],
        versions=versions(planned),
        port=args.port,
        log=args.farend_log,
    )
    told = False

    def client(_: argparse.Namespace) -> Any:
        """RoboLab asks for one as soon as it has made a task's environment, and at the first of
        them the port is told. To make one Isaac Sim loads a scene and compiles its shaders, which
        takes minutes the first time, and it may hold Python's lock all the while. Whoever asked
        the far end something then would have no answer, and take this engine for one that hangs."""
        nonlocal told
        if not told:
            told = True
            if args.ready_file:
                bridge.write_ready(args.ready_file, far.port)
            bridge.say("listening", port=far.port, pid=os.getpid())
        return bridge.RoboglotClient(far, rig, action_space=args.action_space)

    far.start()  # before anything slow, so that a port somebody else has is known at once
    try:
        run_evaluation(launch, policy=POLICY, client_factory=client, episode_runner=fly)
    finally:
        far.close()


def versions(planned: dict[str, Any]) -> dict[str, str]:
    """What the far end's welcome says it runs on."""
    said = {"python": platform.python_version()}
    for name in ("robolab", "roboglot"):
        at = planned[name]
        said[name] = (at["commit"] or "unknown") + (" with changes" if at["changed"] else "")
    for name in ("isaaclab", "isaacsim", "torch", "numpy"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            said[name] = importlib.metadata.version(name)
    return said


def _leave(code: int) -> NoReturn:
    """Ends the process on the spot, and Isaac Sim with it. With each environment RoboLab has closed
    its recordings and its videos, and nothing else is left to write.

    To close Isaac Sim itself is no way out. Where it works it ends the process there and then, and
    with 0 whatever happened (RoboLab's tests/conftest.py). And with Isaac Lab 2.2 on Isaac Sim 5.0
    it may never come back once a scene has run (isaac-sim/IsaacLab, issue 3475): a runner would
    wait a minute for every engine that has done its work."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)


def main(argv: Sequence[str] | None = None) -> int:
    args = _flags(argv)
    # says in words that this Python has none, before anything looks for a part of it
    robolab = _robolab_root(args.robolab)
    if args.list_tasks:
        sys.stdout.write("".join(f"{name}\n" for name in benchmark_tasks(robolab)))
        return 0
    if args.dry_run_config:
        sys.stdout.write(json.dumps(plan(args), indent=2) + "\n")
        return 0
    if args.ready_file:
        # one that an engine before this left would say that this one listens already
        args.ready_file.unlink(missing_ok=True)
    try:
        _app, launch = _launch(args)
        _evaluate(args, launch)
    except BaseException:
        traceback.print_exc()
        _leave(1)
    _leave(0)


if __name__ == "__main__":
    sys.exit(main())
