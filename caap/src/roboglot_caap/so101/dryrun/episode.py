"""One dry run's episode: a runner played through Roboglot's real backend over a world, and the
record of how it ended.

The backend is `LeRobotReal`, the code that drives the arm, handed the simulated follower, the
world's clock and the runner, with `--no-async-chunks` as a program needs (the runner asks for a
chunk only once the last has played). It is connected, then the verb `manipulate` runs one
segment as long as the episode's budget, and the verdict comes from the runner's own record of
the program and from the world, never from how the segment ended: `manipulate` is ok on a stall
and on its time running out, and only the world knows where the cube went.

The clock stands still while a runner thinks, so the world never sees how long that took. Every
answer is timed on the wall as well (`TimedRunner`), and an episode with one longer than
`Settings.answer_limit_s` fails; one that is still thinking past it is stopped, so a runner
that never answers cannot hold a dry run for good.

A program passes when it ends with "done", with no time-out and no error, and, in a scene with a
judge, CaaP's cube task's, with the judge's checks passed as well. The record keeps CaaP's fields
where they apply (caap/sim_runner.py 296-340 at 733c0ba), with the sends the step cap cut, the
answers' timing and the program's hash as CaaP computes it.

`dry_run` is the one call for a program's file: the program runner
(`roboglot_caap.runner.program.ProgramRunner`) over the world as its `Senses`, and the record.
`run_episode` plays any runner, as the tests' own scripted ones.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from roboglot.glotfile.schema import SEGMENT_MAX_S
from roboglot.transport.base import Intent
from roboglot.verbs.registry import VerbContext, VerbResult
from roboglot_caap.hashing import program_sha256
from roboglot_caap.runner.policy_host import PolicyHost
from roboglot_caap.runner.program import LOWEST_RATE_HZ, Host, ProgramRunner
from roboglot_caap.so101.dryrun.clock import WorldClock
from roboglot_caap.so101.dryrun.cube import cube_scene
from roboglot_caap.so101.dryrun.follower import Servo, SimulatedFollower, follower_config
from roboglot_caap.so101.dryrun.world import Scene, World
from roboglot_caap.so101.kinematics import JointMap
from roboglot_caap.so101.skills import cube_task, load_config
from roboglot_caap.so101.types import JOINTS
from roboglot_lerobot.mock import CALL_S
from roboglot_lerobot.policy.loop import MAX_RATE_HZ, speed_cap
from roboglot_lerobot.policy.runner import Chunk, Features, Observation, PolicyRunner
from roboglot_lerobot.real import LeRobotReal
from roboglot_lerobot.verbs import ManipulateParams, manipulate

RATE_HZ = 10.0
"""Sends a second (ADR-0082): the rate a program's runner is asked to play at."""
SPEED_SCALE = 0.5
"""CaaP's speed scale (config/so101.yaml `control.speed_scale`): with `vmax_deg_s` 120, the
planner's limit of 60 degrees a second."""
MAX_STEP_DEG = 60.0
"""The step cap a dry run gives the arm (ADR-0082): at ten sends a second the loop's cap per send
(`policy.loop.speed_cap`) is 60 degrees, which a plan at 60 degrees a second never reaches."""
BUDGET_S = 40.0
"""CaaP's episode budget (config/task_pick_place.yaml `budgets.episode_timeout_s`)."""
ANSWER_LIMIT_S = 3.0
"""The longest one answer of a runner may take on the wall."""
WATCH_S = 0.05
"""How often, on the wall, the watch looks at the answer being waited for."""
LOG_LINES = 12
"""How many of the program's last log lines a record keeps, as CaaP's did (sim_runner.py 338)."""
JOIN_S = 30.0
"""How long, on the wall, an episode waits for its runner's threads once the segment is over: a
program that returned has ended its own, and a stopped one's child is killed within the program
runner's `KILL_S` of 10 s."""


@dataclass(frozen=True)
class Settings:
    """How a dry run runs, ADR-0082's settings by default.

    `rate_hz`, `speed_scale` and `budget_s` are for the runner too, which plays at that rate,
    plans at that share of CaaP's top speed, and counts that budget in the arm's time.
    `max_step_deg` is the arm's step cap. `servo` is how a goal lands. `scene` is the world, and
    None is CaaP's cube task placed by `seed`. `instruction` is what `manipulate` tells the
    runner, and None tells it the cube task's text."""

    rate_hz: float = RATE_HZ
    speed_scale: float = SPEED_SCALE
    max_step_deg: float = MAX_STEP_DEG
    budget_s: float = BUDGET_S
    answer_limit_s: float = ANSWER_LIMIT_S
    servo: Servo = field(default_factory=Servo)
    seed: int = 100
    scene: Scene | None = None
    instruction: str | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rate_hz) and LOWEST_RATE_HZ <= self.rate_hz <= MAX_RATE_HZ):
            raise ValueError(
                f"rate_hz is {self.rate_hz!r}, and a program runs at {LOWEST_RATE_HZ:g} to "
                f"{MAX_RATE_HZ:g} sends a second"
            )
        if not (math.isfinite(self.budget_s) and 0 < self.budget_s <= SEGMENT_MAX_S):
            raise ValueError(
                f"budget_s is {self.budget_s!r}, and a segment runs above 0 and at most "
                f"{SEGMENT_MAX_S:g} s, the task file's limit"
            )
        for name in ("speed_scale", "max_step_deg", "answer_limit_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a number above 0, not {value!r}")

    def world_scene(self) -> Scene:
        """The scene this dry run's world is built from."""
        return self.scene if self.scene is not None else cube_scene(self.seed)

    def described(self) -> dict[str, Any]:
        """The settings as a record keeps them: numbers, and the scene by its placement."""
        said = asdict(self)
        said.pop("scene")
        said["cap_per_send_deg"] = speed_cap(self.max_step_deg, self.rate_hz)
        return said


@dataclass(frozen=True)
class ProgramOutcome:
    """What a runner's own record says of the program it ran: what it returned, why it failed or
    whether it ran out of time, the skills' refusals and recoveries, the marks it set, its log,
    the gripper's reading at its first grasp, the traceback's tail and the plans' floor, and in
    `runner` whatever else the runner said of its episode."""

    returned: str | None = None
    error: str | None = None
    timed_out: bool = False
    refusals: tuple[str, ...] = ()
    recoveries: int = 0
    marks: Mapping[str, float] = field(default_factory=dict)
    log: tuple[str, ...] = ()
    grasp_opening: float | None = None
    traceback: str = ""
    floor_s: float | None = None
    runner: Mapping[str, Any] = field(default_factory=dict)


RUNNERS_OWN_ENDINGS = frozenset(
    {"raised", "host", "refused", "time", "wall", "still", "slow", "async", "unasked"}
)
"""The program runner's endings (`roboglot_caap.runner.barrier.Ending`) that say why a program
ended other than by what it returned. A `failed` one returned something else, which CaaP's words
say, a `stopped` one was ended from outside, which the segment's ending says, and a `done` one
ended well."""
RUNNERS_WORDS = (
    "ending", "reason", "plans", "chunks", "rows", "holds", "catch_ups", "motion_s", "arm_s",
    "wall_s", "finished",
)  # fmt: skip
"""What a record keeps of the program runner's own account of an episode, besides what CaaP's
records keep."""


def outcome_of(runner: object) -> ProgramOutcome:
    """The runner's own record: the program runner's latest episode (`ProgramRunner.episode`),
    a runner's own `outcome()`, or an empty one from a runner that keeps none, which is a program
    that returned nothing."""
    said = getattr(runner, "outcome", None)
    if callable(said):
        return said()
    episode = getattr(runner, "episode", None)
    return ProgramOutcome() if episode is None else episode_outcome(episode)


def episode_outcome(episode: Any) -> ProgramOutcome:
    """The program runner's record of an episode (`roboglot_caap.runner.program.EpisodeRecord`)
    read as CaaP's `run_episode` read its host's result and its skills' telemetry
    (sim_runner.py 288-300): the error is the host's, or the runner's reason where the runner
    ended the program itself."""
    own = episode.ending in RUNNERS_OWN_ENDINGS
    return ProgramOutcome(
        returned=episode.returned,
        error=episode.error or (episode.reason if own else None),
        timed_out=episode.ending in ("time", "wall"),
        refusals=tuple(episode.refusals),
        recoveries=int(episode.recoveries),
        marks=dict(episode.marks),
        log=tuple(episode.log),
        grasp_opening=episode.grasp_opening,
        traceback=episode.traceback,
        floor_s=episode.floor_s,
        runner={key: getattr(episode, key) for key in RUNNERS_WORDS},
    )


program_hash = program_sha256
"""The sha256 of a program as CaaP's `policy_hash` computes it (caap/gate.py 15-19): the one rule
(`roboglot_caap.hashing.program_sha256`), which the program runner's record and the record of
passes take too."""


class TimedRunner:
    """A runner with each answer timed on the wall, passed through to `runner` otherwise.

    `asked_at` is when the answer being waited for was asked, by `time.perf_counter`, or None
    while none is; `answers` is how long each took, in order."""

    def __init__(self, runner: PolicyRunner) -> None:
        self.runner = runner
        self.answers: list[float] = []
        self.asked_at: float | None = None
        self._lock = threading.Lock()

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        asked = time.perf_counter()
        with self._lock:
            self.asked_at = asked
        try:
            return self.runner.next_chunk(observation, sent)
        finally:
            took = time.perf_counter() - asked
            with self._lock:
                self.asked_at = None
                self.answers.append(took)

    def waited_s(self) -> float:
        """How long the answer being waited for has taken so far, or 0 while none is."""
        with self._lock:
            asked = self.asked_at
        return 0.0 if asked is None else time.perf_counter() - asked

    def reset(self, instruction: str) -> None:
        self.runner.reset(instruction)

    def features(self) -> Features:
        return self.runner.features()

    def latency_s(self) -> float:
        return self.runner.latency_s()

    def close(self) -> None:
        self.runner.close()

    def __getattr__(self, name: str) -> Any:
        # whatever else the loop or the connect asks of a runner, the runner's own answers
        return getattr(self.runner, name)


@dataclass
class DryRunRecord:
    """How one dry run ended: CaaP's fields where they apply, and the dry run's own.

    `passed` is the dry run's verdict. `success` is CaaP's, in a scene with a judge, and None in
    one only a person can judge. `cut_sends` counts the sends the step cap cut, out of `sends`.
    `answers` is the wall timing of the runner's answers. `ran_s` is how long the segment ran in
    the arm's time, and `took_s` how long the dry run took on the wall."""

    program_hash: str | None
    placement: str
    seed: int | None
    passed: bool
    success: bool | None
    refusals: list[str]
    recoveries: int
    error: str | None
    cut_sends: int
    sends: int
    answers: dict[str, Any]
    ran_s: float
    took_s: float
    settings: dict[str, Any]
    notes: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RunnerFor = Callable[[World, Settings], PolicyRunner]
"""What builds the runner for an episode, given its world (the senses a program's skills read)
and its settings."""


async def _watch(arm: LeRobotReal, timed: TimedRunner, limit_s: float, said: list[str]) -> None:
    """Stop the segment once the answer being waited for has taken longer than `limit_s` on the
    wall, and say so in `said`."""
    while True:
        await asyncio.sleep(WATCH_S)
        waited = timed.waited_s()
        if waited > limit_s:
            said.append(
                f"the runner had not answered after {waited:.1f} s on the wall, over the "
                f"{limit_s:g} s a dry run allows, and the segment was stopped"
            )
            await arm.send_intent(Intent(kind="stop"))
            return


async def _segment(
    arm: LeRobotReal, timed: TimedRunner, settings: Settings, instruction: str
) -> tuple[VerbResult, list[str]]:
    """`manipulate` for one segment of the episode's budget, watched on the wall."""
    arm.set_segment_s(settings.budget_s)
    said: list[str] = []
    watch = asyncio.create_task(_watch(arm, timed, settings.answer_limit_s, said))
    try:
        result = await manipulate(
            VerbContext(transport=arm), ManipulateParams(instruction=instruction)
        )
    finally:
        watch.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watch
    return result, said


def _where(world: World) -> dict[str, Any]:
    """Where a world ended, for a scene with no judge: each item, the gripper and the joints."""
    truth = world.truth()
    return {key: truth[key] for key in ("items", "gripper", "joints")}


async def run_episode(
    runner_for: RunnerFor,
    settings: Settings | None = None,
    *,
    program: str | None = None,
    joint_map: JointMap | None = None,
    tcp_offset_m: tuple[float, float, float] | None = None,
    stops: Mapping[str, tuple[float, float]] | None = None,
) -> DryRunRecord:
    """Play the runner `runner_for` builds through the real backend over `settings`' world, and
    say how it ended. `program` is the program's text, for its hash.

    `joint_map` and `tcp_offset_m` are the arm's, which the world places the jaws by, and `stops`
    where its servo stops each joint, as an arm's cell gives them all (`roboglot_caap.check`).
    The joint map and the tool offset come together or not at all: left out, they are CaaP's cube
    task's, as `load_config` reads them, and so is the instruction where `Settings.instruction`
    gives none. `stops` left out are the chain's ranges (`chain_stops`)."""
    if (joint_map is None) != (tcp_offset_m is None):
        raise ValueError("an arm's joint map and its tool offset are given together, or neither")
    settings = settings or Settings()
    scene = settings.world_scene()
    config = load_config() if joint_map is None or settings.instruction is None else {}
    if joint_map is None or tcp_offset_m is None:
        joint_map = JointMap.from_config(config)
        offset = (config.get("tcp") or {}).get("offset_m") or (0.0, 0.0, 0.0)
        tcp_offset_m = (float(offset[0]), float(offset[1]), float(offset[2]))
    follower = SimulatedFollower(
        follower_config(settings.max_step_deg),
        start=dict(zip(JOINTS, scene.start, strict=True)),
        servo=settings.servo,
        stops=stops,
    )
    world = World(scene, follower, joint_map, tcp_offset_m)
    runner = runner_for(world, settings)
    timed = TimedRunner(runner)
    arm = LeRobotReal(
        robot=follower,
        policy=timed,
        timeout_s=CALL_S,
        max_step_deg=settings.max_step_deg,
        clock=WorldClock(world),
        async_chunks=False,
    )
    instruction = settings.instruction or str(config.get("text") or "run the program")
    began = time.perf_counter()
    async with contextlib.AsyncExitStack() as closing:
        # the runner is closed however the episode ends, after the arm where it was connected
        closing.callback(runner.close)
        await arm.connect()
        closing.push_async_callback(arm.close)
        verb, stopped = await _segment(arm, timed, settings, instruction)
        judged = scene.judge is not None
        env_ok, env = scene.judge(world) if scene.judge is not None else (True, _where(world))
    threads_ended = await _join(runner)
    took_s = time.perf_counter() - began
    outcome = outcome_of(runner)
    return _record(
        settings, scene, world, follower, timed, verb, stopped, outcome, judged, env_ok, env,
        program, took_s, threads_ended,
    )  # fmt: skip


async def _join(runner: object) -> bool:
    """Wait on the wall, for at most `JOIN_S`, for the threads of a runner that has any (the
    program runner's episode, and the thread that kills its child), so its record is final; and
    say whether they ended."""
    join = getattr(runner, "join", None)
    if not callable(join):
        return True
    return bool(await asyncio.to_thread(join, JOIN_S))


def _record(
    settings: Settings,
    scene: Scene,
    world: World,
    follower: SimulatedFollower,
    timed: TimedRunner,
    verb: VerbResult,
    stopped: list[str],
    outcome: ProgramOutcome,
    judged: bool,
    env_ok: bool,
    env: dict[str, Any],
    program: str | None,
    took_s: float,
    threads_ended: bool,
) -> DryRunRecord:
    """The verdict and the record: CaaP's `run_episode` (sim_runner.py 296-312) on the runner's
    own record and the world, before any word from the segment's ending. A program that returned
    anything but "done" ended its segment `error` on purpose, as the runner ends one, and CaaP's
    record says what it returned rather than how the segment ended."""
    ended = str(verb.data.get("ended", "unstarted"))
    longest = max(timed.answers, default=0.0)
    timed_out = outcome.timed_out or ended == "time"
    returned = outcome.returned
    error: str | None = None
    if stopped:
        error = stopped[0]
    elif longest > settings.answer_limit_s:
        error = (
            f"an answer of the runner took {longest:.2f} s on the wall, over the "
            f"{settings.answer_limit_s:g} s a dry run allows"
        )
    elif outcome.error is not None:
        error = outcome.error
    elif returned not in (None, "done"):
        pass  # CaaP's words for it, below
    elif ended == "time":
        error = f"the program had not ended when the episode's {settings.budget_s:g} s ran out"
    elif ended != "chunks":
        error = f"the segment ended {ended}: {verb.summary}"
    ran = error is None and not timed_out and returned == "done"
    passed = ran and env_ok
    if not passed and error is None:
        if returned != "done":
            error = returned or "the policy returned nothing"
        else:
            error = "the policy returned done but " + "; ".join(env.get("reasons", []))
    first = scene.items[0]
    marks = dict(outcome.marks)
    return DryRunRecord(
        program_hash=None if program is None else program_hash(program),
        placement=scene.placement,
        seed=scene.seed,
        passed=passed,
        success=passed if judged else None,
        refusals=list(outcome.refusals),
        recoveries=int(outcome.recoveries),
        error=error,
        cut_sends=follower.cut_sends,
        sends=len(follower.actions),
        answers={
            "count": len(timed.answers),
            "longest_s": round(longest, 4),
            "total_s": round(sum(timed.answers), 4),
            "limit_s": settings.answer_limit_s,
        },
        ran_s=float(verb.data.get("seconds", 0.0)),
        took_s=round(took_s, 3),
        settings=settings.described() | {"placement": scene.placement},
        notes={
            "returned": returned,
            "marks": marks,
            "floor_s": outcome.floor_s,
            "cube_xy": [float(first.xy[0]), float(first.xy[1])],
            "gripper_at_grasp": outcome.grasp_opening,
            "failing_segment": max(marks, key=lambda k: marks[k]) if marks and not passed else None,
            "env": env,
            "timed_out": timed_out,
            "traceback_tail": outcome.traceback,
            "log": list(outcome.log)[-LOG_LINES:],
            "segment": {"ended": ended, "summary": verb.summary},
            "runner": dict(outcome.runner) | {"threads_ended": threads_ended},
            "world": {
                "steps": world.steps,
                "time_s": round(world.t_s, 3),
                "attaches": world.attaches,
                "notes": list(world.notes),
            },
        },
    )


async def dry_run(
    path: str | Path,
    settings: Settings | None = None,
    *,
    host: Callable[[], Host] | None = None,
) -> DryRunRecord:
    """A program's dry run: the file at `path` played by the program runner
    (`roboglot_caap.runner.program.ProgramRunner`) through the real backend over the world that
    `settings` give, ADR-0082's by default, and the record of how it ended.

    The file is read as Python reads a source file, its byte-order mark dropped and its line
    endings made LF, so the text that runs is the text the record's hash is of. The runner plays
    at `Settings.rate_hz`, counts `Settings.budget_s` of the arm's time, and the skills plan at
    `Settings.speed_scale` on CaaP's own cube task's planner, configuration and poses
    (`roboglot_caap.so101.skills.cube_task`). `host` makes the program's host, the sandbox's own
    (`PolicyHost`) by default, which starts a program only where ADR-0084 lets it; a host that
    refuses ends the dry run failed, with its reason. A program the sandbox's check turns away is a
    ValueError, as the runner raises it, before any arm is built."""
    settings = settings or Settings()
    program = Path(path)
    source = await asyncio.to_thread(program.read_text, encoding="utf-8-sig")
    task = cube_task()
    config = task["config"]
    config["control"] = dict(config.get("control") or {}) | {"speed_scale": settings.speed_scale}

    def runner_for(world: World, settings: Settings) -> ProgramRunner:
        return ProgramRunner(
            source,
            senses=world,
            name=program.name,
            rate_hz=settings.rate_hz,
            budget_s=settings.budget_s,
            host=host if host is not None else PolicyHost,
            kinematics=task["kinematics"],
            config=config,
            poses=task["poses"],
        )

    return await run_episode(runner_for, settings, program=source)


__all__ = [
    "ANSWER_LIMIT_S",
    "BUDGET_S",
    "JOIN_S",
    "MAX_STEP_DEG",
    "RATE_HZ",
    "RUNNERS_OWN_ENDINGS",
    "RUNNERS_WORDS",
    "SPEED_SCALE",
    "DryRunRecord",
    "ProgramOutcome",
    "RunnerFor",
    "Settings",
    "TimedRunner",
    "dry_run",
    "episode_outcome",
    "outcome_of",
    "program_hash",
    "run_episode",
]
