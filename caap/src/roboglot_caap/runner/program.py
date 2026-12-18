"""A CaaP program as a policy: the runner Roboglot's policy loop asks for chunks, which runs the
program in its sandboxed child and answers with the goals its skills gather.

A program is one Python file whose `run(s)` calls the skills (`roboglot_caap.so101.skills`) and
returns `"done"` or `"failed: <reason>"`. `ProgramRunner` is a `PolicyRunner`
(`roboglot_lerobot.policy.runner`): each segment's `reset` starts an episode, which runs the
program through its host (`roboglot_caap.runner.policy_host.PolicyHost`, the sandbox, by default)
on a thread of its own, the program's text in the host's child and its skills in this process,
over a `Barrier` (`roboglot_caap.runner.barrier`) that turns them into chunks. What it keeps to:

- **One chunk at a time.** The skills' goals are gathered, and a read with goals gathered sends
  them as one chunk and waits for the reading the loop takes after it was played. So a program
  needs the loop to play each chunk out before it asks again (`--no-async-chunks`), and the
  runner tells from the ticks it is asked at: a request before the last chunk can have played
  out ends the program, with a reason that names the flag.
- **The first chunk holds two goals.** A runner whose first chunk holds one is asked every tick
  from then on, so the first answer of every episode is the runner's own: the arm's body held
  where it reads, two ticks, the gripper left out so a squeeze is kept. It also lets a loop
  that asks while chunks still play be told before the program has moved the arm.
- **A hold is an empty answer** and never a goal: the loop counts a second of goals that move the
  arm less than `STILL_DEG` as a stall. A run of holds is kept under `PATIENCE_S`, inside the
  loop's patience for a chunk, a move of less than `STILL_DEG` sends nothing, and a move whose
  goals creep holds the ticks that would make such a second (`Skills._paced`).
- **The step cap is no fault.** The backend never says that the cap cut a goal, in any key, and a
  move ends by sending its target again while the cap cut the last goal short and the arm went
  where it was sent, so a planned move the cap cuts on most sends still reaches its target. A
  goal clipped to a joint's travel is left to the loop's own guard (`CLIP_SUSTAIN_S`).
- **The arm's values are given.** The planner, the configuration and the poses the skills are
  built on are the runner's arguments, and nothing is read for one left out.
- **A chunk holds at most `MAX_CHUNK` goals**, the wire's limit, and a longer one goes out in
  parts, one a request, none of them once the episode has ended other than with done.
- **Each answer within `answer_s`** of the wall's clock, less the time the arm has already had
  nothing to send, down to `MIN_ANSWER_S`, and a program that takes longer is ended: on the arm
  the loop would starve it, and on a lockstep clock the arm would never know.
- **Two clocks.** The episode's budget is in the arm's time, ticks over the rate, and ends the
  program at the first request past it. Its time on the wall's clock kills the child, through the
  host's deadline while the program thinks and the runner's own while it waits for the loop.
- **A program outlives no segment.** The loop says nothing to its runner when it ends a segment,
  on a stall or its time, so a program left waiting for a request that does not come is ended
  (`roboglot_caap.runner.barrier.UNASKED_S`) and its child killed.
- **`reset` and `close` never wait.** They end the episode, kill its child from a thread of
  their own and return, and a new episode starts at once.
- **Done is a chunk with `done` set**, after the program returned `"done"`. Every other ending
  raises `ProgramError`, which ends the segment `error` with the reason as its text: a program
  that returned anything else, raised, ran out of either clock, held the arm too long, answered
  too slowly, or that its host refused or ended. The sandbox's refusal, where its child cannot
  cap itself (`SandboxRefused`, ADR-0084), is the reason in the host's own words. An episode
  ended by `reset` or `close` is `stopped`, whatever its host says of the stop after it.

`EpisodeRecord` is the runner's own account of each episode, for whatever judges it.
"""

from __future__ import annotations

import contextlib
import copy
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from roboglot_caap.hashing import program_sha256
from roboglot_caap.runner.barrier import PATIENCE_S, Barrier, Ending, Link, Request, Stopped
from roboglot_caap.runner.policy_host import PolicyHost, SandboxRefused
from roboglot_caap.runner.sandbox import check_ast
from roboglot_caap.so101.senses import Senses
from roboglot_caap.so101.skills import Skills
from roboglot_caap.so101.types import JOINTS, HostResult
from roboglot_lerobot.policy.loop import MAX_RATE_HZ, STARVE_S
from roboglot_lerobot.policy.protocol import MAX_CHUNK
from roboglot_lerobot.policy.runner import Chunk, Features, Observation

RATE_HZ = 10.0
"""The rate a program's goals go out at unless its runner is given another: the verbs' own tick
(`roboglot_lerobot.verbs.TICK_S`), at which the loop's step cap is the verbs' step."""
LOWEST_RATE_HZ = 10.0
"""The lowest rate a program runs at, the default: the verbs' own tick, and the one rate at which
the arm's speed under the cap has been measured. Slower, the loop's step cap gains nothing: a send
still moves a joint no more than the verbs' step, while the speed the cap allows falls with the
rate (`roboglot_lerobot.policy.loop.speed_cap`), so a slower rate only makes the arm slower. And
the loop ends a segment on a second of goals that leave the arm where it was (`STALL_S`): after a
close meets the cube, the round that finds the jaws stopped and `_finish`'s round of the target
are four ticks of them, and a lift's first sends, slow at the start of its ramp, add more
(`roboglot_caap.so101.skills.Skills._in_rounds`). At ten a second they take about half of that
second, and at five they can fill it."""
MIN_ANSWER_S = STARVE_S / 2
"""The least time on the wall's clock an answer is given, however long the arm has held still
before it was asked: the runner's own patience for an answer is cut by the time the arm has
already had nothing to send, so that the two together stay inside the loop's patience, down to
this, which leaves half of `STARVE_S` for the answer to land in."""
RATE_SOURCE = "the program runner's rate"
"""Where the rate comes from, as the loop quotes it in a refusal."""
PROBE_ROWS = 2
"""How many ticks the first answer of an episode holds the arm where it reads."""
KILL_S = 10.0
"""How long the thread that ends an episode goes on killing its child, while the episode's thread
is still alive: a child its host started just after the first kill is killed by a later one."""
LOG_LINES = 400
"""How many of the program's log lines a record keeps, its host's own bound."""


class Host(Protocol):
    """What runs a program: `PolicyHost`, or a test's stand-in. `run_policy` runs `src` to its
    end and calls `skills` for it, on the calling thread, and `stop` kills whatever it started.
    The runner calls `stop` from a thread of its own while `run_policy` runs, again and again
    until the program's thread ends (`KILL_S`), since a program that thinks calls no skill that
    could unwind it."""

    def run_policy(
        self, src: str, skills: Any, *, timeout_s: float | None = None
    ) -> HostResult: ...

    def stop(self) -> None: ...


class ProgramError(RuntimeError):
    """Why an episode ended other than with `done`, raised to the policy loop, which ends the
    segment `error` with this text. `kind` is the `Ending`'s."""

    def __init__(self, ending: Ending) -> None:
        super().__init__(ending.reason)
        self.kind = ending.kind
        self.ending = ending


@dataclass
class EpisodeRecord:
    """One episode, as the runner saw it.

    `ending` is the `Ending`'s kind (`running` until it ends) and `reason` its clause. `returned`,
    `error` and `traceback` are the program's, as its host reported them, and `log`, `marks`,
    `refusals`, `recoveries`, `plans`, `grasp_opening`, `motion_s`, `floor_s` and `catch_ups`
    its skills' telemetry. `arm_s` is the arm's time from the first request the program took to
    the latest, and `wall_s` the wall's from its reset to its end. `chunks`, `rows` and `holds`
    count the program's answers: those with goals, their goals, and the empty ones, the runner's
    first answer left out. `first_tick` and `last_tick` are the loop's ticks of the first and last
    request. `finished` is whether the program's thread has ended, after which nothing changes."""

    instruction: str
    program: str
    sha256: str
    ending: str = "running"
    reason: str = ""
    returned: str | None = None
    error: str | None = None
    traceback: str = ""
    log: list[str] = field(default_factory=list)
    marks: dict[str, float] = field(default_factory=dict)
    refusals: list[str] = field(default_factory=list)
    recoveries: int = 0
    plans: int = 0
    grasp_opening: float | None = None
    motion_s: float = 0.0
    floor_s: float = 0.0
    catch_ups: int = 0
    arm_s: float = 0.0
    wall_s: float = 0.0
    chunks: int = 0
    rows: int = 0
    holds: int = 0
    first_tick: int | None = None
    last_tick: int | None = None
    finished: bool = False


class ProgramRunner:
    """Run the program `source` as a policy, one episode a segment (the module's docstring).

    `senses` answers what the joints cannot (`roboglot_caap.so101.senses.Senses`), the same one
    for every episode, and one call at a time across them. `kinematics`, `config` and `poses` are
    the arm's, which the skills are built on (the planner, `config/` merged as `load_config`
    reads it, and the taught poses), and none is read for a caller that leaves it out:
    `roboglot_caap.so101.skills.cube_task()` names CaaP's own. Each episode has a copy of the
    planner of its own, since a stopped episode's thread can still be planning while the next one
    starts. `name` names the program in the record. `rate_hz` is the rate its goals go out at,
    `LOWEST_RATE_HZ` to the loop's highest. `budget_s` is each episode's time on the arm, the
    task's `budgets.episode_timeout_s` from `config` unless it is given, and `wall_s` its time on
    the wall's clock before its child is killed, twice the budget unless it is given. `answer_s`
    is how long one answer may take on the wall's clock. `host` makes each episode's host, a
    fresh one each, `PolicyHost` by default. `on_end` is handed each episode's record once it is
    final, on the episode's own thread, and whatever it raises is dropped: it is how a policy
    server says how each episode ended, which `manipulate`, ok on its time either way, cannot.

    The program is checked before anything else (`roboglot_caap.runner.sandbox.check_ast`), and a
    program that fails the check, a rate outside the band or a time that is not a positive number
    of seconds is a ValueError here, before any arm is asked for."""

    def __init__(
        self,
        source: str,
        *,
        senses: Senses,
        kinematics: Any,
        config: Mapping[str, Any],
        poses: Mapping[str, Any],
        name: str = "program",
        rate_hz: float = RATE_HZ,
        budget_s: float | None = None,
        wall_s: float | None = None,
        answer_s: float = PATIENCE_S,
        host: Callable[[], Host] = PolicyHost,
        on_end: Callable[[EpisodeRecord], None] | None = None,
    ) -> None:
        errors = check_ast(source, mode="policy")
        if errors:
            raise ValueError("the program fails the sandbox's check: " + "; ".join(errors))
        if not isinstance(senses, Senses):
            raise TypeError(f"senses must be a Senses, and {type(senses).__name__} is not one")
        rate = float(rate_hz)
        if not (math.isfinite(rate) and LOWEST_RATE_HZ <= rate <= MAX_RATE_HZ):
            raise ValueError(
                f"rate_hz={rate_hz!r} is outside the {LOWEST_RATE_HZ:g} to {MAX_RATE_HZ:g} Hz a "
                "program runs at"
            )
        if kinematics is None:
            raise TypeError("kinematics must be the arm's planner, and None is no planner")
        self.source = source
        self.senses = senses
        self.name = str(name)
        self.rate_hz = rate
        self.kinematics = kinematics
        self.config: dict[str, Any] = dict(config)
        self.poses: dict[str, Any] = dict(poses)
        if budget_s is None:
            budget_s = (self.config.get("budgets") or {}).get("episode_timeout_s")
            if budget_s is None:
                raise ValueError("no budget_s was given, and the config has no budgets")
        self.budget_s = _seconds("budget_s", budget_s)
        self.wall_s = _seconds("wall_s", 2 * self.budget_s if wall_s is None else wall_s)
        self.answer_s = _seconds("answer_s", answer_s)
        self.host = host
        self.on_end = on_end
        self.sha256 = program_sha256(source)
        self.senses_lock = threading.Lock()
        self._episode: _Episode | None = None
        self._episodes: list[_Episode] = []

    # ── the PolicyRunner ────────────────────────────────────────────────────────────────

    def reset(self, instruction: str) -> None:
        """End the episode running, if one is, without waiting for it, and start the next."""
        self._stop_current(Ending("stopped", "a new segment started"))
        episode = _Episode(self, str(instruction))
        self._episode = episode
        self._episodes.append(episode)
        episode.start()

    def features(self) -> Features:
        return Features(rate_hz=self.rate_hz, rate_source=RATE_SOURCE)

    def next_chunk(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        episode = self._episode
        if episode is None:
            raise RuntimeError("the program's runner was asked for a chunk before any reset")
        return episode.answer(observation, sent)

    def latency_s(self) -> float:
        return 0.0

    def close(self, reason: str = "the program's runner was closed") -> None:
        """End the episode running, if one is, without waiting for it, `stopped` with `reason`:
        a server that runs another program next says so, rather than that this one closed."""
        self._stop_current(Ending("stopped", reason))

    # ── the record ──────────────────────────────────────────────────────────────────────

    @property
    def episode(self) -> EpisodeRecord | None:
        """The latest episode's record as it stands, a copy, or None before the first."""
        return None if self._episode is None else self._episode.snapshot()

    @property
    def episodes(self) -> list[EpisodeRecord]:
        """Every episode's record, oldest first, each a copy."""
        return [episode.snapshot() for episode in self._episodes]

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the latest episode's thread, and the one killing its child if there is one,
        for at most `timeout` seconds. Whether they have ended."""
        episode = self._episode
        return True if episode is None else episode.join(timeout)

    def _stop_current(self, ending: Ending) -> None:
        if self._episode is not None:
            self._episode.stop(ending)


def _seconds(name: str, value: Any) -> float:
    seconds = float(value)
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"{name}={value!r} must be a number of seconds above 0")
    return seconds


class _Episode:
    """One episode: the program's thread, its host, its skills over a `Barrier`, the runner's
    side of the `Link`, and the record."""

    def __init__(self, runner: ProgramRunner, instruction: str) -> None:
        self.runner = runner
        self.link = Link(wall_s=runner.wall_s, period_s=1.0 / runner.rate_hz, first_rows=PROBE_ROWS)
        self.barrier = Barrier(
            self.link,
            runner.senses,
            rate_hz=runner.rate_hz,
            budget_s=runner.budget_s,
            senses_lock=runner.senses_lock,
        )
        self.skills = Skills(
            self.barrier,
            kinematics=copy.deepcopy(runner.kinematics),
            config=runner.config,
            poses=runner.poses,
        )
        self.host = runner.host()
        self.record = EpisodeRecord(
            instruction=instruction, program=runner.name, sha256=runner.sha256
        )
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="roboglot-caap-program", daemon=True)
        self.killer: threading.Thread | None = None
        self.started = time.monotonic()
        self.seq = 0
        self.probed = False
        self.expect: int | None = None
        """The earliest tick the next request can come at, one chunk at a time."""
        self.last: tuple[int, int] = (0, 0)
        """The tick of the last answer with goals in it, and how many it held."""
        self.idle_from = 0
        self.carry: tuple[dict[str, float], ...] = ()
        self.carry_done = False
        self.done_said = False

    def start(self) -> None:
        self.thread.start()

    # ── the runner's side ───────────────────────────────────────────────────────────────

    def answer(self, observation: Observation, sent: Mapping[str, float]) -> Chunk:
        tick = int(observation.tick)
        if self.expect is not None and tick < self.expect:
            at, n = self.last
            raise self._fail(
                Ending(
                    "async",
                    f"the loop asked for the program's next chunk at tick {tick}, before the "
                    f"chunk of {n} goals it was given at tick {at} had played out, and a program "
                    "is played one chunk at a time: run it with --no-async-chunks",
                )
            )
        if self.done_said:
            return Chunk(tick, (), done=True)
        if not self.probed:
            return self._probe(tick, observation)
        with self.lock:
            self.record.last_tick = tick
        ending = self.link.ending
        if ending is not None and ending.kind != "done":
            raise self._fail(ending)  # whatever it gave before is played no further
        if self.carry:
            rows, self.carry = self.carry[:MAX_CHUNK], self.carry[MAX_CHUNK:]
            return self._chunk(tick, rows, done=self.carry_done and not self.carry)
        self.seq += 1
        request = Request(
            seq=self.seq,
            tick=tick,
            reading=observation.reading,
            sent=dict(sent),
            idle_from=self.idle_from,
        )
        # the arm has had nothing to send since idle_from, which the loop's patience counts too
        idle_s = max(0, tick - self.idle_from) / self.runner.rate_hz
        within = min(self.runner.answer_s, max(MIN_ANSWER_S, PATIENCE_S - idle_s))
        got = self.link.ask(request, within)
        if got is None:
            raise self._fail(
                Ending(
                    "slow",
                    f"the program gave the arm no answer in {within:.3g} s of the wall's clock",
                )
            )
        if isinstance(got, Ending):
            if got.kind != "done":
                raise self._fail(got)
            rows, self.carry = got.rows[:MAX_CHUNK], got.rows[MAX_CHUNK:]
            self.carry_done = True
            return self._chunk(tick, rows, done=not self.carry)
        rows, self.carry = got[:MAX_CHUNK], got[MAX_CHUNK:]
        return self._chunk(tick, rows, done=False)

    def _probe(self, tick: int, observation: Observation) -> Chunk:
        body = {
            joint: float(observation.reading[f"{joint}.pos"])
            for joint in JOINTS
            if joint != "gripper" and f"{joint}.pos" in observation.reading
        }
        if not body:
            raise self._fail(
                Ending("refused", f"the arm's reading at tick {tick} named no joint to hold")
            )
        self.probed = True
        with self.lock:
            self.record.first_tick = tick
        rows = (body,) * PROBE_ROWS
        self._played(tick, len(rows))
        return Chunk(tick, rows)

    def _chunk(self, tick: int, rows: tuple[dict[str, float], ...], *, done: bool) -> Chunk:
        self._played(tick, len(rows))
        with self.lock:
            self.record.last_tick = tick
            if rows:
                self.record.chunks += 1
                self.record.rows += len(rows)
            elif not done:
                self.record.holds += 1
        if done:
            self.done_said = True
        return Chunk(tick, rows, done=done)

    def _played(self, tick: int, n: int) -> None:
        """Note an answer of `n` goals at `tick`: the loop plays them on the ticks after it, one
        at a time, and asks again on the tick after the last, which is the first it has nothing
        to send on."""
        self.expect = tick + n + 1
        if n:
            self.last = (tick, n)
            self.idle_from = tick + n + 1

    def _fail(self, ending: Ending) -> ProgramError:
        return ProgramError(self.stop(ending))

    def stop(self, ending: Ending) -> Ending:
        """End the episode with `ending` unless it has ended, kill its child from a thread of its
        own, and say the ending in force. Never waits."""
        final = self.link.end(ending)
        if self.killer is None:
            self.killer = threading.Thread(
                target=self._kill, name="roboglot-caap-kill", daemon=True
            )
            self.killer.start()
        return final

    def _kill(self) -> None:
        until = time.monotonic() + KILL_S
        while True:
            with contextlib.suppress(Exception):
                self.host.stop()
            self.thread.join(0.25)
            if not self.thread.is_alive() or time.monotonic() >= until:
                return

    def join(self, timeout: float | None) -> bool:
        until = None if timeout is None else time.monotonic() + timeout
        for thread in (self.thread, self.killer):
            if thread is None or not thread.ident:
                continue
            thread.join(None if until is None else max(0.0, until - time.monotonic()))
        return not any(t is not None and t.is_alive() for t in (self.thread, self.killer))

    # ── the program's side ──────────────────────────────────────────────────────────────

    def _run(self) -> None:
        result: HostResult | None = None
        ending: Ending | None = None
        try:
            result = self.host.run_policy(
                self.runner.source, self.skills, timeout_s=self.runner.wall_s
            )
        except Stopped:
            pass  # whoever stopped it set the ending
        except SandboxRefused as e:
            # the host's own words, whole. A stop from `_kill` while the host waits for its child
            # reads as one too, and the ending the stop set first is the one that holds.
            ending = Ending("refused", f"the program's host would not run it: {e}")
        except Exception as e:
            ending = (
                Ending("host", f"the program's host raised {_said(e)}")
                if self.barrier.took_any
                else Ending("refused", f"the program's host would not run it: {_said(e)}")
            )
        except BaseException as e:
            ending = Ending("host", f"the program's thread was stopped by {_said(e)}")
        else:
            ending = self._ending_of(result)
        final = self.link.end(ending) if ending is not None else self.link.ending
        self._close(result, final)
        if (on_end := self.runner.on_end) is not None:
            with contextlib.suppress(Exception):
                on_end(self.snapshot())

    def _ending_of(self, result: HostResult) -> Ending:
        if result.ok and result.returned == "done":
            return Ending("done", "the program returned done", rows=self.barrier.leftover())
        if result.ok:
            return Ending("failed", f"the program returned {result.returned!r}, not 'done'")
        if result.timed_out:
            return Ending(
                "wall",
                f"the program ran past its {self.runner.wall_s:g} s of wall time, and was killed",
            )
        error = result.error or "nothing said why"
        if result.traceback_tail:
            return Ending("raised", f"the program raised {error}")
        # a host that would not run the program raised (`_run`); one that reports a failure
        # started it, and its child ended without a word from the program, as a crash does
        return Ending("host", f"the program's host ended it: {error}")

    def _close(self, result: HostResult | None, final: Ending | None) -> None:
        tele: dict[str, Any] = {}
        with contextlib.suppress(Exception, Stopped):
            tele = dict(self.skills.telemetry())
        with self.lock:
            rec = self.record
            if final is not None:
                rec.ending, rec.reason = final.kind, final.reason
            if result is not None:
                rec.returned, rec.error = result.returned, result.error
                rec.traceback = result.traceback_tail
                rec.log, rec.marks = list(result.log), dict(result.marks)
                rec.refusals = list(result.refusals)
            else:
                rec.log = [str(line) for line in tele.get("log", [])][-LOG_LINES:]
                rec.marks = {str(k): float(v) for k, v in dict(tele.get("marks", {})).items()}
                rec.refusals = [str(r) for r in tele.get("refusals", [])]
            rec.recoveries = int(tele.get("recoveries", 0))
            rec.plans = int(tele.get("plans", 0))
            opening = tele.get("grasp_opening")
            rec.grasp_opening = None if opening is None else float(opening)
            rec.motion_s = float(tele.get("motion_s", 0.0))
            rec.floor_s = float(tele.get("floor_s", 0.0))
            rec.catch_ups = int(tele.get("catch_ups", 0))
            rec.arm_s = round(self.barrier.arm_s, 3)
            rec.wall_s = round(time.monotonic() - self.started, 3)
            rec.finished = True

    def snapshot(self) -> EpisodeRecord:
        with self.lock:
            record = copy.deepcopy(self.record)
        if record.ending == "running" and (ending := self.link.ending) is not None:
            record.ending, record.reason = ending.kind, ending.reason
        return record


def _said(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


__all__ = [
    "KILL_S",
    "LOWEST_RATE_HZ",
    "MIN_ANSWER_S",
    "PROBE_ROWS",
    "RATE_HZ",
    "RATE_SOURCE",
    "EpisodeRecord",
    "Host",
    "ProgramError",
    "ProgramRunner",
]
