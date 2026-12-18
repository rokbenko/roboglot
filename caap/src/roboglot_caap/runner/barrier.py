"""Where a program's skills meet the policy loop: the hand-off between the two threads, and the
backend the skills drive across it.

The loop asks the runner for a chunk on its worker thread, and the program runs on a thread of its
own, inside its host's `run_policy`, whose skill calls run in this process. `Link` passes one
request at a time between them: the runner posts the loop's observation and waits for an answer,
and the program takes the request, goes on until it has goals to send or something to read, and
answers. `Barrier` is the program's side of it, the backend `Skills` drives
(`roboglot_caap.so101.backend_base.RobotBackend`):

- **Goals are gathered, not sent.** `set_joints` adds a tick's goal to the chunk being built. A
  read with goals gathered answers the request it holds with them, as one chunk, and waits for the
  loop's next request, whose reading is the one that follows the chunk. A read with nothing
  gathered is answered from the request already held.
- **A hold is an empty answer**, a tick each: the arm holds the goals it has and nothing is sent,
  which the loop counts as a wait for the next chunk and not as goals. A run of them is kept
  under `PATIENCE_S`, inside the loop's patience, and a program that would hold longer is ended.
- **Time is ticks.** `now` is the held request's tick, or the latest one's, and the ticks
  gathered since, over the rate: it sends nothing, and waits for nothing but the episode's first
  request. The episode's budget is ticks too: no goal is gathered past it, and the request that
  reaches it ends the program.
- **Nothing after the end.** Once the episode has ended, every call that would read the arm,
  send it a goal, hold it or ask the world raises, and a `Senses` is asked nothing more: its
  calls are made one at a time across every episode of the runner, under the lock the runner
  hands each episode's barrier.

The program is ended by raising `Stopped` on its thread, which is a BaseException, so the host's
handler of a skill's errors, which hands an Exception to the program as the call's error, lets it
through, and the host's own `finally` kills the child.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from roboglot_caap.so101.senses import STILL_DEG, STILL_S, Reading, Senses
from roboglot_caap.so101.skills import JAWS_SETTLE_S
from roboglot_caap.so101.types import JOINTS, Arm, Detection
from roboglot_lerobot.policy.loop import EXACT, FIRST_CHUNK_S, STARVE_S
from roboglot_lerobot.real import SETTLE_GAP_S

T = TypeVar("T")

PATIENCE_S = FIRST_CHUNK_S - STARVE_S
"""How long the program may leave the arm with nothing to send, in the arm's time, and how long
the runner waits for one answer, on the wall's: the loop's patience for a chunk, which one asked
for at a time gets for every chunk (`FIRST_CHUNK_S`), less a second (`STARVE_S`) for the answer
that ends the wait to land in. Past it the loop would end the segment as starved, with a reason
that says nothing of the program, so the runner ends it first and says why."""
TRACE_LEN = 32
"""How many of the gripper's latest readings a `Reading` carries: a second and more at any rate
the loop paces, which is more than any rule of settling looks back."""
UNASKED_S = 10.0
"""How long, on the wall's clock, past twice the arm's time to play the program's last answer,
the program waits for the loop's next request before it takes the loop to have stopped asking:
its segment ended, on a stall, its time or a stop, with the program still running. It is ended
then and its child killed, rather than left waiting until its time on the wall runs out."""


@dataclass(frozen=True)
class Ending:
    """How an episode ended, the first way it did. `kind` is one of `done`, `failed` (the program
    returned something else), `raised` (it raised), `host` (its host ended it), `refused` (its
    host would not run it), `time` (its budget of the arm's time ran out), `wall` (its time on
    the wall's clock ran out), `still` (it left the arm with nothing to send too long), `slow` (it
    took too long to answer), `async` (the loop asked while a chunk still played), `unasked` (the
    loop stopped asking, its segment over) or `stopped` (a reset or a close). `reason` says it in
    a clause, and `rows` is what a program that returned `done` had gathered and not sent."""

    kind: str
    reason: str
    rows: tuple[dict[str, float], ...] = ()


class Stopped(BaseException):
    """Raised on the program's thread when its episode has ended, to unwind the program, its
    host and its child. A BaseException, so that the host's handler of a skill's errors does not
    hand it to the program to catch."""

    def __init__(self, ending: Ending) -> None:
        super().__init__(ending.reason)
        self.ending = ending


@dataclass(frozen=True)
class Request:
    """One request of the loop's, as the program takes it: `seq` counts them, `tick` and
    `reading` are the observation's, `sent` the goals the loop sent last, and `idle_from` the
    tick from which the loop has had nothing to send, the tick after the last chunk with goals
    in it was played out."""

    seq: int
    tick: int
    reading: Mapping[str, Any]
    sent: Mapping[str, float] = field(default_factory=dict)
    idle_from: int = 0


class Link:
    """The hand-off between the runner's thread and the program's, one per episode. The runner
    posts a request and waits for its answer (`ask`), and the program takes it (`take`) and
    answers it (`give`). The first `end` ends the episode for both: the runner's wait returns it,
    and the program's next `take` or `give` raises `Stopped`.

    Two clocks bound the program's own waits. `wall_s` is its time on the wall's clock in all. And
    a program left waiting for a request that does not come, `UNASKED_S` past twice the arm's
    time to play its last answer (`period_s` a goal, `first_rows` for the runner's own first
    answer), has had its segment ended under it by the loop, and is ended `unasked`."""

    def __init__(
        self,
        *,
        wall_s: float,
        period_s: float,
        first_rows: int = 0,
        unasked_s: float | None = None,
    ) -> None:
        self._cond = threading.Condition()
        self._request: Request | None = None
        self._answers: dict[int, tuple[dict[str, float], ...]] = {}
        self._ending: Ending | None = None
        self._deadline = time.monotonic() + wall_s
        self._wall_s = wall_s
        self._period_s = period_s
        self._unasked_s = UNASKED_S if unasked_s is None else unasked_s
        self._asked_by = self._due(first_rows)
        self._last_tick: int | None = None

    def _due(self, rows: int) -> float:
        return time.monotonic() + self._unasked_s + 2 * (rows + 1) * self._period_s

    @property
    def ending(self) -> Ending | None:
        with self._cond:
            return self._ending

    def end(self, ending: Ending) -> Ending:
        """End the episode with `ending`, unless it has ended already, and say the ending in
        force."""
        with self._cond:
            if self._ending is None:
                self._ending = ending
                self._cond.notify_all()
            return self._ending

    def check(self) -> None:
        """Raise `Stopped` if the episode has ended: the program's side, before anything it does."""
        with self._cond:
            if self._ending is not None:
                raise Stopped(self._ending)

    def ask(self, request: Request, within: float) -> tuple[dict[str, float], ...] | Ending | None:
        """The runner's side: post `request` and wait for the program's answer, for at most
        `within` seconds of the wall's clock. The answer's goals, the ending if the episode ended
        first, or None if `within` ran out."""
        with self._cond:
            if self._ending is not None:
                return self._ending
            self._request = request
            self._last_tick = request.tick
            self._cond.notify_all()
            until = time.monotonic() + within
            while request.seq not in self._answers and self._ending is None:
                left = until - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
            if self._request is request:
                self._request = None  # never taken: nobody is to answer it now
            if request.seq in self._answers:
                return self._answers.pop(request.seq)
            return self._ending

    def take(self) -> Request:
        """The program's side: wait for the runner's next request and take it."""
        with self._cond:
            while True:
                if self._ending is not None:
                    raise Stopped(self._ending)
                if self._request is not None:
                    request, self._request = self._request, None
                    return request
                now = time.monotonic()
                if now >= self._deadline:
                    self._end_here(
                        Ending(
                            "wall",
                            f"the program ran past its {self._wall_s:g} s of wall time, and was "
                            "killed",
                        )
                    )
                if now >= self._asked_by:
                    after = (
                        "never asked the program for a chunk"
                        if self._last_tick is None
                        else f"asked for nothing after tick {self._last_tick}"
                    )
                    self._end_here(
                        Ending(
                            "unasked",
                            f"the policy loop {after}: its segment had ended, with the program "
                            "still running",
                        )
                    )
                self._cond.wait(min(self._deadline, self._asked_by) - now)

    def _end_here(self, ending: Ending) -> None:
        """End the episode from the program's side, under the lock, and unwind the program."""
        self._ending = ending
        self._cond.notify_all()
        raise Stopped(ending)

    def give(self, request: Request, rows: tuple[dict[str, float], ...]) -> None:
        """The program's side: answer `request` with `rows`, none for a hold."""
        with self._cond:
            if self._ending is not None:
                raise Stopped(self._ending)
            self._answers[request.seq] = rows
            self._asked_by = self._due(len(rows))
            self._cond.notify_all()


class Barrier:
    """The backend a program's skills drive across a `Link` (the module's docstring), on the
    program's thread only. `senses` answers what the joints cannot (`Senses`), under
    `senses_lock`, which the runner shares among its episodes. `rate_hz` is the program's rate
    and `budget_s` its time on the arm, from the first tick the program is asked at."""

    name = "roboglot"

    def __init__(
        self,
        link: Link,
        senses: Senses,
        *,
        rate_hz: float,
        budget_s: float,
        senses_lock: threading.Lock | None = None,
    ) -> None:
        self.rate_hz = float(rate_hz)
        self.period_s = 1.0 / self.rate_hz
        self.budget_s = float(budget_s)
        self._link = link
        self._senses = senses
        self._senses_lock = senses_lock if senses_lock is not None else threading.Lock()
        self._held: Request | None = None
        self._pending: list[dict[str, float]] = []
        self._reading: Reading | None = None
        self._first: int | None = None
        self._latest: int | None = None
        self._joints: dict[str, float] = {}
        self._still_since: int | None = None
        self._anchor: dict[str, float] = {}
        self._trace: deque[tuple[float, float]] = deque(maxlen=TRACE_LEN)
        self._settle_ticks = max(1, math.ceil(JAWS_SETTLE_S * self.rate_hz - EXACT))

    # ── time ────────────────────────────────────────────────────────────────────────────

    def now(self) -> float:
        """The arm's time at the next goal to be gathered. The program's time starts at the
        first request it is asked, which a program's first call waits for, so a mark it sets
        before anything else is at that request and not at the runner's own first answer. It
        reads the time and nothing else, so it answers after the episode has ended too, as the
        skills' telemetry asks it to."""
        if self._held is None and self._latest is None:
            self._hold_one()
        tick = self._held.tick if self._held is not None else self._latest
        assert tick is not None
        return (tick + len(self._pending)) * self.period_s

    @property
    def took_any(self) -> bool:
        """Whether the program has taken a request of the loop's yet: a program its host never
        ran has not."""
        return self._first is not None

    @property
    def arm_s(self) -> float:
        """The arm's time the episode has had, from the first tick the program was asked at to
        the latest, whether or not it holds a request now."""
        if self._latest is None or self._first is None:
            return 0.0
        return (self._latest - self._first) * self.period_s

    # ── reads ───────────────────────────────────────────────────────────────────────────

    def reading(self) -> Reading:
        self._hold_one()
        if self._pending:
            self._answer(self._gathered())
        assert self._reading is not None
        return self._reading

    def get_joints(self) -> Arm:
        return dict(self.reading().joints)

    # ── sends ───────────────────────────────────────────────────────────────────────────

    def set_joints(self, target: Mapping[str, float]) -> None:
        held = self._hold_one()
        if self._past_budget(held.tick + len(self._pending) + 1):
            if self._pending:
                # what fits goes out, and the request after it is the one the budget ends on
                self._answer(self._gathered())
            self._out_of_time()
        self._pending.append({j: float(target[j]) for j in JOINTS if j in target})

    def hold(self, seconds: float) -> None:
        ticks = max(1, math.ceil(float(seconds) * self.rate_hz - EXACT))
        held = self._hold_one()
        until = held.tick + len(self._pending) + ticks
        if self._pending:
            self._answer(self._gathered())
        while (held := self._hold_one()).tick < until:
            if (held.tick + 1 - held.idle_from) * self.period_s >= PATIENCE_S - EXACT:
                self._end(
                    "still",
                    f"the program left the arm with nothing to send for {PATIENCE_S:g} s, and "
                    f"the policy loop ends a segment after {FIRST_CHUNK_S:g} s of that",
                )
            self._answer(())

    def leftover(self) -> tuple[dict[str, float], ...]:
        """The goals gathered and never sent, which a program that has returned leaves."""
        return self._gathered()

    # ── what the joints cannot say ──────────────────────────────────────────────────────

    def detect_cube(self) -> Detection | None:
        reading = self._still(STILL_S)
        return self._sense(lambda: self._senses.detect_cube(reading))

    def refine_cube(self, hover_z: float) -> Detection | None:
        reading = self._still(STILL_S)
        return self._sense(lambda: self._senses.refine_cube(float(hover_z), reading))

    def cube_in_bowl(self) -> bool:
        reading = self._still(STILL_S)
        return bool(self._sense(lambda: self._senses.cube_in_bowl(reading)))

    def is_holding(self) -> bool:
        reading = self._still(SETTLE_GAP_S, at_most=self._settle_ticks, past=False)
        return bool(self._sense(lambda: self._senses.is_holding(reading)))

    def status(self) -> dict[str, Any]:
        return {"ok": True, "errors": []}

    def close(self) -> None:
        pass

    # ── internals ───────────────────────────────────────────────────────────────────────

    def _sense(self, ask: Callable[[], T]) -> T:
        """Ask the `Senses`, one call at a time across the runner's episodes, and never once
        this episode has ended."""
        with self._senses_lock:
            self._link.check()
            return ask()

    def _gathered(self) -> tuple[dict[str, float], ...]:
        rows, self._pending = tuple(self._pending), []
        return rows

    def _hold_one(self) -> Request:
        """The request the program holds, taken first if it holds none yet. Raises `Stopped`
        once the episode has ended, whatever the program asks for."""
        self._link.check()
        if self._held is None:
            self._take()
        assert self._held is not None
        return self._held

    def _answer(self, rows: tuple[dict[str, float], ...]) -> None:
        """Answer the request held with `rows`, none for a hold, and take the next."""
        held = self._hold_one()
        self._held = None
        self._link.give(held, rows)
        self._take()

    def _take(self) -> None:
        request = self._link.take()
        self._held = request
        if self._first is None:
            self._first = request.tick
        self._latest = request.tick
        joints: dict[str, float] = {}
        for joint in JOINTS:
            value = request.reading.get(f"{joint}.pos", self._joints.get(joint))
            if value is None:
                raise ValueError(f"the arm's reading at tick {request.tick} has no {joint}")
            joints[joint] = float(value)
        self._joints = joints
        if (
            self._still_since is None
            or request.idle_from > self._still_since
            or any(abs(joints[j] - self._anchor[j]) > STILL_DEG for j in JOINTS)
        ):
            self._still_since, self._anchor = request.tick, dict(joints)
        t = request.tick * self.period_s
        self._trace.append((t, joints["gripper"]))
        self._reading = Reading(
            tick=request.tick,
            t=t,
            joints=joints,
            sent={str(k): float(v) for k, v in request.sent.items()},
            frames={k: v for k, v in request.reading.items() if not str(k).endswith(".pos")},
            still_s=(request.tick - self._still_since) * self.period_s,
            gripper=tuple(self._trace),
        )
        if self._past_budget(request.tick):
            self._out_of_time()

    def _past_budget(self, tick: int) -> bool:
        first = self._first if self._first is not None else tick
        return (tick - first) * self.period_s > self.budget_s + EXACT

    def _out_of_time(self) -> None:
        self._end("time", f"the program ran out of its {self.budget_s:g} s of the arm's time")

    def _end(self, kind: str, reason: str) -> None:
        raise Stopped(self._link.end(Ending(kind, reason)))

    def _still(self, seconds: float, *, at_most: int | None = None, past: bool = True) -> Reading:
        """The latest reading once the arm has stood still with nothing sent for more than
        `seconds` (`past`), or for `seconds` at the least, held a tick at a time until it has,
        for `at_most` ticks if that is given: the reading a detection reads its frame from, and
        the one a grasp is judged on."""
        reading = self.reading()
        waited = 0
        while (
            reading.still_s <= seconds + EXACT if past else reading.still_s < seconds - EXACT
        ) and (at_most is None or waited < at_most):
            self.hold(self.period_s)
            reading = self.reading()
            waited += 1
        return reading


__all__ = ["PATIENCE_S", "UNASKED_S", "Barrier", "Ending", "Link", "Request", "Stopped"]
