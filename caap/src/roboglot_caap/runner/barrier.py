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
- **Time is ticks.** `now` is the held request's tick and the ticks gathered since, over the
  rate, and sends nothing. The episode's budget is ticks too: no goal is gathered past it, and
  the request that reaches it ends the program.

The program is ended by raising `Stopped` on its thread, which is a BaseException, so the host's
handler of a skill's errors, which hands an Exception to the program as the call's error, lets it
through, and the host's own `finally` kills the child.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from roboglot_caap.so101.senses import STILL_DEG, STILL_S, Reading, Senses
from roboglot_caap.so101.types import JOINTS, Arm, Detection
from roboglot_lerobot.policy.loop import EXACT, FIRST_CHUNK_S, STARVE_S

PATIENCE_S = FIRST_CHUNK_S - STARVE_S
"""How long the program may leave the arm with nothing to send, in the arm's time, and how long
the runner waits for one answer, on the wall's: the loop's patience for a chunk, which one asked
for at a time gets for every chunk (`FIRST_CHUNK_S`), less a second (`STARVE_S`) for the answer
that ends the wait to land in. Past it the loop would end the segment as starved, with a reason
that says nothing of the program, so the runner ends it first and says why."""
TRACE_LEN = 32
"""How many of the gripper's latest readings a `Reading` carries: a second and more at any rate
the loop paces, which is more than any rule of settling looks back."""


@dataclass(frozen=True)
class Ending:
    """How an episode ended, the first way it did. `kind` is one of `done`, `failed` (the program
    returned something else), `raised` (it raised), `host` (its host ended it), `refused` (its
    host would not run it), `time` (its budget of the arm's time ran out), `wall` (its time on
    the wall's clock ran out), `still` (it left the arm with nothing to send too long), `slow` (it
    took too long to answer), `async` (the loop asked while a chunk still played) or `stopped`
    (a reset or a close). `reason` says it in a clause, and `rows` is what a program that
    returned `done` had gathered and not sent."""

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
    and the program's next `take` or `give` raises `Stopped`. `wall_s` bounds the program's own
    waits, so a program the loop has stopped asking is ended once its time on the wall's clock is
    up, rather than left waiting with its child."""

    def __init__(self, *, wall_s: float) -> None:
        self._cond = threading.Condition()
        self._request: Request | None = None
        self._answers: dict[int, tuple[dict[str, float], ...]] = {}
        self._ending: Ending | None = None
        self._deadline = time.monotonic() + wall_s
        self._wall_s = wall_s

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

    def ask(self, request: Request, within: float) -> tuple[dict[str, float], ...] | Ending | None:
        """The runner's side: post `request` and wait for the program's answer, for at most
        `within` seconds of the wall's clock. The answer's goals, the ending if the episode ended
        first, or None if `within` ran out."""
        with self._cond:
            if self._ending is not None:
                return self._ending
            self._request = request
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
                left = self._deadline - time.monotonic()
                if left <= 0:
                    self._ending = Ending(
                        "wall",
                        f"the program ran past its {self._wall_s:g} s of wall time, and was killed",
                    )
                    self._cond.notify_all()
                    raise Stopped(self._ending)
                self._cond.wait(left)

    def give(self, request: Request, rows: tuple[dict[str, float], ...]) -> None:
        """The program's side: answer `request` with `rows`, none for a hold."""
        with self._cond:
            if self._ending is not None:
                raise Stopped(self._ending)
            self._answers[request.seq] = rows
            self._cond.notify_all()


class Barrier:
    """The backend a program's skills drive across a `Link` (the module's docstring), on the
    program's thread only. `senses` answers what the joints cannot (`Senses`), `rate_hz` is the
    program's rate and `budget_s` its time on the arm, from the episode's first tick."""

    name = "roboglot"

    def __init__(self, link: Link, senses: Senses, *, rate_hz: float, budget_s: float) -> None:
        self.rate_hz = float(rate_hz)
        self.period_s = 1.0 / self.rate_hz
        self.budget_s = float(budget_s)
        self._link = link
        self._senses = senses
        self._held: Request | None = None
        self._pending: list[dict[str, float]] = []
        self._reading: Reading | None = None
        self._first: int | None = None
        self._joints: dict[str, float] = {}
        self._still_since: int | None = None
        self._anchor: dict[str, float] = {}
        self._trace: deque[tuple[float, float]] = deque(maxlen=TRACE_LEN)

    # ── time ────────────────────────────────────────────────────────────────────────────

    def now(self) -> float:
        tick = self._held.tick if self._held is not None else (self._first or 0)
        return (tick + len(self._pending)) * self.period_s

    @property
    def took_any(self) -> bool:
        """Whether the program has taken a request of the loop's yet: a program its host never
        ran has not."""
        return self._first is not None

    @property
    def arm_s(self) -> float:
        """The arm's time the episode has had, from its first tick to its latest reading."""
        if self._held is None or self._first is None:
            return 0.0
        return (self._held.tick - self._first) * self.period_s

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
        return self._senses.detect_cube(self._still())

    def refine_cube(self, hover_z: float) -> Detection | None:
        return self._senses.refine_cube(float(hover_z), self._still())

    def cube_in_bowl(self) -> bool:
        return bool(self._senses.cube_in_bowl(self._still()))

    def is_holding(self) -> bool:
        return bool(self._senses.is_holding(self.reading()))

    def status(self) -> dict[str, Any]:
        return {"ok": True, "errors": []}

    def close(self) -> None:
        pass

    # ── internals ───────────────────────────────────────────────────────────────────────

    def _gathered(self) -> tuple[dict[str, float], ...]:
        rows, self._pending = tuple(self._pending), []
        return rows

    def _hold_one(self) -> Request:
        """The request the program holds, taken first if it holds none yet."""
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

    def _still(self) -> Reading:
        """The latest reading once the arm has stood still for more than `STILL_S`, held with
        nothing sent until it has: the one a detection reads its frame from."""
        reading = self.reading()
        while reading.still_s <= STILL_S + EXACT:
            self.hold(self.period_s)
            reading = self.reading()
        return reading


__all__ = ["PATIENCE_S", "Barrier", "Ending", "Link", "Request", "Stopped"]
