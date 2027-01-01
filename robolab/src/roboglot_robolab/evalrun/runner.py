"""The run: slots side by side, each one engine and one session at a time.

A slot takes a task, starts an engine for it and flies its runs one after another. For each run it
waits until the far end says an episode has begun, starts a session, watches both, and reads the
verdict from the row RoboLab writes. The simulator stands still whenever the pilot has not asked
for a move, so nothing here is ever in a hurry: a session that waits out a usage limit costs its
episode no simulated time.

**What counts.** An episode counts from the moment its session could act. A session that never
could, because the robot's server did not come up or its opening event was not what was asked for,
is `grounded`: no step was played that its pilot had asked for, and the episode is still to be
flown. Its robot's server may have had the arm held still for the episode's first half second,
which the next session's does not do again. Everything after that counts as it stands, whoever is
to blame, and RoboLab's row says how. But a session that a limit, an outage, a lost connection or a
crash of Claude Code's own broke off has not ended: it is resumed where it was, in the same episode.

**A pilot that stops while its episode runs on has stopped.** Its session is over. The far end holds
the arm where it is until the task's time limit, and RoboLab writes its row. Nobody tells the pilot
that the episode runs on: RoboLab ends one the moment its success check passes, so that would tell
it what the check says.

**For practice `--send-on` tells it so,** in one fixed message (`pilot.SEND_ON`), and the same
session goes on, with its robot's server and its seat as they were. It is not told so before its
opening event has been held to what was asked for, since one that has no tools has not stopped but
never could begin. Nor is it after a refusal, a limit, a lost connection or an error, nor once it
has been told three times in a row and the robot has not moved since: then its word stands.

**An episode whose engine died** (or whose machine did) has no row, and no hand writes one. RoboLab
begins such a run again when it is started again, as it does for anyone. This runner then says `end`
at once instead of flying it a second time, RoboLab stands still until the task's time limit and
writes its row, and the ledger says what happened.

**What repeats is stopped.** One episode may be lost to an accident, and two in a row in one slot
are none. Where they are of one task, that task is set aside for this run and the slot flies the
next. Where they are of two, or where three in a row are lost over all slots, it is no task's own
trouble and would go on until every episode is lost: the run stops there and says what repeated
(`Runner._brake`). What was lost stays lost and is counted.
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
from collections import Counter, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import Any, NoReturn, Protocol

from roboglot_robolab.farend.wirecodec import Refused, Status

from .engine import UNKNOWN, Engine, EngineFailed, differ
from .experiment import CHANGES, Experiment, Refusal, same_commit
from .far import Gone, Line, say_end
from .figures import in_words, many
from .keeper import HOLD
from .ledger import (
    CLOSED,
    ENDED,
    FLYING,
    LONG_WAIT_S,
    OPEN,
    Flight,
    Key,
    Ledger,
    LedgerError,
    stamp,
)
from .pilot import SENT_IN_A_ROW, Air, Session
from .rows import Row, RowError, mend, row_of, rows, sync
from .stream import (
    HEARD_OVER,
    Ending,
    Record,
    clean,
    ending_of,
    is_ours,
    objections,
    server_failed,
)

SESSION_TRIES = 3
"""How often an episode's session is started where the earlier ones could not act. The robot's
server failed to come up once on a machine under load, and nothing had moved."""
ENGINE_TRIES = 3
"""How many engines in a row may fail on one task without finishing an episode that was flown in
them, before the task is set aside for this run."""
LOST_IN_A_ROW = 3
"""How many episodes may be lost one after the other, over all slots, until the run stops. A task
that is set aside because no engine comes up on it counts as one."""
LOST_IN_A_SLOT = 2
"""And within one slot, where the good flights of the others would hide it. Two of one task set that
task aside, and the slot goes on with another. Two of two tasks stop the run."""
LOSES = ("engine_died", "no_picture", "session_failed", "outage", "refused")
"""The ends that count as such a loss. One whose pilot never played a step does too, however it
ended: then the pilot could not act, or nothing it was told made it."""
WELL = ("pilot_done", "episode_over")
"""And those that say all is well again."""
CREDITS = "usage credits"
"""The name `Limits` keeps it under that the account pays beyond its plan."""
ASK_S = 10.0
"""How long a session may take to end its turn when it is asked to, and say its last account."""
RESET_MARGIN_S = 30.0
"""How long after a limit's reset the session goes on."""

DONE, REFUSED, STOPPED, WRONG, LOST = 0, 2, 3, 4, 5
"""How `run` exits: every episode is flown and none was lost to a fault that was not the pilot's;
it would not start; it stopped with episodes left as it was told to, and a usage limit tells it to;
it stopped because something is wrong and a person has to look; every episode is flown, and some
were lost so."""

GO, NO_MORE, LAND, DROP = range(4)
"""How far the run is being stopped: not at all; no new episode; those in the air are ended now and
their rows waited for; everything ends at once."""
ASKED = {
    NO_MORE: "asked to stop: what is in the air is finished first, and Ctrl-C again ends it now",
    LAND: "asked to stop now: what is in the air is ended, and its rows are waited for",
    DROP: "asked to stop at once: what is in the air counts as it stands",
}


class Pilot(Protocol):
    """What a slot asks of a session (`pilot.Session`)."""

    id: str
    record: Record

    @property
    def expected(self) -> Any: ...
    @property
    def runs(self) -> bool: ...
    @property
    def waits(self) -> bool: ...
    def start(self, *, resume: bool = False, words: str = "", served: bool = False) -> None: ...
    def say(self, words: str) -> None: ...
    def finish(self) -> None: ...
    def stop(self, *, ask_s: float = 0.0) -> None: ...
    def ending(self) -> Ending: ...


@dataclass(frozen=True)
class Options:
    """What may differ from one start of an experiment to the next."""

    max_sessions: int
    slots: int = 1
    stop_at: float = 0.9
    """The share of a usage limit's window at which no further session is begun."""
    when_limited: str = "stop"
    """`stop`, or `wait` until that window resets."""
    wait_s: float = 6 * 3600.0
    """How long one episode may wait for limits and outages, all together."""
    session_s: float = 90 * 60.0
    """How long the robot may stand and wait for one session, all together. What the simulator takes
    to play a move is not the pilot's time, and neither is a wait for a limit or an outage."""
    grace_s: float = 60.0
    """How long a session may talk on once its episode is over, and how long its process may take to
    leave once nothing more is said to it."""
    silent_s: float = 900.0
    """How long a session may say nothing at all while the robot stands. While the LLM thinks,
    Claude Code says so every few seconds. While the robot plays it may say nothing: eight moves of
    up to 56 seconds passed without a word (real flights, December 2026), and one call may be a
    chain of many."""
    still_s: float = 1800.0
    """How long an engine may answer nothing at all while its process runs, and how long it may show
    no change while it is not waiting for the pilot. After an `end` it plays what is left of the
    task's time. One that tells of none of those steps gets the time they may take it
    (`keeper.HOLD`)."""
    backoff_s: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 480.0, 600.0)
    """How long to wait after each outage in a row that names no end, and before another session is
    started where one could not act."""
    poll_s: float = 0.25
    keep_pictures: bool = False
    air: Path | None = None
    """Where the sessions fly from, where that is not the experiment's own folder."""
    keep_free_gb: float = 0.0
    """How much has to be left on the disk for another session to be begun. A disk that is full ends
    every engine at once, and what they had in the air is lost."""


class _Enough(Exception):
    """This slot begins nothing more."""


@dataclass(frozen=True)
class Landed:
    """How a session ended, for the ledger."""

    how: str
    """One of `ledger.HOW`."""
    why: str = ""
    flown: bool = True
    """Whether the pilot could act at all."""
    halt: str = ""
    """Why the whole run has to stop, where every episode would end the same way."""


@dataclass
class Outcome:
    """What came of one thing a slot did, for the brake."""

    slot: int
    task: str
    what: str
    """In a few words, such as `A run 3 (engine died)`."""
    why: str
    lost: bool | None
    """None says neither that something is wrong nor that all is well, as with a session that ran
    out of time or that was stopped by hand."""


class Limits:
    """The account's usage limits as its sessions last reported them.

    Sessions side by side speak of one account, each about once and as it begins, and each is asked
    for its word again at every look. So a word counts by when it was said: one that is read again
    never takes the place of a newer one. One from a time to come was said before the clock was set
    back, and any other takes its place."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._said: dict[str, tuple[float, float, float]] = {}
        """Of each window by its name: when it was spoken of last, the share used, its reset."""

    def note(self, said: Mapping[str, Any]) -> None:
        if not said:
            return
        at, resets = float(said.get("at") or 0.0), float(said.get("resets") or 0.0)
        told = {name: (w["used"], w["resets"]) for name, w in (said.get("windows") or {}).items()}
        # no share of the plan excuses this, and it ends as the window does that is used up
        told[CREDITS] = (math.inf if said.get("overage") else 0.0, resets)
        now = time.time() + 1.0  # the times are rounded
        with self._lock:
            for name, (used, ends) in told.items():
                before = self._said.get(name, (math.inf, 0.0, 0.0))[0]
                if before > now or before <= at <= now:
                    self._said[name] = (at, used, ends)

    def forget_endless(self) -> None:
        """Leaves out what names no reset. What an earlier runner heard of it would never end, and
        no session could be begun to hear how it is now."""
        with self._lock:
            self._said = {name: said for name, said in self._said.items() if said[2]}

    def objection(self, stop_at: float, now: float) -> tuple[str, float]:
        """Why no further session should be begun, and when that ends where a reset ends it."""
        with self._lock:
            for name, (_at, used, resets) in sorted(self._said.items()):
                if used < stop_at or 0 < resets <= now:
                    continue  # or it has begun anew since, and nothing has been said of it yet
                why = (
                    "the account is paying for this in usage credits, beyond its plan"
                    if name == CREDITS
                    else f"{used:.0%} of the {name} limit is used, and --stop-at-utilization is "
                    f"{stop_at:.0%}"
                )
                until = f"It resets at {stamp(resets)}" if resets else "It names no reset"
                return f"{why}. {until}", resets
        return "", 0.0


class Runner:
    """One start of `roboglot-robolab run`, from the lock being taken to its exit code."""

    def __init__(
        self,
        experiment: Experiment,
        ledger: Ledger,
        options: Options,
        *,
        new_engine: Callable[..., Engine],
        new_session: Callable[..., Pilot],
        secrets: list[str] | None = None,
        changed: Callable[[], str] = lambda: "",
        computer: Mapping[str, Any] | None = None,
        out: Callable[[str], None] = lambda _line: None,
    ) -> None:
        """`new_engine(task=, folder=, start=)` and `new_session(air=, record=, session=,
        instruction=, address=, folder=)` make what a slot starts. `secrets` are kept out of every
        record. `changed` is asked before each session, and says so where what flies is no longer
        what the experiment froze. `computer` is what the ledger says of the one this runs on
        (`experiment.this_computer`)."""
        self.experiment = experiment
        self.ledger = ledger
        self.options = options
        self.air = experiment.air(options.air)
        self.new_engine = new_engine
        self.new_session = new_session
        self.secrets = secrets or []
        self._hidden = [secret.encode() for secret in self.secrets]
        self.changed = changed
        self.computer = dict(computer or {})
        self.limits = Limits()
        self.level = GO
        self.reasons: list[str] = []
        self.code = DONE
        self.begun = 0
        self.aside: set[str] = set()
        """The tasks nothing more is flown of until the runner is started again."""
        self.served = False
        """Whether the LLM has answered any session since the runner was started. What the service
        turns down before that is most likely wrong here, as a key with a letter missing is."""
        self._out = out
        self._asked = GO
        self._lock = threading.RLock()
        self._queue: deque[str] = deque()
        self._outcomes: list[Outcome] = []
        self._braked = False
        self._warned: set[str] = set()

    # ── the run ──────────────────────────────────────────────────────────────────────────────

    def run(self) -> int:
        self._begin()
        slots = [
            threading.Thread(target=Slot(self, n).run, name=f"slot {n}", daemon=True)
            for n in range(min(self.options.slots, len(self._queue)))
        ]
        for slot in slots:
            slot.start()
        try:
            while alive := [slot for slot in slots if slot.is_alive()]:
                self.heed()
                alive[0].join(0.1)
        except BaseException:
            self.halt("the runner itself was interrupted", level=DROP, code=STOPPED)
            for slot in slots:
                slot.join(60.0)
            raise
        return self._end()

    def _begin(self) -> None:
        first = self.ledger.last("experiment")
        if first is None:
            self.ledger.say("experiment", id=self.experiment.id)
        elif first["id"] != self.experiment.id:
            raise Refusal(
                f"{self.ledger.path} belongs to an experiment with other settings than "
                f"{self.experiment.path} says: one of the two files is not this folder's"
            )
        self.ledger.say(
            "runner",
            pid=os.getpid(),
            slots=self.options.slots,
            max_sessions=self.options.max_sessions,
            air=str(self.options.air or ""),
            **self.computer,
        )
        for line in self.ledger.all("ended"):
            self.limits.note((line.get("told") or {}).get("limits", {}).get("last") or {})
        self.limits.forget_endless()
        for flight in list(self.ledger.flights.values()):
            if flight.state == FLYING:
                # its session died with the runner that watched it, whatever it was doing
                task, run = flight.key
                told = self._account(flight)
                self.ledger.say(
                    "ended", task=task, run=run, how="runner_died", why="", played=None, told=told
                )
        # what was begun is finished first, and what would not start is tried again after the rest
        aside = {line["task"] for line in self.ledger.all("aside")}
        order = sorted(
            self.experiment.tasks, key=lambda task: (task in aside, self.folder(task) is None)
        )
        self._queue = deque(task for task in order if self.left(task))
        shutil.rmtree(self.air, ignore_errors=True)
        left = sum(len(self.left(task)) for task in self._queue)
        self.say(f"{len(self.experiment.keys) - left} episodes are done and {left} are left")

    def _account(self, flight: Flight) -> dict[str, Any]:
        """What a session came to, from its record alone, where the runner that watched it died."""
        path = self.experiment.episode(flight.key) / "stream.jsonl"
        return Record.reread(path, flight.session).totals() if path.exists() else {}

    def _end(self) -> int:
        left = sum(len(self.left(task)) for task in self.experiment.tasks)
        if left and self.code == DONE:
            self.halt("no task is left that can be flown now", code=WRONG)
        flown = [self.ledger.flight(key) for key in self.experiment.keys]
        faults = Counter(flight.fault for flight in flown if flight.fault)
        lost = sum(faults.values())
        if not left and self.code in (DONE, STOPPED):
            self.code = LOST if lost else DONE
        why = "; ".join(self.reasons)
        try:
            self.ledger.say("runner_end", code=self.code, why=why, left=left, lost=lost)
        except (OSError, LedgerError) as e:
            # as on a full disk. What was flown is in the ledger already, and that is what counts
            self.code = WRONG
            why = "; ".join([*self.reasons, f"the ledger took no last line: {e}"])
        if left:
            self.say(f"stopped with {left} episodes left: {why}")
        else:
            wrong = f", and something is wrong: {why}" if self.code == WRONG else ""
            self.say(f"every episode is flown{wrong}")
        if lost:
            self.say(
                f"lost to a fault that was not the pilot's: {many(lost, 'episode')} "
                f"({in_words(faults)}). Each counts as its row says"
            )
        if left:
            first = "put that right, and then " if self.code == WRONG else ""
            self.say(f"{first}start the same command again to go on from here")
        return self.code

    def interrupted(self) -> None:
        """A Ctrl-C: one level further than the run is at. A signal handler calls this, so it only
        leaves word, and the main thread's next look does it."""
        self._asked = min(max(self.level, self._asked) + 1, DROP)

    def terminated(self) -> None:
        """The system asks for an end, and may not wait long for it."""
        self._asked = max(self._asked, LAND)

    def heed(self) -> None:
        """Does what the two above left word of."""
        if self._asked > self.level:
            self.halt(ASKED[self._asked], level=self._asked)

    def halt(self, why: str, *, level: int = NO_MORE, code: int = STOPPED) -> None:
        """No new episode from here on, or less than that."""
        with self._lock:
            if why and why not in self.reasons:
                self.reasons.append(why)
                self.say(f"no new episode is begun: {why}" if level == NO_MORE else why)
            self.level = max(self.level, level)
            self.code = max(self.code, code)

    def say(self, text: str, slot: int | None = None) -> None:
        where = "" if slot is None else f"slot {slot}  "
        text = clean(text.encode("utf-8", "backslashreplace"), self._hidden).decode()
        self._out(f"{time.strftime('%H:%M:%S')}  {where}{text}")

    def warn(self, text: str, slot: int) -> None:
        """Says once what every engine of the run would have said."""
        with self._lock:
            if text in self._warned:
                return
            self._warned.add(text)
            self.say(text, slot)

    # ── what the slots share ─────────────────────────────────────────────────────────────────

    def take(self) -> str | None:
        """The next task with runs left, or None once there is none or no more is to begin."""
        with self._lock:
            if self.level or not self._queue:
                return None
            return self._queue.popleft()

    def left(self, task: str) -> list[int]:
        """The runs of a task that have no verdict in the ledger yet."""
        return [
            run
            for run in range(self.experiment.episodes)
            if self.ledger.flight((task, run)).state != CLOSED
        ]

    def folder(self, task: str) -> Path | None:
        """Where a task's engine writes, once it has been given a place. It keeps that place for
        good: RoboLab skips the runs it finds there, and its merge refuses a task found in two."""
        line = self.ledger.last("task", task=task)
        return None if line is None else self.experiment.root / str(line["folder"])

    def place(self, task: str, slot: int) -> Path:
        found = self.folder(task)
        if found is None:
            self.ledger.say("task", task=task, folder=f"slots/{slot}/{task}")
            found = self.folder(task)
            assert found is not None
        return found

    def may_begin(self, slot: int) -> bool:
        """Whether one more session may be started, counted where it may."""
        wrong = self.changed() or self._no_room()
        if wrong:
            self.halt(wrong, code=WRONG)
            return False
        told = ""
        while True:
            with self._lock:
                if self.level:
                    return False
                if self.experiment.stop_file.exists():
                    self.halt(f"{self.experiment.stop_file} is there")
                    return False
                if self.begun >= self.options.max_sessions:
                    self.halt(f"--max-sessions {self.options.max_sessions} have been started")
                    return False
                why, until = self.limits.objection(self.options.stop_at, time.time())
                if not why:
                    self.begun += 1
                    return True
                if self.options.when_limited != "wait" or not until:
                    self.halt(why)
                    return False
            if why != told:  # for the first time, or another limit holds it now
                self.say(f"waiting: {why}", slot)
                self.ledger.say("waiting", slot=slot, why=why)
                told = why
            time.sleep(min(self.options.poll_s, max(0.0, until - time.time()) + 0.01))

    def _no_room(self) -> str:
        """Why the disks that an episode is written to have no room for another, or nothing."""
        for folder in (self.experiment.root, self.air):
            there = next((one for one in (folder, *folder.parents) if one.exists()), folder)
            free = shutil.disk_usage(there).free / 1e9
            if free < self.options.keep_free_gb:
                return (
                    f"{free:.1f} GB are left on the disk that has {there}, and --keep-free-gb is "
                    f"{self.options.keep_free_gb:g}. Make room on it"
                )
        return ""

    def ended(
        self, key: Key, how: str, why: str, told: dict[str, Any], *, slot: int, played: int
    ) -> Outcome:
        """Writes down how a flight ended, after so many control steps of its pilot's, and stops
        the run where it is one loss too many."""
        lost: bool | None = None
        if how in LOSES or (how != "stopped" and not played):
            lost = True
        elif how in WELL:
            lost = False
        what = how.replace("_", " ") + ("" if played else " with no step played")
        with self._lock:
            self.ledger.say(
                "ended", task=key[0], run=key[1], how=how, why=why, played=played, told=told
            )
            said = f"{key[0]} run {key[1]} ({what})"
            return self._note(Outcome(slot, key[0], said, why, lost))

    def row_lost(self, key: Key, outcome: Outcome, why: str) -> None:
        """A flight had ended, and its engine failed before it wrote the row."""
        with self._lock:
            self.ledger.say("row_lost", task=key[0], run=key[1], why=why)
            if not outcome.lost:
                outcome.what += ", whose row was never written"
                outcome.why, outcome.lost = why, True
                self._brake(outcome.slot)

    def closed(self, key: Key, row: Row) -> None:
        """Writes down the verdict RoboLab gave. It says nothing to the brake: the row may be of a
        run that nobody flew (`Slot._episode`)."""
        self.ledger.say(
            "closed",
            task=key[0],
            run=key[1],
            success=row.success,
            steps=row.steps,
            env_name=row.env_name,
            row=row.sha256,
            **({} if row.decided else {"no_verdict": True}),
        )

    def will_not_start(self, task: str, why: str, slot: int) -> None:
        """No engine comes up on a task, and none of its episodes is lost by it. It is one loss for
        the brake, since there may be a next task like it, and one more."""
        with self._lock:
            self._set_aside(task, why, slot)
            self._note(Outcome(slot, task, f"{task} (set aside)", why, lost=True))

    def _set_aside(self, task: str, why: str, slot: int) -> None:
        self.aside.add(task)
        self.ledger.say("aside", task=task, why=why)
        self.say(f"{task} is set aside for this run: {why}", slot)
        self.reasons.append(f"{task} was set aside: {why}")
        self.code = max(self.code, WRONG)

    def _note(self, outcome: Outcome) -> Outcome:
        self._outcomes.append(outcome)
        self._brake(outcome.slot)
        return outcome

    def _brake(self, slot: int) -> None:
        """Stops where one loss follows the other: a task that lost them alone, or the run. What the
        losses of two tasks share costs the next episode too, whatever it is, and only a person can
        find it."""
        if self._braked:
            return
        told = [one for one in self._outcomes if one.lost is not None]
        here = _in_a_row([one for one in told if one.slot == slot])
        everywhere = _in_a_row(told)
        tasks = {one.task for one in here}
        if len(here) >= LOST_IN_A_SLOT and len(tasks) > 1:
            self._braked = True
            self.halt(_lost(here, f" in slot {slot}"), code=WRONG)
        elif len(everywhere) >= LOST_IN_A_ROW:
            self._braked = True
            self.halt(_lost(everywhere), code=WRONG)
        elif len(here) >= LOST_IN_A_SLOT and not tasks <= self.aside:
            self._set_aside(here[0].task, _lost(here, f" in slot {slot}"), slot)


def _in_a_row(seen: list[Outcome]) -> list[Outcome]:
    """The losses at the end of what was seen, with nothing good after the first."""
    return list(takewhile(lambda one: bool(one.lost), reversed(seen)))[::-1]


def _lost(losses: list[Outcome], where: str = "") -> str:
    each = ", ".join(one.what for one in losses)
    return (
        f"{len(losses)} in a row were lost{where}: {each}. The last one's word was: "
        f"{losses[-1].why or 'none'}"
    )


class Slot:
    """One engine after another, and one session at a time in it."""

    def __init__(self, runner: Runner, number: int) -> None:
        self.runner = runner
        self.number = number
        self.landed = 0
        """How many flights got the row of the engine they were flown in."""

    def run(self) -> None:
        try:
            while (task := self.runner.take()) is not None:
                self._task(task)
        except _Enough:
            pass
        except (Refusal, RowError, LedgerError) as e:
            self.runner.halt(str(e), code=WRONG)
        except Exception as e:
            # A mistake of this program's own. The ledger is as true as before it, so the run stops
            # rather than guess.
            traceback.print_exc(file=sys.stderr)
            self.runner.halt(f"slot {self.number} failed: {type(e).__name__}: {e}", code=WRONG)

    def say(self, text: str) -> None:
        self.runner.say(text, self.number)

    # ── a task ───────────────────────────────────────────────────────────────────────────────

    def _task(self, task: str) -> None:
        runner = self.runner
        folder = runner.place(task, self.number)
        barren = 0
        while runner.left(task):
            if runner.level or task in runner.aside:
                return
            landed = self.landed
            why = self._engine(task, folder)
            if self.landed > landed:
                barren = 0
            elif why:
                barren += 1
            if barren >= ENGINE_TRIES:
                runner.will_not_start(task, why, self.number)
                return

    def _engine(self, task: str, folder: Path) -> str:
        """One engine on a task, for as long as it lives. Answers why it failed, or nothing."""
        runner, ledger = self.runner, self.runner.ledger
        start = 1 + sum(1 for line in ledger.all("engine") if line["task"] == task)
        engine = runner.new_engine(task=task, folder=folder, start=start)
        self._wait_for(engine, task)
        self._settle(engine, task)
        if not runner.left(task):
            return ""
        ledger.say("engine", task=task, start=start, slot=self.number, argv=engine.command)
        self.say(f"{task}: starting engine {start}")
        why = ""
        try:
            engine.start()
            with engine.wait_ready(lambda: runner.level > GO, runner.options.poll_s) as line:
                self._introduce(line, task, start)
                self._follow(engine, line, task, start)
        except EngineFailed as e:
            why = str(e)
        except (Refused, RowError) as e:
            why = f"{type(e).__name__}: {e}"
        finally:
            code = engine.stop()
            ledger.say("engine_end", task=task, start=start, code=code, why=why)
        if why:
            self.say(f"{task}: engine {start} failed: {why}")
        return "" if runner.level else why

    def _wait_for(self, engine: Engine, task: str) -> None:
        """Until the engine of a runner that died has written its last row and gone."""
        told = False
        while not engine.free():
            if self.runner.level:
                raise _Enough
            if not told:
                self.say(f"{task}: the engine of an earlier runner is still ending its episode")
                told = True
            time.sleep(self.runner.options.poll_s)

    def _settle(self, engine: Engine, task: str) -> None:
        """Reads the rows that were written with nobody there to read them."""
        cut = mend(engine.output)
        if cut:
            self.runner.ledger.say("mended", task=task, characters=len(cut))
        there = rows(engine.output)
        if there:
            sync(engine.output)
        for row in there:
            flight = self.runner.ledger.flight((task, row.run))
            if flight.state == ENDED:
                self.runner.closed(flight.key, row)
                self._told(flight.key, row)
            elif flight.state != CLOSED:
                raise Refusal(
                    f"{engine.output} has a row for run {row.run} of {task}, which the ledger "
                    f"says is {flight.state}: this folder was flown by something else"
                )

    def _introduce(self, line: Line, task: str, start: int) -> None:
        """Holds the engine to the experiment before anything flies in it."""
        said = line.welcome
        versions = dict(said.get("versions") or {})
        frozen = self.runner.experiment.frozen
        want = frozen["action_space"]
        if said.get("action_space") != want:
            self._wrong(f"the engine moves in {said.get('action_space')}, not in {want}")
        # where the engine says which RoboLab it is, that is the one the experiment froze
        asked = str(frozen["robolab"]["commit"]).partition("+")[0]
        has = str(versions.get("robolab") or UNKNOWN).partition(" ")[0]
        if asked and has != UNKNOWN and not (has.startswith(asked) or asked.startswith(has)):
            self._wrong(f"the engine flies RoboLab at {has}, and the experiment says {asked}")
        for doubt in _doubts(versions, str(frozen["roboglot"]["commit"])):
            if not frozen.get("practice"):
                self._wrong(f"{doubt}. That can be no entry for the leaderboard's form")
            self.runner.warn(f"practice, since {doubt}", self.number)
        before = self.runner.ledger.last("engine_ready")
        name = str(said.get("engine") or "")
        if before is not None and (
            before["engine"] != name or differ(before["versions"], versions)
        ):
            self._wrong(
                f"this engine is {name} {versions}, and the episodes before were flown in "
                f"{before['engine']} {before['versions']}"
            )
        self.runner.ledger.say(
            "engine_ready",
            task=task,
            start=start,
            engine=name,
            versions=versions,
            cameras=said.get("cameras"),
            step_s=said.get("step_s"),
        )

    def _wrong(self, why: str) -> None:
        self.runner.halt(why, code=WRONG)
        raise _Enough

    def _follow(self, engine: Engine, line: Line, task: str, start: int) -> None:
        """Flies every episode the engine begins, until each run of the task has its row."""
        runner = self.runner
        still = _Still(runner.options.still_s)
        seen = 0
        while runner.left(task):
            if runner.level:
                raise _Enough
            if task in runner.aside:
                return  # and the run it has begun meanwhile, it begins again another time
            status = _status(engine, line)
            if status is not None and status.phase == "running" and status.episode != seen:
                seen = status.episode
                self._episode(engine, line, (task, status.run), status, start)
                still = _Still(runner.options.still_s)
                continue
            if status is not None and status.phase == "closing":
                _went(engine)
            still.look(status)
            time.sleep(runner.options.poll_s)
        engine.leave()

    # ── an episode ───────────────────────────────────────────────────────────────────────────

    def _episode(self, engine: Engine, line: Line, key: Key, status: Status, start: int) -> None:
        runner = self.runner
        if not 0 <= key[1] < runner.experiment.episodes:
            self._wrong(f"the engine began run {key[1]} of {key[0]}, which nobody asked for")
        flight = runner.ledger.flight(key)
        if flight.state == CLOSED:
            self._wrong(f"the engine began run {key[1]} of {key[0]} again, which has its verdict")
        if flight.state != OPEN:
            self.say(f"{key[0]} run {key[1]}: flown before and without a row, so it is ended now")
            if not flight.row_lost:
                why = "its engine died, or the runner did before it could tell"
                runner.ledger.say("row_lost", task=key[0], run=key[1], why=why)
            engine.fly(status.episode)
            self._say_end(engine, status.episode, "it was flown before and its row was lost")
            self._land(engine, line, key, status.episode)
            return
        landed, outcome = self._fly(engine, line, key, status, start)
        try:
            if landed.how != "episode_over":
                self._say_end(engine, status.episode, landed.how)
            self._land(engine, line, key, status.episode)
        except (EngineFailed, Refused) as e:
            runner.row_lost(key, outcome, str(e))
            raise
        self.landed += 1

    def _say_end(self, engine: Engine, episode: int, why: str) -> None:
        """Ends the episode in its pilot's place, and asks again while the engine has nobody there
        to hear it."""
        still = _Still(self.runner.options.still_s)
        while True:
            engine.check()
            try:
                say_end(engine.port, episode, why)
                return
            except Gone:
                still.look(None)
            if self.runner.level >= DROP:
                raise _Enough
            time.sleep(self.runner.options.poll_s)

    def _fly(
        self, engine: Engine, line: Line, key: Key, status: Status, start: int
    ) -> tuple[Landed, Outcome]:
        """Starts the episode's session, and once more where that one could not act. Answers how
        the one that could has ended."""
        runner, ledger = self.runner, self.runner.ledger
        folder = runner.experiment.episode(key)
        record = Record(
            folder / "stream.jsonl",
            secrets=runner.secrets,
            pictures=folder / "pictures" if runner.options.keep_pictures else None,
        )
        try:
            for attempt in range(1, SESSION_TRIES + 1):
                if not runner.may_begin(self.number):
                    raise _Enough
                session_id = str(uuid.uuid4())
                air = Air.make(runner.air, session_id)
                session = runner.new_session(
                    air=air,
                    record=record,
                    session=session_id,
                    instruction=status.instruction,
                    # this episode and no other, whenever the session's server comes to sit down
                    address=f"127.0.0.1:{engine.port}/{status.episode}",
                    folder=folder,
                )
                ledger.say(
                    "begin",
                    task=key[0],
                    run=key[1],
                    session=session_id,
                    slot=self.number,
                    start=start,
                    episode=status.episode,
                )
                engine.fly(status.episode)
                self.say(f"{key[0]} run {key[1]}: flying, session {session_id}")
                flying = _Flying(self, engine, line, session, key, status)
                ends = {"slot": self.number, "played": 0}
                try:
                    landed = flying.run()
                except (EngineFailed, Refused) as e:
                    session.stop()
                    ends["played"] = flying.steps
                    how = "no_picture" if engine.blind() else "engine_died"
                    runner.ended(key, how, str(e), record.totals(), **ends)
                    raise
                finally:
                    session.stop()
                    with contextlib.suppress(OSError):
                        shutil.copyfile(air.robot_json, folder / "robot.json")
                    air.clear()
                if landed.flown:
                    break
                # The keeper is told first. A runner that died after the line and before the word
                # would leave it to end an episode for which the ledger knows no flight.
                engine.land()
                ledger.say("grounded", task=key[0], run=key[1], why=landed.why)
                record.forget()
                self.say(f"{key[0]} run {key[1]}: the session could not act: {landed.why}")
                if landed.halt or attempt == SESSION_TRIES:
                    runner.halt(
                        landed.halt
                        or f"{SESSION_TRIES} sessions in a row could not act: {landed.why}",
                        code=WRONG,
                    )
                    raise _Enough
                self._pause(engine, attempt)
            # The simulator moves only as it is asked to, so an episode that came to its own end
            # was played, also where that was over before anyone looked.
            ends["played"] = flying.steps or int(landed.how == "episode_over")
            outcome = runner.ended(key, landed.how, landed.why, record.totals(), **ends)
            if landed.halt:
                runner.halt(landed.halt, code=WRONG)
            if runner.level >= DROP:
                raise _Enough
            return landed, outcome
        finally:
            record.close()

    def _pause(self, engine: Engine, tried: int) -> None:
        """Between two sessions that could not act: what kept the first from it may pass, as where a
        computer is short of memory. Nothing is in the air, so an engine that dies now costs none
        of its episodes."""
        waits = self.runner.options.backoff_s
        until = time.monotonic() + waits[min(tried, len(waits)) - 1]
        while time.monotonic() < until and not self.runner.level:
            engine.check()
            time.sleep(self.runner.options.poll_s)

    def _land(self, engine: Engine, line: Line, key: Key, episode: int) -> None:
        """Waits for the episode's row and writes the verdict down."""
        runner = self.runner
        still = _Still(runner.options.still_s)
        while (row := row_of(engine.output, key[1])) is None:
            if runner.level >= DROP:
                raise _Enough
            status: Status | None = None
            failed: Exception | None = None
            try:
                status = _status(engine, line)
            except (EngineFailed, Refused) as e:
                failed = e
            closing = status is not None and status.phase == "closing"
            if status is not None and status.episode != episode:
                failed = EngineFailed(f"it went on and wrote no row for run {key[1]}")
            if failed is not None or closing:
                # RoboLab writes the row before it goes on, so by now it is there or never will be
                if (row := row_of(engine.output, key[1])) is not None:
                    break
                if failed is not None:
                    raise failed
                _went(engine)
            still.look(status)
            time.sleep(runner.options.poll_s)
        sync(engine.output)
        runner.closed(key, row)
        engine.land()
        self._told(key, row)

    def _told(self, key: Key, row: Row) -> None:
        flight = self.runner.ledger.flight(key)
        minutes = max(0.0, flight.ended - flight.began) / 60
        said = f"{'success' if row.success else 'failure'} after {row.steps} steps"
        if not row.decided:
            said = "no verdict in its row, which counts as a failure,"
        self.say(
            f"{key[0]} run {key[1]}: {said} and {minutes:.1f} min ({flight.how.replace('_', ' ')})"
        )


def _status(engine: Engine, line: Line) -> Status | None:
    """The far end's word, or None where it has none just now.

    That is no death while the engine's process runs. A library of the simulator's that keeps
    Python's lock to itself leaves nobody there to answer, for as long as it loads something, and
    the engine goes on after it. `_Still` says when it has been too long. An engine that has ended
    raises `EngineFailed`, with its exit code and its last words."""
    engine.check()  # first, since the port of one that has ended may be another's by now
    try:
        return line.status()
    except Gone:
        return None


def _doubts(versions: Mapping[str, Any], commit: str) -> list[str]:
    """What an engine says of the two checkouts it runs from that no entry for the form could have.
    `commit` is Roboglot's here. An engine that does not know says nothing against itself."""
    robolab, roboglot = (
        str(versions.get(name) or UNKNOWN).replace(" with changes", CHANGES)
        for name in ("robolab", "roboglot")
    )
    found = []
    if robolab.endswith(CHANGES):
        found.append(f"the engine's RoboLab is at {robolab}, and no commit has those changes")
    if not roboglot.startswith(UNKNOWN) and not same_commit(roboglot, commit):
        found.append(
            f"the engine has Roboglot at {roboglot}, and this runner is at "
            f"{commit or 'a commit nobody knows'}"
        )
    return found


def _went(engine: Engine) -> NoReturn:
    """An engine whose far end closes with a row still owed is on its way out, by an error more
    often than not. It is waited for, since its last words say by which."""
    engine.leave()
    try:
        engine.check()
    except EngineFailed as e:
        raise EngineFailed(f"it closed with a row still to write: {e}") from e
    raise EngineFailed("it closed with a row still to write")


class _Still:
    """Notices an engine that shows no change while nobody keeps it waiting, and one that has
    answered nothing for as long."""

    def __init__(self, limit_s: float) -> None:
        self._limit_s = limit_s
        self._seen: tuple[Any, ...] = ()
        self._since = self._heard = time.monotonic()
        self._held: int | None = None
        """How many steps there were at the first look after the pilot's `end`."""

    def look(self, status: Status | None) -> None:
        now = time.monotonic()
        if status is None:
            if now - self._heard > self._limit_s:
                raise EngineFailed(
                    f"it has answered nothing for {self._limit_s / 60:.3g} minutes, and its "
                    "process runs"
                )
            return
        self._heard = now
        seen = (status.phase, status.episode, status.steps, status.t, status.ended_by_pilot)
        limit_s = self._limit_s
        if status.ended_by_pilot:
            self._held = status.steps if self._held is None else self._held
            if status.steps == self._held:  # it may be one that does not tell of what it holds
                limit_s = max(limit_s, HOLD * status.time_limit_s)
        if status.waiting or seen != self._seen:
            self._seen, self._since = seen, now
        elif now - self._since > limit_s:
            raise EngineFailed(
                f"nothing has changed in it for {limit_s / 60:.3g} minutes ({status.phase}, "
                f"{status.steps} steps)"
            )


class _Flying:
    """One episode in the air: its session, the far end's word on it, and the clocks."""

    def __init__(
        self,
        slot: Slot,
        engine: Engine,
        line: Line,
        session: Pilot,
        key: Key,
        status: Status,
    ) -> None:
        self.runner = slot.runner
        self.options = slot.runner.options
        self.say = slot.say
        self.engine, self.line, self.session, self.key = engine, line, session, key
        self.record = session.record
        self.episode = status.episode
        self.status = status
        """What the far end said last."""
        self.heard = True
        """Whether it had an answer at the last look."""
        self.over = False
        self.left = False
        """Whether the engine has gone, with this episode's row written."""
        self.seated = False
        """Whether the far end ever said a pilot was there."""
        self.steps = 0
        """How many were played of what its pilot asked for. Whether it could act hangs on this, so
        what our own code has the arm do as the robot's server sits down is not in it."""
        self.active_s = self.waited_s = 0.0
        self._failed_s = 0.0
        """How much of `Record.failed_s` has been moved from the one to the other."""
        self._played = 0.0
        """When the robot was last seen at a move, on `time.monotonic`'s clock."""
        self.outages = self.failures = 0
        self._calls = 0
        """How many tools the pilot had called when its session broke off the last time."""
        self.resumed = False
        self._message = str(slot.runner.experiment.frozen["session"].get("send_on") or "")
        """What it is told where it stops too early, or nothing where the experiment has it end."""
        self._sent = self._sent_at = 0
        """How often in a row it was told so with no step in between, and the steps there were."""
        self._still = _Still(self.options.still_s)
        self._waiting = False
        self._told_of = False
        """Whether the ledger has it that the session waits by itself just now."""
        self._ticked = time.monotonic()

    def run(self) -> Landed:
        """From the session's start to its end, with every outage it may wait out in between."""
        words = ""
        while True:
            ended = self._start(words) or self._watch()
            if isinstance(ended, Landed):
                return ended
            words = ""
            if ended.kind == "done":  # it stopped too early, and its process has left besides
                words = self._told_on()
            elif (landed := self._wait_out(ended)) is not None:
                return landed
            self.resumed = True

    def _start(self, words: str) -> Landed | Ending | None:
        """Starts the session's process, the first one or the next. Where the computer will not have
        it, as where no memory is left, the pilot has said nothing yet or goes on later."""
        try:
            self.session.start(resume=self.resumed, words=words, served=self.runner.served)
        except OSError as e:
            why = f"its process could not be started: {e}"
            if self.resumed:
                return Ending("never_began", why)
            return Landed("refused", why, flown=False)
        return None

    # ── looking ──────────────────────────────────────────────────────────────────────────────

    def _look(self) -> None:
        """One look at the far end, and at the clocks."""
        if not self.left:
            self._ask()
        now = time.monotonic()
        if self._waiting or now < self.record.waits_until:
            self.waited_s += now - self._ticked
        elif self.heard and self.status.waiting:  # while the robot moves, its pilot waits too
            self.active_s += now - self._ticked
        # a request that failed looked like a pilot that thinks, for as long as it took
        failed_s = self.record.failed_s - self._failed_s
        theirs = min(failed_s, self.active_s)
        self.active_s -= theirs
        self.waited_s += theirs
        self._failed_s += failed_s
        if self.heard and not self.status.waiting:
            self._played = now
        self._ticked = now
        self.runner.limits.note(self.record.last_limits)

    def _ask(self) -> None:
        """What the far end says of the episode, or its row where there is no far end any more.

        After a task's last run an engine writes the row and leaves, often between two looks. That
        is no death: the episode is over, and its session has a closing sentence still to say. One
        that leaves without the row died with the episode in the air, whatever its exit code."""
        try:
            status = _status(self.engine, self.line)
        except (EngineFailed, Refused):
            if row_of(self.engine.output, self.key[1]) is None:
                raise
            self.over = self.left = True
            return
        self._still.look(status)
        self.heard = status is not None
        if status is None:
            self.over = self.over or row_of(self.engine.output, self.key[1]) is not None
            return
        self.status = status
        if status.phase == "closing" and row_of(self.engine.output, self.key[1]) is None:
            _went(self.engine)
        if status.episode == self.episode:
            self.seated = self.seated or status.pilot
            self.steps = max(self.steps, status.steps - status.unasked)
        self.over = self.over or status.episode != self.episode or status.phase != "running"

    def _hear(self) -> None:
        """Looks until the far end has an answer, where what comes next hangs on it: one that is
        silent just now may have ended the episode."""
        self._look()
        while not (self.heard or self.over) and self.runner.level < LAND:
            time.sleep(self.options.poll_s)
            self._look()

    def _watch(self) -> Landed | Ending:
        """Until the session's process ends or has to. An `Ending` is one to go on after."""
        checked: dict[str, Any] | None = None
        over_since = finished = 0.0
        while True:
            ended = not self.session.runs
            ending = self.session.ending() if ended else None
            init = self.record.init
            if init is not None and init is not checked:  # each of its turns may open with one
                checked = init
                refused = self._check(init)
                if refused is not None:
                    return refused
            if ending is not None:
                self._hear()
                return self._judge(ending)
            # A whole turn may come in while the far end is asked. It counts as ended once its
            # opening has been checked, which is the next round's first thing. The opening came in
            # before the end did, so the end is asked for first. And the far end is asked after
            # that: its word from before the turn's last move is no word on where that move led.
            stopped = self.session.waits and self.record.init is checked
            self._look()
            self._tell_of_waits()
            now = time.monotonic()
            if self.over:
                over_since = over_since or now
                if now - over_since > self.options.grace_s:
                    self.session.stop(ask_s=ASK_S)
                    return Landed("episode_over", "the session talked on and was stopped")
            asked, answered = self.session.expected.llm, self.record.llms
            self.runner.served = self.runner.served or bool(answered)
            others = [name for name in answered if not is_ours(name, asked)]
            if others:
                why = f"{', '.join(others)} answered in place of the LLM that was asked for"
                self.session.stop()
                return Landed("refused", why, halt=why)
            if self.runner.level >= LAND:
                self.session.stop(ask_s=ASK_S)
                return Landed("stopped")
            if self.active_s > self.options.session_s:
                self.session.stop(ask_s=ASK_S)
                return Landed("out_of_time", f"it had {self.options.session_s / 60:g} minutes")
            if self.waited_s > self.options.wait_s:
                self.session.stop(ask_s=ASK_S)
                return self._outlasted(f"it had waited {self.waited_s / 60:.0f} minutes")
            quiet_s = now - max(self.record.heard, self.record.waits_until, self._played)
            its_turn = not (self.session.waits or finished)
            if quiet_s > self.options.silent_s and its_turn:
                self.session.stop()
                # a lost connection's time is the service's and not the pilot's
                self.active_s = max(0.0, self.active_s - quiet_s)
                self.waited_s += quiet_s
                return Ending("outside", "the session fell silent")
            if stopped and (self.over or (self.heard and self.status.waiting)):
                if self._goes_on(ending_of(self.record)):
                    self.session.say(self._told_on())
                else:
                    self.session.finish()
                    finished = now
            elif finished and now - finished > self.options.grace_s:
                self.session.stop()  # its last turn has ended, and that is what it is judged by
            time.sleep(self.options.poll_s)

    def _tell_of_waits(self) -> None:
        """Writes it down where the session has asked the service for long and heard nothing, and
        where it was answered then. It asks again by itself, whatever is told here."""
        since, (task, run) = self.record.unanswered, self.key
        if self._told_of and not since:
            self._told_of = False
            self.runner.ledger.say("resume", task=task, run=run)
            self.say(f"{task} run {run}: the service answers again")
        elif since and not self._told_of and time.time() - since > LONG_WAIT_S:
            self._told_of = True
            why = ": ".join(filter(None, (self.record.retrying, self.record.retrying_words)))
            self.runner.ledger.say(
                "wait", task=task, run=run, why=why, inside=True, since=round(since, 3)
            )
            self.say(f"{task} run {run}: waiting for the service, which is asked again: {why}")

    # ── a pilot that stopped too early ───────────────────────────────────────────────────────

    def _goes_on(self, ending: Ending) -> bool:
        """Whether a pilot whose turn ended so is sent on."""
        return (
            bool(self._message)
            and ending.kind == "done"
            and not self.over
            and self.runner.level < LAND
            and (self._sent < SENT_IN_A_ROW or self.steps > self._sent_at)
        )

    def _told_on(self) -> str:
        """The message as it is now, counted and written down."""
        self._sent = 1 if self.steps > self._sent_at else self._sent + 1
        self._sent_at = self.steps
        left = f"{max(0.0, self.status.time_limit_s - self.status.t):.1f} s"
        words = self._message.replace("N s", left, 1)
        self.record.send_on(self.session.id, words)
        self.say(f"{self.key[0]} run {self.key[1]}: it stopped with {left} left, and is sent on")
        return words

    # ── judging ──────────────────────────────────────────────────────────────────────────────

    def _check(self, init: dict[str, Any]) -> Landed | Ending | None:
        """Holds the session's opening event to what was asked for."""
        found = objections(init, self.session.expected)
        if not found:
            return None
        self.session.stop()
        self._hear()
        if server_failed(init, self.session.expected):
            why = "the robot's server did not come up"
            if self.resumed or self.record.sent_on:
                return Ending("never_began", why)
            if not self.steps:  # it may sit at the robot by now, but this session cannot call it
                return Landed("refused", why, flown=False)
        moved = self.steps > 0 or self.record.calls > 0
        why = f"invalid_session: {'; '.join(found)}"
        return Landed("refused", why, flown=moved, halt=why)

    def _judge(self, ending: Ending) -> Landed | Ending:
        """What a session that ended by itself means for its episode."""
        if self.over:
            return Landed("episode_over", ending.why)
        if ending.kind == "done" and ending.why == HEARD_OVER:
            # The far end knows, and by its word the episode runs. Then something was misread on the
            # way, and that is no pilot that stopped: its session goes on where it was.
            why = "it was told that the episode is over, and the far end says that it runs"
            ending = Ending("outside", why, sure=False)
        if self.record.unheard:
            ending = Ending("done", "its process left without a word to what it was told")
        if self._goes_on(ending):
            return ending
        if ending.kind == "done" and self._sent >= SENT_IN_A_ROW:
            why = f"{ending.why}, and told {self._sent} times in a row to go on it moved nothing"
            return Landed("pilot_done", why)
        if ending.kind in ("done", "declined"):
            return Landed("pilot_done", ending.why)
        if ending.kind == "outside":
            return ending
        moved = self.steps > 0 or self.record.calls > 0
        if ending.kind == "operator":
            return Landed("refused", ending.why, flown=moved, halt=ending.why)
        if ending.kind == "never_began":
            if self.resumed or moved or self.seated:
                return ending
            return Landed("refused", ending.why, flown=False)
        return Landed("session_failed", ending.why)

    def _outlasted(self, why: str) -> Landed:
        """The wait allowed is used up. The next episode would be begun into the same outage. One
        whose pilot had called nothing yet has not begun either."""
        began = self.steps > 0 or self.record.calls > 0
        halt = f"{self.key[0]} run {self.key[1]} was given up: {why}"
        return Landed("outage", why, flown=began, halt=halt)

    def _wait_out(self, ending: Ending) -> Landed | None:
        """Waits until the session may go on, or says why it may not. The engine stands still."""
        if self.record.calls > self._calls:  # it got somewhere since
            self._calls = self.record.calls
            self.outages = self.failures = 0
        if ending.kind == "never_began" or not ending.sure:
            self.failures += 1
            if self.failures >= SESSION_TRIES:
                why = f"{SESSION_TRIES} times in a row it got nowhere: {ending.why}"
                return Landed("session_failed", why)
        else:
            self.failures = 0
        if ending.resets > time.time():
            wait_s = ending.resets - time.time() + RESET_MARGIN_S
        else:
            wait_s = self.options.backoff_s[min(self.outages, len(self.options.backoff_s) - 1)]
        self.outages += 1
        if self.waited_s + wait_s > self.options.wait_s:
            return self._outlasted(f"{ending.why}, and it may wait no longer")
        task, run = self.key
        self._told_of = False
        self.runner.ledger.say("wait", task=task, run=run, why=ending.why, for_s=round(wait_s, 1))
        self.say(f"{task} run {run}: waiting {wait_s / 60:.1f} min: {ending.why}")
        until = time.monotonic() + wait_s
        self._waiting = True
        stands = 0
        # It goes on only where the robot stands still too. A move that was in the air as the
        # session broke off may end the episode yet, and then there is nothing to go on with.
        while time.monotonic() < until or stands < 2:
            self._look()
            if self.over:
                return Landed("episode_over", f"{ending.why}, and the episode ended meanwhile")
            if self.runner.level >= LAND:
                return Landed("stopped")
            stands = stands + 1 if self.heard and self.status.waiting else 0
            time.sleep(self.options.poll_s)
        self._waiting = False
        self.runner.ledger.say("resume", task=task, run=run)
        self.say(f"{task} run {run}: going on")
        return None


__all__ = [
    "DONE",
    "DROP",
    "GO",
    "LAND",
    "LOST",
    "NO_MORE",
    "REFUSED",
    "STOPPED",
    "WRONG",
    "Landed",
    "Limits",
    "Options",
    "Outcome",
    "Pilot",
    "Runner",
    "Session",
    "Slot",
]
