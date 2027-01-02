"""The two times the leaderboard's form asks for, from the far end's log.

The form's own words, from `questionnaire.json` of the space `nvidia/robolab-leaderboard` at
b3792fc3, as read on 24 December 2026. Inference time (`latency`):

    `How long your model takes to produce an action, from receiving an observation to returning`
    `the action, for a single episode. Include model inference and any reasoning time.`

Replan delay (`replanning`):

    `How long the robot waits on your model between finishing one action chunk or motion plan and`
    `starting the first action of the next, for a single episode.`
    `Blocking execution: this will include model inference time, including network latency (see`
    `below) and data processing.`

And of both: `Report the median (P50) and 90th percentile (P90) of those per-episode values`. The
revision before it, of 21 December, also said to leave out what the simulator itself takes to step
and to render, and that is still how it is reckoned here.

**How that reads here.** The simulator stands still while the pilot decides, so one clock, the
engine's, measures both: `stood_s` on an `act` is how long the simulation had stood when the move
arrived (`farend/server.py`). One decision is that time less what the simulator itself spent on
the pictures the pilot asked for meanwhile (`took_s` of each `observe`). So it holds the LLM's
reasoning, every look it took on the way, the network and our own processing.

- *Inference time* is each decision of an episode. The first has no move before it, so it counts
  from the pilot's hello, when its first observation could reach it, and not from the episode's
  start, when no session existed yet. The half second for which the arm is held still then, before
  any observation, is no decision (`far.not_asked_for`), and the first one counts from its end.
- *Replan delay* is each decision but the first, which follows no move.

A verb plays its move as several `act`s that follow each other at once. They are one motion plan,
so what lies between them is no decision (`SAME_MOVE_S`). Neither is what lies between the moves of
one answer, be they a chain in one call or several calls: the LLM decided on all of them before the
first was made, and the robot waits there for our own processing alone, however long that takes.

A pilot that stops and is sent on (`pilot.SEND_ON`) has not moved, and the robot waits on. So its
last words, the runner's message and what the LLM makes of it are in one decision, the one whose
move comes next, and the message begins no decision of its own.

An episode's value is the mean over its decisions, as RoboLab's own row averages the calls of its
policy (`policy_inference_avg_ms`). P50 and P90 are then taken over the episodes.

**What is left out, and said.** A decision during which the account's usage limit was reached, the
service or the network was down or the session's own loop crashed, so that it had to be resumed,
holds that wait and no inference. The ledger knows when each was. Their number is told beside the
times. What `chat.py` waits by itself before it sends a request again stays in them where it is no
longer than `ledger.LONG_WAIT_S` at a stretch, and that is said too.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .experiment import Experiment
from .far import NOT_THE_PILOT, not_asked_for, read_log
from .figures import many, mean, percentile
from .ledger import CLOSED, ENDED, Flight, fold, read
from .loops import kept_of, loop_of

SAME_MOVE_S = 0.5
"""Two `act`s closer than this are parts of one move. Between two parts Roboglot does arithmetic,
which is milliseconds, and between two decisions an LLM on the network answers, which is seconds."""


@dataclass
class Decisions:
    """One episode's decisions, in seconds, in order."""

    first: float | None = None
    later: list[float] = field(default_factory=list)
    left_out: int = 0

    @property
    def all(self) -> list[float]:
        return ([] if self.first is None else [self.first]) + self.later


def one_answer(acted: Iterable[tuple[float, float]], last: float, now: float) -> bool:
    """Whether one answer asked for two moves that follow each other, by when each arrived."""
    return any(since < last and now <= until for since, until in acted)


def decisions(
    log: Iterable[Mapping[str, Any]],
    episode: int,
    waits: Iterable[tuple[float, float]] = (),
    acted: Iterable[tuple[float, float]] = (),
) -> Decisions:
    """The decisions of one episode in one engine's log. `waits` are the times, from and to, when
    the session stood still for the service's sake, and `acted` those when the robot could be doing
    what one of its answers asked for (`acted_of`)."""
    waits, acted = list(waits), list(acted)
    found = Decisions()
    pictures = last = 0.0
    moved = False
    for row in log:
        if row.get("episode") != episode or row.get("who") in NOT_THE_PILOT:
            continue
        if row["kind"] == "observe":
            pictures += float(row["took_s"])
        elif not_asked_for(row):
            pictures = 0.0  # the robot stands from the end of it on
        elif row["kind"] == "act":
            stood = float(row["stood_s"])
            if not moved:
                stood = min(stood, float(row["seated_s"]))
            decided = max(0.0, stood - pictures)
            pictures = 0.0
            # to the millisecond, as the runner writes the times of its waits. Where a clock ticks
            # slowly, a move and the wait that follows it can be of one tick, and the rounding alone
            # would have that wait begin before the move
            arrived = round(float(row["wall"]), 3)
            # looked for in all the time the robot stood, or the first decision of a session that
            # was lost and resumed would be only what it thought since it sat down again
            waited = any(a < arrived and b > arrived - float(row["stood_s"]) for a, b in waits)
            planned = decided < SAME_MOVE_S or one_answer(acted, last, arrived)
            last = arrived
            if moved and planned and not waited:
                continue
            if waited:
                found.left_out += 1
            elif moved:
                found.later.append(decided)
            else:
                found.first = decided
            moved = True
    return found


def waits_of(flight: Flight) -> list[tuple[float, float]]:
    """When this episode's session waited: for a limit inside Claude Code, for a service that gave
    no answer for long, and between two of its processes."""
    inside = [(float(a), float(b)) for a, b in flight.told.get("limit_waits") or [] if b > a]
    between = [(float(w["since"]), float(w["since"]) + float(w["s"])) for w in flight.waits]
    return sorted(inside + between)


def acted_of(flight: Flight) -> list[tuple[float, float]]:
    """From when to when the robot could be doing what each answer of the episode's asked for. A
    ledger from before this was kept has none, and there only `SAME_MOVE_S` tells."""
    return [(float(a), float(b)) for a, b in flight.told.get("acted") or []]


def measure(experiment: Experiment) -> dict[str, Any]:
    """Both times over every episode that has ended, and what they are made of."""
    events = read(experiment.ledger)
    folders = {
        str(e["task"]): experiment.root / str(e["folder"]) for e in events if e["event"] == "task"
    }
    inference: list[float] = []
    replan: list[float] = []
    count = left_out = without = 0
    logs: dict[Path, list[dict[str, Any]]] = {}
    for flight in fold(events).values():
        if flight.state not in (ENDED, CLOSED) or not flight.session:
            continue
        path = folders[flight.task] / f"farend-{flight.start}.jsonl"
        if path not in logs:
            logs[path] = read_log(path)
        found = decisions(logs[path], flight.episode, waits_of(flight), acted_of(flight))
        count += len(found.all)
        left_out += found.left_out
        if found.all:
            inference.append(mean(found.all))
        else:
            without += 1
        if found.later:
            replan.append(mean(found.later))
    return {
        "latency": _over_episodes(inference),
        "replanning": _over_episodes(replan),
        "decisions": count,
        "left_out": left_out,
        "episodes_without": without,
        **kept_of(experiment.frozen),
    }


def _over_episodes(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"p50_s": None, "p90_s": None, "episodes": 0}
    return {
        "p50_s": round(percentile(values, 0.5), 3),
        "p90_s": round(percentile(values, 0.9), 3),
        "episodes": len(values),
    }


def answer(said: Mapping[str, Any]) -> str:
    """One of the two as the form wants it written."""
    if said["p50_s"] is None:
        return "not measured"
    return f"P50 {said['p50_s']:.2f} s, P90 {said['p90_s']:.2f} s"


def notes(said: Mapping[str, Any]) -> str:
    """The form's `timing_notes`: how both were measured."""
    loop = loop_of(said)
    return (
        "Execution is blocking: the simulator stands still while the LLM decides. Both times are "
        "taken in the simulator's process, from the end of one move to the arrival of the next, "
        "less the simulator's own time for the pictures asked for in between. The moves that one "
        "answer of the LLM's asked for count as one. The times hold the LLM's reasoning, its looks "
        "at the scene, the network to the hosted LLM and our processing. "
        "Inference time counts every decision of an episode, the first from the moment the pilot "
        "connected and the arm had been held still at the start; replan delay counts all but the "
        "first. An episode's value is the mean over "
        f"its decisions. {many(said['decisions'], 'decision')} in "
        f"{many(said['latency']['episodes'], 'episode')}. {said['left_out']} more are left out "
        f"because {loop.fell}, and "
        f"{many(said['episodes_without'], 'episode')} had none to measure.{loop.held}"
    )


def table(said: Mapping[str, Any]) -> list[str]:
    first, later = said["latency"], said["replanning"]
    return [
        f"inference time  {answer(first)}  ({many(first['episodes'], 'episode')})",
        f"replan delay    {answer(later)}  ({many(later['episodes'], 'episode')})",
        f"decisions       {said['decisions']}, and {said['left_out']} left out for "
        f"{loop_of(said).left_out} in them",
        f"without any     {many(said['episodes_without'], 'episode')}",
        "",
        "timing_notes    " + notes(said),
    ]


__all__ = [
    "Decisions",
    "acted_of",
    "answer",
    "decisions",
    "measure",
    "notes",
    "one_answer",
    "table",
]
