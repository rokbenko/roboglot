"""`roboglot-robolab status`: where an experiment stands, from its settings and its ledger alone.

It writes nothing, so it may be asked at any time, while a runner flies too. A run may take days,
so the first line has in short whether all is well, how much is done, when the rest will be, and
what to do where it is not well."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable
from itertools import takewhile
from typing import Any

from .experiment import Experiment, groups_of, whole_of
from .figures import cut_short, in_words, many, mean, named, percentile, wilson
from .ledger import CLOSED, ENDED, FLYING, Flight, fold, read, stamp
from .loops import by_chat, end_of, kept_of, loop_of
from .pack import not_for_the_form
from .runner import WRONG
from .stream import OPERATORS

QUIET_H = 3.0
"""How many hours a runner may write nothing until something is wrong with it. An engine's start, a
session's 90 minutes, the simulator's own time and the wait for the row are less than that."""
SAME_WINDOW_S = 3600.0
"""Two readings of a usage limit are of one window where their resets are this near. A new window
of the shortest limit there is resets five hours after the last."""


def survey(experiment: Experiment, groups: str | None = None) -> dict[str, Any]:
    """Everything `status` tells, as numbers. `groups` are told apart besides, and are given as
    `experiment.groups_of` takes them."""
    events = read(experiment.ledger)
    flights = fold(events)
    tasks: list[dict[str, Any]] = []
    for task in experiment.tasks:
        of = [flights.get((task, run), Flight(task, run)) for run in range(experiment.episodes)]
        done = [f for f in of if f.state == CLOSED]
        tasks.append(
            {
                "task": task,
                "done": len(done),
                "successes": sum(bool(f.success) for f in done),
                "in_the_air": sum(f.state in (FLYING, ENDED) for f in of),
                "left": len(of) - len(done),
            }
        )
    closed = [f for f in flights.values() if f.state == CLOSED]
    flown = [f for f in flights.values() if f.state in (ENDED, CLOSED)]
    minutes = [(f.ended - f.began) / 60 for f in flown if f.how != "runner_died"]
    told = [f.told for f in flown if f.told.get("whole")]
    summed = [f.told for f in flown if f.told.get("tokens") and not f.told.get("whole")]
    runner = next((e for e in reversed(events) if e["event"] == "runner"), None)
    finished = next((e for e in reversed(events) if e["event"] in ("runner", "runner_end")), None)
    left = sum(t["left"] for t in tasks)
    whole = whole_of(experiment.frozen)
    part = experiment.frozen.get("part")
    said: dict[str, Any] = {
        "experiment": str(experiment.root),
        "llm": experiment.frozen["llm"],
        "effort": experiment.frozen["effort"],
        **kept_of(experiment.frozen),
        "action_space": experiment.frozen["action_space"],
        "init_pose_noise": experiment.frozen["init_pose_noise"],
        "practice": bool(experiment.frozen.get("practice")),
        "not_for_the_form": not_for_the_form(whole),
        "part": part and {"number": part["number"], "of": part["of"]},
        "whole": len(whole["tasks"]),
        "runner": {
            "flying": experiment.busy(),
            "pid": runner["pid"] if runner else None,
            "slots": runner["slots"] if runner else 0,
            "since": runner["at"] if runner else None,
            "stopped_because": (
                finished.get("why", "") if finished and finished["event"] == "runner_end" else None
            ),
        },
        "aside": _aside(events),
        "episodes": {
            "asked": len(experiment.keys),
            "in_the_air": sum(t["in_the_air"] for t in tasks),
            "left": left,
            **{k: v for k, v in _score(tasks).items() if k != "tasks"},
        },
        "draw": experiment.frozen["draw"],
        "groups": {
            name: _score([one for one in tasks if one["task"] in members])
            for name, members in (groups_of(experiment.tasks, groups) if groups else {}).items()
        },
        "tasks": tasks,
        "minutes": {
            "mean": mean(minutes),
            "p50": percentile(minutes, 0.5) if minutes else None,
            "p90": percentile(minutes, 0.9) if minutes else None,
            "waited_mean": mean([_waited(f) / 60 for f in flown]),
        },
        "tokens": _tokens(told),
        "tokens_summed": _tokens(summed),
        "turns": mean([float(t["turns"]) for t in told]),
        "context": _context(flown),
        "chains": _chains(flown),
        "sent_on": {f"{f.task} run {f.run}": n for f in flown if (n := f.told.get("sent_on"))},
        "cost_usd": None
        if by_chat(experiment.frozen) and told and all(t["cost_usd"] is None for t in told)
        else sum(float(t["cost_usd"] or 0) for t in told),
        "limits": limits(flown),
        "ended": dict(Counter(end_of(f) for f in flown).most_common()),
        "lost": dict(Counter(f.fault for f in flown if f.fault).most_common()),
        "no_verdict": [f"{f.task} run {f.run}" for f in closed if f.no_verdict],
        "grounded": sum(len(f.grounded) for f in flights.values()),
        "hours_left": _hours_left(events, left),
    }
    code = finished.get("code") if finished else None
    air = [f for f in flights.values() if f.state == FLYING]
    return {"in_short": _in_short(said, code, _waits(events, air), events), **said}


def _in_short(
    said: dict[str, Any], code: int | None, waits: str, events: list[dict[str, Any]]
) -> str:
    """The first line of `status`. `code` is what the last runner ended with, where it did."""
    episodes, runner, hours = said["episodes"], said["runner"], said["hours_left"]
    asked, done, again = episodes["asked"], episodes["done"], "start the same command again"
    if not episodes["left"]:
        if said["part"]:
            return f"all {asked:,} episodes of this part are flown. Next is `join`, once all are"
        return f"all {asked:,} episodes are flown. Next are `timing` and `pack`"
    # rounded down, or it would be 100% with some of them left
    share = f"{done:,} of {asked:,} episodes are done ({100 * done // asked}%)"
    if hours is not None:
        share += ", and the rest takes about "
        share += f"{hours:.0f} h" if hours >= 2 else f"{hours * 60:.0f} min"
    if runner["pid"] is None:
        return "nothing has been flown yet"
    if not runner["flying"]:
        why = runner["stopped_because"]
        if why is None:
            return f"it has stopped, since the runner or its computer died: {again}. {share}"
        if code == WRONG:
            return (
                f"something is wrong, and it has stopped: {why}. Put that right, and then {again}. "
                f"{share}"
            )
        return f"it has stopped: {why}. To go on, {again}. {share}"
    if waits.partition(":")[0] in OPERATORS:
        return f"something is wrong, and it goes on by itself once that is right: {waits}. {share}"
    if waits:
        return f"it waits, and goes on by itself: {waits}. {share}"
    now = time.time()
    quiet_h = (now - events[-1]["time"]) / 3600
    if quiet_h > QUIET_H:
        return (
            f"something is wrong: the runner has written nothing for {quiet_h:.1f} h. Stop it, and "
            f"then {again}. {share}"
        )
    if said["aside"]:
        return (
            f"something is wrong with {many(len(said['aside']), 'task')}, set aside for the reason "
            f"below, and the others are flown. Put that right, and once this has ended {again}. "
            f"{share}"
        )
    if hours is None:
        return f"all is well: {share}"
    until = stamp(now + hours * 3600)[:16].replace("T", " ")
    return f"all is well: {share}, until {until} UTC {loop_of(said).unless}"


def _waits(events: list[dict[str, Any]], air: list[Flight]) -> str:
    """What the whole run stands still for, or nothing: a limit's reset, before which no episode is
    begun, or a limit or an outage that each one in the air waits out."""
    if events and events[-1]["event"] == "waiting":
        return str(events[-1]["why"])
    stand = [str(f.waits[-1]["why"]) for f in air if f.waits and not f.waits[-1]["s"]]
    if not stand or len(stand) < len(air):
        return ""
    # a person can do something for these
    return next((why for why in stand if why.partition(":")[0] in OPERATORS), stand[0])


def _aside(events: list[dict[str, Any]]) -> dict[str, str]:
    """The tasks the last runner flies no more, each with the reason."""
    since = takewhile(lambda event: event["event"] != "runner", reversed(events))
    return {event["task"]: event["why"] for event in since if event["event"] == "aside"}


def _score(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """How often these tasks' episodes succeeded, of those that are done."""
    done, successes = sum(t["done"] for t in tasks), sum(t["successes"] for t in tasks)
    return {
        "tasks": len(tasks),
        "done": done,
        "successes": successes,
        "rate": successes / done if done else None,
        "wilson_95": wilson(successes, done),
    }


def _score_in_words(score: dict[str, Any]) -> str:
    if not score["done"]:
        return "none is done"
    low, high = score["wilson_95"]
    return (
        f"{score['successes']} of {score['done']}, {score['rate']:.1%} (Wilson 95%: {low:.1%} to "
        f"{high:.1%})"
    )


def _tokens(told: list[dict[str, Any]]) -> dict[str, Any]:
    """What an episode takes, over these sessions, and how many they are."""
    each = {
        name: mean([float(t["tokens"][name]) for t in told])
        for name in ("input", "cache_read", "cache_write", "output")
    }
    return {**each, "episodes": len(told)}


def _context(flown: list[Flight]) -> dict[str, Any]:
    """How full the sessions' contexts got, by tokens and by pictures, and from which of them
    something was taken on their way: all of it but a summary, or something older."""
    counted = [f for f in flown if "compactions" in f.told]

    def those(name: str) -> dict[str, int]:
        return {f"{f.task} run {f.run}": f.told[name] for f in counted if f.told.get(name)}

    return {
        "sessions": len(counted),
        "largest": max((f.told["largest_context"] for f in counted), default=0),
        "compacted": those("compactions"),
        "pictures": mean([float(f.told["pictures"]) for f in counted]),
        "most_picture_bytes": max((f.told.get("picture_bytes", 0) for f in counted), default=0),
        "cut": those("context_cuts"),
    }


def _chains(flown: list[Flight]) -> dict[str, int]:
    """How often these pilots sent several verbs in one call, and what came of it."""
    sent = [chain for f in flown for chain in f.told.get("chains") or []]
    return {
        "sent": len(sent),
        "verbs": sum(chain["steps"] for chain in sent),
        "cut_short": cut_short(sent),
    }


def _those(which: dict[str, int], of: int, what: str) -> str:
    """How many sessions something happened to, and which, each with how often."""
    if not which:
        return f"no session {what}"
    return f"{len(which)} of {many(of, 'session')} {what}: {_most(which)}"


def _most(which: dict[str, int]) -> str:
    """The episodes something happened to, each with how often, and the most of it first."""
    most = sorted(which.items(), key=lambda one: -one[1])
    return named([f"{name} ({times}x)" for name, times in most])


def _in_words(tokens: dict[str, Any], written: str) -> str:
    return (
        f"{written} {tokens['output']:,.0f} written, {tokens['input']:,.0f} read new, "
        f"{tokens['cache_write']:,.0f} read into the cache, {tokens['cache_read']:,.0f} read "
        "from it, an episode"
    ).strip()


def _waited(flight: Flight) -> float:
    inside = sum(max(0.0, b - a) for a, b in flight.told.get("limit_waits") or [])
    return inside + sum(float(wait["s"]) for wait in flight.waits)


def _hours_left(events: list[dict[str, Any]], left: int) -> float | None:
    """At the pace of the last runner that finished an episode it had begun, its engines' starts
    included. What the runner before had left in the air is closed in its first second, and says
    nothing of a pace. What is in the air counts as half done: were it nothing, eight slots would
    seem several times slower than they are until each had finished a few."""
    begun = [i for i, event in enumerate(events) if event["event"] == "runner"]
    for i, at in reversed(list(enumerate(begun))):
        its = events[at : begun[i + 1] if i + 1 < len(begun) else len(events)]
        flown = {(e["task"], e["run"]) for e in its if e["event"] == "begin"}
        closed = flown & {(e["task"], e["run"]) for e in its if e["event"] == "closed"}
        if closed:
            took, air = float(its[-1]["time"]) - float(its[0]["time"]), len(flown - closed) / 2
            return max(0.0, left - air) * took / (len(closed) + air) / 3600
    return None


def limits(flown: Iterable[Flight]) -> dict[str, dict[str, Any]]:
    """Each usage limit by name: the share used at the last reading, and what these episodes took.

    What they took is how far the share rose within each window, over all the windows there were.
    Whatever else the account did meanwhile is in it."""
    readings: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    count = 0
    for flight in sorted(flown, key=lambda f: f.began):
        said = flight.told.get("limits") or {}
        count += bool(said.get("last"))
        for when, which in ((flight.began, "first"), (flight.ended, "last")):
            reading = said.get(which) or {}
            for name, window in (reading.get("windows") or {}).items():
                readings.setdefault(name, []).append((float(reading.get("at") or when), window))
    found: dict[str, dict[str, Any]] = {}
    for name, seen in readings.items():
        seen.sort(key=lambda reading: reading[0])
        spans: list[list[float]] = []  # each window's reset, first share and highest share
        for _when, window in seen:
            if not spans or abs(window["resets"] - spans[-1][0]) > SAME_WINDOW_S:
                spans.append([window["resets"], window["used"], window["used"]])
            spans[-1][2] = max(spans[-1][2], window["used"])
        last = seen[-1][1]
        rose = sum(highest - first for _resets, first, highest in spans)
        found[name] = {
            "used": last["used"],
            "resets": last["resets"],
            "first": seen[0][1]["used"],
            "rose": rose,
            "each": rose / count if count else 0.0,
        }
    return found


def table(said: dict[str, Any]) -> list[str]:
    """The survey as lines that read as well in a log as on a screen."""
    episodes, runner, minutes = said["episodes"], said["runner"], said["minutes"]
    loop = loop_of(said)
    noise = " ".join(f"{value:g}" for value in said["init_pose_noise"]) or "none"
    lines = [
        f"in short     {said['in_short']}",
        f"experiment   {said['experiment']}",
        f"flown by     {said['llm']}, effort {said['effort']}, {said['action_space']}, "
        f"pose noise {noise}",
    ]
    if part := said["part"]:
        lines.append(
            f"part         {part['number']} of {part['of']} of a run of {said['whole']} tasks, "
            "which `join` puts together"
        )
    against = said["not_for_the_form"]
    if said["practice"] or against:
        lines.append(f"practice     {'; '.join(against) or 'it was called so as it began'}")
    if runner["flying"]:
        lines.append(
            f"runner       flying, pid {runner['pid']}, {runner['slots']} slots, since "
            f"{runner['since']}"
        )
    elif runner["pid"] is None:
        lines.append("runner       none has been started")
    elif runner["stopped_because"] is None:
        lines.append(f"runner       none: the last, of {runner['since']}, died")
    else:
        lines.append(f"runner       none: {runner['stopped_because'] or 'the last one finished'}")
    for task, why in said["aside"].items():
        if why not in (runner["stopped_because"] or ""):
            lines.append(f"set aside    {task}: {why}")
    draw = said["draw"]
    if draw:
        lines.append(
            f"tasks        {said['whole']} of the {draw['of']} named, drawn by the seed "
            f"{draw['seed']}" + (f" after its first {draw['skip']}" if draw["skip"] else "")
        )
    lines += [
        f"episodes     {episodes['done']} of {episodes['asked']} done, "
        f"{episodes['in_the_air']} in the air, {episodes['left']} left",
    ]
    if episodes["done"]:
        lines.append(f"successes    {_score_in_words(episodes)}")
    for name, score in said["groups"].items():
        lines.append(f"group        tasks {name}: {_score_in_words(score)}")
    if minutes["p50"] is not None:
        lines.append(
            f"minutes      {minutes['mean']:.1f} an episode (P50 {minutes['p50']:.1f}, "
            f"P90 {minutes['p90']:.1f}), of them {minutes['waited_mean']:.1f} {loop.waiting}"
        )
    tokens = said["tokens"]
    if tokens["episodes"]:
        usd = said["cost_usd"]
        cost = loop.no_price if usd is None else f"${usd:.2f} in all {loop.price}"
        lines += [
            f"tokens       {_in_words(tokens, '')}, by the account of "
            f"{many(tokens['episodes'], 'session')}",
            f"turns        {said['turns']:.1f} an episode, and {cost}",
        ]
    summed = said["tokens_summed"]
    if summed["episodes"]:
        lines.append(
            f"tokens       {_in_words(summed, 'at least')}, by our own sum over the answers of "
            f"{many(summed['episodes'], 'session')} that gave no account"
        )
    context = said["context"]
    if context["sessions"]:
        lines += [
            f"context      {context['largest']:,} tokens at the most, and "
            + _those(context["compacted"], context["sessions"], loop.summed_up),
            f"pictures     {context['pictures']:.1f} an episode, "
            f"{context['most_picture_bytes'] / 1e6:.1f} MB at the most, and "
            + _those(context["cut"], context["sessions"], loop.cut),
        ]
    chains = said["chains"]
    if chains["sent"]:
        lines.append(
            f"chains       {many(chains['sent'], 'call')} of several verbs, {chains['verbs']} "
            f"verbs run in them, and {chains['cut_short']} ended early"
        )
    if said["sent_on"]:
        lines.append(
            f"sent on      {many(sum(said['sent_on'].values()), 'time')}, where a pilot stopped "
            f"while its episode ran: {_most(said['sent_on'])}"
        )
    for name, limit in sorted(said["limits"].items()):
        ends = f"resets {stamp(limit['resets'])}" if limit["resets"] else "it names no reset"
        lines.append(
            f"limit        {name}: {limit['used']:.1%} used, {limit['first']:.1%} at the first "
            f"episode, {limit['each'] * 100:.2f} points an episode; {ends}"
        )
    if said["hours_left"] is not None and episodes["left"]:
        lines.append(f"time left    about {said['hours_left']:.1f} h at the last runner's pace")
    total = sum(said["ended"].values())
    for how, count in said["ended"].items():
        lines.append(f"ended        {count / total:4.0%}  {count:4d}  {loop.ends.get(how, how)}")
    if said["lost"]:
        lines.append(
            f"lost         {sum(said['lost'].values())} of {total} to a fault that was not the "
            f"pilot's: {in_words(said['lost'])}"
        )
    if said["no_verdict"]:
        lines.append(
            f"no verdict   {many(len(said['no_verdict']), 'row')}, counted as failures as RoboLab "
            f"counts them: {named(said['no_verdict'])}"
        )
    if said["grounded"]:
        lines.append(f"grounded     {said['grounded']} sessions that could not act, flown again")
    begun = [t for t in said["tasks"] if t["done"] or t["in_the_air"]]
    if begun:
        wide = max(len(t["task"]) for t in begun)
        lines += ["", f"{'task':<{wide}}  done  success  in the air  left"]
        lines += [
            f"{t['task']:<{wide}}  {t['done']:4d}  {t['successes']:7d}  {t['in_the_air']:10d}  "
            f"{t['left']:4d}"
            for t in begun
        ]
    untouched = len(said["tasks"]) - len(begun)
    if untouched:
        lines.append(f"{untouched} {'task has' if untouched == 1 else 'tasks have'} not begun")
    return lines


__all__ = ["limits", "survey", "table"]
