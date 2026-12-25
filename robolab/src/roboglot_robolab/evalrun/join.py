"""`roboglot-robolab join`: a run that was flown in parts, as the one experiment that it is.

    roboglot-robolab run scored-1 ... --part 1/2      on one computer
    roboglot-robolab run scored-2 ... --part 2/2      on another, at the same time
    roboglot-robolab join scored scored-1 scored-2    where both folders are, once all is flown

A part is an experiment like any other, flown by a runner of its own. What it is a part of was
frozen before its first episode, so nobody can choose by what came of them which folders make up a
run. All that can speak against a join is looked for before anything is written, and told at once.

Then the new folder has what `status`, `timing` and `pack` read:

    experiment.json   what the parts were all flown with, all of the tasks, and under `parts` how
                      many episodes of which part were flown on which card
    ledger.jsonl      the parts' own lines as they stand, one part after the other, each behind a
                      line `part` that names the folder it came from
    slots/, episodes/   the parts' files. The videos and recordings are linked where the disk allows
                      it. What a program may still add a line to is copied, so that whatever is done
                      in the new folder leaves the parts as they are

The parts are only read, and nobody flies on in the new folder: its settings are no start's.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .engine import differ
from .experiment import Experiment, Refusal, apart, part_of, whole_of
from .figures import many
from .ledger import CLOSED, Flight, Key, fold, read, stamp
from .pack import check
from .stream import as_line

GROWS = (".jsonl", ".log")
"""The files a program adds lines to: the rows, the far end's logs, the sessions' streams and what
the engines said."""
NAMED = 10
"""How many faults of one part are told. `pack` on that part tells all of them."""


@dataclass(frozen=True)
class Part:
    """One of the folders, as it was read."""

    experiment: Experiment
    frozen_at: str
    events: list[dict[str, Any]]
    flights: dict[Key, Flight]

    @property
    def number(self) -> int:
        return int(self.experiment.frozen["part"]["number"])

    @property
    def name(self) -> str:
        return f"part {self.number}, {self.experiment.root}"

    @property
    def folders(self) -> dict[str, str]:
        """Where each task's engine wrote, from the experiment's folder."""
        return {str(e["task"]): str(e["folder"]) for e in self.events if e["event"] == "task"}


def join(out: Path, roots: Sequence[Path]) -> dict[str, Any]:
    """Puts the parts in `roots` together in `out`, a new folder, and answers what went into it."""
    if out.exists():
        raise Refusal(f"{out} is there already: join writes a new folder and adds to none")
    building = out.with_name(out.name + ".building")
    if building.exists():
        raise Refusal(f"{building} is left from a join that did not finish: delete it first")
    if inside := [str(root) for root in roots if out.is_relative_to(root)]:
        raise Refusal(f"{out} is inside {inside[0]}, and join changes none of the parts")
    parts = [_read(root) for root in roots]
    if faults := _faults(parts):
        raise Refusal(
            "these are not the parts of one run, and nothing was written:\n  " + "\n  ".join(faults)
        )
    parts.sort(key=lambda part: part.number)
    first = parts[0].experiment
    joined = Experiment.freeze(building, {**whole_of(first.frozen), "parts": _accounts(parts)})
    for text in (first.prompt, first.contract):
        if text.is_file():
            shutil.copyfile(text, building / text.name)
    with open(joined.ledger, "wb") as f:
        f.writelines(as_line(line, []) for line in _lines(joined, parts))
        f.flush()
        os.fsync(f.fileno())
    took: Counter[str] = Counter()
    for part in parts:
        for task, folder in part.folders.items():
            _bring(part.experiment.root / folder, building / folder, took)
            episodes = Path("episodes", task)
            _bring(part.experiment.root / episodes, building / episodes, took)
    if faults := check(Experiment.load(building)).faults:
        raise Refusal(
            f"put together they are not one whole run, and {building} is left to look at:\n  "
            + "\n  ".join(faults)
        )
    os.replace(building, out)
    return {
        "parts": [
            {**account, "folder": str(part.experiment.root), "computers": _computers(part)}
            for part, account in zip(parts, joined.frozen["parts"], strict=True)
        ],
        "out": str(out),
        "tasks": len(joined.tasks),
        "episodes": len(joined.keys),
        **{name: took[name] for name in ("linked", "copied", "bytes")},
    }


def _read(root: Path) -> Part:
    experiment = Experiment.load(root)
    if not experiment.frozen.get("part"):
        raise Refusal(
            f"{root} is no part of a run, since it was begun without --part. Which folders make up "
            "a run is said before they are flown, or it could be chosen by what came of them"
        )
    events = read(experiment.ledger)
    frozen_at = json.loads(experiment.path.read_text("utf-8")).get("frozen_at", "")
    return Part(experiment, str(frozen_at), events, fold(events))


# ── are they one run ──────────────────────────────────────────────────────────────────────────


def _faults(parts: Sequence[Part]) -> list[str]:
    """Whatever keeps these folders from being one run, flown once and by one system."""
    first = parts[0]
    settings = shared(first.experiment.frozen)
    found = []
    for other in parts[1:]:
        found += [
            f"{name}: {first.name} has {_short(one)}, and {other.name} has {_short(two)}"
            for name, one, two in apart(settings, shared(other.experiment.frozen))
        ]
    if found:
        return found
    of = int(first.experiment.frozen["part"]["of"])
    there = Counter(part.number for part in parts)
    found += [f"part {n} of {of} is not among them" for n in range(1, of + 1) if not there[n]]
    found += [f"{many(times, 'folder')} are part {n}" for n, times in there.items() if times > 1]
    for part in parts:
        found += _of_one(part)
    if not found:
        found += _between(parts)
    return found


def shared(frozen: Mapping[str, Any]) -> dict[str, Any]:
    """What of a part's settings has to be the same in every other: all but which part it is.

    Of a path on the computer its last part counts, since two computers may call their users
    otherwise. What is in the files is held by the hash of the code and by what every engine says
    of itself."""
    engine = frozen["engine"]
    command = [_last_part(word) for word in engine["command"]]
    return {
        **whole_of(frozen),
        "part": {"of": frozen["part"]["of"]},
        "engine": {**engine, "command": command, "cwd": _last_part(engine["cwd"])},
    }


def _last_part(word: str) -> str:
    ours = PureWindowsPath(word).is_absolute() or PurePosixPath(word).is_absolute()
    return PureWindowsPath(word).name if ours else word


def _of_one(part: Part) -> list[str]:
    """Why a part is not whole. Of one that is not flown to its end the number is enough."""
    experiment = part.experiment
    left = sum(part.flights.get(key, Flight(*key)).state != CLOSED for key in experiment.keys)
    if left:
        now = "a runner is flying it now, and " if experiment.busy() else ""
        return [f"{part.name}: {now}{left} of its {many(len(experiment.keys), 'episode')} are left"]
    frozen = experiment.frozen["part"]
    if experiment.tasks != part_of(frozen["whole"], frozen["number"], frozen["of"]):
        return [f"{part.name}: its tasks are not those of part {part.number} of {frozen['of']}"]
    faults = check(experiment).faults
    more = [f"{part.name}: and {len(faults) - NAMED} more"] if len(faults) > NAMED else []
    return [*(f"{part.name}: {fault}" for fault in faults[:NAMED]), *more]


def _between(parts: Sequence[Part]) -> list[str]:
    """What is wrong with parts that are whole each by itself."""
    found = []
    for what, of in (("session", "session"), ("environment", "env_name")):
        tasks: dict[str, set[str]] = {}
        for flight in (flight for part in parts for flight in part.flights.values()):
            tasks.setdefault(getattr(flight, of), set()).add(flight.task)
        found += [
            f"{what} {name} is in {' and '.join(sorted(those))}"
            for name, those in tasks.items()
            if len(those) > 1
        ]
    engines = [(part, e) for part in parts for e in part.events if e["event"] == "engine_ready"]
    one, said = engines[0]
    for other, now in engines:
        versions = differ(said["versions"], now["versions"])
        if said["engine"] != now["engine"] or versions:
            what = ", ".join(versions) or "name"
            found.append(
                f"the engines differ by {what}: {one.name} was flown in {said['engine']} "
                f"{said['versions']}, and {other.name} in {now['engine']} {now['versions']}"
            )
            break
    return found


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 100 else f"{text[:97]}..."


# ── what the new folder says ──────────────────────────────────────────────────────────────────


def _computers(part: Part) -> list[dict[str, Any]]:
    """The computers a part was flown on, by its runners' own lines, each with its cards and with
    the number of episodes begun there. A part whose computer died has gone on on another."""
    found: list[dict[str, Any]] = []
    now: dict[str, Any] = {}
    flown: dict[Key, dict[str, Any]] = {}
    for event in part.events:
        if event["event"] == "runner":
            name, cards = str(event.get("machine") or ""), list(event.get("cards") or [])
            now = next((one for one in found if one["machine"] == name), {})
            if not now:
                now = {"machine": name, "cards": cards, "episodes": 0}
                found.append(now)
        elif event["event"] == "begin":
            flown[str(event["task"]), int(event["run"])] = now
    for one in flown.values():
        one["episodes"] += 1
    return [one for one in found if one["episodes"]]


def _accounts(parts: Sequence[Part]) -> list[dict[str, Any]]:
    """The parts as the settings have them, which are published: a computer is a number there, and
    a card its name."""
    numbers: dict[str, int] = {}
    return [
        {
            "number": part.number,
            "experiment": part.experiment.id,
            "frozen_at": part.frozen_at,
            "tasks": len(part.experiment.tasks),
            "episodes": len(part.experiment.keys),
            "flown_on": [
                {
                    "computer": numbers.setdefault(one["machine"], len(numbers) + 1),
                    "cards": [card.partition(",")[0] for card in one["cards"]],
                    "episodes": one["episodes"],
                }
                for one in _computers(part)
            ],
        }
        for part in parts
    ]


def _lines(joined: Experiment, parts: Sequence[Part]) -> Iterable[dict[str, Any]]:
    """The ledger: what the parts' have, but for the line that each began with, which said whose
    ledger it was."""
    now = time.time()
    when = {"at": stamp(now), "time": round(now, 3)}
    yield {"event": "experiment", **when, "id": joined.id}
    for part in parts:
        whose = {"number": part.number, "of": len(parts), "id": part.experiment.id}
        yield {"event": "part", **when, **whose, "folder": str(part.experiment.root)}
        yield from (event for event in part.events if event["event"] != "experiment")


def _bring(source: Path, target: Path, took: Counter[str]) -> None:
    """A folder's files, linked or copied, and counted."""
    if not source.is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    with os.scandir(source) as entries:
        for entry in entries:
            there = target / entry.name
            if entry.is_dir():
                _bring(Path(entry.path), there, took)
                continue
            if not entry.name.endswith(GROWS):
                try:
                    os.link(entry.path, there)
                except OSError:  # another disk, or somebody else's file
                    pass
                else:
                    took["linked"] += 1
                    continue
            shutil.copy2(entry.path, there)
            took["copied"] += 1
            took["bytes"] += there.stat().st_size


# ── what is told of it ────────────────────────────────────────────────────────────────────────


def table(said: Mapping[str, Any]) -> list[str]:
    """What `join` says it did, with the names that nothing published has."""
    lines = []
    for part in said["parts"]:
        flown = "; ".join(
            f"{many(one['episodes'], 'episode')} on {one['machine'] or 'an unnamed computer'} with "
            f"{_listed(one['cards'], 'card')}"
            for one in part["computers"]
        )
        lines += [
            f"part {part['number']}       {part['folder']}",
            f"             {many(part['tasks'], 'task')}, {flown}",
        ]
    return [
        *lines,
        f"files        {said['linked']:,} linked, and {said['copied']:,} copied, which are "
        f"{said['bytes'] / 1e6:,.0f} MB",
        f"joined       {said['out']}: {many(said['episodes'], 'episode')} of "
        f"{many(said['tasks'], 'task')}. Next are `timing` and `pack`",
    ]


def _listed(names: Sequence[str], what: str) -> str:
    """What a ledger names, or that it names none."""
    return " and ".join(names) or f"a {what} that its ledger does not name"


def told(frozen: Mapping[str, Any], events: Iterable[Mapping[str, Any]]) -> str:
    """What a reader of the result has to be told of a run that was flown in parts, or nothing where
    it was not. `events` are the lines of its ledger."""
    parts = frozen.get("parts")
    if not parts:
        return ""
    computers = {one["computer"] for part in parts for one in part["flown_on"]}
    spans: list[list[float]] = []
    for event in events:
        if event["event"] == "part":
            spans.append([])
        elif event["event"] in ("begin", "closed"):
            spans[-1].append(float(event["time"]))
    at_once = max(map(min, spans)) < min(map(max, spans))
    where = f"on {many(len(computers), 'computer')}" + (" at the same time" if at_once else "")
    each = "; ".join(
        f"part {part['number']} has {many(part['tasks'], 'task')}, "
        + " and ".join(
            f"{many(one['episodes'], 'episode')} on computer {one['computer']} with "
            f"{_listed(one['cards'], 'card')}"
            for one in part["flown_on"]
        )
        for part in parts
    )
    nth = {2: "second", 3: "third"}.get(len(parts), f"{len(parts)}th")
    return (
        f"Parts. The run was flown in {many(len(parts), 'part')}, {where}: {each}. Which tasks are "
        f"in which part was settled before the first episode and by no result: part N has every "
        f"{nth} task of the list, from the Nth on. What was frozen before the first "
        "episode, the code among it, and the versions that every simulator named are the same in "
        "all of them, or they could not have been put together. No episode is in two."
    )


__all__ = ["join", "shared", "table", "told"]
