"""`roboglot-robolab pack`: a whole experiment as the folder that is submitted, or why it is not.

First everything is held against everything: the tasks and runs that were asked for, the ledger,
and the rows RoboLab wrote. One thing amiss and nothing is written, and each fault is named with
its task and run. Then the folder:

    output/           RoboLab's own, as its `analysis/compile_results.py --merge` leaves it: each
                      task's folder, `episode_results.jsonl` with every row, and `results.json`
    episodes.jsonl    what the pilot's side says of each episode: how it ended, turns, tokens
    form.json, form.md    an answer to every question of the form or who has to give it, the numbers
                      they rest on, and the disclosures
    pilot.md, contract.glot   the prompt and the task contract that every session was given
    manifest.json     the size and sha256 of every file above, and what it was all flown with

The experiment itself is only read. Its files are linked into the new folder where the disk allows
it, and copied where it does not.

An experiment can be whole and still be no entry for the form: practice, on some of the tasks or on
layouts that were moved. `not_for_the_form` tells that from the settings alone, so it can be asked
before they are frozen and not 1,200 episodes later. It can be packed, to be looked at, and then
everything here begins with `LABEL` and the reasons. One that was flown in the small world, or with
code no commit has, is packed with `--rehearsal` alone.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from . import timing
from .engine import UNKNOWN, differ, world
from .experiment import CHANGES, Code, Experiment, Refusal, groups_of, same_commit, text_hash
from .far import NOT_THE_PILOT, not_asked_for, read_log
from .figures import many, percentile, wilson
from .ledger import CLOSED, ROW_LOST, Flight, LedgerError, fold, read
from .llms import KNOWN
from .loops import SERVICES, by_chat, end_of, flag, loop_of
from .pilot import APIS, BILLINGS, CHAIN_MAX, OFFERED, RESUME_PROMPT, ROBOT_TOOLS, SENT_IN_A_ROW
from .rows import NAME, Row, RowError, rows
from .stream import clean, is_ours

CHUNK = 1024 * 1024
ROBOLAB, MOCK = "robolab", "world"
"""What RoboLab and the small world call themselves as engines (`run.py`, `farend/world.py`)."""
SMALL_WORLD = world()[0][-1]
"""The word of an engine's command that only the small world's has."""
ROBOT = "robolab:sim"
"""RoboLab's arm by the name Roboglot has for it. `robolab:mock` brings a world of its own."""

TASKS = 120
TASKS_SHA256 = "fe2ac32adad20660c3bfa3bd580b029eaaa450941fa4f9e11932cd5ca1c05752"
"""The benchmark's tasks: how many there are, and `names_hash` of their names, sorted, as
`bridge/robolab/run.py --list-tasks` prints them at RoboLab 364f1b88. The names themselves stand
nowhere in this package."""
RUNS = 10
"""How few runs of each task an entry may have: the form asks for at least 10 and encourages 25 or
more (`instructions.md` of its space at b3792fc3, read on 24 December 2026)."""
COMMIT = re.compile(r"[0-9a-f]{7,40}")
"""What the form takes for a commit (`_SHA` in the `submission_form.py` of its space)."""
VERSION = re.compile(r"\d+\.\d+\.\d+\S*")
"""What a version of Claude Code looks like."""
LABEL = "PRACTICE, not for the form"
"""What stands on top of everything that is written of a run that is no entry for it."""


# ── is it one for the form ────────────────────────────────────────────────────────────────────

NO_ROBOLAB = "its engine is the small world of this package and not RoboLab"


def not_for_the_form(frozen: Mapping[str, Any]) -> list[str]:
    """Why an experiment with these settings is practice and no entry for the form, a line each, and
    nothing where it can be one.

    It reads the settings alone, as `run` freezes them, so it can be asked before the first episode.
    After the last it is too late, since none of them can be changed any more."""
    session, tasks, runs = frozen["session"], frozen["tasks"], frozen["episodes"]
    found = []
    if SMALL_WORLD in frozen["engine"]["command"]:
        found.append(NO_ROBOLAB)
    if session["server"] != "roboglot":
        found.append("its robot's server is a stand-in and not Roboglot")
    if session["robot"] != ROBOT:
        found.append(f"its robot is {session['robot']}, and RoboLab's arm is {ROBOT}")
    if len(tasks) != TASKS:
        found.append(f"it flies {many(len(tasks), 'task')}, and the benchmark has {TASKS}")
    elif names_hash(sorted(tasks)) != TASKS_SHA256:
        found.append(f"its {TASKS} tasks are not the {TASKS} that RoboLab lists at 364f1b88")
    if runs < RUNS:
        found.append(f"it flies {many(runs, 'run')} of each task, and an entry needs {RUNS}")
    if frozen["init_pose_noise"]:
        moved = " ".join(f"{value:g}" for value in frozen["init_pose_noise"])
        found.append(f"its layouts are not RoboLab's own but moved, by --init-pose-noise {moved}")
    if frozen["seed"] != 0:
        found.append(f"its simulator's seed is {frozen['seed']}, and RoboLab's own runs take 0")
    for what, commit, do in (
        ("Roboglot", frozen["roboglot"]["commit"], "run a checkout, or give --roboglot-commit"),
        ("RoboLab", frozen["robolab"]["commit"], "give --robolab or --robolab-commit"),
    ):
        if not commit:
            found.append(f"{what}'s commit is not known: {do}")
        elif commit.endswith(CHANGES):
            found.append(
                f"{what} has changes that its commit {commit[:12]} does not have: fly a clean "
                "checkout"
            )
        elif not COMMIT.fullmatch(commit):
            found.append(f"{what}'s commit is given as {commit!r}, which is no commit's hash")
    if session["own_sign_in"]:
        found.append(
            "its sessions sign in as Claude Code does on this computer, and find whatever else is "
            "set up for it there: fly with a token and not with --own-sign-in"
        )
    if not by_chat(frozen) and not VERSION.fullmatch(frozen["claude_code"]):
        found.append(
            f"Claude Code's version is not known: it is given as {frozen['claude_code']!r}"
        )
    return found


def names_hash(names: Iterable[str]) -> str:
    """The sha256 of tasks' names, one a line, as `docs/guides/robolab/protocol.md` has it for each
    of the groups that practice and the scored run are told apart by."""
    return text_hash("".join(f"{name}\n" for name in names))


# ── is it whole ───────────────────────────────────────────────────────────────────────────────


@dataclass
class Checked:
    """What an experiment comes to when everything in it is held against everything else."""

    faults: list[str] = field(default_factory=list)
    """Why it is not whole."""
    unfit: list[str] = field(default_factory=list)
    """Why it may not be sent though it is: not RoboLab, not Roboglot, or nothing a commit has."""
    practice: list[str] = field(default_factory=list)
    """Why it is no entry for the form: `not_for_the_form`, and what its engines and the code here
    say besides. What is in `unfit` is in here too, in the words of the other."""
    whole: list[tuple[Flight, Row]] = field(default_factory=list)
    """Every episode without a fault, with its row, in the order of the tasks."""


def check(experiment: Experiment) -> Checked:
    """An experiment is whole when each run of each task has one row, the ledger closed that run
    with that very row, one session flew it, and nothing changed underneath while it was flown."""
    faults: list[str] = []
    try:
        events = read(experiment.ledger)
        flights = fold(events)
    except LedgerError as e:
        return Checked([str(e)])
    strangers = _strangers(events)
    if experiment.busy():
        faults.append("a runner is flying it now")
    folders = {str(e["task"]): str(e["folder"]) for e in events if e["event"] == "task"}
    asked = set(experiment.keys)
    for key in sorted(set(flights) - asked):
        if flights[key].tries or flights[key].state != "open":
            faults.append(f"{key[0]} run {key[1]}: it was flown and nobody asked for it")

    whole: list[tuple[Flight, Row]] = []
    environments: dict[str, str] = {}
    for task in experiment.tasks:
        if task not in folders:
            faults.append(f"{task}: none of its {experiment.episodes} runs was flown")
            continue
        output = experiment.root / folders[task] / "output"
        try:
            there = rows(output)
        except RowError as e:
            faults.append(f"{task}: {e}")
            continue
        names = {row.env_name for row in there}
        if len(names) > 1:
            faults.append(f"{task}: its rows name {len(names)} environments: {sorted(names)}")
        for name in names:
            if environments.setdefault(name, task) != task:
                faults.append(f"{task}: its rows name {name}, as those of {environments[name]} do")
            # RoboLab keeps one for each environment, and the engines that stand in for it none
            if not strangers and not (output / name).is_dir():
                faults.append(f"{task}: {output / name}, with its logs and videos, is not there")
        times = Counter(row.run for row in there)
        for run in sorted(set(times) - set(range(experiment.episodes))):
            faults.append(f"{task} run {run}: it has a row and nobody asked for it")
        by_run = {row.run: row for row in there}
        for run in range(experiment.episodes):
            flight = flights.get((task, run), Flight(task, run))
            found = _episode_faults(experiment, flight, by_run.get(run), times[run])
            faults += [f"{task} run {run}: {fault}" for fault in found]
            if not found:
                whole.append((flight, by_run[run]))
    faults += _mixed(experiment, events, flights.values())
    faults += _texts(experiment)
    return Checked(faults, _unfit(experiment, events), _practice(experiment, events), whole)


def _episode_faults(
    experiment: Experiment, flight: Flight, row: Row | None, times: int
) -> list[str]:
    if row is None and flight.state != CLOSED:
        return [f"it has no row, and the ledger says it is {flight.state}"]
    if row is None:
        return ["the ledger has its verdict and its row is gone"]
    if times > 1:
        return [f"it has {times} rows"]
    if flight.state != CLOSED:
        return [f"it has a row, and the ledger says it is {flight.state}"]
    found = []
    if row.sha256 != flight.row:
        found.append("its row is not the one the ledger read its verdict from")
    if row.success != flight.success:
        found.append(f"its row says success {row.success} and the ledger {flight.success}")
    if row.said.get("gt_state_enabled"):
        found.append("it was flown with the simulator's ground truth enabled")
    asked = experiment.frozen["llm"]
    others = [name for name in flight.told.get("llms") or [] if not is_ours(name, asked)]
    if others:
        found.append(f"another LLM answered in it: {', '.join(others)}")
    return found


def _mixed(
    experiment: Experiment, events: list[dict[str, Any]], flights: Iterable[Flight]
) -> list[str]:
    """Whatever could make one result of two systems."""
    found = []
    if [e["id"] for e in events if e["event"] == "experiment"] != [experiment.id]:
        found.append("the ledger is not this experiment.json's")
    kinds: list[dict[str, Any]] = []
    for one in _engines(events):
        if not any(
            one["engine"] == kind["engine"] and not differ(one["versions"], kind["versions"])
            for kind in kinds
        ):
            kinds.append(one)
    if len(kinds) != 1:
        said = [
            f"{kind['engine']} {json.dumps(kind['versions'], sort_keys=True)}" for kind in kinds
        ]
        found.append(f"its engines say {len(kinds)} sets of versions: {'; '.join(said)}")
    sessions = Counter(f.session for f in flights if f.session)
    for session, times in sessions.items():
        if times > 1:
            found.append(f"session {session} flew {times} episodes")
    return found


def _texts(experiment: Experiment) -> list[str]:
    """The two texts that every session was given, held to what was frozen of them."""
    texts = ((experiment.prompt, "prompt_sha256"), (experiment.contract, "glotfile_sha256"))
    return [
        f"{path.name} is not the text whose hash was frozen: it was changed since"
        for path, name in texts
        if path.is_file()
        and text_hash(path.read_text("utf-8", errors="replace")) != experiment.frozen[name]
    ]


def _engines(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What each engine said of itself as it started."""
    return [event for event in events if event["event"] == "engine_ready"]


def _strangers(events: list[dict[str, Any]]) -> list[str]:
    """What the engines called themselves that were not RoboLab."""
    return sorted({str(e["engine"]) for e in _engines(events)} - {ROBOLAB})


def _checkouts(events: list[dict[str, Any]], of: str) -> list[str]:
    """What the engines said their checkout of `of` was at, each once, as `commit_of` would say it.
    One that did not know is left out."""
    said = {str(e["versions"].get(of) or UNKNOWN) for e in _engines(events)}
    return sorted(
        one.replace(" with changes", CHANGES) for one in said if not one.startswith(UNKNOWN)
    )


def robolab_at(experiment: Experiment, events: list[dict[str, Any]]) -> str:
    """RoboLab's commit: the one the experiment froze, or else the one its engines named. Changes
    that an engine found in its checkout are told, whatever was frozen."""
    known = _checkouts(events, "robolab")
    commit = str(experiment.frozen["robolab"]["commit"]) or next(iter(known), "")
    changed = any(one.endswith(CHANGES) for one in known)
    return commit + CHANGES if changed and not commit.endswith(CHANGES) else commit


def _unfit(experiment: Experiment, events: list[dict[str, Any]]) -> list[str]:
    """Whatever would make a submission of it untrue."""
    frozen = experiment.frozen
    found = []
    for name in _strangers(events):
        where = "the small world of this package" if name == MOCK else f"an engine named {name!r}"
        found.append(f"it was flown in {where} and not in RoboLab")
    if frozen["session"]["server"] != "roboglot":
        found.append(f"its robot's server was {frozen['session']['server']}, not Roboglot")
    for what, commit in (
        ("Roboglot", frozen["roboglot"]["commit"]),
        ("RoboLab", robolab_at(experiment, events)),
    ):
        if not commit:
            found.append(f"experiment.json does not say {what}'s commit")
        elif commit.endswith(CHANGES):
            found.append(f"{what} was flown with changes its commit {commit[:12]} does not have")
    return found


def _practice(experiment: Experiment, events: list[dict[str, Any]]) -> list[str]:
    """Why it is no entry for the form: by its settings, by what its engines said that the settings
    did not know, by what it was called as it began, and by the code this is packed with. The
    answers on the harness are read from that, so it has to be the code that flew."""
    frozen = experiment.frozen
    found = not_for_the_form({**frozen, "robolab": {"commit": robolab_at(experiment, events)}})
    for name in _strangers(events):
        said = NO_ROBOLAB if name == MOCK else f"its engine calls itself {name!r}, not RoboLab"
        if said not in found:
            found.insert(0, said)
    commit = str(frozen["roboglot"]["commit"])
    for other in _checkouts(events, "roboglot"):
        if commit and not same_commit(commit, other):
            found.append(
                f"its engine had Roboglot's end of the wire at {other}, and the experiment froze "
                f"Roboglot at {commit}"
            )
    if frozen.get("practice"):
        found.append("it was called practice as it began, by --practice")
    flew = frozen["roboglot"].get("code_sha256")
    if flew and flew != Code().hash():
        found.append(
            "the code it is packed with is not the code that flew, and the answers on the harness "
            f"are read from it: pack it from a checkout of {commit or 'what flew'}"
        )
    return found


# ── the folder ────────────────────────────────────────────────────────────────────────────────


def pack(
    experiment: Experiment,
    out: Path,
    said: Mapping[str, str],
    *,
    rehearsal: bool = False,
    groups: str | None = None,
) -> dict[str, Any]:
    """Writes the submission into `out`, a new folder, and answers what the form is told. `said`
    is what only a person can know: the simulator's GPU, its versions, the results' link. Success
    is told for each of `groups` apart too, which are given as `experiment.groups_of` takes them.
    Where none are given the whole benchmark has those of the protocol."""
    checked = check(experiment)
    whole = checked.whole
    apart = grouped(experiment, groups)
    if checked.faults:
        count = len(checked.faults)
        raise Refusal(
            f"this experiment is not whole, and nothing was written. {count} "
            f"{'fault' if count == 1 else 'faults'}:\n  " + "\n  ".join(checked.faults)
        )
    if checked.unfit and not rehearsal:
        raise Refusal(
            "this experiment is whole and may not be sent, and nothing was written:\n  "
            + "\n  ".join(checked.unfit)
            + "\n--rehearsal packs it all the same, and says so in it"
        )
    if out.exists() and any(out.iterdir()):
        raise Refusal(f"{out} is not empty: pack writes a new folder and adds to none")
    building = out.with_name(out.name + ".building")
    if building.exists():
        raise Refusal(f"{building} is left from a pack that did not finish: delete it first")
    events = read(experiment.ledger)
    folders = {str(e["task"]): str(e["folder"]) for e in events if e["event"] == "task"}
    taken = {
        row.env_name: experiment.root / folders[flight.task] / "output" / row.env_name
        for flight, row in whole
    }
    secrets = _secrets(experiment.frozen, os.environ)
    telling = [str(path) for name in sorted(taken) for path in _telling(taken[name], secrets)]
    if telling:
        raise Refusal(
            "a credential stands in what RoboLab wrote, and nothing was written here. Those files "
            "are taken as they are, so take it out of them by hand and say so in the form's "
            "notes:\n  " + "\n  ".join(telling)
        )

    def write(path: Path, text: str) -> None:
        with open(path, "wb") as f:
            f.write(_cleaned(text.encode("utf-8", "backslashreplace"), secrets))

    output = building / "output"
    output.mkdir(parents=True)
    for name in sorted(taken):
        _take(taken[name], output / name)
    ordered = sorted(whole, key=lambda pair: (pair[1].env_name, pair[1].episode))
    write(output / NAME, "".join(row.text + "\n" for _flight, row in ordered))
    write(output / "results.json", json.dumps(results([row for _f, row in ordered]), indent=2))
    # RoboLab's own formats have no room for it, so in their folder it is a file beside them
    label: dict[str, Any] = {"label": LABEL} if checked.practice else {}
    if label:
        write(output / f"{LABEL}.txt", "\n- ".join([f"{LABEL}:", *checked.practice]) + "\n")
        reasons = {**label, "not_to_be_sent": checked.practice}
    else:
        reasons = {}
    accounts = ({**label, **_account(flight, row)} for flight, row in ordered)
    write(
        building / "episodes.jsonl",
        "".join(json.dumps(one, ensure_ascii=False) + "\n" for one in accounts),
    )
    for text in (experiment.prompt, experiment.contract):
        if text.is_file():
            write(building / text.name, text.read_text("utf-8"))
    answers = form(experiment, whole, timing.measure(experiment), events, said, apart)
    answers = {**reasons, **answers}
    write(building / "form.json", json.dumps(answers, indent=2, ensure_ascii=False) + "\n")
    write(building / "form.md", markdown(answers))
    files = [
        {
            "path": path.relative_to(building).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        for path in sorted(building.rglob("*"))
        if path.is_file()
    ]
    write(
        building / "manifest.json",
        json.dumps(
            {
                **reasons,
                "experiment": experiment.id,
                "flown_with": _published(experiment.frozen),
                "files": files,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    if out.exists():
        out.rmdir()
    os.replace(building, out)
    return answers


def grouped(experiment: Experiment, groups: str | None) -> dict[str, list[str]]:
    """The tasks of each group that success is told for apart. The protocol's have its names."""
    benchmark = names_hash(sorted(experiment.tasks)) == TASKS_SHA256
    if groups is None and not benchmark:
        return {}
    found = groups_of(experiment.tasks, groups or GROUPS)
    if not benchmark or (groups or GROUPS) != GROUPS:
        return found
    named = zip(GROUP_NAMES, found.items(), strict=True)
    return {f"{name}, {numbers}": tasks for name, (numbers, tasks) in named}


def _take(source: Path, target: Path) -> None:
    """A folder's files, linked where the disk allows it, so that a pack of a terabyte of videos
    takes no second one."""
    for path in sorted(source.rglob("*")):
        there = target / path.relative_to(source)
        if path.is_dir():
            there.mkdir(parents=True, exist_ok=True)
            continue
        there.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, there)
        except OSError:
            shutil.copy2(path, there)
    target.mkdir(parents=True, exist_ok=True)


def without_videos(out: Path) -> list[str]:
    """The episodes of a pack that lack one of RoboLab's two videos, or have one that breaks off:
    what the policy saw, `INSTRUCTION_RUN.mp4`, and the view from beside,
    `INSTRUCTION_RUN_viewport.mp4` (`eval/episode.py` at 364f1b88). It is no fault of a result,
    since RoboLab judges without them, but whoever checks one wants to see it."""
    output = out / "output"
    return [
        f"{row.env_name} run {row.run}"
        for row in rows(output)
        if not all(
            any(_plays(video) for video in (output / row.env_name).glob(f"*_{row.run}{end}.mp4"))
            for end in ("", "_viewport")
        )
    ]


def _plays(video: Path) -> bool:
    """Whether a video was finished. The table that a player reads first, its `moov` box, is written
    last of all, so what was broken off has none. One that cannot be read does not play either."""
    with suppress(OSError), open(video, "rb") as f:
        while len(head := f.read(8)) == 8:
            if head[4:] == b"moov":
                return True
            size, read = int.from_bytes(head[:4], "big"), 8
            if size == 1:  # too long for four bytes, so its length stands in the next eight
                size, read = int.from_bytes(f.read(8), "big"), 16
            if size < read:  # as a box has that was never closed
                return False
            f.seek(size - read, os.SEEK_CUR)
    return False


def digest(path: Path) -> str:
    whole = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            whole.update(chunk)
    return whole.hexdigest()


def results(ordered: list[Row]) -> dict[str, Any]:
    """`results.json` as RoboLab's merge regenerates it (`regenerate_results` in
    `analysis/compile_results.py` at 364f1b88)."""
    found: dict[str, Any] = {"success": [], "failure": []}
    each: dict[str, dict[str, list[int]]] = {}
    for row in ordered:
        how = "success" if row.success else "failure"
        found[how].append(f"{row.env_name}_{row.episode}")
        each.setdefault(row.env_name, {"success": [], "failure": []})[how].append(row.episode)
    for name in sorted(each):
        found[name] = {how: sorted(each[name][how]) for how in ("success", "failure")}
    return found


def _account(flight: Flight, row: Row) -> dict[str, Any]:
    """One episode as the pilot's side saw it. The account's usage limits are nobody's business
    and stay out of it, and what `timing` alone reads does too."""
    told = {k: v for k, v in flight.told.items() if k not in ("limits", "limit_waits", "acted")}
    took_s = flight.ended - flight.began
    # the next runner writes down that one died, maybe hours later, and a clock can be set back
    known = flight.how != "runner_died" and took_s >= 0
    return {
        "env_name": row.env_name,
        "episode": row.episode,
        "success": row.success,
        "episode_step": row.steps if row.decided else None,
        **({} if row.decided else {"no_verdict": True}),
        "ended": flight.how,
        "why": flight.why,
        **({"lost": flight.fault} if flight.fault else {}),
        "session": flight.session,
        "minutes": round(took_s / 60, 2) if known else None,
        "sessions_that_could_not_act": flight.grounded,
        **told,
    }


# ── what is nobody's business ─────────────────────────────────────────────────────────────────

SHAPES = re.compile(
    rb"sk-ant-[\w-]{8,}|(?i:(?<=bearer ))[\w.~+/=-]{8,}"
    rb"|\b(?:hf_|nvapi-|gh[pousr]_|github_pat_)[\w-]{8,}"
    rb"|\bv1\.[\w-]{40,}(?:\.[\w-]+)*|\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}"
)
"""What a credential looks like, whoever's it is: Anthropic's, what follows `Bearer`, those of the
places that a simulator and its scenes are downloaded from, and what the keys of a cloud often are,
a JSON Web Token or a long word behind `v1.`. No page of Nebius's that was read shows one of its."""
GUARDED = re.compile(r"TOKEN|KEY|SECRET|PASS|CREDENTIAL|AUTH", re.IGNORECASE)
SHORTEST = 8
"""A variable with such a name, and a value at least so long, holds what may stand nowhere."""
TEXTS = (".csv", ".html", ".json", ".jsonl", ".log", ".md", ".txt", ".yaml", ".yml")
"""The files of RoboLab's that words can stand in. The others are pictures and numbers."""


def _published(frozen: Mapping[str, Any]) -> dict[str, Any]:
    """The settings as the manifest has them. Of what the engine finds set there only the names are
    told, since a value may be a password, and of a path on this computer only its last part. Where
    the engine was started is left out."""
    engine = frozen["engine"]
    return {
        **frozen,
        "engine": {
            "command": [_last_part(word) for word in engine["command"]],
            "env": sorted(engine["env"]),
        },
    }


def _last_part(word: str) -> str:
    ours = PureWindowsPath(word).is_absolute() or PurePosixPath(word).is_absolute()
    return PureWindowsPath(word).name if ours else word


def _secrets(frozen: Mapping[str, Any], base: Mapping[str, str]) -> list[bytes]:
    """What must stand in nothing that is published: what this shell signs in with, and what the
    engine was given under a name that says so. Each as it is, and as JSON writes it. A word of
    fewer than `SHORTEST` characters would take numbers and other words with it."""
    given = [base.get(name, "").strip() for name in BILLINGS.values()]
    given += [value for name, value in frozen["engine"]["env"].items() if GUARDED.search(name)]
    return [
        form.encode()
        for one in given
        if len(one) >= SHORTEST
        for form in {one, json.dumps(one, ensure_ascii=False)[1:-1]}
    ]


def _cleaned(data: bytes, secrets: Iterable[bytes]) -> bytes:
    """`data` without them, and without whatever else has the shape of a credential."""
    shaped = {found.group() for found in SHAPES.finditer(data)}
    return clean(data, sorted({*secrets, *shaped}, key=len, reverse=True))


def _telling(folder: Path, secrets: Sequence[bytes]) -> list[Path]:
    """Every text of RoboLab's in this folder that a credential stands in."""
    texts = (path for path in sorted(folder.rglob("*")) if path.suffix.lower() in TEXTS)
    return [
        path
        for path in texts
        if path.is_file() and _cleaned(data := path.read_bytes(), secrets) != data
    ]


# ── the form ──────────────────────────────────────────────────────────────────────────────────

Answer = str | list[str]
"""What is entered: words, or the label of each box that is ticked, `Other: ...` among them."""

FILL, EMPTY = "TO FILL IN", "LEAVE EMPTY"
"""How an answer begins that this program cannot give, and one that is best not given."""
SUBMITTER = "the submitter"
OPERATOR = "whoever ran the simulator"
UPLOADER = "whoever uploads output/"
"""Who has to answer where this program cannot."""
MARK = re.compile(rf"{FILL} by ([^:]+): ([^\]]+)")
"""One such mark: who, and what. Inside a longer answer it stands in square brackets."""

MODEL = "model"
"""The form's own word, in its titles and its labels, for what everything else here calls the LLM.
It is put into them from here, so that they are the form's to the letter."""
REPOSITORY = "https://github.com/rokbenko/roboglot"
PROTOCOL = "docs/guides/robolab/protocol.md"
"""The page that says what is practised on and by which rules."""
GROUPS = "20261222:40,24,56"
GROUP_NAMES = ("Practice", "Check", "Rest")
"""The seed and the sizes of the groups that page draws the benchmark's tasks into, as
`experiment.groups_of` takes them, and its names for them: what is practised on, what is flown in
one check of the finished system, and what no pilot of ours flies before the scored run."""

QUESTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Submission information",
        (
            ("institution", "Institution/Affiliation name"),
            ("institution_website", "Institution/Affiliation website (Optional)"),
            ("contact_names", "Contact person name(s)"),
            ("contact_email", "Contact email"),
            ("leaderboard", "Which leaderboard are you submitting to?"),
        ),
    ),
    (
        "Policy information",
        (
            ("name", "Policy name"),
            ("version", "Version"),
            ("description", "Policy description"),
            ("policy_type", "Policy type"),
            ("robot", "Robot"),
            ("obs", "Observation Space"),
            ("cameras", "Cameras"),
            ("obs_resolution", "Image resolution"),
            ("action_target", "Action target"),
            ("action_reference", "Action reference"),
            ("action_horizon", "Action horizon"),
            ("control_rate", "Control rate"),
            ("execution", "Execution mode"),
            ("open_source", "Open-sourcing status"),
            ("contribution", "Contribution"),
            ("whats_new", "What's new"),
        ),
    ),
    (
        f"General-purpose {MODEL}",
        (
            ("lm_model", MODEL.title()),
            ("lm_size", f"{MODEL.title()} size (parameters)"),
            ("lm_harness", "Harness type"),
            ("lm_harness_name", "Harness name"),
            ("lm_action_gen", "Action generator type"),
            ("lm_action_gen_name", "Action generator name"),
            ("lm_context", "Context and memory"),
            ("lm_tools", "Tools"),
        ),
    ),
    (
        "Results",
        (
            ("robolab_sha", "RoboLab commit SHA used"),
            ("obs_changes", "Observation changes"),
            ("results_link", "Results file link (folder/archive with metrics + logs)"),
            ("variants", "Instruction variants"),
            ("sim_gpu", "Client GPU"),
            ("isaac_version", "IsaacLab/IsaacSim Version"),
        ),
    ),
    (
        "Timing and compute",
        (
            ("hardware", "Inference GPU"),
            ("hardware_count", "Number of GPUs"),
            ("hardware_precision", "Numeric precision"),
            ("hardware_api", "API provider"),
            ("vram", f"{MODEL.title()} hosting size (VRAM)"),
            ("latency", "Inference time"),
            ("replanning", "Replan delay"),
            ("timing_notes", "Measurement notes (Optional)"),
        ),
    ),
    (
        "Validation",
        (
            ("code_link", "Client/server code link (Optional)"),
            ("model_link", f"{MODEL.title()} Link (Checkpoint Download, or Endpoint) (Optional)"),
            ("model_access_private", f"{MODEL.title()} access (Optional)"),
        ),
    ),
    (
        "Links",
        (
            ("links", "Links (Optional)"),
            ("share_links", "Can we share links on the leaderboard? (Optional)"),
            ("citation", "Citation (Optional)"),
        ),
    ),
    (
        "Attestation",
        (
            ("attestation", "Result integrity attestation"),
            ("data_license", "Results Data"),
            ("notes", "Additional notes (Optional)"),
        ),
    ),
)
"""Every question the form asks of an entry that an LLM flies, in its order, by its id and its
title: `questionnaire.json` of the space `nvidia/robolab-leaderboard` at b3792fc3, read on 24
December 2026. 41 of the 52 have to be answered. The sections it has for other kinds of policy are
left out."""

BOXES = (
    "We did not stitch together results from multiple distinct policies.",
    "We did not cherry-pick or discard failed episodes.",
    "Results follow the official RoboLab evaluation procedure.",
    "We accept that organizers may re-run this policy and expect similar results. (Applicable if "
    "you provided a checkpoint)",
    "One fixed system: the same checkpoints, prompts, harness, and inference procedure ran on "
    "every task. Nothing chose a different policy, checkpoint, prompt, or setting based on which "
    "task was running.",
    "No task-specific content: no prompt, harness, or skill library contains anything written for "
    "specific RoboLab tasks, objects, or scenes.",
    f"No scripted actions: a learned {MODEL} or a planner decides every robot action, as described "
    "in the form introduction.",
    "We have disclosed every component that runs at inference time and how the robot's actions are "
    "produced. We understand organizers assign the leaderboard track from these answers.",
)
"""What the form has attested to, all eight, in its own words."""

CAMERAS = {
    "over_shoulder_left_camera": "Exterior camera left (RGB)",
    "over_shoulder_right_camera": "Exterior camera right (RGB)",
    "wrist_cam": "Wrist camera (RGB)",
}
"""The form's labels for RoboLab's cameras (`robolab/variations/camera.py`, `robots/droid.py`)."""
WRIST = "wrist_cam"
BY_DEFAULT = ("over_shoulder_left_camera", WRIST)
"""The cameras a policy has where nobody asks for others (`WRIST_LEFT` in RoboLab's
`registrations/droid/camera_presets.py`)."""
LAB_2_2 = "0.44."
"""How Isaac Lab 2.2.0 calls its own Python package where it runs from its checkout, as in RoboLab's
container: `version` in its `source/isaaclab/config/extension.toml` is 0.44.9."""
ISAAC = (
    ("2.2.", "5.0.", "IsaacLab 2.2 / IsaacSim 5.0"),
    (LAB_2_2, "5.0.", "IsaacLab 2.2 / IsaacSim 5.0"),
    ("2.3.", "5.1.", "IsaacLab 2.3 / IsaacSim 5.1"),
)
"""The form's labels for Isaac Lab and Isaac Sim, after how the versions of each begin."""
IN_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
IN_WORDS += ["ten", "eleven", "twelve"]


def form(
    experiment: Experiment,
    whole: list[tuple[Flight, Row]],
    times: Mapping[str, Any],
    events: list[dict[str, Any]],
    said: Mapping[str, str],
    groups: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """An answer to every question of the form, by its id and in the form's order, and below them
    the numbers they rest on.

    What follows from the run or from the code is written out. What only a person can say is marked
    with who has to, and so is what is better left empty: no question is passed over."""
    frozen, ready = experiment.frozen, _engines(events)[-1]
    robolab = robolab_at(experiment, events)
    played = _moves(experiment, whole, events)
    score = _score(whole)
    apart = {
        name: {
            "tasks": len(members),
            "names_sha256": names_hash(members),
            **_score([(flight, row) for flight, row in whole if flight.task in members]),
        }
        for name, members in groups.items()
    }
    success = _success(experiment, score, apart)
    given = {
        **_submission(),
        **_policy(frozen, ready, played),
        **_pilot(frozen, whole, ready),
        **_results(frozen, ready, robolab, said),
        **_timing(frozen, times, events),
        **_links(frozen),
        **_attestation(
            frozen,
            (
                _open_source(frozen),
                success,
                *_parts(frozen, events),
                PRACTICE,
                READ,
                *_came_from(frozen),
                *_how_it_went(frozen, whole),
                _other_llms(frozen, whole),
                DETECTOR,
                _repeatable(frozen),
            ),
        ),
    }
    answers = {name: given[name] for _section, asked in QUESTIONS for name, _title in asked}
    return {
        "answers": answers,
        "left_to_fill_in": _left(answers),
        "boxes": _boxes(experiment, whole, robolab, events),
        "numbers": {
            "tasks": len(experiment.tasks),
            "episodes_per_task": experiment.episodes,
            **score,
            "groups": apart,
            "timing": dict(times),
            "moves": {
                "count": len(played),
                "median_steps": percentile(played, 0.5) if played else None,
                "fewest_steps": min(played, default=None),
                "most_steps": max(played, default=None),
            },
            "ended": {
                how: count
                for how, count in Counter(end_of(flight) for flight, _row in whole).most_common()
            },
            "lost": dict(Counter(flight.fault for flight, _row in whole if flight.fault)),
            "rows_without_a_verdict": _undecided(whole),
            "sessions_that_could_not_act": sum(len(flight.grounded) for flight, _row in whole),
            "sessions_resumed": len(_resumed(whole)),
        },
        "disclosures": disclosures(experiment, whole, ready, events),
    }


def _fill(who: str, what: str) -> str:
    return f"{FILL} by {who}: {what}"


def _left(answers: Mapping[str, Answer]) -> dict[str, list[str]]:
    """What is still to be filled in, by question, each with who and what."""
    found = {}
    for name, said in answers.items():
        marks = MARK.findall(said if isinstance(said, str) else "\n".join(said))
        if marks:
            found[name] = [f"{who}: {what}" for who, what in marks]
    return found


def _word(count: int) -> str:
    return IN_WORDS[count] if count < len(IN_WORDS) else str(count)


def _listed(names: Sequence[str]) -> str:
    """`a`, `a and b`, `a, b and c`."""
    return " and ".join(filter(None, [", ".join(names[:-1]), *names[-1:]]))


def _by_joints(frozen: Mapping[str, Any]) -> bool:
    """Whether the arm was commanded by its joints, RoboLab's own default, or by the hand's pose."""
    return bool(frozen["action_space"] == "joint")


def _cameras(ready: Mapping[str, Any]) -> list[str]:
    return [str(camera["name"]) for camera in ready.get("cameras") or []]


def _plans(frozen: Mapping[str, Any]) -> bool:
    """Whether a tool of this run has a path planner in it, which the form counts for a track of
    its own: `Two or more deciders, or any planner` makes an entry a system."""
    return PLANNER in frozen["verbs"]


def _track(frozen: Mapping[str, Any]) -> str:
    """An entry whose actions an LLM makes itself, with or without a harness around it."""
    said = f"General Purpose {MODEL.title()} (LM)"
    if not _plans(frozen):
        return said
    asks = _fill(
        SUBMITTER,
        f"what the organizers answered on `{PLANNER}`. It has a path planner in it, and by the "
        "form's own words any planner makes an entry a system",
    )
    return f"{said} [{asks}]"


def _resolution(ready: Mapping[str, Any]) -> str:
    """How large the pictures are that the LLM gets, as the engine said that it renders them."""
    sizes: dict[str, list[str]] = {}
    for camera in ready.get("cameras") or []:
        sizes.setdefault(f"{camera['width']}x{camera['height']}", []).append(str(camera["name"]))
    if not sizes:
        return _fill(OPERATOR, "how large the pictures are, since the engine named no camera")
    each = "; ".join(f"{_listed(names)}: {size}" for size, names in sizes.items())
    return (
        f"{each}, as they are rendered. Our code does not resize, crop or pad them. A close-up, "
        "which the LLM may ask for, is a part of one of them, made 2 to 8 times larger, and then "
        "no larger than the whole"
    )


# ── the LLM, and whoever hosts it ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Hosted:
    """What is told of the LLM and of whoever hosts it, in the words of the answers."""

    pilot: str
    """Who flies the arm, in the entry's one sentence."""
    used: str
    """Whether it is as its maker released it."""
    host: str
    reached: str
    """The form's `Model`: its name, its effort, and by which way it was reached."""
    size: str
    status: str
    """The form's `Open` or `Closed`."""
    weights: str
    """And the note on that."""
    computed: dict[str, Answer]
    """The answers on the GPU."""
    way: str
    """How the simulator's computer reached it."""
    precision: str
    thinking: str
    """What becomes of its earlier thinking."""
    checkpoint: str
    access: str
    link: str
    share: str
    opened: str
    """Which links somebody has to have opened."""
    rerun: str
    """What there is for the box on a run by the organizers."""
    varies: str


def hosted(frozen: Mapping[str, Any]) -> Hosted:
    """The LLM of a run with these settings: Claude, or one behind a Chat Completions API."""
    return _by_a_chat_api(frozen) if by_chat(frozen) else _by_anthropic(frozen)


def _by_an_api(provider: str) -> dict[str, Answer]:
    """The form's answers on the GPU of an LLM that somebody else hosts."""
    return {
        "hardware": f"API-hosted {MODEL}: no GPU of your own",
        "hardware_count": f"0: API {MODEL}s only",
        "hardware_precision": f"N/A: API {MODEL}s only",
        "hardware_api": provider,
        "vram": "N/A",
    }


VARIES = "The LLM is hosted, and its answers vary from run to run"


def _by_anthropic(frozen: Mapping[str, Any]) -> Hosted:
    reached = (
        "signed in with a Claude subscription"
        if frozen["session"]["billing"] == "subscription"
        else "by a key of the Claude API"
    )
    return Hosted(
        pilot="A Claude LLM, used as Anthropic released and hosts it and run in Claude Code",
        used="The LLM is used as released.",
        host="Anthropic",
        reached=f"Anthropic's {_claude(frozen['llm'])} at effort {frozen['effort']}, hosted by "
        f"Anthropic and reached through Claude Code, {reached}",
        size="Undisclosed",
        status=_fill(
            SUBMITTER,
            "Open or Closed. The form takes Open for a promise that the LLM will be open some day. "
            "The notes say that the harness is open and the LLM is Anthropic's",
        ),
        weights="The LLM is Anthropic's, and is not.",
        computed=_by_an_api("Anthropic"),
        way="over the internet",
        precision="",
        thinking="",
        checkpoint=f"{EMPTY}: the LLM is Anthropic's, and whoever runs this again signs in with "
        "an account of their own",
        access=f"{EMPTY}: there is no endpoint and no checkpoint",
        link="",
        share="Yes - Client/server code, or nothing",
        opened="both links of this form were opened",
        rerun="No checkpoint is given, so by its own last words this one does not apply, and the "
        f"form takes the eight only together. {VARIES}.",
        varies=f"{VARIES}.",
    )


def _by_a_chat_api(frozen: Mapping[str, Any]) -> Hosted:
    """What the settings say of it, what is known of it by its id, and marks for the rest."""
    llm, effort, session = str(frozen["llm"]), str(frozen["effort"]), frozen["session"]
    billing, api = str(session["billing"]), str(session["api"])
    known = KNOWN.get(llm)
    # whoever gives another address by --api has the LLM from somebody else
    service = SERVICES[billing] if api.rstrip("/") == APIS[billing] else None
    host = service.host if service else f"whoever answers at {api}"

    def ask(who: str, what: str) -> str:
        return f"[{_fill(who, what)}]"

    heat, top_p, longest = (
        flag(frozen, name) for name in ("--temperature", "--top-p", "--longest-answer")
    )
    set_here = [f"{what} {to}" for what, to in (("temperature", heat), ("top-p", top_p)) if to]
    drawn = (
        f"at {' and '.join(set_here)}" if set_here else "by chance, at the service's own settings"
    )
    at_most = (
        f", and none has more than {int(longest):,} tokens, its thinking among them"
        if longest.isdigit()
        else ""
    )
    reached = (
        f"at effort {effort}, hosted by {host} and reached by its Chat Completions API"
        + (f" ({service.name}, {api}) with a key, paid by the token" if service else " with a key")
        + ". The effort goes with every request as `reasoning_effort`. "
        + (service.effort if service else "What becomes of it there is not known here")
        + (f". {known.maker}'s card knows {known.effort} alone" if known else "")
        + f". Its answers are drawn {drawn}{at_most}."
    )
    its_word = known if known and service and known.service == billing else None
    computed: dict[str, Answer] = (
        _by_an_api(service.name)
        if service
        else {
            "hardware": _fill(
                OPERATOR,
                f"the GPU behind {api}, or that it is an API-hosted {MODEL}, by the form's list",
            ),
            "hardware_count": _fill(OPERATOR, f"how many there are, or 0: API {MODEL}s only"),
            "hardware_precision": _fill(OPERATOR, "at which precision the LLM runs on them"),
            "hardware_api": _fill(OPERATOR, f"who serves the LLM at {api}"),
            "vram": _fill(OPERATOR, "how much VRAM it takes there, or N/A"),
        }
    )
    precision = (
        f" {its_word.precision}"
        if its_word
        else f" {ask(OPERATOR, f'at which precision {host} serves {llm}')}"
        if service
        else ""
    )
    way = "over the internet" if service else f"at {api}"
    varies = f"{VARIES}: they are drawn {drawn}, and no seed goes with a request."
    thinks = (
        " Its thinking goes back to it with its answers, as far as the LLM's own chat template "
        "keeps it"
    )
    if known is None:
        return Hosted(
            pilot=f"The LLM {llm}, hosted by {host} and run in an agent loop of our own",
            used=f"The LLM is used as {host} hosts it.",
            host=host,
            reached=f"{llm} {reached} "
            + ask(SUBMITTER, "whose LLM it is, and whether it is used as its maker released it"),
            size=_fill(SUBMITTER, f"how many parameters {llm} has, or Undisclosed"),
            status=_fill(
                SUBMITTER,
                "Open or Closed. The harness is open. Whether the LLM's weights are is not known "
                "here, and the form takes Open for a promise that they will be",
            ),
            weights=ask(SUBMITTER, f"whether the weights of {llm} are open, and by which licence"),
            computed=computed,
            way=way,
            precision=precision,
            thinking=f"{thinks} {ask(SUBMITTER, 'what the template of this one keeps of it')}.",
            checkpoint=_fill(SUBMITTER, f"a link to the checkpoint of {llm}, or nothing"),
            access=_fill(SUBMITTER, "the box where that link needs a token, or nothing"),
            link="",
            share="Yes - Client/server code, or nothing",
            opened="every link of this form was opened",
            rerun=f"It applies where a checkpoint is linked under {MODEL.title()} Link. {varies} A "
            "person has to know: is one linked, and may the organizers expect similar results?",
            varies=varies,
        )
    name = f"{known.maker}'s {known.name}"
    # what answers to its name at an address of somebody else's may have been changed there
    released = ", used as released," if service else ","
    return Hosted(
        pilot=f"{name}{released} hosted by {host} and run in an agent loop of our own",
        used="The LLM is used as released." if service else f"The LLM is used as {host} hosts it.",
        host=host,
        reached=f"{name} ({llm}){released} {reached}"
        + (
            ""
            if service
            else f" {ask(SUBMITTER, f'whether it is used there as {known.maker} released it')}"
        ),
        size=known.size,
        status="Open",
        weights=f"The loop that calls the LLM is a part of it. The LLM's weights are open too: "
        f"{known.maker} gives them out under {known.licence}, at {known.checkpoint}.",
        computed=computed,
        way=way,
        precision=precision,
        thinking=f"{thinks}, and that keeps all of it."
        if not known.drops
        else f"{thinks}: that drops {known.drops}"
        + (
            ". Here that is the task's instruction, or what a session was told as it went on, and "
            "so all that it thought after that stays."
            if flag(frozen, "--pictures-in") == "answers"
            else ", which a message with pictures is."
        ),
        checkpoint=f"{known.checkpoint}\n\nThis is {known.maker}'s own checkpoint"
        + (f", and {its_word.serves}" if its_word else "")
        + f". {known.too_large}. "
        + (
            f"So whoever runs this again reaches the LLM at {service.name}, by the name {llm} and "
            "with a key of their own."
            if service
            else "So whoever runs this again needs a service that hosts it."
        ),
        access=f"{EMPTY}: the checkpoint is {known.maker}'s and open to anybody",
        link=f" {MODEL.title()}: {known.checkpoint}.",
        share=f"Yes - Client/server code and Yes - {MODEL.title()}, or nothing",
        opened="every link of this form was opened",
        rerun=f"The checkpoint that is linked is {known.maker}'s own, so this one applies. "
        f"{varies} A person has to know: may the organizers expect similar results?",
        varies=varies,
    )


def _open_source(frozen: Mapping[str, Any]) -> str:
    return (
        f"Open source. The harness is: Roboglot, Apache-2.0, at {REPOSITORY}. "
        f"{hosted(frozen).weights}"
    )


def _repeatable(frozen: Mapping[str, Any]) -> str:
    return f"Repeatability. {hosted(frozen).varies}"


def _submission() -> dict[str, Answer]:
    return {
        "institution": _fill(
            SUBMITTER,
            "one that can be shown to hold. The organizers verify each submitter's identity and "
            "organization, and reject an entry where they cannot",
        ),
        "institution_website": _fill(SUBMITTER, "or nothing, since it is optional"),
        "contact_names": _fill(SUBMITTER, "whom the organizers can write to"),
        "contact_email": _fill(SUBMITTER, "and where, with a comma between two addresses"),
        "leaderboard": "RoboLab-120",
    }


def _policy(
    frozen: Mapping[str, Any], ready: Mapping[str, Any], played: Sequence[int]
) -> dict[str, Answer]:
    names, llm = _cameras(ready), hosted(frozen)
    step_s = float(ready.get("step_s") or 0)
    looks: Answer = _fill(OPERATOR, "which cameras, since the engine named none")
    if names:
        looks = [
            *(CAMERAS.get(name, f"Other: {name} (RGB)") for name in names),
            "Depth from any camera (name it)",
            f"Other: depth of {_listed(names)}",
        ]
    eyes = "an RGB-D camera" if len(names) == 1 else f"{_word(len(names))} RGB-D cameras"
    moved = "end-effector moves and the gripper"
    if _movements(frozen):
        moved = "end-effector moves, the gripper and a library of small movements in code"
    return {
        "name": _fill(
            SUBMITTER,
            "better the harness's name than the LLM's, since the form credits an entry that is "
            "nothing but a released LLM to the LLM's developer",
        ),
        "version": f"{EMPTY}: only a new version of an entry that is on the board has one",
        "description": f"{llm.pilot}, flies the arm itself by tool calls, one move or a chain of "
        f"them in each: it looks through {eyes if names else 'RGB-D cameras'}, turns pixels it "
        f"picks into 3D points, and commands {moved}, with no learned robot policy.",
        "policy_type": _track(frozen),
        "robot": "DROID, as RoboLab ships it and with no modification: a Franka Panda arm with a "
        "Robotiq 2F-85 gripper",
        "obs": ["RGB Image", "Depth Image", "Proprioception"],
        "cameras": looks,
        "obs_resolution": _resolution(ready),
        "action_target": "Joint positions" if _by_joints(frozen) else "End-effector pose",
        "action_reference": "Absolute",
        "action_horizon": (
            f"Varies with what the LLM asks for: a median of {percentile(played, 0.5):g} "
            f"actions an answer, from {min(played)} to {max(played)}"
            if played
            else _fill(OPERATOR, "it is counted in the far end's logs, and they are not there")
        ),
        "control_rate": (
            f"{1 / step_s:g} Hz" if step_s else _fill(OPERATOR, "the engine did not say it")
        ),
        "execution": "Blocking",
        "open_source": llm.status,
        "contribution": [
            "Inference or harness method (e.g. a new planning, memory, or coordination method)"
        ],
        "whats_new": _whats_new(frozen),
    }


def _arrivals() -> tuple[str, str, str]:
    """What counts as arrived where the arm stops, at a waypoint it only passes, and where a weight
    in the hand bends an arm whose drives nobody told of it."""
    from roboglot_robolab import verbs

    return (
        f"{1000 * verbs.ARRIVED_M:g} mm and {math.degrees(verbs.ARRIVED_RAD):.0f} degrees",
        f"{100 * verbs.PASSED_M:g} cm and {math.degrees(verbs.PASSED_RAD):.0f} degrees",
        f"{100 * verbs.SAG_M:g} cm",
    )


def _most_held_up() -> str:
    from roboglot_robolab.farend import kinematics

    return f"{kinematics.LOAD_MAX_N / 10:.0f} kg"


def _slides() -> str:
    """The one number in an answer that nobody measured in the episode."""
    from roboglot_robolab import verbs

    (low, first), (high, more) = verbs.SLIDES
    return (
        "how fast a thing of that weight slides out of this hand while it moves, or may in a hand "
        "that leans over one finger. That rate is reckoned and not measured: we fitted it to "
        f"episodes another entry has published, {1000 * first:g} mm a second for each newton over "
        f"{low:g} and {1000 * more:g} more for each over {high:g}."
    )


WAYS = (
    "Two ways of a plain move are not a straight line, and both are our code's. Where the cameras' "
    "depth has shown something in the line of an empty hand, that goes over it by one fixed way. "
    "And to the pose the arm started at, where no straight line leads there, every joint turns "
    "back to where it began."
)
"""`verbs.py` has the first so that the hand shifts nothing on its way (`_freely`), and the second
so that no arm is stuck where only refusals are left (`_by_joints`)."""

STILL = (
    "Some things still fall into their place when an episode begins. So our server first has the "
    "arm hold still for half a second, by a rule of ours. That counts against the episode's time, "
    "and the LLM's first picture comes after it."
)
"""What our code has the arm do before the LLM has said anything. `_boxes` and `_its_tools` name it,
too, and `timing.notes`."""
NEVER = (
    "None picks an object, a grasp or a place by itself. A number that it was given it changes "
    "only where that one does not go and the nearest does, as is told of each that does so, and "
    "its answer says it. One that fails ends there and says why, and our code does not start it "
    "again. One that has closed on nothing opens the hand and draws it back first. A movement may "
    "go slower than the speed it was given, as where it lifts what was just gripped."
)
"""What holds of each of them. How slowly it lifts that is `OFF_M_S` in `movements/body.py`."""
PLANNER = "travel"
"""The one movement with a path planner in it (`Search` in `movements/travel.py`)."""
AGAIN = "may close the hand several times in one call, by our rule"
"""What `_settled` says of a movement that goes on by gripping anew."""
UNLESS = "unless the LLM has said in the call"
"""And of one that a rule keeps from what it was asked for, until the call says to do it even so."""


def _settled() -> dict[str, str]:
    """What a movement settles by a rule in code although nobody asked for it in the call, by the
    movement's name. A strict reader of the form has to find it there. So what its card does not
    tell the LLM, or not in so many words, has its sentence here."""
    from roboglot_robolab.movements import (
        anew,
        bring,
        carry,
        edges,
        grips,
        hop,
        into,
        level,
        named,
        pull,
        push,
        relief,
        room,
        set_down,
        stand_up,
        swing,
        take,
        tip_over,
        wipe,
    )

    return {
        "measure": f"It names up to {_word(named.TOLD)} ways to grip what is under the LLM's "
        "pixel, each by a number and the best first, by nothing but its shape and the room for the "
        "hand and the arm. How good each is follows from a formula that we fitted to closings of "
        "our practice flights. Near where the hand has just brought nothing up it counts a grip "
        "for less, up to "
        f"{100 * grips.AFTER_M[1]:g} cm off, and so it does, as it names the next, near those that "
        "it has named. What the arm has felt to weigh "
        f"{grips.HEAVY_KG:g} kg or more it rates by that weight from then on, and for a hand that "
        f"leans by {grips.LEAN_DEG:g} degrees where one would as it lifts that. "
        "The LLM takes one or none. Of something flat whose largest face is "
        f"{edges.LEANS_DEG[0]:g} to {edges.LEANS_DEG[1]:g} degrees off level it looks for grips "
        "over its edges too, with the hand along that face, and leaves out those from above whose "
        "fingers would close aslant on it. Where it is in what it leans on, such a grip counts as "
        "bearing no more of its weight than pulls down along its slope. Narrow pieces side by side "
        f"in one plane, with grooves of up to {1000 * relief.GROOVE_M:g} mm between them, it takes "
        f"for one thing where there are at least {_word(relief.MANY)}, or {_word(relief.FEW)} if "
        "the bottom of the grooves shows. Of what is closed and too wide for the "
        "hand as it lies it names instead the call that brings it up on its side, if one goes by "
        "the looks. Of what lies on its side and would stand on an end it names the call that "
        "stands it up too: one for each end that may come up, or the one for its open end. The LLM "
        "sends one of them or none.",
        "room": f"It names up to {_word(room.TOLD)} places on the surface at the LLM's pixel, or "
        "on the floor inside what that shows, each by a number, and more only where the LLM asks "
        f"for them, up to {_word(room.MANY)}. It looks for the thing that the "
        "hand holds or that was measured last, unless the LLM names a grip or a size, and names "
        "those places first where the hand has room by a grip that was named for the thing. Where "
        f"one within {100 * room.ASIDE_M:g} cm of a place has more room all round, up to "
        f"{100 * room.AIRY_M[0]:g} cm, it names that one. If the hand holds the thing already, it "
        f"works out for up to {_word(room.SETS_OUT)} of them whether the hand gets over the place "
        "with it from where it is, names one first for which it does, and says of the others what "
        "keeps the hand from there. Where it gets to none of them it names the calls that bring "
        "the thing there by way of the start pose, if that goes. It says how large that surface or "
        "that inside is, and where its middle lies. Of "
        "each it says, by what all looks so far have shown, whether something hangs over "
        "it, and if so how a hand gets in under that: turned otherwise, or leaning by the least of "
        "a small fixed set of leans that goes, and to which side it is open. Where that hangs too "
        "low for the arm behind a hand from above, those grips alone count that bring the thing in "
        "level from that side. If none that was named does, it asks of up to "
        f"{_word(room.DENSE)} places there, {100 * room.BESIDE_M:g} cm apart, whether an open hand "
        f"gets in to them level. For up to {_word(room.ANEW)} of those to which it does, those "
        "near the pixel first, it works out a grip by itself, until one is found that is fair or "
        "better. It is the best by the same formula of those of a hand that leans, and of those "
        "that hold as well that for which the hand turns less from the thing to that side. One "
        f"that leaves {100 * level.FOLDS_M:g} cm round the arm and {100 * level.ROOM_M:g} cm round "
        "the hand and the thing on the way in, with the arm as it is folded by then, goes before "
        f"all others. After {_word(room.TAKEN)} such grips it looks no further. "
        "Something longer than a floor with walls is deep it has stick out at "
        f"the open side, by up to {100 * room.STICKS:g} % of its length. The answer names the "
        "calls that take the thing, carry it to the first place and set it down, which the LLM may "
        "send or not. If the grip is over an edge of something that leans in something, the call "
        "that draws it out of that comes after the first of them, and the place is as long as the "
        "thing is once it lies. Where the hand holds the thing by a grip that does not get in, "
        "they first put it back where it was taken. Where no picture shows what is over the first "
        "place, as high as the arm goes up behind the hand, and the hand is empty, it names none "
        "at first but the calls that look there and ask again. Where the hand holds something, or "
        "that look has been named before, it names the look beside the place. And where no picture "
        "shows whether what the pixel is on is open and has a floor inside, it names one look at "
        "that instead.",
        "look_at": "It has the picture the right way up or turned by half, whichever turns the "
        "hand less, or the other where the arm has no way to that or something stands there, and "
        "says which. It gets there as a plain move does, so an empty hand goes over what the "
        "cameras' depth has shown in its line, by the same fixed way. Where that is not free "
        f"either nothing moves, {UNLESS} to go there even so. Then, and where the arm has no way, "
        "the answer names the nearest other yaw, pitch or distance that goes, if one is found, or "
        "the way by the pose the arm started at. The LLM may send that or not.",
        PLANNER: "It has a path planner in it: the LLM names the pose, and a search over what the "
        "cameras' depth has shown lays the way there for the empty hand and the arm. If it finds "
        "none, nothing moves.",
        "take": "Where the LLM names the number of a grip, the open hand goes there first: to "
        f"{100 * bring.BACKS_M[0]:g} cm before it, or to {100 * bring.BACKS_M[1]:g}, with either "
        "of its fingers on either side, straight or by the fixed way of a plain move over what the "
        "cameras' depth has shown, or by the pose the arm started at. Of these it takes the first "
        "that goes, worked out before anything moves, and first the way round that the grip has, "
        "where that was named for a place under something. If none does, or what the grip was on "
        "is no longer there, nothing moves, and the answer says why. If none does, it names "
        "another grip on the same thing to which the hand gets, which the LLM may send or not: one "
        "that was named before, or else the best by the same formula of those of a hand that "
        "leans, which it works out for that by itself. A hand that is shut on nothing it opens "
        "first. Where the arm gets to the grip only so, it turns the hand half round, "
        "which is the same grip with the two fingers changed over. Where the cameras' depth shows "
        f"that a finger would stand in something there, nothing moves, by our rule, {UNLESS} to go "
        "there even so. "
        "It weighs what it has gripped as it begins to lift. What weighs "
        f"{grips.HEAVY_KG:g} kg or more it lets down again at once where it stood, by our rule, "
        f"{UNLESS} how far the hand is to lean. Where by the cameras' depth such a grip bears "
        "that, by how much of the pads touches it and how far off it balances, it lifts it from "
        "there with the hand leaning by "
        f"{grips.LEAN_DEG:g} degrees, so that one finger is partly under it. Else it stays closed "
        "on it as it stands, and the LLM is told the weight and decides what comes next. The hand "
        "leans to the side where there is room, before it lifts or on the way up, and lifts as far "
        "as that needs if the LLM names no height. "
        f"It lifts by {100 * take.NOD_M:g} cm more than it "
        "is to and goes down again by that, to feel whether the thing hangs free. Where something "
        "light does not, or what it lifts leaning, it goes straight on up, for an end of it may "
        "still stand: as high as that "
        "end is away from the hand by the cameras' depth, and then, if it still does not, to "
        f"{take.MOST_CM:g} cm over where the hand closed, or as high as the arm gets or as nothing "
        "hangs over it. Where something hangs over the hand by that depth, or over the arm behind "
        "it, it lifts no higher than "
        f"up to that, and not at all where that is under {100 * take.LOW_M:g} cm, and the answer "
        "names the carry that brings the hand level out from under it, which the LLM may send or "
        f"not. Where something stops the open hand {100 * take.EARLY_M:g} cm or more "
        "before the point, it draws back by "
        f"up to {100 * take.BACK_M:g} cm and ends without closing. A lean it leaves out where the "
        f"hand leans by {take.LEANT_DEG:g} degrees or more already, and a lift outside "
        f"{take.LIFT_CM:g} to {take.MOST_CM:g} cm it takes for the nearest of the two, and says "
        "so. It weighs on that way up, and what it took for light it sets back at once if that "
        "turns out heavy later on. If nothing hangs in the hand then, it opens, draws back along "
        f"the fingers by up to {100 * anew.BACK_TO_M:g} cm and ends. For its answer the code then "
        "takes a picture by itself, which the LLM is not shown and which takes none of the "
        "episode's time, looks for the thing in it, and names the call that measures it there. "
        "After a lift it does so to say how the thing hangs. What it has over its edge, and whose "
        "low end still is in what it leans on, it lifts no further than it was to, and the answer "
        "names the call that draws it out. Where something is too heavy, or an end of it still "
        "stands, the answer may name a call that can come next.",
        "carry": "Where the LLM names the number of a place, the code reckons where the hand has "
        "to be for what it holds to hang over the middle of that place, turned as it goes there, "
        "and how high it goes over what the cameras' depth has shown, in the last look too where "
        "the arm has met something since, and in the looks before that as well where the arm gets "
        "over that. Of the ways round that the "
        "thing goes there it takes the first for which the arm has a way, also from there straight "
        "down and back out, that of the least turn first. Where the arm does not get over the "
        "place as high as the thing has to go on the way, it comes down aslant to there, by that "
        "depth, from the last point of a fixed few on its way across from which that goes. If "
        "there is none, nothing moves, the answer may name another of the places that were "
        "numbered with that one, to which there is a way, and "
        "where something hangs over the hand the answer names the level way out from under that, "
        "which the LLM may send or not. Where the arm has no way from where it stands but would "
        "have one from the start pose, the answer names the calls that go by there, which the "
        "LLM may send or not. Over a place that something hangs low over, or where the "
        "arm behind the hand would meet something up there by that depth, it does not "
        "come from above. It goes to in front of that, as far out as nothing hangs over the hand "
        "any more, down there, and then level in, by one fixed way: along the hand's own level "
        "line. In the same way it comes level out first where something hangs over the hand, or "
        "over the arm behind it, as it "
        "sets out and is in its way. To a height under the hand's it goes across at the height it "
        "has and then down, until it is there or touches something. "
        "It leans the hand, where the LLM asks for that, over the finger with which the "
        f"arm has a way. Under {grips.HEAVY_KG:g} kg or more it leans one that does not lean by "
        f"{grips.LEAN_DEG:g} degrees, by our rule, {UNLESS} how far to lean, which may be not at "
        "all. Where the grip would not bear that by the cameras' depth it does not set out, and "
        "the answer names the short hops that lead there, which the LLM may call or not. Nor does "
        "it set out where the cameras' depth has shown something on its way, "
        f"{UNLESS} to go there even so, and the answer says from which height on it would go over "
        "that, if the arm gets so high. It takes something so heavy to have slid down in the hand "
        "by then, at the rate that we reckoned. Where something stops it on the way, the answer "
        "says what the cameras' depth has shown there, and may name one call that can come next, "
        "which the LLM may send or not: the look at what no picture has shown, or a way higher "
        "over what one has. Where the LLM names no speed, it goes "
        f"{carry.LIGHT_M_S:g} m/s with what it knows to be lighter than that and "
        f"{carry.SPEED_M_S:g} m/s with all else. A speed over {carry.MOST_M_S:g} m/s it takes for "
        "that. At its end the code takes a picture by itself, which the LLM is not shown and which "
        "takes none of the episode's time, to say how the thing hangs. Where that is otherwise "
        "than it was measured, the next way is reckoned by it, as it is by the one that is taken "
        "once a thing was lifted.",
        "set_down": "Where the LLM names the number of a place, it goes down to the height at "
        "which the thing stood when it was measured, over that place, and lets go of it there "
        "although nothing was felt. Where the answer had said before that the thing has no room "
        "there, it lets go wherever something stops it. If the hand is not over that place, "
        "nothing moves. Where the LLM names neither a place nor a height, the code reckons from "
        "the looks so far, or from a place that was numbered there, at which height the thing "
        f"stands on what is under its middle. It goes quickly until {100 * set_down.NEAR_M:g} cm "
        "over that height or the one that was named, whichever is higher, and slowly from there. "
        "What something stops over "
        f"{100 * set_down.HIGH_M:g} cm above that height, or above the one that the LLM named, it "
        f"does not let go, by our rule, {UNLESS} that height, and the answer may name the call "
        "that goes on from there. A "
        "hand that is shut on nothing it opens over the place all the same. Where the arm does not "
        "get as far back as was asked it draws back by half of that, by 3 cm or not at all. "
        "Where by the cameras' depth something hangs low over the hand, or the arm behind it has "
        "no room to go back that far, it draws back along its "
        f"fingers by {100 * into.BACK_STEPS * into.STEP_M:g} cm, or as long as it comes nearer to "
        "nothing there, and then level out from under that. "
        "It turns a hand that leans level once the first of what it holds stands, before it opens. "
        "Where something stops that "
        "turn it ends there, the hand still closed, and the answer may name the two calls that can "
        "go on from there. Before it goes down the code takes a picture by itself, which the "
        "LLM is not shown, to say in its answer whether the thing hung askew.",
        "lay_down": "To which side the thing leans it tells by the push on the hand, and goes "
        "round its end that way. It does not set out, by our rule, where the cameras' depth shows "
        f"that what it comes to lie on is not level, {UNLESS} to go there even so. Where it ends "
        "too high to let go, the answer names the call that lets go there even so, which the LLM "
        "may send or not.",
        "stand_up": "By a number it goes to the grip that has it, closes there and goes round the "
        "foot that was found with that grip as the thing was measured. Without one it works out "
        "by how much what the hand holds is off upright, from how it was measured and from a "
        "picture that it takes by itself and that the LLM is not shown. What was measured with an "
        "open end gets that on top, what stood is turned back to how it stood, and of something "
        "closed that lay the end that hangs lower is the foot, or the one farther from the hand, "
        "unless the LLM names it. Either way it takes a picture before it lets go, which the LLM "
        "is not shown either: that tells what still leans by more than "
        f"{stand_up.LEANS_DEG:g} degrees. That it does not let go, and the answer names the call "
        "that turns it by the rest, which the LLM may send or not. Where something ends its "
        "way no farther than that from its end it lets the thing stand there. It turns the hand "
        "aside on its way, by as little as it needs, where the wrist has no way without that. "
        "Where the foot presses on the ground meanwhile it gives way upwards, by up to "
        f"{100 * stand_up.GIVES_M:g} cm.",
        "hop": "It makes one hop a call. Where the way is longer than the LLM allows for one, or "
        f"than {hop.EACH_CM:g} cm where it says nothing of that, nothing moves, and the answer "
        "names the shorter hops that lead there, which the LLM may call or not. A hand that leans "
        "it turns level first, and then it lowers what hangs there until that stands, by up to "
        f"{100 * hop.STANDS_M:g} cm, {UNLESS} to let go up there. Where the cameras' depth shows "
        "something in the way, which it can tell once it has closed, it goes nowhere, and a hand "
        f"that was open before opens again, {UNLESS} to go there even so. A hop that ends with "
        "another gap between the fingers than it began with, or "
        f"{100 * hop.FLUSH_M:g} cm or more over its height, counts as failed, so that a chain of "
        "calls ends there. If the hand has closed on nothing it opens and draws back, and the code "
        "looks for the thing in a picture that it takes by itself.",
        "swing": "To press as hard as the LLM has said the hand leaves its circle, by up to "
        f"{100 * swing.SLACK_M:g} cm towards the line and {100 * swing.WIDER_M:g} cm away from it.",
        "tip_over": "How hard it pushes, how fast and how far round it goes is the code's to find. "
        "It pushes level, harder and harder, until the thing gives way, goes round the edge that "
        "the LLM named, or has slid on to, with a share of that, and ends a little past where the "
        "thing falls by itself by the cameras' depth. Where the arm cannot feel that push to the "
        "side it goes by what it was sent to push with. "
        "Where the LLM names the way that the thing goes over, the code takes a picture by itself "
        "if something was touched since the last look, which the LLM is not shown. Then the shut "
        "hand comes down behind it first, by one fixed way up, across and down over what that "
        "depth has shown. Where the arm would have little hold to the side then, it folds its "
        "elbow out to one side on that way, as far as that depth shows room for it, and the hand "
        "goes where it goes without that. It gives up where it has come no farther round for "
        f"{_word(tip_over.STALLS_STEPS)} control steps. "
        "At the end it feels from above whether what lay flat stands on its side, and goes "
        f"up by {100 * tip_over.UP_M:g} cm. It does not move, by our rule, where that depth shows "
        "no room for the thing to fall, no such edge or a thing too flat to come up, "
        f"{UNLESS} to tip it even so, and the answer names the call that goes by what they show, "
        "the other way round too, which the LLM may send or not. Where no look shows a thing "
        "before that edge it names the call that looks there, or that measures it.",
        "push": "It does not set out, by our rule, where the cameras' depth shows that the thing "
        "would come over the end of the ground by half, that the fingertips would pass over it or "
        f"that nothing stands on the way, {UNLESS} to go there even so, and the answer may name "
        "the call that goes. On its way the hand gives way up and down, by up to "
        f"{100 * push.YIELDS_M:g} cm, to what it feels there, and it ends where nothing pushes "
        "back any more.",
        "wipe": "How deep it goes it tells by the push on the hand. Where it loses the touch it "
        "goes on at the last depth, and ends after "
        f"{_word(wipe.GONE_STEPS)} control steps without one.",
        "pull": "The way is the code's to find: it goes on the way that the thing went in its last "
        f"{100 * pull.BACK_M:g} cm, and gives way to what the hand feels beside that. Where the "
        "LLM names only how far, it goes along the length of the thing in the hand by the cameras' "
        "depth, the nearer end first, and never down. Where the hand has something flat over its "
        "edge, by a grip that was named, and the low end of that still is in what it leans on by "
        "the looks so far, it goes another way: up along its slope and turning with it, so that it "
        "goes on leaning on the same point, until it is "
        f"{edges.STEEP_DEG[0]:g} degrees off level, or {edges.STEEP_DEG[1]:g} or "
        f"{edges.STEEP_DEG[2]:g} where the arm gets no further, and then straight up until its low "
        f"end is {100 * edges.OVER_M:g} cm over that. For its answer the code then takes a picture "
        "by itself, which the LLM is not shown and which takes none of the episode's time, to say "
        "how the thing hangs. As it hangs then it is carried and set down, and the answer names "
        "the call that carries it to its place, if it has one.",
        "twist": "It may close the hand several times in one call, by our rule: where the wrist "
        "runs out before the turn is done that the LLM asked for, it lets go, draws back, turns "
        "back and closes again. Where the thing stops turning it ends.",
    }


def _nearest(frozen: Mapping[str, Any]) -> str:
    """What a strict reader of "No scripted actions" would stop at first, by the contract."""
    from roboglot_robolab.movements import anew, grips, take

    ours, settled = _movements(frozen), _settled()
    again = [f"`{name}`" for name in ours if AGAIN in settled.get(name, "")]
    told = [
        f"By the letter {_listed(again)} {'come' if len(again) > 1 else 'comes'} nearest to a "
        "motion that a rule sets off again."
        if again
        else "No movement that the contract allows closes the hand a second time by itself, and "
        "our code begins none anew that has failed."
    ]
    near = {
        "take": f"`take`, which lets down again what weighs {grips.HEAVY_KG:g} kg or more as it "
        "begins to lift that, and lifts it from there with the hand leaning or leaves it there, "
        "unless the LLM has said how far the hand is to lean, draws back by up to "
        f"{100 * take.BACK_M:g} cm where "
        "something has stopped it early, and opens and draws back by up to "
        f"{100 * anew.BACK_TO_M:g} cm where nothing hangs in it",
        "hop": "`hop`, which opens the hand again where it sees something in its way once it has "
        "closed",
    }
    if goes := [said for name, said in near.items() if name in ours]:
        lead = "Near to one of these comes" if again else "What comes nearest to one of these is"
        told.append(f"{lead} {', and '.join(goes)}.")
    keeps = [name for name in ("move_tool", "move_tool_path") if name in frozen["verbs"]]
    keeps += [name for name in ours if UNLESS in settled.get(name, "")]
    if held := [f"`{name}`" for name in keeps]:
        told.append(
            f"And where it is likely to go wrong a rule of ours keeps {_listed(held)} from what "
            "was asked for, until the LLM says in the call to do it even so."
        )
    return " ".join(told)


def _movements(frozen: Mapping[str, Any]) -> dict[str, str]:
    """The movements that the contract allows, each with its card. So the form has of each what the
    LLM is told of it, word for word, and one that is added is told by its own card."""
    from roboglot_robolab.movements import MOVEMENTS

    return {one.name: one.card for one in MOVEMENTS if one.name in frozen["verbs"]}


def _that_look(frozen: Mapping[str, Any]) -> list[str]:
    """Those among them that only look."""
    from roboglot_robolab import verbs

    ours = verbs.robolab_verbs()
    return [name for name in _movements(frozen) if ours[name].read_only]


def _library(frozen: Mapping[str, Any]) -> str:
    """The movements: what holds of all, and then one a line, by its card and by what it settles
    beyond that."""
    from roboglot_robolab.movements.body import NUMB_M

    ones = _movements(frozen)
    if not ones:
        return ""
    looks, settled = _that_look(frozen), _settled()
    told = "\n".join(
        f"- `{name}`{' (moves nothing)' if name in looks else ''}: {card}"
        + (f" SETTLED BY OUR CODE: {settled[name]}" if name in settled else "")
        for name, card in ones.items()
    )
    feels, numb = (
        (
            "what the arm feels, which is reckoned from how far its joints give way",
            " Where the arm has little hold to the side a movement feels no push from there, and "
            f"its answer says so if that was {100 * NUMB_M:g} cm of its way or more.",
        )
        if _by_joints(frozen)
        else ("how far the arm stays behind its way", "")
    )
    still = f" Nothing moves in {_listed([f'`{name}`' for name in looks])}: there the code only"
    return (
        f"Movements: a library of {_word(len(ones))} small general skills in code. No LLM is "
        "called while one runs. The LLM chains them with the plain moves, and there is no program "
        "for a job. Each is run by one call, with the numbers that the LLM gave it, or the default "
        "that the LLM was told where it gave none. One that moves the arm has a loop of its own, "
        f"mostly at the control rate, and what ends it is its own rule, mostly by {feels}. By that "
        "it may also press on, give way beside its line, or follow the way that what it holds can "
        f"go.{numb} Then it says what came of it. {NEVER} Each way is checked as a plain move's "
        "line is before the arm goes it, or step by step where it is only found as the arm goes."
        f"{f'{still} looks.' if looks else ''}\n\n"
        "Each of them, in the words that the LLM has of it. Behind SETTLED BY OUR CODE stands what "
        "it settles by a rule of ours that the LLM did not ask for in the call. Such a rule is the "
        "same for every task and every object. A name that ends in _cm or _n is a number of the "
        f"call, in centimetres or newtons.\n{told}\n\n"
    )


def _came_from(frozen: Mapping[str, Any]) -> list[str]:
    """Where the movements come from, for a reader who asks whether one was made for a task."""
    if not _movements(frozen):
        return []
    return [
        "Where the movements come from. What goes wrong with an arm and a hand like these was "
        "counted over the episodes that another entry has published, all of them together. They "
        f"are of the same {TASKS} tasks. The movements were then built and tried in the practice "
        "engine of our own, on MuJoCo, at the practice tasks and at tables of our own. None was "
        "made for a task, an object or a scene, and none names one. The log in "
        f"{PROTOCOL} has what each change rests on."
    ]


def _whats_new(frozen: Mapping[str, Any]) -> str:
    """What this entry adds to the LLM, and with that everything that stands between the LLM's
    words and the arm: the form has a paragraph here, and a single line where it asks what produces
    the actions (`_by_what`)."""
    from roboglot_robolab import verbs

    waypoints = _word(verbs.MAX_WAYPOINTS)
    count = _word(len(frozen["verbs"]))
    llm = hosted(frozen)
    return (
        f"{llm.used} What is new is the harness: Roboglot, an open-source MCP "
        "server that gives an LLM a robot's verbs and stands between the two, with an allow-list, "
        "budgets and a verdict the LLM must give before the first motion. For this entry it has "
        f"{count} verbs on RoboLab's arm, and none of them picks an object, a grasp or a "
        "place by itself.\n\n"
        f"What runs in an episode: the LLM, which {llm.host} hosts; {loop_of(frozen).does}; "
        "Roboglot's server, with these verbs and all that is told of them here; "
        "our client in RoboLab's process, which gives RoboLab's own loop one command a control "
        "step, the next of those that the server sent, and once the session has ended the last of "
        "them, up to RoboLab's own limit; RoboLab; and our runner, which starts them and commands "
        f"the arm nothing. {STILL}\n\n"
        "Looking: pixels the LLM picks become 3D points by that camera's own depth. A pixel on an "
        "edge is reported as one, with the last pixel of the nearer side and the point that lies "
        "there. A pixel can be picked in a close-up as well as in the whole picture.\n\n"
        f"Moving: {_moving(frozen)}\n\n"
        f"Reach: {_reach(frozen)}\n\n"
        f"{_library(frozen)}"
        f"Chaining: up to {_word(CHAIN_MAX)} of these verbs go into one call, in the LLM's order "
        "and with numbers that it chose before the first was played, each through every check that "
        "it meets alone. The chain ends at the first that is refused or not done, and no move "
        "after that one is tried, so that nothing is played which was planned for an arm that is "
        "elsewhere. Where the last of them is `observe`, that look is taken wherever the chain "
        "ended. The answer says what became of each. Our code sends none again that was refused or "
        "not done, and the next one starts from where the arm measurably stands.\n\n"
        "Several of these ideas were in silos-0 before (Apache-2.0, "
        "github.com/tabtabtabai/silos-0): asking for points by their pixels, up to "
        f"{_word(verbs.MAX_POINTS)} at a time, a path of up to {waypoints} waypoints with the "
        "gripper changed on arrival, and an arrival within 5 mm. We started from those numbers and "
        "use none of its code."
    )


def _pilot(
    frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]], ready: Mapping[str, Any]
) -> dict[str, Answer]:
    looks = [f"`{name}`" for name in _that_look(frozen)]
    llm, loop = hosted(frozen), loop_of(frozen)
    return {
        "lm_model": llm.reached,
        "lm_size": llm.size,
        "lm_harness": "Agentic",
        "lm_harness_name": f"{loop.harness} Its only tools are {_word(len(OFFERED))} of the "
        f"{_word(len(ROBOT_TOOLS))} of Roboglot {frozen['roboglot']['version']}, over MCP."
        f"{loop.plays}{_sent_on(frozen)}",
        "lm_action_gen": "Skills" if _movements(frozen) else "Direct output",
        "lm_action_gen_name": _by_what(frozen),
        "lm_context": _context(frozen, whole, ready),
        "lm_tools": [
            "Image tools (crop, zoom)",
            "Motion planner or IK",
            "Other: depth of the pixels the LLM picks, as 3D points"
            + (
                f", and sizes, grips and places worked out from it, by {_listed(looks)}"
                if looks
                else ""
            )
            + (
                f". Of motion planner or IK it has both: inverse kinematics, and in `{PLANNER}` a "
                "path planner"
                if _plans(frozen)
                else ". Of motion planner or IK it has inverse kinematics alone, and no planner"
            ),
        ],
    }


def _when_it_stops(frozen: Mapping[str, Any]) -> str:
    """What becomes of a session whose LLM ends its turn before the episode is over."""
    stops = "Where it ends its turn before that,"
    if _sent_on(frozen):
        return f"{stops} it is told that the episode still runs, as Harness name tells."
    return f"{stops} its session is over, and nobody tells it that the episode still runs."


def _sent_on(frozen: Mapping[str, Any]) -> str:
    """The one thing the runner itself says to a session that has not broken off, word for word, and
    nothing where the experiment has it say none."""
    words = frozen["session"].get("send_on")
    if not words:
        return ""
    return (
        " A session whose LLM ends its turn while the episode still runs is told one fixed "
        f'message and goes on. It is the same for every task and every episode: "{words}" The '
        "simulated seconds left are the only thing in it that changes. It is sent at most "
        f"{_word(SENT_IN_A_ROW)} times in a row without a move or a wait in between, and then the "
        "session ends."
    )


def _claude(llm: str) -> str:
    """`Claude Opus 5.6 (claude-opus-5-6)`: the name as its maker writes it, and the id."""
    found = re.fullmatch(r"claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?:-\d{8})?", llm)
    if found is None:
        return llm
    family, major, minor = found.groups()
    return f"Claude {family.title()} {major}{f'.{minor}' if minor else ''} ({llm})"


def _path_ends() -> str:
    """When a path of several moves ends before its last, in the words that its tool has for the
    LLM."""
    from roboglot_robolab import verbs

    said = re.search(r"\bIt ends at [^.]+\.", verbs.MOVE_TOOL_PATH)
    return f' Of a path of several moves its tool says: "{said.group()}"' if said else ""


def _by_what(frozen: Mapping[str, Any]) -> str:
    """What produces the actions, in the single line that the form has for it. How they come about
    is under What's new, in full."""
    ones, looks = _movements(frozen), _that_look(frozen)
    library = settles = ""
    if ones:
        library = f", and by our library of {_word(len(ones))} small general movements in code"
        library += f", {_word(len(looks))} of which only look" if looks else ""
        settles = ", and what each movement settles by a rule of ours,"
    solver = (
        "Our own inverse kinematics turns every way into joint positions."
        if _by_joints(frozen)
        else "RoboLab's stock differential inverse kinematics follows every way."
    )
    planner = (
        f"One movement, `{PLANNER}`, has a path planner in it."
        if _plans(frozen)
        else "There is no path planner in any of its tools."
    )
    return (
        f"The LLM itself, by plain moves of the gripper's tool point{library}. {solver} {planner} "
        f"How an action comes about{settles} stands under What's new."
    )


def _beside_the_line() -> str:
    """What the joints are commanded beside the line that the LLM asked for, in `joint`, and by what
    each is reckoned. Whatever `transport.py` sends the arm against a fault of its own is here."""
    from roboglot_robolab import sideways, wrist
    from roboglot_robolab.farend import kinematics

    rules = (
        "The drives trail. So each joint is commanded ahead of the line by what RoboLab's own "
        "drives, with their damping, make it trail: by its speed there times "
        f"{kinematics.LEAD_S:.2g} s, and never past its limits. That is reckoned, and nothing that "
        "is measured goes into it.",
        "The drives are springs, which give way to a weight in the hand. So each joint is "
        f"commanded above the line by as much as that, up to {_most_held_up()}, as the controller "
        "of a real arm is told its load. That weight is found by how far below its target the arm "
        "measurably comes to rest.",
        "With something thin between its fingers RoboLab's hand turns the wrist by itself. So "
        "joints 5 to 7 are commanded against that turn, by what they measurably read, up to "
        f"{wrist.MOST_NM:g} N m.",
        "Where joint 2 is near 0 RoboLab's arm has next to no hold to the side, as its makers say "
        f"in issue 60 of their repository. So within {sideways.NEAR_RAD:g} rad of 0 joints 1 and 3 "
        "are commanded farther ahead, or farther back to stop the arm, by "
        f"{sideways.MOST_RAD:g} rad at the most together, for it to turn as one with hold would. "
        "That is calibrated beforehand to RoboLab's robot, from that issue and from episodes that "
        "others have published. How far is reckoned at every step from what the joints measurably "
        "did in the one before, and it ends once the arm has shown that it has hold there.",
    )
    listed = "\n".join(f"- {rule}" for rule in rules)
    return (
        "The joints are not commanded that line itself but what brings the arm onto it, by "
        f"{_word(len(rules))} rules of ours. None of them picks a target, changes the line or its "
        f"time, or plays a motion again.\n{listed}"
    )


def _moving(frozen: Mapping[str, Any]) -> str:
    """How a plain move comes about, from the numbers of the LLM's call to the arm, and what ends
    it."""
    from roboglot_robolab import verbs

    stops, passes, hangs = _arrivals()
    follow, arrived, turns, carries = (
        (
            ", our own inverse kinematics turns it into joint positions, and RoboLab's stock joint "
            f"position control follows those.\n\n{_beside_the_line()}",
            f"and within {passes} at a waypoint it only passes.",
            ". Where it has little hold to the side it may run on past its place. Such a move has "
            "not arrived, and its answer says how fast the arm still turns",
            f" The answer says about how much the hand carries, and {_slides()}",
        )
        if _by_joints(frozen)
        else (
            ", and RoboLab's stock differential inverse kinematics follows it.",
            f"within {passes} at a waypoint it only passes, and within {hangs} where nothing but "
            "the weight in the hand bends the arm off its target, and then the answer says by how "
            "much.",
            "",
            "",
        )
    )
    return (
        "each call of a plain move carries the targets that the LLM chose: an absolute position "
        f"and angles of the gripper's tool point, a speed, which is {verbs.SPEED_M_S:g} m/s, or "
        f"{verbs.HOLDING_M_S:g} with something in the hand, where it gives none, and open or "
        f"close, one to {_word(verbs.MAX_WAYPOINTS)} of them in a row. Our code lays the straight "
        f"line to each out in control steps{follow}\n\n"
        f"Nothing changes the pose that was asked for. {WAYS}\n\n"
        f"{_over()}\n\n"
        f"A move counts as reached by measurement alone: within {stops} where the arm "
        f"stops, {arrived} It ends early where the arm stops making progress, and where what the "
        "hand held is gone. The answer says which of the two and where, or how far short it "
        f"stopped, and the arm holds there{turns}.{_path_ends()} Nothing retries.{carries}\n\n"
        f"Opening and closing take until the fingers have stopped, {verbs.GRIP_MAX_S:g} s at most. "
        "The arm holds still as they open. As they close it draws the hand back by as much as they "
        "swing the pads forward, so that the tool point stays where the LLM put it."
    )


def _over() -> str:
    """What becomes of a plain move in whose way the looks show something, and what is named to the
    LLM where nothing comes of it."""
    from roboglot_robolab import verbs
    from roboglot_robolab.movements import over

    turns = " or ".join((", ".join(map(str, verbs.OTHER_ROUND[:-1])), str(verbs.OTHER_ROUND[-1])))
    first, last = (f"{100 * min(over.ASIDE_M):g}", f"{100 * max(over.ASIDE_M):g}")
    return (
        "Before it sets out our code holds the hand, what hangs in it and the arm against what the "
        "cameras' depth has shown since the arm last met something. Where an empty hand that is "
        "sent to one pose would meet something on the straight line, or pass less than "
        f"{100 * over.CLEAR_M:g} cm over it, it goes to the same pose by one other way, which is "
        "the same for every task: straight up, level across, where it turns as well, and straight "
        f"down, so high that it passes {100 * over.CLEAR_M:g} cm over what is shown. The answer "
        "says so, and over what. There is no search for a way. Where that one is not free either, "
        "or the arm cannot follow it, the hand goes straight if it passes by "
        f"{1000 * over.CLOSE_M:g} mm or more, and else nothing moves. Nor does anything move where "
        "the hand or the arm would stand in something at the end, or where a hand that holds "
        "something would meet it on the way. A path of several poses is never changed: where "
        f"something stands in it nothing moves. All this holds {UNLESS} to go there even so. Then "
        "the hand goes as it was told, and the answer says what stands there. It holds for the way "
        "to the pose the arm started at as well.\n\n"
        "Where nothing moves the answer says what stands there, and may name one other call, which "
        "the LLM may send or not. What only looks from before the arm last met something have "
        "shown, and no later one has seen through, keeps the hand from its way only where such a "
        "call was found. It is the first that goes by the same checks out of a fixed few: "
        f"the same pose with the hand turned by {turns} degrees about its own fingers, or up to "
        f"{verbs.HIGHER_CM} cm higher; a path over what stands there, which may first go {first} "
        f"to {last} cm back along the fingers or towards the robot, or come in along the fingers "
        "over as much at its end; or the path that was asked for, with the way over put in."
    )


def _reach(frozen: Mapping[str, Any]) -> str:
    """What is refused before anything moves, and what a refusal offers."""
    from roboglot_robolab import verbs

    by, slower = (
        (
            "our inverse kinematics",
            " One on which a joint could not keep up is flown slower than was asked. One to the "
            f"side that would end with joint 2 within {verbs.LIMP_RAD:g} rad of 0, where RoboLab's "
            f"arm has no hold to come to rest, ends up to {1000 * verbs.BESIDE_M:g} mm nearer to "
            "the base than asked, or farther out, and the answer to a plain move says by how much.",
        )
        if _by_joints(frozen)
        else ("our own reckoning of that solver", "")
    )
    return (
        "the whole line is checked before anything moves. One that the arm cannot follow, by "
        f"{by}, is refused.{slower} The refusal says what would go instead, where something was "
        "found that does: the hand turned otherwise, a place near it, or the way by the pose the "
        "arm started at. Each of these went through the same check, and the LLM may ask for one or "
        "not."
    )


def _context(
    frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]], ready: Mapping[str, Any]
) -> str:
    """The five things the form wants said, in its order and under its words for them."""
    from roboglot.transport.base import picture_format_of
    from roboglot_robolab.transport import RoboLabTransport

    stops, _passes, hangs = _arrivals()
    arrived = (
        f"within {stops}; about how much the hand carries, and how fast that slides out in "
        "motion, reckoned and not measured; about how much hangs on a hand that grips nothing"
        if _by_joints(frozen)
        else f"within {stops}, or within {hangs} where only the weight in the hand bends the arm, "
        "and by how much it then does"
    )
    cameras = ready.get("cameras") or []
    sizes = _listed(sorted({f"{camera['width']}x{camera['height']}" for camera in cameras}))
    pictures = f"{_listed(_cameras(ready))} at {sizes}" if cameras else "the policy's cameras"
    felt = (
        "; of a movement also where something stopped or touched it, how hard, and what hangs in "
        "the hand, as far as the arm feels it"
        if _movements(frozen)
        else ""
    )
    loop = loop_of(frozen)
    return (
        "One session flies one episode. It starts with one fixed system prompt, the tools and the "
        "task's instruction, and knows of no other episode.\n\n"
        "Observation history: pictures come only when the LLM asks for them, and words in their "
        "place where nothing has moved since it last looked. They come from "
        f"{pictures}, with close-ups cut from them where it asks for one, and are sent as "
        f"{picture_format_of(RoboLabTransport).upper()}{loop.shows}. With each come the pixel "
        "where the tool point is and which way x and y run there, by the camera's calibration"
        f"{loop.names}. They stay in the session, but for what is said under Limits. The arm's "
        "measured pose and the gripper's gap come with every look and every move.\n\n"
        "Text history: all earlier text, tool calls and results stay in the session."
        f"{hosted(frozen).thinking}\n\n"
        f"Feedback: whether a move arrived, {arrived}; how far short of its target a move "
        f"stopped that did not arrive{felt}; the gripper's gap; and the simulated seconds "
        "left. An answer may also name what would go instead or can come next, worked out by a "
        "rule in our code, and nothing of that is played unless the LLM asks for it. "
        "No result of a success check reaches the LLM in any form while the episode runs, "
        "nor does a score, subtask progress or object state. The prompt says that nobody tells it "
        "whether the job counts as done. RoboLab ends an episode at the step its success check "
        "passes, or when the time is up. The LLM is told then that it is over, and not why, and "
        f"nothing that it does after that counts. {_when_it_stops(frozen)}\n\n"
        f"External memory: none. {loop.memory}\n\n"
        f"Limits: {_summed_up(frozen, whole)} Nothing carries over between episodes: each has a "
        f"new session{loop.anew}. {_gone_on(frozen, whole)}"
    )


def _summed_up(frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]]) -> str:
    """What happens when the context fills, by the loop that keeps it, and how often it did: a
    summary by Claude Code's own word, what our loop took out for a busy service by its own, and
    what else was taken out by how much the next answer had to read, since no loop says that of
    itself (`stream.Record`)."""
    loop = loop_of(frozen)
    counted, left = _figures(whole, "compactions", "context_cuts", "largest_context")
    said = dict.fromkeys(("summed", "held", "busy", "fewer", "cut"), "")
    if counted:
        of = many(len(counted), "session")
        fullest = (
            f"the fullest held {max(int(told['largest_context']) for told in counted):,} tokens."
        )
        said["summed"] = (
            f" That happened in {sum(bool(told['compactions']) for told in counted)} of {of}, and "
            f"{fullest}"
        )
        said["held"] = f" Of {of} {fullest}"
        said["busy"] = (
            " A busy service made pictures go in "
            f"{sum(bool(told.get('busy_cuts')) for told in counted)} of {of}."
        )
        said["cut"] = (
            f" {loop.shown_by} {sum(bool(told['context_cuts']) for told in counted)} of {of}."
        )
    if fewest := [int(told["fewer_pictures"]) for told in counted if told.get("fewer_pictures")]:
        said["fewer"] = (
            f" That happened in {len(fewest)} of {of}, down to {min(fewest)} at the fewest."
        )
    return loop.full.format(**said, left=left)


def _figures(whole: Sequence[tuple[Flight, Row]], *names: str) -> tuple[list[dict[str, Any]], str]:
    """What the sessions' records add up to, of those that have all of these figures, and a
    sentence on how many do not: one that was not counted is none where nothing happened."""
    counted = [flight.told for flight, _row in whole if set(names) <= flight.told.keys()]
    left = len(whole) - len(counted)
    return counted, f" {many(left, 'session')} had no count of this." if left else ""


def _resumed(whole: Iterable[tuple[Flight, Row]]) -> list[Flight]:
    """The flights whose session broke off and went on."""
    return [flight for flight, _row in whole if any(map(_a_break, flight.waits))]


def _a_break(wait: Mapping[str, Any]) -> bool:
    """Whether a session broke off for this wait and went on after it. One that nothing came after
    has no length, and one that is `inside` broke nothing off."""
    return wait["s"] > 0 and not wait.get("inside")


def _gone_on(frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]]) -> str:
    """How often a session broke off and went on, and with which words."""
    loop = loop_of(frozen)
    return (
        f"A session that broke off, for {loop.breaks}, "
        f'went on with its own history and the words "{RESUME_PROMPT}", while the '
        f"simulator stood still. That happened in {len(_resumed(whole))} of "
        f"{many(len(whole), 'session')}.{loop.lost}"
    )


def _results(
    frozen: Mapping[str, Any], ready: Mapping[str, Any], robolab: str, said: Mapping[str, str]
) -> dict[str, Answer]:
    return {
        "robolab_sha": robolab
        or _fill(OPERATOR, "RoboLab's commit, which neither the experiment nor its engine knew"),
        "obs_changes": _obs_changes(frozen, ready),
        "results_link": said.get("results_link")
        or _fill(UPLOADER, "where output/ can be downloaded with no sign-in, the link alone"),
        "variants": ["Default"],
        "sim_gpu": said.get("sim_gpu") or _fill(OPERATOR, "the GPU that ran it"),
        "isaac_version": said.get("isaac_version") or _isaac(ready["versions"]),
    }


def _isaac(versions: Mapping[str, Any]) -> str:
    """The form's label for the versions the engine said it runs."""
    lab, sim = str(versions.get("isaaclab") or UNKNOWN), str(versions.get("isaacsim") or UNKNOWN)
    if UNKNOWN in (lab, sim):
        return _fill(OPERATOR, "the engine did not know its Isaac Lab and Isaac Sim")
    known = (label for a, b, label in ISAAC if lab.startswith(a) and sim.startswith(b))
    return next(known, f"Other: IsaacLab {lab} / IsaacSim {sim}")


def _counted_otherwise(versions: Mapping[str, Any]) -> str:
    """That Isaac Lab's package has a number of its own, where that is the one the engine named."""
    lab = str(versions.get("isaaclab") or "")
    if not lab.startswith(LAB_2_2):
        return ""
    return f" Isaac Lab numbers its Python package apart from its releases: {lab} is of 2.2."


def _obs_changes(frozen: Mapping[str, Any], ready: Mapping[str, Any]) -> str:
    """What `bridge/robolab/run.py` does that RoboLab's own runner does not, as far as it touches
    what is observed, and what stays as it was."""
    moved = " ".join(f"{value:g}" for value in frozen["init_pose_noise"])
    names = _cameras(ready)
    added = [name for name in names if name not in BY_DEFAULT]
    more = (
        f" Beside the two cameras that a policy has by default there is {_listed(added)}, by a "
        "preset of RoboLab's own."
        if added
        else ""
    )
    outside = "exterior ones" if len(set(names) - {WRIST}) > 1 else "exterior one"
    registered = (
        ""
        if _by_joints(frozen)
        else " The environments are registered with RoboLab's `auto_env_registrations_abs_ik.py`, "
        "so their names end in `AbsIK`."
    )
    layouts = (
        f"Initial poses were randomized, by RoboLab's own --init-pose-noise {moved}. Tasks, "
        "scenes, lighting, physics, success checks and time limits were not modified."
        if moved
        else "Tasks, scenes, initial poses, lighting, physics, success checks and time limits were "
        "not modified."
    )
    return (
        "Depth was enabled on the cameras the policy uses, "
        f"{_listed(names) or 'which the engine did not name'}, so the observation gains each one's "
        f"depth, pose and intrinsics.{more} The policy uses the depth and the intrinsics of each "
        f"and the pose of the {outside}. The wrist camera's pose is worked out from the "
        "arm's own reading and the camera's fixed mount. For depth to render without a window all "
        "sensors, the contact sensors among them, are read at every physics step "
        "(`lazy_sensor_update=False`), as in RoboLab's own `policies/volo/registration.py`."
        f"{registered} Kit's frame rate limiter and hang detector are off, and neither changes "
        "anything in the simulation. No camera was moved, and none renders at another size than "
        f"RoboLab has it. {layouts} The patch is "
        f"`bridge/robolab/run.py` of Roboglot at {frozen['roboglot']['commit'] or 'no commit'}, "
        "and its first lines list everything that differs from RoboLab's own runner."
    )


def _parts(frozen: Mapping[str, Any], events: Iterable[Mapping[str, Any]]) -> list[str]:
    """What was flown where, of a run that `join` made of its parts."""
    from .join import told

    return list(filter(None, [told(frozen, events)]))


def _computers(frozen: Mapping[str, Any]) -> int:
    """On how many computers it was flown, by the accounts that `join` leaves of its parts."""
    parts = frozen.get("parts") or []
    return len({one["computer"] for part in parts for one in part["flown_on"]}) or 1


def _timing(
    frozen: Mapping[str, Any], times: Mapping[str, Any], events: Iterable[Mapping[str, Any]]
) -> dict[str, Answer]:
    slots = max((int(e.get("slots") or 1) for e in events if e["event"] == "runner"), default=1)
    ran, many_ = "One simulator ran" if slots == 1 else f"Up to {_word(slots)} simulators ran", ""
    where, harness = "where that computer stood", "The harness ran on the simulator's computer"
    shared = ", and whether its simulators shared one GPU"
    if (computers := _computers(frozen)) > 1:
        many_ = f" on each of {_word(computers)} computers"
        where, harness = "where those computers stood", "The harness ran on each of them"
        shared = ", and whether the simulators of each shared one GPU"
    where += shared if slots > 1 else ""
    llm = hosted(frozen)
    return {
        **llm.computed,
        "latency": timing.answer(times["latency"]),
        "replanning": timing.answer(times["replanning"]),
        "timing_notes": f"{timing.notes(times)}\n\n"
        f"{ran} at a time{many_}. {harness} and used no GPU, and the LLM was reached from there "
        f"{llm.way}.{llm.precision} [{_fill(OPERATOR, where)}]\n\n"
        "RoboLab's own rows time the policy at each control step (`policy_inference`). Here that "
        f"holds all the time the simulator stood still, {loop_of(frozen).stands_still}, so "
        "their averages are neither of the two times above.",
    }


def _links(frozen: Mapping[str, Any]) -> dict[str, Answer]:
    commit, llm = str(frozen["roboglot"]["commit"]), hosted(frozen)
    return {
        "code_link": (
            f"{REPOSITORY}/tree/{commit}"
            if COMMIT.fullmatch(commit)
            else _fill(SUBMITTER, "a link to what was flown, which is at no commit that is known")
        ),
        "model_link": llm.checkpoint,
        "model_access_private": llm.access,
        "links": f"Client/server code: {REPOSITORY}. For a fake data example, `robolab:mock` is "
        "the same tools over the same wire, with a small world of its own and no simulator "
        f"(docs/guides/robolab/README.md).{llm.link}",
        "share_links": _fill(SUBMITTER, llm.share),
        "citation": f"{EMPTY}: there is no paper",
    }


def _attestation(frozen: Mapping[str, Any], notes: Iterable[str]) -> dict[str, Answer]:
    return {
        "attestation": _fill(
            SUBMITTER,
            "all eight boxes, each once it was held to what stands beside it below, and once "
            f"{hosted(frozen).opened} with no sign-in",
        ),
        "data_license": _fill(SUBMITTER, "I Agree, once the terms above it were read"),
        "notes": "\n\n".join(notes),
    }


SEED, SIZES = GROUPS.partition(":")[0], GROUPS.partition(":")[2].split(",")
PRACTICE = (
    "Practice. The prompt and the tools were worked on in programs of our own, above all in one "
    "that has the scenes, the things and the success checks of the practice tasks from RoboLab's "
    "public files and MuJoCo for the physics and the pictures, and then on RoboLab itself. In "
    "both the layouts were moved as RoboLab's own `--init-pose-noise 0.1` moves them. The rules "
    f"for that are in {PROTOCOL}, written before the first practice flight on RoboLab itself. The "
    f"seed {SEED} draws {SIZES[0]} of the {TASKS} tasks to practise on, {SIZES[1]} for one check "
    f"of the finished system, and {SIZES[2]} that no pilot of ours flies before the scored run. No "
    "LLM sees a layout that is scored before that run. RoboLab has no second set of tasks, so "
    f"the {SIZES[0]} are among the {TASKS} that are scored. The page's log names every change "
    "that came after the first practice flight. "
    f"[{_fill(SUBMITTER, 'that it went so, by that log, or what went otherwise')}]"
)
READ = (
    f"What the authors had read. The public files of all {TASKS} tasks, for a test that keeps "
    "their words out of the prompt and the tools. And what other entries published, the records of "
    "their episodes over the whole benchmark among it, for how the simulated hand behaves when it "
    "closes, holds and lets go, for how the arm turns where it has little hold to the side, and "
    f"for what made their pilots fail. So counts over the same {TASKS} tasks have shaped the "
    "prompt's advice on gripping and some of the tools' defaults. Only what holds for any object "
    "was taken from there, and the same log names each change that came of it."
)
"""Both are that page's word and nothing this program can see, so a person holds the first of them
to how it went."""
DETECTOR = (
    "Detector. Roboglot's server attaches a colour-blob detector to any robot with a camera, and "
    "its captions say so. This robot's verbs never call it, and no detection reaches the LLM."
)
"""`mcp_server.py` builds one where nobody asked for another, and says `the detections are its` of
the first camera of every look."""

OF_ROBOLAB = re.compile(r"\b(?:robolab|isaac\w*|simulat\w*)\b", re.IGNORECASE)
"""Words that tell a pilot of the benchmark or that its arm is simulated. The form's instructions
at b3792fc3: `The policy should not take in any RoboLab-specific information, e.g., task names,
descriptions of the simulator, etc.`"""


OF_ITS_FOLDER = re.compile(r"robolab|isaac|simulat", re.IGNORECASE)


def _told_by_a_path(experiment: Experiment, events: Iterable[Mapping[str, Any]]) -> str:
    """The word of these that stands in the path of the folder the sessions flew from, by the
    ledger, or nothing. Claude Code tells the LLM that path beside every picture it keeps, and our
    own loop tells it none."""
    if by_chat(experiment.frozen):
        return ""
    root = str(experiment.root)
    for event in events:
        if event["event"] == "part":
            root = str(event["folder"])
        elif event["event"] == "runner" and (
            found := OF_ITS_FOLDER.search(str(event.get("air") or root))
        ):
            return found.group()
    return ""


def _told_of_robolab(experiment: Experiment, events: Iterable[Mapping[str, Any]]) -> str:
    """What the prompt that was flown says of RoboLab or a simulator, word for word, and what the
    server's answers do (`test_no_word_the_server_hands_the_pilot_names_the_benchmark`)."""
    if not experiment.prompt.is_file():
        return ""
    sentences = re.split(r"(?<=[.:])\s+", experiment.prompt.read_text("utf-8"))
    found = [" ".join(one.split()) for one in sentences if OF_ROBOLAB.search(one)]
    word = _told_by_a_path(experiment, events)
    listed = (
        " An answer that brings a picture names the file that Claude Code keeps it in, and that "
        f"path had the word `{word}` in it, by the folder that the sessions flew from. No other "
        "answer of the tools that it is given has such a word."
        if word
        else " Neither has an answer of the tools that it is given."
    )
    listed += loop_of(experiment.frozen).begins
    listed += (
        " The server's `robot_list` would name the arm's adapter, `robolab`, and the pilot does "
        "not have it."
    )
    if not found:
        return f" The prompt has no word of RoboLab or of a simulator.{listed}"
    return (
        " The form's instructions want nothing of RoboLab's in a policy, a description of the "
        f"simulator among it, and the prompt has {many(len(found), 'sentence')} on it: "
        f"{' '.join(found)}{listed}"
    )


def _of_its_robot(frozen: Mapping[str, Any]) -> str:
    """What our code is fitted to that is RoboLab's own. The form's instructions want nothing of
    RoboLab's in a policy, so a strict reader has to find it told, and what it is not."""
    fitted = ["the measures and limits of its arm and its hand", "how the camera sits on the hand"]
    if _by_joints(frozen):
        fitted += [
            "how its drives trail and give way",
            "how fast things slide out of its hand",
            "where its arm has little hold to the side",
        ]
    return (
        "What the tools know of RoboLab is its robot, as every controller knows its arm: "
        f"{_listed(fitted)}. None of that hangs on a task, an object or a scene."
    )


def _scored(whole: Sequence[tuple[Flight, Row]]) -> str:
    """Whether RoboLab's subtask checks were on, by its own rows: the form's instructions give an
    entry without them no score."""
    none = sum(row.said.get("score") is None for _flight, row in whole)
    if not none:
        return "RoboLab's subtask checks were on: every row has a score."
    return (
        f"{many(none, 'row')} of {len(whole)} have no score of RoboLab's subtask checks, and the "
        "form's instructions want those on. A person has to know: why?"
    )


def _boxes(
    experiment: Experiment,
    whole: Sequence[tuple[Flight, Row]],
    robolab: str,
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """For each thing that is attested to, what this run's files have for it and what only a person
    can know. None is ticked here."""
    frozen = experiment.frozen
    library = bool(_movements(frozen))
    ways = ", or the way of a movement" if library else ""
    if _plans(frozen):
        ways += f", or the way that `{PLANNER}` found by its path planner"
    shaped = ["its advice on gripping", "some of its tools' defaults"]
    shaped += ["the library of movements"] if library else []
    shaped += ["the message for a pilot that ends its turn too early"] if _sent_on(frozen) else []
    lost = sum(bool(flight.fault) for flight, _row in whole)
    layouts = "moved" if frozen["init_pose_noise"] else "default"
    commit = str(frozen["roboglot"]["commit"]) or "a commit nobody knows"
    parts = frozen.get("parts") or []
    there = (
        "One LLM, effort, prompt, task contract, set of versions and way of paying were frozen "
        f"before the first episode, and this is that one experiment, {experiment.id[:12]}."
        + (
            f" It was flown in {_word(len(parts))} parts, all of them by these settings, as the "
            "notes tell."
            if parts
            else ""
        ),
        f"{many(len(whole), 'episode')} of {len(experiment.keys)} are in, as RoboLab's rows have "
        f"them. {lost} were lost to a fault that was not the pilot's, and count as their rows say. "
        "A person has to know: was another scored run begun? Then the notes have to say so.",
        f"RoboLab's own `run_evaluation` at {robolab or 'a commit nobody knows'}: one environment "
        f"at a time, seed {frozen['seed']}, the default instructions, the {layouts} layouts, "
        f"{_runs(experiment)}. {_scored(whole)} What differs from RoboLab's own runner, depth "
        "above all, is told under Observation changes, where the form asks for it.",
        hosted(frozen).rerun,
        f"One prompt (sha256 {frozen['prompt_sha256']}), one task contract (sha256 "
        f"{frozen['glotfile_sha256']}) and the same tools for every task. The runner knows a "
        "task's name and gives it to no session.",
        f"`tests/test_robolab_task_words.py` at {commit} keeps the names of the benchmark's tasks, "
        f"scenes and objects out of the package. {_of_its_robot(frozen)} Counts over other "
        f"entries' episodes on the same tasks have shaped {_listed(shaped)}, as the notes say. A "
        f"person has to know: was any change in the log of {PROTOCOL} made for one of them?"
        f"{_told_of_robolab(experiment, events)}",
        "The LLM chose every target, and our code laid out the way there: a straight line, one "
        "fixed way over what the cameras' depth has shown in that, or home by the joints"
        f"{ways}, as What's new tells. For the first half second of an episode the arm was "
        "held still, which no LLM asked for. The runner commands the arm nothing. Where a session "
        "ended with its episode still running, the arm was held to what it was told last, up to "
        "RoboLab's own limit."
        + (
            " A movement that the LLM called ran to its end in code, with the numbers of the call, "
            "and what it settles by itself is told there, movement by movement. The form has "
            "skills among what an LLM may produce its actions by. It does not take motion "
            "sequences that are written by hand and run without the LLM choosing them, rules that "
            "pick or change actions by the task, the object or the scene, recovery or retry "
            "motions that a hand-written rule sets off, or rules that override or edit what the "
            f"LLM asked for. {_nearest(frozen)} A person has to know: is any of the movements one "
            "of these?"
            if library
            else ""
        ),
        f"The answers above name the LLM, {loop_of(frozen).name}, Roboglot's server, its inverse "
        "kinematics, our client in RoboLab's process and RoboLab. A person has to know: were they "
        "pasted whole?",
    )
    return [{"box": box, "what_there_is": what} for box, what in zip(BOXES, there, strict=True)]


def moves(
    log: Iterable[Mapping[str, Any]], episode: int, acted: Iterable[tuple[float, float]] = ()
) -> list[int]:
    """How many control steps each of an episode's moves played, by the far end's log.

    A move is what one decision brings about, told apart as `timing.decisions` does: a verb plays
    it as several `act`s that follow each other at once, and all that one answer of the LLM's asked
    for is one move, a chain as well as several calls. What was sent and never played is none, and
    neither is the half second for which the arm is held still at the start."""
    found: list[int] = []
    acted = list(acted)
    pictures = last = 0.0
    for row in log:
        if row.get("episode") != episode or row.get("who") in NOT_THE_PILOT:
            continue
        if row["kind"] == "observe":
            pictures += float(row["took_s"])
        elif not_asked_for(row):
            pictures = 0.0
        elif row["kind"] == "act":
            at_once = float(row["stood_s"]) - pictures < timing.SAME_MOVE_S
            if not found or not (at_once or timing.one_answer(acted, last, float(row["wall"]))):
                found.append(0)
            found[-1] += int(row["played"])
            pictures, last = 0.0, float(row["wall"])
    return [steps for steps in found if steps]


def _moves(
    experiment: Experiment, whole: Iterable[tuple[Flight, Row]], events: Iterable[dict[str, Any]]
) -> list[int]:
    """Every move of every episode. One log is held at a time, since they are long."""
    folders = {str(e["task"]): str(e["folder"]) for e in events if e["event"] == "task"}
    found: list[int] = []
    last: tuple[Path | None, list[dict[str, Any]]] = (None, [])
    for flight, _row in whole:
        path = experiment.root / folders[flight.task] / f"farend-{flight.start}.jsonl"
        if path != last[0]:
            last = path, read_log(path)
        found += moves(last[1], flight.episode, timing.acted_of(flight))
    return found


def _score(whole: Sequence[tuple[Flight, Row]]) -> dict[str, Any]:
    """How many of these episodes succeeded, as RoboLab's rows say."""
    successes = sum(row.success for _flight, row in whole)
    return {
        "episodes": len(whole),
        "successes": successes,
        "success_rate": successes / len(whole),
        "wilson_95": wilson(successes, len(whole)),
    }


def _success(
    experiment: Experiment, score: Mapping[str, Any], apart: Mapping[str, Mapping[str, Any]]
) -> str:
    """Success for all and for each group, with what its intervals leave out of account."""

    def told(one: Mapping[str, Any]) -> str:
        low, high = one["wilson_95"]
        return (
            f"{one['successes']} of {one['episodes']} episodes, {one['success_rate']:.1%} (Wilson "
            f"95% interval {low:.1%} to {high:.1%})"
        )

    said = f"Success. {told(score)}."
    if apart:
        each = "; ".join(f"{name}: {told(one)}" for name, one in apart.items())
        said += f" By group, in the order that a seed draws the tasks in: {each}."
    if experiment.episodes > 1:
        said += (
            " The intervals take every episode for a draw of its own. The runs of one task are "
            "none, so they are narrower than they should be."
        )
    return said


def _undecided(whole: Iterable[tuple[Flight, Row]]) -> list[str]:
    return [f"{flight.task} run {flight.run}" for flight, row in whole if not row.decided]


def _runs(experiment: Experiment) -> str:
    """`10 runs of each of 120 tasks`, `2 runs of 1 task`."""
    tasks = many(len(experiment.tasks), "task")
    each = "each of " if len(experiment.tasks) > 1 else ""
    return f"{many(experiment.episodes, 'run')} of {each}{tasks}"


# ── what a reader has to be told ──────────────────────────────────────────────────────────────


def disclosures(
    experiment: Experiment,
    whole: Sequence[tuple[Flight, Row]],
    ready: Mapping[str, Any],
    events: Iterable[Mapping[str, Any]] = (),
) -> list[str]:
    """What a reader has to be told, each in sentences of its own, and from this run's own files
    wherever they know it. What did not happen is said too, so that nobody has to ask."""
    frozen = experiment.frozen
    noise = " ".join(f"{value:g}" for value in frozen["init_pose_noise"])
    moved = f"Its layouts were moved, by --init-pose-noise {noise}." if noise else ""
    return [
        "Nothing is left out, and nothing was flown twice: "
        f"{many(len(whole), 'episode')}, {_runs(experiment)}.",
        *_parts(frozen, events),
        *_one_system(experiment),
        *_its_tools(frozen),
        f"The simulator is {ready['engine']} {json.dumps(ready['versions'], sort_keys=True)}."
        f"{_counted_otherwise(ready['versions'])} "
        f"{moved or 'No layout was moved.'} It stands still while the LLM decides, and an "
        "episode's time limit counts what is played and nothing else.",
        PRACTICE,
        READ,
        *_came_from(frozen),
        *_how_it_went(frozen, whole),
        _broke_off(frozen, whole),
        f"Full sessions. {_summed_up(frozen, whole)}",
        _other_llms(frozen, whole),
        DETECTOR,
        _repeatable(frozen),
    ]


def _one_system(experiment: Experiment) -> list[str]:
    frozen, session = experiment.frozen, experiment.frozen["session"]
    texts = [path.name for path in (experiment.prompt, experiment.contract) if path.is_file()]
    here = f" In this folder: {_listed(texts)}." if texts else ""
    settings = ", ".join(f"{name}={value}" for name, value in session["environment"].items())
    loop = loop_of(frozen)
    return [
        f"One system for every task: {frozen['llm']} at effort {frozen['effort']}, {loop.version}, "
        f"Roboglot {frozen['roboglot']['version']} at "
        f"{frozen['roboglot']['commit'] or 'a commit nobody knows'}, {loop.prompt} (sha256 "
        f"{frozen['prompt_sha256']}) and one task contract (sha256 {frozen['glotfile_sha256']}). "
        f"All of it was frozen before the first episode.{here}",
        loop.alone,
        loop.set_up.format(flags=shlex.join(session["flags"]), settings=settings or "none"),
    ]


def _its_tools(frozen: Mapping[str, Any]) -> list[str]:
    """What the LLM can do with the verbs its task contract allows, and what its tools do that it
    did not ask for."""
    from roboglot_robolab import verbs

    allowed = frozen["verbs"]
    ours = {name: verb for name, verb in verbs.robolab_verbs().items() if name in allowed}
    look = [f"`{name}`" for name, verb in ours.items() if verb.read_only]
    move = [f"`{name}`" for name, verb in ours.items() if not verb.read_only]
    ones = [f"`{name}`" for name in _movements(frozen)]
    rules = (
        f" {_listed(ones)} are movements: code of ours that goes on without the LLM from the call "
        "to its end. What's new tells of each, and of what it settles by a rule of ours that the "
        f"LLM did not ask for in the call. {NEVER}"
        if ones
        else ""
    )
    plain = "plain verb" if ones else "verb"
    return [
        f"Its tools. The LLM has {_word(len(OFFERED))} of the {_word(len(ROBOT_TOOLS))} tools of "
        f"Roboglot's MCP server and no other: {_listed([f'`{name}`' for name in OFFERED])}. The "
        "rest would repeat its prompt or do nothing here. Through `robot_run_verb` it "
        f"has the arm's {_word(len(allowed))} verbs, and through `robot_run_verbs` up to "
        f"{_word(CHAIN_MAX)} of them in one call. {_listed(look)} look, and cost no simulated "
        f"time. {_listed(move)} play control steps. `stop` ends one that is running.",
        "What the tools do by themselves. For the first half second of an episode the arm is held "
        "still. Nothing moves before the LLM has given a verdict on the task. A call outside the "
        "task contract's limits, a line that the arm cannot follow, or a way in which the "
        "cameras' depth has shown something, is refused before the start, with the reason, but for "
        f"what What's new tells of the last. No {plain} picks a target, corrects one or "
        f"tries anything twice.{rules} A chain of verbs in one call plays them in the order the "
        "LLM wrote, ends at the first that is refused or not done, and leaves out every move after "
        "it. Where the last of them is `observe`, that look is taken all the same. "
        f"{WAYS} Between two calls the arm is told nothing. Once a session has ended, the arm is "
        "held to what it was told last, up to RoboLab's own limit.",
    ]


def _how_it_went(frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]]) -> list[str]:
    """How the episodes ended, and what became of those where that was nobody's doing."""
    flights, loop = [flight for flight, _row in whole], loop_of(frozen)
    hows = Counter(end_of(flight) for flight in flights)
    first, total = hows.pop("episode_over", 0), many(len(flights), "episode")
    again = [flight for flight in flights if flight.row_lost]
    before = sum(flight.fault == ROW_LOST for flight in again)
    undecided = _undecided(whole)
    grounded = Counter(
        textwrap.shorten(why.rstrip(". "), 200, placeholder=" ...")
        for flight in flights
        for why in flight.grounded
    )
    return [
        "How the episodes ended. RoboLab ends an episode, by its success check or its time limit. "
        f"In {first} of {total} it did so before the session had ended."
        + "".join(f" {_times(n)} {loop.ends.get(how, how)}." for how, n in hows.most_common())
        + " Whichever ended first, an episode counts as RoboLab's row says.",
        "Time. In one episode the robot stands and waits for its pilot for "
        f"{frozen['session_minutes']:g} minutes at most, all together. What the simulator takes to "
        f"play a move is not counted, and neither is {loop.waits}. "
        f"{hows['out_of_time']} of {many(len(flights), 'session')} used them up.",
        *_stopped_early(frozen, whole),
        "Second starts. RoboLab begins a run again whose row it never wrote. "
        + (
            f"{many(before, 'episode')} of these had ended when the simulator failed, before it "
            f"wrote the row, and {many(len(again) - before, 'episode')} had been cut off in the "
            "air. The row there is now is of the second start, which was ended at once and flown "
            "by nobody. It counts as it says."
            if again
            else "There was none: every row is of the run that the LLM flew."
        ),
        "Verdicts. "
        + (
            f"{many(len(undecided), 'row')} with no verdict, as RoboLab wrote them (`success: "
            f"null`): {_some(undecided)}. They count as failures, as in RoboLab's own reports."
            if undecided
            else "Every row has one."
        ),
        "Sessions that could not act. "
        + (
            f"{many(grounded.total(), 'session')}, each before its LLM had asked for a step, so "
            f"the next session flew the episode. The reasons: {_counted(grounded)}."
            if grounded
            else "There was none."
        ),
    ]


def _stopped_early(frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]]) -> list[str]:
    """How often a session was sent on after its LLM had ended its turn too early."""
    if not _sent_on(frozen):
        return []
    counted, left = _figures(whole, "sent_on")
    times = [int(told["sent_on"]) for told in counted if told["sent_on"]]
    often = (
        f"It was sent {_times(sum(times)).lower()}, in {len(times)} of "
        f"{many(len(counted), 'session')}."
        if times
        else f"It was sent in none of {many(len(counted), 'session')}."
    )
    return [f"Turns that ended too early.{_sent_on(frozen)} {often}{left}"]


def _broke_off(frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]]) -> str:
    """The sessions that went on after a break, and those that waited without one."""
    reasons = Counter(
        str(wait["why"]).partition(":")[0]
        for flight in _resumed(whole)
        for wait in flight.waits
        if _a_break(wait)
    )
    said = f"Broken sessions. {_gone_on(frozen, whole)}"
    if reasons:
        said += f" The reasons: {_counted(reasons)}."
    waited = loop_of(frozen).waited.format(
        limits=sum(bool(flight.told.get("limit_waits")) for flight, _row in whole),
        sessions=many(len(whole), "session"),
        retried=_retried(whole),
        long=sum(any(w.get("inside") for w in flight.waits) for flight, _row in whole),
    )
    return f"{said} {waited}"


def _retried(whole: Sequence[tuple[Flight, Row]]) -> str:
    """How many sessions asked the service again without breaking off, of those that counted it."""
    counted, left = _figures(whole, "retries")
    if not counted:
        return left
    again = sum(bool(told["retries"]) for told in counted)
    return f" It did so in {again} of {many(len(counted), 'session')}.{left}"


def _other_llms(frozen: Mapping[str, Any], whole: Sequence[tuple[Flight, Row]]) -> str:
    """Claude Code can turn to another LLM for work of its own, and its account then names it. A
    service that hosts one may write its name otherwise than it was asked for."""
    asked, loop = str(frozen["llm"]), loop_of(frozen)
    accounts = loop.accounts
    beside = Counter(
        str(name)
        for flight, _row in whole
        for name in flight.told.get("by_llm") or {}
        if not is_ours(str(name), asked)
    )
    named = {str(name) for flight, _row in whole for name in flight.told.get("llms") or []}
    written = _some(sorted(named - {asked})) if loop.ours else ""
    said = f"Other LLMs. Every answer in every session's record is {asked}'s, by the name on it" + (
        f", which the service writes as {written}" if written else ""
    )
    if not beside:
        return f"{said}, and {accounts} name no other."
    others = _some([f"{name} in {many(n, 'session')}" for name, n in beside.most_common()])
    return (
        f"{said}. {accounts[0].upper()}{accounts[1:]} name another beside it, for work of its "
        f"own that is in no record: {others}."
    )


def _times(count: int) -> str:
    return "Once" if count == 1 else f"{count} times"


def _counted(reasons: Counter[str]) -> str:
    """`2 times the one; once the other`, the most frequent first."""
    return _some([f"{_times(count).lower()} {why}" for why, count in reasons.most_common()])


def _some(listed: Sequence[str], most: int = 20) -> str:
    """The first of them, and how many there are beyond."""
    more = len(listed) - most
    rest = [f"and {more} more, which episodes.jsonl has"] if more > 0 else []
    return "; ".join([*listed[:most], *rest])


def markdown(told: Mapping[str, Any]) -> str:
    """The same as `form.json`, to read and to paste from: first what is still to be filled in, then
    every question under the form's own title."""
    numbers, answers = told["numbers"], told["answers"]
    low, high = numbers["wilson_95"]
    unfit = told.get("not_to_be_sent") or []
    titles = {name: title for _section, asked in QUESTIONS for name, title in asked}
    lines = [f"# {LABEL}", "", "**A rehearsal, not to be sent:**", ""] if unfit else []
    lines += [*(f"- {one}" for one in unfit), *([""] if unfit else [])]
    lines += [
        "# RoboLab submission",
        "",
        f"{numbers['successes']} of {numbers['episodes']} episodes succeeded: "
        f"{numbers['success_rate']:.1%} (Wilson 95% interval {low:.1%} to {high:.1%}), in "
        f"{many(numbers['tasks'], 'task')} with {many(numbers['episodes_per_task'], 'run')} each.",
        "",
        *_apart(numbers["groups"]),
        "## Left to fill in",
        "",
        *(
            f"- {titles[name]} (`{name}`), by {'; by '.join(marks)}"
            for name, marks in told["left_to_fill_in"].items()
        ),
    ]
    for section, asked in QUESTIONS:
        lines += ["", f"## {section}"]
        for name, title in asked:
            said = answers[name]
            lines += ["", f"### {title} (`{name}`)", ""]
            lines += [said] if isinstance(said, str) else [f"- {one}" for one in said]
            if name == "attestation":
                lines += ["", *(f"- [ ] {b['box']}\n  {b['what_there_is']}" for b in told["boxes"])]
    lines += ["", "## Disclosures", ""]
    lines += [f"- {said}" for said in told["disclosures"]]
    return "\n".join(lines) + "\n"


def _apart(groups: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Success by group, a row each. The hash is the one the protocol's page has for the group."""
    if not groups:
        return []
    lines = [
        "| Tasks, as the seed draws them | How many | Succeeded | Wilson 95% | SHA-256 of names |",
        "|---|---|---|---|---|",
    ]
    for name, group in groups.items():
        low, high = group["wilson_95"]
        lines.append(
            f"| {name} | {group['tasks']} | {group['successes']} of {group['episodes']}, "
            f"{group['success_rate']:.1%} | {low:.1%} to {high:.1%} | `{group['names_sha256']}` |"
        )
    return [*lines, ""]


__all__ = [
    "Checked",
    "check",
    "disclosures",
    "form",
    "grouped",
    "markdown",
    "moves",
    "names_hash",
    "not_for_the_form",
    "pack",
    "results",
]
