"""`roboglot-robolab pack`: a whole experiment as the folder that is submitted, or why it is not.

First everything is held against everything: the tasks and runs that were asked for, the ledger,
and the rows RoboLab wrote. One thing amiss and nothing is written, and each fault is named with
its task and run. Then the folder:

    output/           RoboLab's own, as its `analysis/compile_results.py --merge` leaves it: each
                      task's folder, `episode_results.jsonl` with every row, and `results.json`
    episodes.jsonl    what the pilot's side says of each episode: how it ended, turns, tokens
    form.json, form.md    the form's numbers and disclosures, by the ids of its questions
    manifest.json     the size and sha256 of every file above, and what it was all flown with

The experiment itself is only read. Its files are linked into the new folder where the disk allows
it, and copied where it does not.

An experiment can be whole and still be no entry for the form: practice, on some of the tasks or on
layouts that were moved. `not_for_the_form` tells that from the settings alone, so it can be asked
before they are frozen and not 1,200 episodes later, and what is packed of such a one says it. One
that was flown in the small world, or with code no commit has, is packed with `--rehearsal` alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import timing
from .engine import UNKNOWN, differ, world
from .experiment import CHANGES, Experiment, Refusal, groups_of, same_commit, text_hash
from .figures import many, wilson
from .ledger import CLOSED, HOW, ROW_LOST, Flight, LedgerError, fold, read
from .rows import NAME, Row, RowError, rows
from .stream import is_ours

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
"""How many runs of each task every entry on the leaderboard had on 21 December 2026."""
COMMIT = re.compile(r"[0-9a-f]{7,40}")
"""What the form takes for a commit (`_SHA` in the `submission_form.py` of its space)."""
VERSION = re.compile(r"\d+\.\d+\.\d+\S*")
"""What a version of Claude Code looks like."""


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
        found.append(f"it flies {many(runs, 'run')} of each task, and an entry has {RUNS}")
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
    if not VERSION.fullmatch(frozen["claude_code"]):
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
    """Why it is no entry for the form: `not_for_the_form`, and what its engines said besides. What
    is in `unfit` is in here too, in the words of the other."""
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
    did not know, and by what it was called as it began."""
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
    is told for each of `groups` apart too, which are given as `experiment.groups_of` takes them."""
    checked = check(experiment)
    whole = checked.whole
    apart = groups_of(experiment.tasks, groups) if groups else {}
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
    output = building / "output"
    output.mkdir(parents=True)
    events = read(experiment.ledger)
    folders = {str(e["task"]): str(e["folder"]) for e in events if e["event"] == "task"}
    for task in experiment.tasks:
        source = experiment.root / folders[task] / "output"
        for name in sorted({row.env_name for flight, row in whole if flight.task == task}):
            _take(source / name, output / name)

    ordered = sorted(whole, key=lambda pair: (pair[1].env_name, pair[1].episode))
    _write(output / NAME, "".join(row.text + "\n" for _flight, row in ordered))
    _write(output / "results.json", json.dumps(results([row for _f, row in ordered]), indent=2))
    _write(
        building / "episodes.jsonl",
        "".join(json.dumps(_account(f, row), ensure_ascii=False) + "\n" for f, row in ordered),
    )
    answers = form(experiment, whole, timing.measure(experiment), events, said, apart)
    if checked.practice:
        answers = {"not_to_be_sent": checked.practice, **answers}
    _write(building / "form.json", json.dumps(answers, indent=2, ensure_ascii=False) + "\n")
    _write(building / "form.md", markdown(answers))
    files = [
        {
            "path": path.relative_to(building).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        for path in sorted(building.rglob("*"))
        if path.is_file()
    ]
    _write(
        building / "manifest.json",
        json.dumps(
            {
                **({"not_to_be_sent": checked.practice} if checked.practice else {}),
                "experiment": experiment.id,
                "flown_with": experiment.frozen,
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


def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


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
    and stay out of it."""
    told = {k: v for k, v in flight.told.items() if k not in ("limits", "limit_waits")}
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
        "minutes": round((flight.ended - flight.began) / 60, 2),
        "sessions_that_could_not_act": flight.grounded,
        **told,
    }


# ── the form ──────────────────────────────────────────────────────────────────────────────────


def form(
    experiment: Experiment,
    whole: list[tuple[Flight, Row]],
    times: Mapping[str, Any],
    events: list[dict[str, Any]],
    said: Mapping[str, str],
    groups: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """The answers that follow from what was flown, by the ids of the form's questions, and below
    them the numbers they rest on. What nobody told this program says so, for a person to fill."""
    frozen = experiment.frozen
    ready = next(e for e in reversed(events) if e["event"] == "engine_ready")
    joint = frozen["action_space"] == "joint"
    billing = (
        "a Claude subscription, signed in to the unmodified Claude Code"
        if frozen["session"]["billing"] == "subscription"
        else "the Claude API, by key"
    )
    ask = "TO FILL IN: "
    pose_noise = " ".join(f"{value:g}" for value in frozen["init_pose_noise"])
    changes = (
        "Yes: depth and the intrinsics of the cameras the policy uses were enabled. No camera was "
        "moved. Tasks, scenes, physics, success checks and time limits were not modified."
    )
    if pose_noise:
        changes += f" Initial poses were randomized with --init-pose-noise {pose_noise}."
    step_s = float(ready.get("step_s") or 0)
    return {
        "answers": {
            "action_target": "Joint positions" if joint else "End-effector pose",
            "action_reference": "Absolute",
            "control_rate": f"{1 / step_s:g} Hz" if step_s else ask + "the control rate",
            "execution": "Blocking",
            "lm_model": f"{frozen['llm']}, effort {frozen['effort']}, through {billing}",
            "lm_size": "Undisclosed",
            "lm_harness": "Agentic",
            "lm_harness_name": f"Claude Code {frozen['claude_code']}, headless, with Roboglot "
            f"{frozen['roboglot']['version']} as its only tools over MCP",
            "robolab_sha": robolab_at(experiment, events),
            "obs_changes": changes,
            "variants": "Default",
            "results_link": said.get("results_link") or ask + "where output/ can be downloaded",
            "sim_gpu": said.get("sim_gpu") or ask + "the simulator's GPU",
            "isaac_version": said.get("isaac_version") or ask + "IsaacLab and IsaacSim",
            "hardware": "API-hosted " + "model" + ": no GPU of your own",
            "hardware_count": "0: API " + "models" + " only",
            "hardware_api": "Anthropic",
            "latency": timing.answer(times["latency"]),
            "replanning": timing.answer(times["replanning"]),
            "timing_notes": timing.notes(times),
        },
        "numbers": {
            "tasks": len(experiment.tasks),
            "episodes_per_task": experiment.episodes,
            **_score(whole),
            "groups": {
                name: {
                    "tasks": len(members),
                    "names_sha256": names_hash(members),
                    **_score([(f, row) for f, row in whole if f.task in members]),
                }
                for name, members in groups.items()
            },
            "timing": dict(times),
            "ended": {
                how: count
                for how, count in Counter(flight.how for flight, _row in whole).most_common()
            },
            "lost": dict(Counter(flight.fault for flight, _row in whole if flight.fault)),
            "rows_without_a_verdict": _undecided(whole),
            "sessions_that_could_not_act": sum(len(flight.grounded) for flight, _row in whole),
            "sessions_resumed": sum(bool(flight.waits) for flight, _row in whole),
        },
        "disclosures": disclosures(experiment, whole, ready),
    }


def _score(whole: Sequence[tuple[Flight, Row]]) -> dict[str, Any]:
    """How many of these episodes succeeded, as RoboLab's rows say."""
    successes = sum(row.success for _flight, row in whole)
    return {
        "episodes": len(whole),
        "successes": successes,
        "success_rate": successes / len(whole),
        "wilson_95": wilson(successes, len(whole)),
    }


def _undecided(whole: list[tuple[Flight, Row]]) -> list[str]:
    return [f"{flight.task} run {flight.run}" for flight, row in whole if not row.decided]


def disclosures(
    experiment: Experiment, whole: list[tuple[Flight, Row]], ready: Mapping[str, Any]
) -> list[str]:
    """What a reader has to be told, each from this run's own files."""
    frozen = experiment.frozen
    hows = Counter(flight.how for flight, _row in whole)
    grounded = sum(len(flight.grounded) for flight, _row in whole)
    said = [
        f"Every episode is in: {many(len(experiment.tasks), 'task')} with "
        f"{many(experiment.episodes, 'run')} each, flown once, none left out.",
        f"One system for every task: {frozen['llm']} at effort {frozen['effort']}, one system "
        f"prompt (sha256 {frozen['prompt_sha256']}), one task contract (sha256 "
        f"{frozen['glotfile_sha256']}), Claude Code {frozen['claude_code']}.",
        "A new Claude Code session for each episode, with an empty working folder and a new "
        "configuration folder. Its memory, CLAUDE.md files and connectors are off, so nothing "
        "carries over.",
        "Claude Code's system prompt is replaced by ours and its built-in tools are removed. Its "
        f"only tools are Roboglot's, over MCP. Its flags: {' '.join(frozen['session']['flags'])}",
        "Its settings: "
        + ", ".join(f"{k}={v}" for k, v in frozen["session"]["environment"].items()),
        f"Roboglot {frozen['roboglot']['version']} at {frozen['roboglot']['commit']}.",
        f"The simulator: {ready['engine']} {json.dumps(ready['versions'], sort_keys=True)}.",
        "The simulator stands still while the LLM decides.",
    ]
    if frozen["init_pose_noise"]:
        said.append(f"Initial poses were randomized: --init-pose-noise {frozen['init_pose_noise']}")
    said += [
        f"{count} of {len(whole)} episodes: {HOW.get(how, how)}. Each counts as RoboLab's row says."
        for how, count in hows.most_common()
    ]
    again = sum(flight.fault == ROW_LOST for flight, _row in whole)
    if again:
        said.append(
            f"{many(again, 'episode')} of these had ended when the simulator failed, before it "
            "wrote the row. The row there is now is of a second start of the run, which was ended "
            "at once and flown by nobody."
        )
    undecided = _undecided(whole)
    if undecided:
        said.append(
            f"{many(len(undecided), 'row')} with no verdict, as RoboLab wrote them (`success: "
            f"null`): {', '.join(undecided)}. They count as failures, as in RoboLab's own reports."
        )
    if grounded:
        said.append(
            f"{grounded} sessions never got the robot's tools, because their MCP server did not "
            "come up. No step had been played, and those episodes were flown by the next session."
        )
    return said


def markdown(answers: Mapping[str, Any]) -> str:
    """The same as `form.json`, to read and to paste from."""
    numbers = answers["numbers"]
    low, high = numbers["wilson_95"]
    unfit = answers.get("not_to_be_sent") or []
    lines = [
        "# RoboLab submission",
        "",
        *(["**A rehearsal, not to be sent:**", ""] if unfit else []),
        *(f"- {one}" for one in unfit),
        *([""] if unfit else []),
        f"{numbers['successes']} of {numbers['episodes']} episodes succeeded: "
        f"{numbers['success_rate']:.1%} (Wilson 95% interval {low:.1%} to {high:.1%}), over "
        f"{many(numbers['tasks'], 'task')} with {many(numbers['episodes_per_task'], 'run')} each.",
        "",
        *_apart(numbers["groups"]),
        "## The form",
        "",
        "| Question | Answer |",
        "|---|---|",
    ]
    lines += [
        f"| `{name}` | {str(said).replace('|', '/')} |" for name, said in answers["answers"].items()
    ]
    lines += ["", "## Disclosures", ""]
    lines += [f"- {said}" for said in answers["disclosures"]]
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
    "markdown",
    "names_hash",
    "not_for_the_form",
    "pack",
    "results",
]
