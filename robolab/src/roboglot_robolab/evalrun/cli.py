"""`roboglot-robolab`: fly the benchmark, see where it stands, time it and pack it.

    roboglot-robolab run FOLDER --llm NAME --effort high --engine COMMAND --tasks-file FILE
                                --init-pose-noise 0.1 --practice --max-sessions 40
    roboglot-robolab run FOLDER --max-sessions 40
    roboglot-robolab status FOLDER
    roboglot-robolab timing FOLDER
    roboglot-robolab compare FOLDER ANOTHER
    roboglot-robolab join OUT PART ANOTHER
    roboglot-robolab pack FOLDER OUT
    roboglot-robolab probe --llm NAME --effort high

The first `run` in a folder freezes every setting that could make two episodes differ. The second
line above is how it goes on after that: a setting left out is the folder's own, and one that is
given has to agree with it. `run --dry-run` shows the settings, the tasks and one session's whole
command line, and starts and writes nothing. A first `run` whose settings could be no entry for the
leaderboard's form is refused with what speaks against it, unless `--practice` calls it that.

With `--part 1/2` a run flies every second of its tasks, and another computer the others with
`--part 2/2`, at the same time and each in a folder of its own. Once both are flown and both folders
are on one computer, `join` makes the one run of them that `timing` and `pack` take.

Ctrl-C once finishes what is in the air and begins nothing more. Twice ends what is in the air and
waits for its rows. Three times ends everything at once, and the next start goes on from there. A
file named `stop` in the folder does what the first does, and a terminal that goes away ends
nothing.

`run` exits with 0 only where every episode is flown and none was lost to a fault that was not the
pilot's, such as a simulator that died. 5 is every episode flown and some lost so. 3 is a run that
stopped with episodes left because it was told to, or because a usage limit is near. 4 is a run
that stopped or set a task aside because something is wrong: look at what it says before you start
it again. 2 is a run that did not start.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import platform
import re
import shlex
import shutil
import signal
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .engine import START_S, Engine, engine_environment, world
from .experiment import (
    Code,
    Experiment,
    Refusal,
    allowed_by,
    commit_of,
    differences,
    draw,
    installed,
    part_of,
    tasks_from,
    text_hash,
    this_computer,
    whole_of,
)
from .ledger import Ledger, LedgerError, read
from .llms import KNOWN, PLACES, Ways, ways_of
from .pilot import (
    APIS,
    BILLINGS,
    CHAT,
    EFFORTS,
    ROBOGLOT,
    SEND_ON,
    SIGN_IN_NAMES,
    Air,
    Recipe,
    Session,
    claude_version,
    full_name,
    message,
    passed_on,
    too_long,
)
from .pointing import UNITS
from .rows import RowError
from .runner import DONE, REFUSED, WRONG, Options, Runner

PACKAGE = Path(__file__).resolve().parents[1]
PROMPT = PACKAGE / "pilot.md"
CONTRACT = PACKAGE / "tasks" / "tabletop.glot"
"""The one system prompt, less the tools it names (`default_prompt`), and the one task contract, for
every task there is."""

EPISODES = 10
"""How many runs of each task the benchmark asks for: 1,200 episodes over its 120 tasks."""
SESSION_MINUTES = 90.0
"""How long the robot may stand and wait for one session, its waits for the service left out."""
KEEP_FREE_GB = 5.0
"""How much has to be left on the disk for another session. The longest of RoboLab's tasks lasts 300
simulated seconds. By the rate of two videos that another entry published, such an episode leaves
some 120 MB, so this has room for all that is in the air and for what else the computer writes."""
ACTION_SPACE = "joint"
"""How the arm is moved: by RoboLab's own way of controlling it, a target for each joint, which our
own solver finds. In the other, RoboLab's solver finds the joints for a pose of the hand. Neither
has been measured in RoboLab. On 22 December 2026 the same 40 moves to a leaning hand were asked of
a stand-in for it that is not in this repository: this way reached 35 of them, the other 24, and 32
once our tools had learned to work that solver out (docs/adr/0085)."""


def default_prompt(glotfile: Path = CONTRACT) -> str:
    """The system prompt a pilot flies by unless `--pilot-prompt` names another: `pilot.md`, which
    speaks of the tools "described below", and the cards of those that the task contract allows. So
    the same code flies with fewer verbs by a shorter contract alone. The part of `pilot.md` on the
    end stands behind the cards, since they are longer than all of it: so the last words of the
    prompt are what a pilot does until a tool says that the episode is over."""
    from roboglot_robolab.verbs import cards

    said = _text(PROMPT, "the pilot's prompt", "--pilot-prompt").rstrip()
    before, heading, end = said.partition("\n# The end\n")
    return f"{before.rstrip()}\n\n# Tools\n\n{cards(allowed_by(glotfile))}\n{heading}{end}"


def _say(line: str) -> None:
    """One line, at once, so a log file has it when it happened. A terminal that was closed under
    the runner is no reason to stop flying."""
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


# ── run ───────────────────────────────────────────────────────────────────────────────────────


def _run(args: argparse.Namespace) -> int:
    from .pack import not_for_the_form

    root = args.experiment.resolve()
    there = Experiment.load(root).frozen if (root / "experiment.json").exists() else {}
    recipe = _recipe(args, root, there)
    asked = _settings(args, there, recipe)
    # a later start is held to the settings there are, whatever they make of it
    practice = [] if there else not_for_the_form(whole_of(asked))
    if args.dry_run:
        air = _air(args.air, read(Experiment(root).ledger))
        changed = differences(there, asked) if there else []
        for line in _shown(recipe, Experiment(root).air(air), asked, practice, changed):
            _say(line)
        return DONE
    base = dict(os.environ)
    missing = recipe.sign_in_missing(base) or too_long(recipe)
    if missing:
        raise Refusal(missing)
    if practice and not asked["practice"]:
        raise Refusal(
            "with these settings the run can be no entry for the leaderboard's form:\n  "
            + "\n  ".join(practice)
            + "\nChange them, or say --practice, which it then is for good"
        )
    with Experiment(root).held():
        experiment = Experiment.freeze(root, asked)
        if experiment.stop_file.exists():
            raise Refusal(f"{experiment.stop_file} is there from before: delete it to go on")
        if asked["practice"] and not there:
            for line in _practice(practice):
                _say(line)
        if (part := asked.get("part")) and not there:
            _say(
                f"this is part {part['number']} of {part['of']} of a run of "
                f"{len(part['whole'])} tasks: `join` puts them together once all are flown"
            )
        contract = _text(recipe.glotfile, "the task contract", "--glotfile")
        experiment.keep(recipe.prompt, contract)
        # Flown from the folder's own copy, so nothing edited meanwhile reaches a later episode.
        recipe = dataclasses.replace(recipe, glotfile=experiment.contract)
        ledger = Ledger(experiment.ledger, secrets=recipe.secrets(base))
        try:
            return _fly(args, experiment, ledger, recipe, base)
        finally:
            ledger.close()


def _air(given: Path | None, events: Sequence[Mapping[str, Any]]) -> Path | None:
    """Where the sessions fly from: as `--air` says, or as the last runner of this ledger had it.

    It is held like the settings an experiment freezes, since the LLM reads that path beside every
    picture. It is in the ledger and not among them, because those are published."""
    asked = None if given is None else given.resolve()
    before = next((e for e in reversed(events) if e["event"] == "runner" and "air" in e), None)
    if before is None:
        return asked
    was = Path(before["air"]) if before["air"] else None
    if asked is not None and asked != was:
        raise Refusal(
            f"--air is {asked}, and the sessions before flew from {was or 'the folder itself'}. "
            "The LLM reads that path beside every picture, so episodes flown from two places are "
            "not one result. Leave --air out to go on as before, or start another experiment in a "
            "new folder"
        )
    return was


def _practice(why: Sequence[str]) -> list[str]:
    """What is said of a run that was called practice."""
    if not why:
        return ["this is practice, because it was called so: its settings are fit for the form"]
    return ["this is practice, and no entry for the leaderboard's form:", *(f"  {w}" for w in why)]


def _fly(
    args: argparse.Namespace,
    experiment: Experiment,
    ledger: Ledger,
    recipe: Recipe,
    base: Mapping[str, str],
) -> int:
    frozen = experiment.frozen
    engine = frozen["engine"]
    engine_env = engine_environment(base, engine["env"])

    def new_engine(*, task: str, folder: Path, start: int) -> Engine:
        return Engine(
            engine["command"],
            env=engine_env,
            cwd=Path(engine["cwd"]) if engine["cwd"] else None,
            folder=folder,
            start=start,
            task=task,
            runs=experiment.episodes,
            action_space=frozen["action_space"],
            noise=frozen["init_pose_noise"],
            seed=frozen["seed"],
            start_s=args.engine_start_minutes * 60,
        )

    def new_session(**given: Any) -> Session:
        return Session(recipe, base=base, **given)

    code = Code()

    def changed() -> str:
        if code.hash() == frozen["roboglot"]["code_sha256"]:
            return ""
        return "Roboglot's code was changed while this experiment flies: put it back as it was"

    runner = Runner(
        experiment,
        ledger,
        Options(
            max_sessions=args.max_sessions,
            slots=args.slots,
            stop_at=args.stop_at_utilization,
            when_limited=args.when_limited,
            wait_s=args.max_wait_hours * 3600,
            session_s=frozen["session_minutes"] * 60,
            grace_s=args.grace_s,
            silent_s=args.silent_s,
            still_s=args.still_s,
            backoff_s=tuple(args.backoff_s),
            poll_s=args.poll_s,
            keep_pictures=args.keep_pictures,
            air=_air(args.air, ledger.events),
            keep_free_gb=args.keep_free_gb,
        ),
        new_engine=new_engine,
        new_session=new_session,
        secrets=recipe.secrets(base),
        changed=changed,
        computer=this_computer(),
        out=_say,
    )
    with _signals(runner):
        return runner.run()


@contextlib.contextmanager
def _signals(runner: Runner) -> Iterator[None]:
    """Ctrl-C goes one level further each time, and a system that asks for an end is given one with
    the rows. The handlers only leave word: the runner's own loop does the rest.

    A terminal that goes away (`SIGHUP`) asks for nothing, under `nohup` or not. The run may take
    days on another machine, and a lost connection to it must not cost what is in the air. The stop
    file and `kill` end it."""
    heard: dict[str, Callable[..., None]] = {
        "SIGINT": lambda *_: runner.interrupted(),
        "SIGTERM": lambda *_: runner.terminated(),
        "SIGBREAK": lambda *_: runner.terminated(),
        "SIGHUP": lambda *_: None,
    }
    before = {}
    for name, do in heard.items():
        if hasattr(signal, name):
            number = getattr(signal, name)
            before[number] = signal.signal(number, do)
    try:
        yield
    finally:
        for number, was in before.items():
            signal.signal(number, was)


def _recipe(args: argparse.Namespace, root: Path, there: Mapping[str, Any]) -> Recipe:
    """How this start would fly: what is given, or what the folder has, or the default."""
    session = there.get("session", {})
    llm = args.llm or there.get("llm")
    # another LLM than the folder's is asked in its own way, and the start is refused by its name
    same = llm == there.get("llm") and session.get("billing") in CHAT
    kept = Experiment(root)
    # A runner killed in its first second may have frozen the settings and not kept these two yet.
    # What stands in for them then has to have the frozen hash, like any other.
    prompt = kept.prompt if there and kept.prompt.exists() else None
    contract = kept.contract if there and kept.contract.exists() else CONTRACT
    recipe = _session_recipe(
        args,
        llm=llm,
        effort=args.effort or there.get("effort"),
        prompt=args.pilot_prompt or prompt,
        glotfile=(args.glotfile or contract).resolve(),
        robot=args.robot or session.get("robot", "robolab:sim"),
        billing=args.billing or session.get("billing", "subscription"),
        own_sign_in=args.own_sign_in or bool(session.get("own_sign_in")),
        wait_s=args.max_wait_hours * 3600,
        send_on=args.send_on or bool(session.get("send_on")),
        api=args.api or str(session.get("api") or ""),
        flown=(session.get("flags") or []) if same else [],
    )
    if recipe.ways and not recipe.ways.points_in:
        raise Refusal(
            f"nobody has written down how {recipe.llm} names a spot in a picture, and an LLM that "
            f"is asked in the wrong way points beside everything: --points-in says "
            f"{' or '.join(UNITS)}, and `roboglot-robolab probe` finds out which"
        )
    return recipe


def _session_recipe(
    args: argparse.Namespace,
    *,
    llm: str | None,
    effort: str | None,
    prompt: Path | None,
    glotfile: Path | None,
    robot: str,
    billing: str,
    own_sign_in: bool,
    wait_s: float,
    send_on: bool,
    api: str,
    flown: Sequence[str] = (),
) -> Recipe:
    """`flown` are the flags that the sessions of this experiment have had so far."""
    such = "nvidia/Nemotron-3.5-Super-VL" if billing in CHAT else "claude-opus-5-6"
    if llm is None:
        raise Refusal(f"--llm says which LLM flies: its full name, such as {such}")
    if not full_name(llm, billing):
        other = next((way for way in BILLINGS if full_name(llm, way)), "")
        raise Refusal(
            f"{llm!r} is no LLM of --billing {billing}, and --billing {other} has such names"
            if other
            else f"{llm!r} is no LLM's full name. An alias names another LLM once a new one is "
            f"out, and then two episodes were flown by two pilots. Give it as {such} is given"
        )
    if effort is None:
        raise Refusal(f"--effort says how hard it thinks: {', '.join(EFFORTS)}")
    ways = _ways(args, llm, effort, billing, flown)
    claude, version = _program(args.claude, billing, own_sign_in, api)
    return Recipe(
        claude=claude,
        claude_code=version,
        llm=llm,
        effort=effort,
        prompt=default_prompt(glotfile or CONTRACT)
        if prompt is None
        else _text(prompt, "the pilot's prompt", "--pilot-prompt"),
        glotfile=glotfile,
        robot=robot,
        server=tuple(command_of(args.roboglot, "--roboglot")) if args.roboglot else ROBOGLOT,
        billing=billing,
        own_sign_in=own_sign_in,
        wait_s=wait_s,
        send_on=send_on,
        api=api,
        ways=ways,
    )


def _ways(
    args: argparse.Namespace, llm: str, effort: str, billing: str, flown: Sequence[str]
) -> Ways | None:
    """How the LLM is asked: as is said here, or as in the experiment so far, or as is known of
    it. Claude Code asks in its own way."""
    said = {name: getattr(args, name) for name, _ in Ways.names()}
    said = {name: value for name, value in said.items() if value is not None}
    if billing not in CHAT:
        if said:
            flag = dict(Ways.names())[next(iter(said))]
            raise Refusal(f"{flag} is for --billing {' or '.join(CHAT)}: Claude Code has its own")
        return None
    known = KNOWN.get(llm)
    if known and effort not in known.efforts:
        raise Refusal(f"{llm} takes --effort {', '.join(known.efforts)}, and not {effort}")
    ways = Ways.of(flown) if flown else ways_of(llm)
    if not ways.points_in:  # an older version began that folder, and did not write it down
        ways = dataclasses.replace(ways, points_in=ways_of(llm).points_in)
    return dataclasses.replace(ways, **said)


def _program(
    claude: str | None, billing: str, own_sign_in: bool, api: str
) -> tuple[tuple[str, ...], str]:
    """Claude Code's command and its version, and neither where it has no part."""
    if billing not in CHAT:
        if api:
            raise Refusal(f"--api is for --billing {' or '.join(CHAT)}: Claude Code has its own")
        words = _claude(claude)
        try:
            return words, claude_version(words)
        except ValueError as e:
            raise Refusal(str(e)) from e
    if claude or own_sign_in:
        flag = "--claude" if claude else "--own-sign-in"
        raise Refusal(f"{flag} is Claude Code's, which has no part in --billing {billing}")
    if api and not re.fullmatch(
        r"https://[^\s/?#@]+(/[^\s?#@]*)?|http://(127\.0\.0\.1|localhost)(:\d+)?(/[^\s?#@]*)?", api
    ):
        raise Refusal(
            f"--api takes an https address with no sign-in in it, or one of this computer's own, "
            f"since the key goes there: {api!r} is neither"
        )
    return (), ""


def _settings(args: argparse.Namespace, there: Mapping[str, Any], recipe: Recipe) -> dict[str, Any]:
    """Everything an experiment freezes, as this start would have it."""
    engine = dict(there.get("engine") or {})
    if args.engine:
        engine["command"], engine["env"] = engine_of(args.engine)
        engine.setdefault("cwd", "")
    elif not engine:
        raise Refusal(
            "--engine is the command that runs episodes: RoboLab's Python and the bridge's "
            "run.py, or `world` for the small world of this package"
        )
    if args.engine_env:
        engine["env"] = {**engine["env"], **_pairs(args.engine_env)}
    if args.engine_cwd:
        engine["cwd"] = str(args.engine_cwd.resolve())

    tasks, drawn = _tasks(args, there)
    part = _part(args, there, tasks)

    def of(name: str, default: Any) -> Any:
        given = getattr(args, name)
        return there.get(name, default) if given is None else given

    return {
        "llm": recipe.llm,
        "effort": recipe.effort,
        "claude_code": recipe.claude_code,
        "prompt_sha256": text_hash(recipe.prompt),
        "glotfile_sha256": text_hash(_text(recipe.glotfile, "the task contract", "--glotfile")),
        "verbs": allowed_by(recipe.glotfile or CONTRACT),
        "action_space": of("action_space", ACTION_SPACE),
        "init_pose_noise": _noise(args, there),
        "seed": of("seed", 0),
        "tasks": part_of(tasks, part["number"], part["of"]) if part else tasks,
        **({"part": part} if part else {}),
        "draw": drawn,
        "episodes": of("episodes", EPISODES),
        "practice": bool(args.practice or there.get("practice")),
        "roboglot": _roboglot(args),
        "python": {"version": platform.python_version(), "packages": installed()},
        "robolab": {"commit": _robolab(args, there)},
        "engine": engine,
        "session": recipe.said(),
        "session_minutes": float(of("session_minutes", SESSION_MINUTES)),
    }


def _tasks(
    args: argparse.Namespace, there: Mapping[str, Any]
) -> tuple[list[str], dict[str, int] | None]:
    """The tasks in the order they are flown, and how they were drawn where they were. Of a part
    they are those of the whole run."""
    if not args.tasks and args.tasks_file is None:
        if there:
            return whole_of(there)["tasks"], there["draw"]
        raise Refusal("no task was named: --tasks A B, or --tasks-file FILE with one a line")
    named = tasks_from(args.tasks or (), args.tasks_file)
    seed, skip = args.task_shuffle_seed, args.task_draw_skip
    if seed is not None:
        return draw(named, seed, args.task_draw, skip), {
            "seed": seed,
            "skip": skip,
            "of": len(named),
        }
    if args.task_draw is not None or skip:
        raise Refusal("a draw needs --task-shuffle-seed, or nobody can draw it again")
    return named, None


def _part(
    args: argparse.Namespace, there: Mapping[str, Any], whole: list[str]
) -> dict[str, Any] | None:
    """Which part of these tasks this experiment flies, or none where it flies all of them."""
    kept = there.get("part")
    given = args.part or (kept and (kept["number"], kept["of"]))
    return {"number": given[0], "of": given[1], "whole": whole} if given else None


def _noise(args: argparse.Namespace, there: Mapping[str, Any]) -> list[float]:
    given = args.init_pose_noise
    if given is not None and len(given) > 2:
        raise Refusal("--init-pose-noise takes metres and, if you like, degrees: two at most")
    if given is None:
        given = [] if args.default_layouts else there.get("init_pose_noise")
    if given is None:
        raise Refusal(
            "say which layouts are flown: --init-pose-noise X [DEGREES] for practice, or "
            "--default-layouts for the ones that are scored, which are flown once, in the "
            "official run"
        )
    return [float(value) for value in given]


def _roboglot(args: argparse.Namespace) -> dict[str, str]:
    import roboglot

    where = Path(roboglot.__file__).resolve().parent
    return {
        "version": roboglot.__version__,
        "commit": args.roboglot_commit or commit_of(where),
        "code_sha256": Code().hash(),
    }


def _robolab(args: argparse.Namespace, there: Mapping[str, Any]) -> str:
    if args.robolab is not None:
        commit = commit_of(args.robolab)
        if not commit:
            raise Refusal(f"{args.robolab} is no checkout git can read the commit of")
        return commit
    return args.robolab_commit or str((there.get("robolab") or {}).get("commit", ""))


def engine_of(text: str) -> tuple[list[str], dict[str, str]]:
    """What `--engine` says: a command, and what its environment needs. `world` is the small one
    of this package."""
    words = command_of(text, "--engine")
    if words[0] != "world":
        return words, {}
    command, env = world()
    return [*command, *words[1:]], env


def command_of(text: str, flag: str) -> list[str]:
    """A command given as one flag: words as a shell splits them, or a JSON list of them."""
    try:
        if text.lstrip().startswith("["):
            words = json.loads(text)
        elif sys.platform == "win32":
            # a shell's rules would take the backslashes out of every path
            words = [word.strip('"') for word in shlex.split(text, posix=False)]
        else:
            words = shlex.split(text)
    except ValueError as e:
        raise Refusal(f"{flag} is not a command: {e}") from e
    if not words or not all(isinstance(word, str) and word for word in words):
        raise Refusal(f"{flag} is not a command: {text!r}")
    return words


def _pairs(given: Sequence[str]) -> dict[str, str]:
    pairs = {}
    for one in given:
        name, there, value = one.partition("=")
        if not name or not there:
            raise Refusal(f"--engine-env takes NAME=VALUE, not {one!r}")
        pairs[name] = value
    return pairs


def _claude(given: str | None) -> tuple[str, ...]:
    """Claude Code's program, by its whole path, since each session starts in a folder of its
    own."""
    words = command_of(given, "--claude") if given else ["claude"]
    found = shutil.which(words[0])
    if found is None:
        raise Refusal(f"{words[0]} is no program here: install Claude Code, or name it by --claude")
    if found.lower().endswith((".cmd", ".bat")):
        raise Refusal(
            f"{found} is a batch file, and Windows would read the pilot's prompt as commands on "
            "the way through it. Name claude.exe itself by --claude"
        )
    return (os.path.abspath(found), *words[1:])


def _text(path: Path | None, what: str, flag: str) -> str:
    assert path is not None
    try:
        text = path.read_text("utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError) as e:
        raise Refusal(f"cannot read {what} from {path}: {e}. {flag} names another") from e
    if not text.strip():
        raise Refusal(f"{path} is empty, and it is {what}")
    return text


def _shown(
    recipe: Recipe,
    folder: Path,
    asked: Mapping[str, Any],
    practice: Sequence[str],
    changed: Sequence[str],
) -> list[str]:
    """One episode's session as it would be started. The environment is told by its names, and no
    value of this shell's own is looked at, so there is nothing secret in it."""
    air = Air(folder / "ID")
    signs_in = SIGN_IN_NAMES[list(BILLINGS).index(recipe.billing)]
    folder_of = {} if recipe.by_chat else {"CLAUDE_CONFIG_DIR": str(air.config)}
    ours = {**folder_of, signs_in: "<this shell's>"}
    given = {**({} if recipe.own_sign_in else ours), **recipe.settings()}
    kept = sorted(name for name in passed_on(os.environ) if name not in given)
    first = "<the task's instruction>"
    command = recipe.command(air, first, "<a new id>", resume=False)
    command[command.index("--system-prompt") + 1] = f"<the {len(recipe.prompt)} characters of it>"
    told = [
        "told         on its standard input, which stays open for as long as it flies:",
        f"  {message(first).decode('ascii').strip()}",
        "and each time it stops while its episode runs, with the seconds left for the N:",
        f"  {message(SEND_ON).decode('ascii').strip()}",
    ]
    missing = recipe.sign_in_missing(os.environ)
    if practice and not asked["practice"]:
        missing = missing or "it can be no entry for the leaderboard's form, and --practice says so"
    if changed:
        words = "this experiment was frozen with other settings:\n  " + "\n  ".join(changed)
        missing = missing or words
    return [
        "settings",
        json.dumps(asked, indent=2, ensure_ascii=False),
        "",
        *([*_practice(practice), ""] if practice or asked["practice"] else []),
        f"started in   {air.work}",
        "command      " + shlex.join(command),
        *(told if recipe.send_on else []),
        "",
        "robot.json   " + json.dumps(recipe.servers(air, "127.0.0.1:PORT/EPISODE"), indent=2),
        "",
        "environment",
        *(f"  {name}={value}" for name, value in given.items()),
        f"  and of this shell's own: {', '.join(kept)}",
        *([] if missing is None else ["", f"it would not start: {missing}"]),
    ]


# ── the others ────────────────────────────────────────────────────────────────────────────────


def _status(args: argparse.Namespace) -> int:
    from .status import survey, table

    said = survey(Experiment.load(args.experiment.resolve()), args.groups)
    for line in [json.dumps(said, indent=2)] if args.json else table(said):
        _say(line)
    return DONE


def _timing(args: argparse.Namespace) -> int:
    from .timing import measure, table

    said = measure(Experiment.load(args.experiment.resolve()))
    for line in [json.dumps(said, indent=2)] if args.json else table(said):
        _say(line)
    return DONE


def _compare(args: argparse.Namespace) -> int:
    from .compare import survey, table

    said = survey(Experiment.load(args.a.resolve()), Experiment.load(args.b.resolve()))
    for line in [json.dumps(said, indent=2)] if args.json else table(said):
        _say(line)
    return DONE


def _join(args: argparse.Namespace) -> int:
    from .join import join, table

    for line in table(join(args.out.resolve(), [part.resolve() for part in args.parts])):
        _say(line)
    return DONE


def _pack(args: argparse.Namespace) -> int:
    from .pack import pack, without_videos

    said = {
        name: value
        for name in ("results_link", "sim_gpu", "isaac_version")
        if (value := getattr(args, name))
    }
    out = args.out.resolve()
    experiment = Experiment.load(args.experiment.resolve())
    answers = pack(experiment, out, said, rehearsal=args.rehearsal, groups=args.groups)
    numbers = answers["numbers"]
    _say(f"{numbers['successes']} of {numbers['episodes']} episodes succeeded")
    for name, group in numbers["groups"].items():
        _say(f"tasks {name}: {group['successes']} of {group['episodes']}")
    if bare := without_videos(out):
        more = f" and {len(bare) - 20} more" if len(bare) > 20 else ""
        _say(
            f"{len(bare)} of {numbers['episodes']} episodes lack one of RoboLab's two videos, or "
            f"it breaks off: {', '.join(bare[:20])}{more}"
        )
    if why := answers.get("not_to_be_sent"):
        _say(f"packed into {out}, and it is not to be sent: {'; '.join(why)}")
    else:
        _say(f"packed into {out}: read form.md there before anything is sent")
    return DONE


def _probe(args: argparse.Namespace) -> int:
    from .probe import probe, table

    recipe = _session_recipe(
        args,
        llm=args.llm,
        effort=args.effort,
        prompt=args.pilot_prompt,
        glotfile=None,
        robot=args.robot,
        billing=args.billing or "subscription",
        own_sign_in=args.own_sign_in,
        wait_s=600.0,
        send_on=args.send_on,
        api=args.api or "",
    )
    base = dict(os.environ)
    missing = recipe.sign_in_missing(base) or too_long(recipe)
    if missing:
        raise Refusal(missing)
    folder = args.folder or Path(tempfile.mkdtemp(prefix="roboglot-robolab-probe-"))
    try:
        said = probe(recipe, folder.resolve(), base)
    finally:
        if args.folder is None:
            shutil.rmtree(folder, ignore_errors=True)
    for line in [json.dumps(said, indent=2)] if args.json else table(said):
        _say(line)
    return DONE if said["fit"] else WRONG


# ── the flags ─────────────────────────────────────────────────────────────────────────────────


def _whole(least: int, most: int | None = None) -> Callable[[str], int]:
    def number(text: str) -> int:
        value = int(text)
        if value < least:
            raise argparse.ArgumentTypeError(f"{value} is below {least}")
        if most is not None and value > most:
            raise argparse.ArgumentTypeError(f"{value} is above {most}")
        return value

    return number


def _above_zero(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"{text} is not above 0")
    return value


def _not_below_zero(text: str) -> float:
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError(f"{text} is below 0")
    return value


def _share(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is no share: 0.9 is nine tenths")
    return value


def _from_to(least: float, most: float) -> Callable[[str], str]:
    """A number, in the one way in which it is written down: 1 is no other setting than 1.0."""

    def number(text: str) -> str:
        if not least <= float(text) <= most:
            raise argparse.ArgumentTypeError(f"{text} is not from {least:g} to {most:g}")
        return str(float(text))

    return number


def _which(text: str) -> tuple[int, int]:
    number, _, of = text.partition("/")
    if not (number.isdecimal() and of.isdecimal() and 1 <= int(number) <= int(of) > 1):
        raise argparse.ArgumentTypeError(f"{text} is no part: 1/2 is the first of two")
    return int(number), int(of)


GROUPS = (
    "tell success apart for groups of the tasks too: the first N that a draw by SEED gives "
    "(--task-shuffle-seed), the next N, and so on"
)


def parser() -> argparse.ArgumentParser:
    asked = argparse.ArgumentParser(
        prog="roboglot-robolab",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = asked.add_subparsers(required=True, metavar="COMMAND")

    run = commands.add_parser("run", help="fly an experiment, or go on with one")
    run.set_defaults(do=_run)
    run.add_argument("experiment", type=Path, help="the folder that holds everything of it")
    run.add_argument(
        "--max-sessions",
        type=_whole(1),
        required=True,
        metavar="N",
        help="how many sessions this start may begin, so that nobody starts a thousand by mistake",
    )
    run.add_argument("--dry-run", action="store_true", help="show what would fly, start nothing")
    _frozen_flags(run)
    _free_flags(run)

    for name, do, words in (
        ("status", _status, "whether all is well, and what is done, running and left"),
        ("timing", _timing, "the form's two times"),
    ):
        reads = commands.add_parser(name, help=words)
        reads.set_defaults(do=do)
        reads.add_argument("experiment", type=Path)
        reads.add_argument("--json", action="store_true")
        if do is _status:
            reads.add_argument("--groups", metavar="SEED:N,N,...", help=GROUPS)

    compare = commands.add_parser(
        "compare", help="hold two rounds of the same tasks against each other, episode by episode"
    )
    compare.set_defaults(do=_compare)
    compare.add_argument("a", type=Path, metavar="A", help="the folder of one of them")
    compare.add_argument("b", type=Path, metavar="B", help="the folder of the other")
    compare.add_argument("--json", action="store_true")

    join = commands.add_parser(
        "join", help="make one run of its parts, which `run --part` flew on several computers"
    )
    join.set_defaults(do=_join)
    join.add_argument("out", type=Path, help="a new folder")
    join.add_argument("parts", type=Path, nargs="+", metavar="PART", help="the folder of each")

    pack = commands.add_parser("pack", help="write the submission, or say why there is none")
    pack.set_defaults(do=_pack)
    pack.add_argument("experiment", type=Path)
    pack.add_argument("out", type=Path, help="a new folder")
    pack.add_argument(
        "--rehearsal",
        action="store_true",
        help="pack a whole experiment that may not be sent, such as one of the small world, and "
        "say so in it",
    )
    pack.add_argument("--groups", metavar="SEED:N,N,...", help=GROUPS)
    pack.add_argument("--results-link", metavar="URL", help="where the output can be downloaded")
    pack.add_argument("--sim-gpu", metavar="NAME", help="the simulator's GPU")
    pack.add_argument("--isaac-version", metavar="TEXT", help="as the form lists it")

    probe = commands.add_parser(
        "probe", help="start one session that calls nothing, and show what it opens with"
    )
    probe.set_defaults(do=_probe)
    _session_flags(probe)
    probe.add_argument("--robot", default="robolab:mock", metavar="ROBOT")
    probe.add_argument("--folder", type=Path, help="keep its record here")
    probe.add_argument("--json", action="store_true")
    return asked


def _session_flags(asked: argparse._ActionsContainer) -> None:
    asked.add_argument("--llm", metavar="NAME", help="the LLM's full name, never an alias")
    asked.add_argument("--effort", choices=EFFORTS)
    asked.add_argument(
        "--pilot-prompt", type=Path, metavar="FILE", help="its system prompt (default: ours)"
    )
    asked.add_argument("--claude", metavar="COMMAND", help="Claude Code, where it is not `claude`")
    asked.add_argument("--roboglot", metavar="COMMAND", help="Roboglot, where it is not this one")
    asked.add_argument(
        "--billing",
        choices=tuple(BILLINGS),
        help="who pays: subscription signs in with CLAUDE_CODE_OAUTH_TOKEN (the default), "
        "api with ANTHROPIC_API_KEY, and nebius with NEBIUS_API_KEY, each from this shell's "
        "environment. With nebius an LLM of Nebius Token Factory flies, without Claude Code",
    )
    asked.add_argument(
        "--api",
        metavar="URL",
        help=f"where that LLM answers, by OpenAI's Chat Completions API (default: "
        f"{APIS['nebius']})",
    )
    _ways_flags(asked)
    asked.add_argument(
        "--own-sign-in",
        action="store_true",
        help="use the sign-in Claude Code has on this computer, for trying things out",
    )
    asked.add_argument(
        "--send-on",
        action="store_true",
        help="for practice: tell a pilot that stops while its episode runs that it runs on, up to "
        "three times in a row without a move or a wait in between. By default it has stopped, "
        "since what it is told so says that the success check has not passed",
    )


def _ways_flags(asked: argparse._ActionsContainer) -> None:
    """How an LLM of `CHAT` is asked, each by the name that it has in `llms.Ways`."""
    asked.add_argument(
        "--points-in",
        choices=UNITS,
        help="what that LLM counts a pixel in, which `probe` finds out. This and the six below "
        "are known of some LLMs (`llms.KNOWN`), and need not be said of those",
    )
    asked.add_argument(
        "--pictures", type=_whole(1), metavar="N", help="the most pictures in one request to it"
    )
    asked.add_argument(
        "--pictures-in",
        choices=PLACES,
        help="where they stand: in the answers of the tools, or in a message after them",
    )
    asked.add_argument(
        "--picture-quality",
        type=_whole(1, 95),
        metavar="N",
        help="the JPEG quality to save them at again, for a service that turns large ones down",
    )
    asked.add_argument(
        "--temperature", type=_from_to(0, 2), metavar="X", help="how freely its answers are drawn"
    )
    asked.add_argument(
        "--top-p", type=_from_to(0, 1), metavar="X", help="and from what share of the likeliest"
    )
    asked.add_argument(
        "--longest-answer",
        type=_whole(1),
        metavar="TOKENS",
        help="the most tokens of one of its answers, its thinking among them",
    )


def _frozen_flags(run: argparse.ArgumentParser) -> None:
    asked = run.add_argument_group(
        "frozen at the first start", "a later start takes them from the folder, or has to agree"
    )
    _session_flags(asked)
    asked.add_argument(
        "--glotfile",
        type=Path,
        help="the task contract (default: the package's). The prompt has the cards of the verbs "
        "that it allows and no others",
    )
    asked.add_argument(
        "--robot", metavar="ROBOT", help="Roboglot's name for the robot (default: robolab:sim)"
    )
    asked.add_argument(
        "--engine",
        metavar="COMMAND",
        help="what runs episodes, as one quoted command or a JSON list of its words; `world` is "
        "the small world",
    )
    asked.add_argument("--engine-cwd", type=Path, metavar="DIR", help="the folder it is run in")
    asked.add_argument(
        "--engine-env", action="append", metavar="NAME=VALUE", help="and what it finds set there"
    )
    asked.add_argument("--tasks", nargs="+", metavar="TASK")
    asked.add_argument("--tasks-file", type=Path, metavar="FILE", help="one task a line")
    asked.add_argument(
        "--task-shuffle-seed", type=int, metavar="S", help="fly them in the order S decides"
    )
    asked.add_argument("--task-draw", type=_whole(1), metavar="N", help="and only N of them")
    asked.add_argument(
        "--task-draw-skip",
        type=_whole(0),
        default=0,
        metavar="M",
        help="after the first M: --task-draw 40, and --task-draw 24 --task-draw-skip 40 of the "
        "same seed, have no task in common",
    )
    asked.add_argument(
        "--part",
        type=_which,
        metavar="N/M",
        help="fly part N of M of these tasks, every Mth from the Nth on, and leave the others "
        "to other computers. Once all parts are flown, `join` makes one run of them",
    )
    asked.add_argument(
        "--episodes", type=_whole(1), metavar="N", help=f"runs of each task (default: {EPISODES})"
    )
    asked.add_argument(
        "--action-space", choices=("joint", "abs_ik"), help=f"default: {ACTION_SPACE}"
    )
    layouts = asked.add_mutually_exclusive_group()
    layouts.add_argument(
        "--init-pose-noise",
        type=_not_below_zero,
        nargs="+",
        metavar="X",
        help="practice layouts: metres, and degrees of yaw if you like",
    )
    layouts.add_argument(
        "--default-layouts", action="store_true", help="the layouts that are scored"
    )
    asked.add_argument("--seed", type=_whole(0), help="the simulator's (default: 0, as its own)")
    asked.add_argument(
        "--air",
        type=Path,
        metavar="DIR",
        help="make the sessions' empty folders in here and not in the experiment's. The LLM is "
        "told the path of its folder beside every picture, so give one whose name tells nothing",
    )
    asked.add_argument(
        "--practice",
        action="store_true",
        help="call it practice, which it stays: whatever can be no entry for the leaderboard's "
        "form is refused without this",
    )
    asked.add_argument(
        "--session-minutes",
        type=_above_zero,
        metavar="M",
        help="how long the robot may stand and wait for one session, outages left out "
        f"(default: {SESSION_MINUTES:g})",
    )
    commit = asked.add_mutually_exclusive_group()
    commit.add_argument("--robolab", type=Path, metavar="DIR", help="RoboLab's checkout")
    commit.add_argument("--robolab-commit", metavar="SHA", help="or its commit, where it is not")
    asked.add_argument("--roboglot-commit", metavar="SHA", help="where git cannot say it")


def _free_flags(run: argparse.ArgumentParser) -> None:
    asked = run.add_argument_group("free at every start")
    asked.add_argument(
        "--slots", type=_whole(1), default=1, metavar="N", help="engines at once (default: 1)"
    )
    asked.add_argument(
        "--stop-at-utilization",
        type=_share,
        default=0.9,
        metavar="SHARE",
        help="begin no session once this share of a usage limit is used (default: 0.9)",
    )
    asked.add_argument(
        "--when-limited",
        choices=("stop", "wait"),
        default="stop",
        help="and then stop, or wait for the reset (default: stop)",
    )
    asked.add_argument(
        "--max-wait-hours",
        type=_not_below_zero,
        default=6.0,
        metavar="H",
        help="how long one episode may wait for a limit or an outage (default: 6)",
    )
    asked.add_argument(
        "--engine-start-minutes",
        type=_above_zero,
        default=START_S / 60,
        metavar="M",
        help=f"how long an engine may take to be ready (default: {START_S / 60:g})",
    )
    asked.add_argument("--keep-pictures", action="store_true", help="keep what the pilot saw")
    asked.add_argument(
        "--keep-free-gb",
        type=_not_below_zero,
        default=KEEP_FREE_GB,
        metavar="GB",
        help="begin no session with less than this left on the disk, since a full one ends every "
        f"engine with its episode in the air (default: {KEEP_FREE_GB:g})",
    )
    clocks = Options(max_sessions=1)
    for name, what in (
        ("grace_s", "how long a session may talk on once its episode is over"),
        ("silent_s", "how long it may say nothing before its connection counts as lost"),
        ("still_s", "how long an engine may show no change that is not the pilot's to make"),
        ("poll_s", "how often everything is looked at"),
    ):
        default = getattr(clocks, name)
        asked.add_argument(
            "--" + name.replace("_", "-"),
            type=_above_zero,
            default=default,
            metavar="S",
            help=f"{what} (default: {default:g})",
        )
    asked.add_argument(
        "--backoff-s",
        type=_above_zero,
        nargs="+",
        default=list(clocks.backoff_s),
        metavar="S",
        help="how long to wait after each outage in a row that names no end, and before another "
        "session is started where one could not act",
    )


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    args = parser().parse_args(argv)
    try:
        return int(args.do(args))
    except (Refusal, LedgerError, RowError, OSError) as e:  # as where a disk is full
        sys.stderr.write(f"roboglot-robolab: {e}\n")
        return REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
