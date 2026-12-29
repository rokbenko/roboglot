"""An experiment: one folder, and the settings that no later start may change.

    experiment.json     what is frozen at the first start
    pilot.md, contract.glot   the prompt and the task contract every session is flown with
    ledger.jsonl        what was flown (`ledger.py`)
    runner.lock         held by the one runner there may be
    stop                make this file and the runner finishes what is in the air and leaves
    slots/<n>/<task>/   the engine's: `output/` is RoboLab's own, with a log and the far end's log
                        for each time the engine was started
    episodes/<task>/<run>/   the pilot's: the session's stream, its stderr and how it was started
    air/<id>/           where a session flies from, unless `--air` names another place, deleted
                        once it has landed

A run is worth reporting only if every episode of it was flown the same way. So the first start
writes down everything that could make two episodes differ, and a later start that would fly with
anything else is refused with the names of what changed. The way out is a new folder.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .keeper import take_lock
from .ledger import Key, stamp

VERSION = 1
"""The layout of `experiment.json`. One of another version is refused."""

LOCK_S = 3.0
"""How long a runner tries for the lock: `status` holds it for a moment to see whether it is
free."""


class Refusal(Exception):
    """Something is not done, with what is wrong and what to do about it."""


@dataclass(frozen=True)
class Experiment:
    """The folder and what is frozen in it."""

    root: Path
    frozen: dict[str, Any] = field(default_factory=dict)

    # ── what is where ────────────────────────────────────────────────────────────────────────

    @property
    def path(self) -> Path:
        return self.root / "experiment.json"

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.jsonl"

    def air(self, elsewhere: Path | None = None) -> Path:
        """Where the folders are that the sessions fly from, and nothing else: in here, or in one
        that is this experiment's alone in the place that `--air` names. The LLM is told that path
        beside every picture it gets, and the name of the experiment is in the first."""
        if elsewhere is None:
            return self.root / "air"
        return elsewhere.resolve() / hashlib.sha256(str(self.root).encode()).hexdigest()[:8]

    @property
    def stop_file(self) -> Path:
        return self.root / "stop"

    @property
    def prompt(self) -> Path:
        return self.root / "pilot.md"

    @property
    def contract(self) -> Path:
        return self.root / "contract.glot"

    def keep(self, prompt: str, contract: str) -> None:
        """Puts the two texts that were frozen by their hashes into the folder. A session is given
        the contract from here, and a person finds here what was flown."""
        _write_whole(self.prompt, prompt)
        _write_whole(self.contract, contract)

    def episode(self, key: Key) -> Path:
        """Where the pilot's record of one episode is."""
        return self.root / "episodes" / key[0] / str(key[1])

    # ── what is frozen ───────────────────────────────────────────────────────────────────────

    @property
    def tasks(self) -> list[str]:
        return list(self.frozen["tasks"])

    @property
    def episodes(self) -> int:
        """How many runs of each task there are."""
        return int(self.frozen["episodes"])

    @property
    def keys(self) -> list[Key]:
        return [(task, run) for task in self.tasks for run in range(self.episodes)]

    @property
    def id(self) -> str:
        """The settings in one word: the ledger's first line has it, so neither file can be
        paired with another experiment's."""
        return hashlib.sha256(_canonical(self.frozen)).hexdigest()

    @classmethod
    def load(cls, root: Path) -> Experiment:
        path = root / "experiment.json"
        try:
            said = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            raise Refusal(
                f"{root} holds no experiment.json: `roboglot-robolab run` makes one"
            ) from None
        except ValueError as e:
            raise Refusal(f"{path} is not JSON: {e}") from e
        if not isinstance(said, dict) or said.get("version") != VERSION:
            raise Refusal(f"{path} is of a layout this version does not read")
        found = cls(root, dict(said["frozen"]))
        if said.get("id") != found.id:
            raise Refusal(
                f"{path} was changed after it was frozen: its settings no longer give its id. "
                "Put the file back as it was, or start another experiment in a new folder"
            )
        return found

    @classmethod
    def freeze(cls, root: Path, asked: Mapping[str, Any]) -> Experiment:
        """The experiment in `root`: made with these settings where there is none, and held to
        them where there is."""
        if (root / "experiment.json").exists():
            there = cls.load(root)
            changed = differences(there.frozen, asked)
            if changed:
                raise Refusal(
                    "this experiment was frozen with other settings, and episodes flown two ways "
                    "are not one result:\n  "
                    + "\n  ".join(changed)
                    + "\nGo on with the settings it has, or start another in a new folder"
                )
            return there
        made = cls(root, json.loads(_canonical(asked)))
        if made.ledger.exists():
            raise Refusal(f"{root} has a ledger and no experiment.json: that is not a new folder")
        root.mkdir(parents=True, exist_ok=True)
        _write_whole(
            made.path,
            json.dumps(
                {
                    "version": VERSION,
                    "id": made.id,
                    "frozen_at": stamp(time.time()),
                    "frozen": made.frozen,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
        )
        return made

    @contextmanager
    def held(self) -> Iterator[None]:
        """The folder, for one runner at a time. A dead runner holds nothing."""
        by = time.monotonic() + LOCK_S
        while (fd := take_lock(self.root / "runner.lock")) is None:
            if time.monotonic() > by:
                raise Refusal(f"another runner is flying {self.root}: one at a time")
            time.sleep(0.1)
        try:
            yield
        finally:
            os.close(fd)

    def busy(self) -> bool:
        """Whether a runner holds the folder now."""
        fd = take_lock(self.root / "runner.lock")
        if fd is not None:
            os.close(fd)
        return fd is None


def _canonical(said: Mapping[str, Any]) -> bytes:
    return json.dumps(said, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _write_whole(path: Path, text: str) -> None:
    """A file that is there whole or not at all, and is on the disk when this returns."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def apart(
    one: Mapping[str, Any], other: Mapping[str, Any], under: str = ""
) -> Iterator[tuple[str, Any, Any]]:
    """What is not the same in two sets of settings: its name, and what it is in each. A command's
    flags are told one by one, since nobody finds the one that differs in a line of them all."""
    for name in sorted({*one, *other}):
        old, new = one.get(name), other.get(name)
        if isinstance(old, dict) and isinstance(new, dict):
            yield from apart(old, new, f"{under}{name}.")
        elif old != new:
            # the same flags in another order are another command, and are told as a whole
            if (was := _flags(old)) != (now := _flags(new)) and was and now:
                yield from apart(was, now, f"{under}{name} ")
            else:
                yield f"{under}{name}", old, new


def _flags(said: Any) -> dict[str, str]:
    """The flags of a command, each with what is behind it, or nothing where this is no such
    list."""
    found: dict[str, list[str]] = {}
    for word in said if isinstance(said, list) else []:
        if isinstance(word, str) and word.startswith("--"):
            behind = found.setdefault(word, [])
        elif not found:
            return {}
        else:
            behind.append(str(word))
    return {name: " ".join(words) for name, words in found.items()}


def differences(there: Mapping[str, Any], asked: Mapping[str, Any]) -> list[str]:
    """What a start asks for that its folder does not have, a line each, by name."""
    return [
        f"{name}: it has {_short(old)}, and this start has {_short(new)}"
        for name, old, new in apart(there, json.loads(_canonical(asked)))
    ]


def allowed_by(glotfile: Path) -> list[str]:
    """The verbs that a task contract lets the pilot run."""
    from roboglot.glotfile.parser import GlotParseError, load_glot

    try:
        return list(load_glot(glotfile).frontmatter.verbs.allow)
    except GlotParseError as e:
        raise Refusal(f"the task contract {glotfile} is none: {e}") from e


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 100 else f"{text[:97]}..."


# ── the tasks ─────────────────────────────────────────────────────────────────────────────────


def tasks_from(given: Sequence[str], file: Path | None) -> list[str]:
    """The tasks named on the command line or in a file, one a line, `#` beginning a comment."""
    if given and file is not None:
        raise Refusal("give the tasks by --tasks or by --tasks-file, not by both")
    names = list(given)
    if file is not None:
        try:
            lines = file.read_text("utf-8").splitlines()
        except OSError as e:
            raise Refusal(f"cannot read the tasks from {file}: {e}") from e
        names = [name for line in lines if (name := line.split("#", 1)[0].strip())]
    if not names:
        raise Refusal("no task was named: --tasks A B, or --tasks-file FILE with one a line")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise Refusal(f"named twice: {', '.join(twice)}")
    # a task is a folder's name here and in RoboLab's output
    odd = [name for name in names if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", name)]
    if odd:
        raise Refusal(f"not a task's name: {', '.join(odd)}")
    return names


def draw(tasks: Iterable[str], seed: int, count: int | None, skip: int = 0) -> list[str]:
    """`count` of the tasks after the first `skip`, in an order the seed alone decides.

    The order is that of each name's hash with the seed, so it does not depend on how the tasks
    were listed, on this Python's random numbers or on this computer. Practice takes the first 40
    of a seed's order, and Gate B takes 24 of the rest by skipping those 40."""
    order = sorted(tasks, key=lambda task: hashlib.sha256(f"{seed}:{task}".encode()).digest())
    chosen = order[skip : None if count is None else skip + count]
    if not chosen or (count is not None and len(chosen) < count):
        raise Refusal(
            f"{len(order)} tasks were named, and that is too few to skip {skip} and draw {count}"
        )
    return chosen


def groups_of(tasks: Sequence[str], said: str) -> dict[str, list[str]]:
    """The groups that `SEED:N,N,...` cuts the tasks into, in the order that the seed decides
    (`draw`): the first N of them, the next N, and so on. Every task is in one of them.

    So practice and the scored run are told apart by the same words that drew the practice."""
    found = re.fullmatch(r"(-?\d+):(\d+(?:,\d+)*)", said.strip())
    if found is None:
        raise Refusal(f"groups are given as SEED:N,N,..., such as 7:40,24,56, and not as {said!r}")
    sizes = [int(size) for size in found[2].split(",")]
    if 0 in sizes or sum(sizes) != len(tasks):
        raise Refusal(
            f"the groups of {said} have {sum(sizes)} tasks, and this experiment has {len(tasks)}: "
            "each of its tasks has to be in one of them"
        )
    left = draw(tasks, int(found[1]), None)
    groups, before = {}, 0
    for size in sizes:
        groups[f"{before + 1} to {before + size}"] = left[before : before + size]
        before += size
    return groups


def part_of(tasks: Sequence[str], number: int, of: int) -> list[str]:
    """Part `number` of `of` parts of these tasks: every `of`th, from the `number`th on. So each
    part has tasks from everywhere in the list, and which ones is nobody's choice."""
    found = list(tasks[number - 1 :: of])
    if not found:
        raise Refusal(f"part {number} of {of} has no task: there are {len(tasks)} in all")
    return found


def whole_of(frozen: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of the run that these are a part of (`--part`), with all of its tasks, or these
    themselves where they are the whole."""
    whole = {name: value for name, value in frozen.items() if name != "part"}
    return {**whole, "tasks": frozen["part"]["whole"]} if frozen.get("part") else whole


# ── what was flown with ───────────────────────────────────────────────────────────────────────


CHANGES = "+changes"
"""What follows a commit where the files flown were not that commit's."""


def same_commit(one: str, other: str) -> bool:
    """Whether two words for a commit, either of which may be short, stand for the same files."""
    a, b = one.removesuffix(CHANGES), other.removesuffix(CHANGES)
    alike = bool(a and b) and (a.startswith(b) or b.startswith(a))
    return alike and one.endswith(CHANGES) == other.endswith(CHANGES)


def commit_of(folder: Path) -> str:
    """The commit a checkout is at, with `+changes` where its files are not that commit's, or
    nothing where this is no checkout."""

    def git(*asked: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(folder), *asked],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    if head is None:
        return ""
    changes = git("status", "--porcelain", "--untracked-files=no")
    return head.strip() + ("" if changes == "" else CHANGES)


FLIES = ("roboglot", "roboglot_robolab")
"""The packages whose code is between the pilot and the simulator."""
RUNNER = "roboglot_robolab/evalrun/"
STARTS = tuple(RUNNER + name for name in ("pilot.py", "chat.py", "llms.py", "pointing.py"))
"""This runner decides nothing in an episode, but for how its session is started, and for the
session itself where that is our own, with how its LLM is asked and how it names a pixel."""
BRIDGE = "bridge/robolab"
"""RoboLab's end of the wire. It is in no package, so what was installed without a checkout has
none, and the commit its engine says it is at is then all that is known of it."""
READ = (".py", ".md", ".glot", ".json", ".yaml", ".yml", ".toml")


def flies(name: str) -> bool:
    """Whether a file has a part in an episode, by its path from the package or the checkout."""
    if name.startswith(BRIDGE):
        return name.endswith((".py", ".sh"))
    return name.endswith(READ) and (name in STARTS or not name.startswith(RUNNER))


class Code:
    """The files that fly: those of the packages, and the bridge's where this is a checkout.

    A commit says what was meant to run, and their hash says what did. It is asked for again
    before every session, and all of it, about 2 MB, is read each time. A file's size and time say
    less: a change within the same tick of the clock can leave both as they were."""

    def __init__(self) -> None:
        self._roots: dict[str, str] = {}
        for package in FLIES:
            spec = importlib.util.find_spec(package)
            if spec is None or not spec.submodule_search_locations:
                raise Refusal(f"{package} is not installed beside {sys.executable}")
            self._roots[package] = next(iter(spec.submodule_search_locations))
        # CHECKOUT/robolab/src/roboglot_robolab
        bridge = Path(self._roots["roboglot_robolab"], *[os.pardir] * 3, BRIDGE).resolve()
        if (bridge / "run.py").is_file():
            self._roots[BRIDGE] = str(bridge)

    def _files(self, folder: str, inside: str) -> Iterator[tuple[str, str]]:
        with os.scandir(folder) as entries:
            found = sorted(entries, key=lambda entry: entry.name)
        for entry in found:
            name = f"{inside}/{entry.name}"
            if entry.is_dir():
                if entry.name != "__pycache__":
                    yield from self._files(entry.path, name)
            elif flies(name):
                yield name, entry.path

    def hash(self) -> str:
        whole = hashlib.sha256()
        for package, root in self._roots.items():
            for name, path in self._files(root, package):
                with open(path, "rb") as f:
                    data = f.read()
                # by its text and not its bytes, or a checkout on Windows is other code than one
                # on Linux
                whole.update(name.encode() + b"\0" + data.replace(b"\r\n", b"\n") + b"\0")
        return whole.hexdigest()


def installed(needs: Iterable[str] = ("roboglot", "roboglot-robolab")) -> dict[str, str]:
    """The version of every package these need to run, and of what those need in turn, as they are
    installed here. The two themselves are held by their files."""
    ours = set(needs)
    left, found = list(ours), dict[str, str]()
    while left:
        name = re.sub(r"[-_.]+", "-", left.pop()).lower()
        if name in found:
            continue
        try:
            about = importlib.metadata.metadata(name)
        except importlib.metadata.PackageNotFoundError:
            continue  # another system's, or another Python's
        found[name] = str(about["Version"])
        for one in about.get_all("Requires-Dist") or []:
            word = re.match(r"[A-Za-z0-9._-]+", one)
            if word is not None and not re.search(r"\bextra\s*==", one):
                left.append(word[0])
    return {name: found[name] for name in sorted(found) if name not in ours}


_ROOT = Path("/")
"""Under which Linux tells of the computer."""


def this_computer() -> dict[str, Any]:
    """What a runner's line in the ledger says of the computer it runs on: its name, with some
    letters behind it that no other of that name has, and each NVIDIA card with its memory and its
    driver. The ledger is published nowhere.

    Linux gives every installation a number. But machines that were made from one image may all have
    the image's, and one name, as GitHub's do. So the addresses of the network cards count too."""
    name = socket.gethostname()
    own: set[bytes] = set()
    cards = (_ROOT / "sys/class/net").glob("*/device")  # Docker's have an address and no device
    for told in (_ROOT / "etc/machine-id", *(card.parent / "address" for card in cards)):
        with suppress(OSError):
            own.add(told.read_bytes().strip())
    if own:
        name += "-" + hashlib.sha256(b" ".join(sorted(own))).hexdigest()[:6]
    asked = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version"]
    try:
        done = subprocess.run(
            [*asked, "--format=csv,noheader"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):  # none, or one that nobody can ask
        return {"machine": name, "cards": []}
    lines = done.stdout.decode("utf-8", "replace").splitlines() if done.returncode == 0 else []
    return {"machine": name, "cards": [line.strip() for line in lines if line.strip()]}


def text_hash(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


__all__ = [
    "Code",
    "Experiment",
    "Refusal",
    "allowed_by",
    "apart",
    "commit_of",
    "differences",
    "draw",
    "groups_of",
    "installed",
    "part_of",
    "same_commit",
    "tasks_from",
    "text_hash",
    "this_computer",
    "whole_of",
]
