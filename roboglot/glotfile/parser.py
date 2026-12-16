"""Turns a `.glot` file into a `GlotFile`, or fails loudly with a path and a reason.

The format is deliberately SKILL.md-shaped — YAML frontmatter between `---` fences, then a
Markdown body — so that people who write agent skills already know how to write a glot file.
Leading `#` comment lines above the first fence are allowed (see `tasks/fetch.glot`).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

import yaml
from pydantic import ValidationError

from roboglot.glotfile.schema import GlotFile, GlotFrontmatter

FENCE = "---"


class GlotParseError(ValueError):
    """A `.glot` file that cannot be loaded. `path` is for the human, `reason` for the log."""

    def __init__(self, reason: str, path: str | None = None) -> None:
        self.reason = reason
        self.path = path
        super().__init__(f"{path or '<text>'}: {reason}")


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"{loc}: {err['msg']}")
    return "; ".join(lines)


def split_frontmatter(text: str) -> tuple[str, str]:
    """Return (yaml_text, body). A byte-order mark, and leading blank and `#` comment lines,
    are skipped."""
    # Notepad can save UTF-8 with a byte-order mark, which plain UTF-8 decodes to a character
    # in front of the first line that `strip()` keeps, so a valid file was refused as having no
    # frontmatter. One mark at the very start is how the file was encoded, not what it says, and
    # it is dropped here rather than in `load_glot` because every caller comes through here.
    lines = text.removeprefix("\ufeff").splitlines()
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
        i += 1
    if i >= len(lines) or lines[i].strip() != FENCE:
        raise GlotParseError("missing frontmatter: file must start with a '---' fence")
    try:
        end = next(j for j in range(i + 1, len(lines)) if lines[j].strip() == FENCE)
    except StopIteration as e:
        raise GlotParseError("unterminated frontmatter: no closing '---' fence") from e
    yaml_text = "\n".join(lines[i + 1 : end])
    body = "\n".join(lines[end + 1 :]).strip("\n")
    return yaml_text, body


def parse_glot_text(text: str, path: str | None = None) -> GlotFile:
    try:
        yaml_text, body = split_frontmatter(text)
    except GlotParseError as e:
        raise GlotParseError(e.reason, path) from None
    try:
        data = yaml.safe_load(yaml_text)
    except yaml.YAMLError as e:
        raise GlotParseError(f"frontmatter is not valid YAML: {e}", path) from None
    if not isinstance(data, dict):
        raise GlotParseError("frontmatter must be a YAML mapping", path)
    try:
        frontmatter = GlotFrontmatter.model_validate(data)
    except ValidationError as e:
        raise GlotParseError(_format_validation_error(e), path) from None
    if not body.strip():
        raise GlotParseError("body is empty: a task file needs task instructions", path)
    return GlotFile(frontmatter=frontmatter, body=body, path=path)


#: A task file's endings: `.glot`, the one the repository uses, and `.task` and `.brief`,
#: which are read the same way.
SUFFIXES = (".glot", ".task", ".brief")


def bundled_tasks_dir() -> Path | None:
    """Where the starter tasks live: inside the wheel, or at the repo root in a checkout."""
    try:
        pkg_dir = Path(str(resources.files("roboglot"))) / "tasks"
    except (ModuleNotFoundError, TypeError):
        pkg_dir = None
    if pkg_dir and pkg_dir.is_dir():
        return pkg_dir
    repo_dir = Path(__file__).resolve().parents[2] / "tasks"
    return repo_dir if repo_dir.is_dir() else None


NOT_A_TASK_FILE = (
    f"no task file to read there: a task is read only from a file whose name ends in "
    f"{', '.join(SUFFIXES[:-1])} or {SUFFIXES[-1]}, or by the name of one bundled with "
    "Roboglot, so check the name and the path"
)
"""The one refusal of a path that leads to no task file Roboglot can read: a name that is no task
file's, a task file's name with nothing there, a folder, a link to anything else, and a path the
system will not judge. It is the same whichever it was. A path can come from someone other than
the person at the keyboard, an MCP client steered by text it read among them, and a refusal that
differed would tell them what is at a path the user can reach; a task loaded from any file at all
would show them part of it. It reads right to a person who mistyped a task file's name too."""

_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{n}" for port in ("COM", "LPT") for n in "0123456789¹²³"}
)
"""The names Windows keeps for its devices, with an ending or without: a stat of such a name
opens the device, a serial port among them. The list is CPython's (`ntpath.isreserved`, 3.13),
with the ports numbered 0 as well."""


def _a_windows_device(name: str) -> bool:
    """Whether Windows reads `name`, the last part of a path, as one of its devices: the part
    before its first dot, with trailing spaces dropped as Windows drops them, in any case."""
    return name.partition(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICES


def _in_the_device_namespace(path: str) -> bool:
    """Whether `path` is written in Windows' device namespace, where a name reaches a device and
    not a file: `\\\\.\\`, `\\??\\`, or `\\\\?\\` followed by anything but a drive letter's path.
    `\\\\?\\UNC\\` is a network path, like any other UNC path, and is left to the rest of the
    rule."""
    text = path.replace("/", "\\")
    if text.startswith(("\\\\.\\", "\\??\\")):
        return True
    if not text.startswith("\\\\?\\"):
        return False
    rest = text[4:]
    drive = len(rest) >= 3 and rest[0].isascii() and rest[0].isalpha() and rest[1:3] == ":\\"
    return not (drive or rest.upper().startswith("UNC\\"))


def named_as_a_task(name: str) -> bool:
    """Whether `name` ends as a task file's does (`SUFFIXES`), in any ASCII case, as Windows
    matches those letters. Only ASCII: `str.lower()` turns the Kelvin sign into a `k`, and a file
    whose name ends in it is no `.task` on any file system. A trailing dot or space is not such
    an ending, though Windows drops either when it opens the file, so `notes.txt.` is never read
    as a task. On Windows a name holding a colon names a stream inside some file, never a file of
    its own."""
    if os.name == "nt" and ":" in name:
        return False
    return any(
        name[-len(ending) :].isascii() and name[-len(ending) :].lower() == ending
        for ending in SUFFIXES
    )


def upload_name_refused(name: str) -> bool:
    """Whether the page turns away an upload of this name before it writes it: any name the
    path rule would refuse on any platform, a colon, which Windows writes as a stream inside
    another file, a device's name, and a name with a folder in it."""
    return any(c in name for c in ":/\\") or not named_as_a_task(name) or _a_windows_device(name)


def _refused_by_name(given: str, p: Path) -> bool:
    """Whether `given` is refused before the system is asked anything about it. A `..` after a
    named part: Linux and macOS look the part up before they go back, so whether the path
    loaded would say whether that folder is there. A leading `..` goes back from the folder the
    command started in, which is there. On Windows, a device's name or the device namespace,
    which a stat would open."""
    named = False
    for part in p.parts[1:] if p.anchor else p.parts:
        if part == "..":
            if named:
                return True
        else:
            named = True
    if os.name == "nt":
        return _in_the_device_namespace(given) or _a_windows_device(p.name)
    return False


def _leads_to_a_task_file(path: Path, given: str) -> None:
    """Refuse `path` unless what it leads to is a task file too, judged by the name of the file
    the system opens: a link or a junction named `x.glot` that leads to any other file is refused
    as a name that is no task file's is."""
    try:
        real = path.resolve(strict=True)
    except (OSError, RuntimeError) as e:
        # gone since it was found, or a loop of links (RuntimeError on 3.11, OSError later)
        raise GlotParseError(NOT_A_TASK_FILE, given) from e
    if not (named_as_a_task(real.name) and real.is_file()):
        raise GlotParseError(NOT_A_TASK_FILE, given)


def resolve_glot_path(name_or_path: str | os.PathLike[str]) -> Path:
    """`tasks/x.glot`, `x.glot`, or just `x`: the last two fall back to the bundled set.

    Only a task file is read, and every path that leads to none is refused in one line,
    `NOT_A_TASK_FILE`, whatever is or is not there. Some paths are refused by name before the
    system is asked anything (`_refused_by_name`). A path whose name does not end as a task
    file's is looked up among the bundled tasks and nowhere else, so nothing at that path is
    asked about. One that does is read only when the file it leads to is a task file as well
    (`_leads_to_a_task_file`). An error of the lookup, a folder the user may not search or a
    name the system finds too long, is the same refusal. A `Path` is judged by its text, as the
    same path written out is."""
    given = os.fspath(name_or_path)
    p = Path(given)
    if _refused_by_name(given, p):
        raise GlotParseError(NOT_A_TASK_FILE, given)
    try:
        if named_as_a_task(p.name) and p.is_file():
            _leads_to_a_task_file(p, given)
            return p
        bundled = bundled_tasks_dir()
        if bundled is not None:
            for candidate in (bundled / p.name, *(bundled / f"{p.name}{s}" for s in SUFFIXES)):
                if named_as_a_task(candidate.name) and candidate.is_file():
                    return candidate
    except (OSError, ValueError) as e:
        # what the system would not answer about the path says no more than a missing one
        raise GlotParseError(NOT_A_TASK_FILE, given) from e
    raise GlotParseError(NOT_A_TASK_FILE, given)


def load_glot(name_or_path: str | os.PathLike[str]) -> GlotFile:
    path = resolve_glot_path(name_or_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        # a task file the user may not read, or one gone since it was found, is refused as a
        # path with nothing there is, so the refusal does not say which it was
        raise GlotParseError(NOT_A_TASK_FILE, os.fspath(name_or_path)) from e
    except UnicodeDecodeError as e:
        # Windows PowerShell 5.1 saves UTF-16 with `>` and `Out-File`, and the decode error
        # escaped every command that reads a .glot as a traceback rather than a sentence.
        if path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff"):
            reason = (
                "saved as UTF-16, which Roboglot does not read: save it as UTF-8 (Windows "
                "PowerShell 5.1's > writes UTF-16, and Set-Content -Encoding utf8 writes UTF-8)"
            )
        else:
            reason = f"not UTF-8 (byte {e.start} is not): save it as UTF-8"
        raise GlotParseError(reason, str(path)) from None
    return parse_glot_text(text, str(path))


def list_bundled_tasks() -> list[Path]:
    bundled = bundled_tasks_dir()
    return sorted(f for s in SUFFIXES for f in bundled.glob(f"*{s}")) if bundled else []


def glot_from_goal(
    goal: str, allow: list[str], *, confirm: Sequence[str] = (), memory: bool = False
) -> GlotFile:
    """An ad-hoc task for `roboglot run --goal "..."`: the goal is the body, the contract is
    permissive-but-safe (the given allowlist, default budgets, the standard abort rules).

    `confirm` is verbs the goal allows only behind the confirm gate, which asks a person at a
    terminal before each call unless `--yes`, or a pipe or file on stdin, answers for them.
    `roboglot run --goal` passes `manipulate` there when the arm has a policy server to hand it
    to (`--policy-url`), and nothing otherwise. A learned policy driving the arm for a segment
    is no safe verb, and without this a goal run given a policy could never use it: so each
    segment goes through the confirm gate instead, a deliberate exception to the rule that a
    goal allows safe verbs alone. Empty is every goal run without a policy, whose contract is
    what it was.

    `memory` is whether the run keeps a memory, and only then does the body ask for a
    `remember`. A `--goal --no-memory` run offered its pilot no such tool and told it twice to
    call one, which at best spends a call on a refusal. A task file is its author's words and
    is left as written (ADR-0025), but this body is Roboglot's own. False is the default because
    a run's memory is off until it is handed one (`RunConfig.memory`), so a caller that forgets
    to say loses a nudge rather than sending its pilot after a tool it was never offered."""
    goal = goal.strip()
    if not goal:
        raise GlotParseError("--goal must not be empty", "<goal>")
    if "stop" not in allow:
        allow = [*allow, "stop"]
    gated = [verb for verb in dict.fromkeys(confirm) if verb]
    allow = [*allow, *(verb for verb in gated if verb not in allow)]
    frontmatter = GlotFrontmatter(
        glot=0,
        name="goal",
        description=goal[:80],
        verbs={"allow": allow, "confirm": gated},  # type: ignore[arg-type]
        success=[
            "The goal as stated is achieved, as best you can verify from the camera and state."
        ],
        abort_when=["Battery below 15%", "Same verb fails 3 times in a row"],
        persona="Practical and honest: say so when you cannot do something.",
    )
    # the words the LLM reads live in one module, and this paragraph names verbs, so it is
    # written from the allowlist granted above rather than from the duck this used to assume
    from roboglot.agent.prompts import goal_strategy

    body = f"# Task\n{goal}\n\n## Strategy\n{goal_strategy(allow, memory=memory)}"
    if memory:
        body += (
            "\n\n## Memory\n"
            "Before you declare success or failure, call `remember` once with one short fact a "
            "future run can use (where something was, what worked, what to avoid), unless the "
            "prompt already remembers it. It costs no step."
        )
    return GlotFile(frontmatter=frontmatter, body=body, path="<goal>")
