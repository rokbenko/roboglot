"""Every `roboglot` command a page tells somebody to type is one the command line takes.

A flag renamed or a subcommand moved leaves the pages that spell it wrong with nothing else on them
changing, and a reader finds out at the prompt. So each command is read off the page and handed to
the real parser, which runs nothing: `make_context` reads the options and the arguments, and stops
before the command's own code.
"""

from __future__ import annotations

import functools
import json
import re
import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.main import get_command

from roboglot.cli import app

REPO = Path(__file__).resolve().parents[1]

PAGES = [
    *(
        page
        for page in sorted((REPO / "docs").rglob("*.md"))
        if not {"adr", "design"} & set(page.relative_to(REPO).parts)
    ),
    *(REPO / name for name in ("README.md", "CONTRIBUTING.md", "RELEASING.md", "SECURITY.md")),
    *sorted(REPO.glob("adapters/*/README.md")),
    REPO / "caap" / "README.md",
    REPO / "robolab" / "README.md",
    *sorted(REPO.glob("bridge/*/README.md")),
]
"""What describes Roboglot as it is now. The ADRs, the design notes and the changelog spell the
commands of their day, and so does the trace of a logged run, whose fence says `text`."""

MEANT_TO_BE_REFUSED = {
    "robot edit NAME --field X --clear F",  # a synopsis: X stands for any field's own flag
}
"""The commands on a page that the parser refuses and should, as `_commands` gives them."""

_FENCE = re.compile(r"^([ >]*)(`{3,})([a-z]*)\s*$")
_ENV = re.compile(r"[A-Z_][A-Z0-9_]*=")
_TAKES_A_VALUE = {"--from", "--with", "--python", "--extra"}
"""uv's own options before the command it runs, whose values may say `roboglot` themselves."""


def _fences(text: str) -> Iterator[tuple[str, list[str]]]:
    """Each fenced block of a page as its language and its lines, wherever it is indented."""
    inside: tuple[str, str, str] | None = None
    lines: list[str] = []
    for line in text.splitlines():
        fence = _FENCE.match(line)
        if inside is None:
            if fence:
                inside, lines = (fence[1], fence[2], fence[3]), []
        elif fence and fence[2] == inside[1] and not fence[3]:
            yield inside[2], lines
            inside = None
        else:
            lines.append(line.removeprefix(inside[0]))


def _shell_lines(text: str) -> Iterator[str]:
    """What a page gives a shell: every line of a `bash` block, and the lines typed at a `$` in a
    capture, each with the lines a backslash carried it onto."""
    for language, lines in _fences(text):
        if language not in ("bash", "console", ""):
            continue
        whole = re.sub(r"\\\n\s*", " ", "\n".join(lines))
        for line in whole.splitlines():
            if language != "bash" and not line.startswith("$ "):
                continue
            yield line.removeprefix("$ ").strip()


def _after_the_launcher(words: list[str]) -> list[str] | None:
    """The words after `roboglot` where that is the command these run, however it is started: by
    its name or a path to it, through uv, or as what `claude mcp add` is given. Else None."""
    if words[:3] == ["claude", "mcp", "add"] and "--" in words:
        words = words[words.index("--") + 1 :]
    while words and _ENV.match(words[0]):
        words = words[1:]
    if words[:1] == ["uvx"] or words[:2] == ["uv", "run"]:
        words = words[1 if words[0] == "uvx" else 2 :]
        while words and words[0].startswith("-"):
            words = words[2 if words[0] in _TAKES_A_VALUE else 1 :]
    if not words or words[0].rsplit("/", 1)[-1] not in ("roboglot", "roboglot.exe"):
        return None
    return words[1:]


def _commands(text: str) -> Iterator[list[str]]:
    """Every `roboglot` command a page gives, as the words after its name."""
    for line in _shell_lines(text):
        if "roboglot" not in line:
            continue  # a line of something else, whose quote may close on the next
        # A path on Windows has backslashes, which a POSIX shell's reader would eat.
        lexer = shlex.shlex(line.replace("\\", "/"), posix=True, punctuation_chars="|&;")
        lexer.whitespace_split = True
        words: list[str] = []
        for word in [*lexer, ";"]:
            if set(word) - set("|&;"):
                words.append(word)
                continue
            args = _after_the_launcher(words)
            words = []
            if args is None:
                continue
            # where a shell sends the output or reads the input is nothing the command is given
            args = list(args)
            while redirect := next((n for n, a in enumerate(args) if a in ("<", ">", ">>")), None):
                del args[redirect : redirect + 2]
            yield [_unbracketed(arg) for arg in args]
    for server in re.finditer(r'"command":\s*("(?:[^"\\]|\\.)*"),\s*"args":\s*(?=\[)', text):
        given, _ = json.JSONDecoder().raw_decode(text, server.end())
        given = [json.loads(server[1]).replace("\\", "/"), *given]
        if (found := _after_the_launcher(given)) is not None:
            yield found


def _unbracketed(word: str) -> str:
    """A word without the brackets a synopsis puts round what may be left out, so that it is read
    with everything in: `[--probe]`, `[--field` and `X]` lose theirs, `<adapter>[:<backend>]` does
    not."""
    word = word.removeprefix("[")
    return word.removesuffix("]") if word.count("]") > word.count("[") else word


@functools.cache
def _root() -> Any:
    """The whole command line, built once: Typer reads every command's signature to build it, which
    takes longer than parsing every line of every page."""
    return get_command(app)


def _resolved(args: list[str]) -> tuple[Any, list[str]]:
    """The command these words name, and the words left for it. The root's own switches, such as
    `--no-color`, stand before the command's name and are skipped over."""
    command = _root()
    switches = {opt for p in command.params for opt in (*p.opts, *p.secondary_opts)}
    args = list(args)
    while args and args[0] in switches:
        args.pop(0)
    # by what it has and not by its type: Typer brings a click of its own, whose Group is not
    # click's, and a walk that stops at the root takes every line as extra arguments
    while args and args[0] in getattr(command, "commands", {}):
        command = command.commands[args.pop(0)]
    return command, args


def _refusal(args: list[str]) -> str | None:
    """Why the parser would not take these words, or None where it takes them."""
    if args == ["--version"]:
        return None
    command, rest = _resolved(args)
    if rest == ["--help"]:
        return None  # the parser answers this itself, and ends there
    if getattr(command, "commands", None) and not getattr(command, "invoke_without_command", False):
        return f"names no command: {args[:2]}"
    try:
        command.make_context("roboglot", rest)
    except Exception as e:  # Typer's click again, so its errors are not click's either
        return f"{type(e).__name__}: {e}"
    return None


def test_every_roboglot_command_a_page_gives_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run sheet and the arm's first steps were the only lines checked, so a wrong flag anywhere
    else stayed until somebody typed it."""
    monkeypatch.chdir(REPO)  # an argument that has to be a file is one in the checkout
    wrong, refused, seen = [], set(), 0
    for page in PAGES:
        for args in _commands(page.read_text(encoding="utf-8")):
            seen += 1
            line = " ".join(args)
            why = _refusal(args)
            if why and line in MEANT_TO_BE_REFUSED:
                refused.add(line)
            elif why:
                wrong.append(f"{page.relative_to(REPO).as_posix()}: roboglot {line}: {why}")
    assert seen > 800, f"only {seen} commands were read off the pages"
    assert not wrong, "\n".join(wrong)
    assert refused == MEANT_TO_BE_REFUSED, "a line here is on no page, or parses now"


def test_every_flag_beside_a_command_in_a_sentence_is_that_commands_own() -> None:
    """A sentence that names `roboglot run --yes` sends a reader to the same prompt as a block does,
    with no block to copy. What a sentence leaves out of the line is not held against it."""
    wrong = []
    for page in PAGES:
        prose = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
        for span in re.findall(r"`roboglot ([^`]+)`", prose):
            command, rest = _resolved(span.split())
            own = {opt for p in command.params for opt in (*p.opts, *p.secondary_opts)}
            for flag in re.findall(r"(?<!\S)--[a-z][a-z-]+", " ".join(rest)):
                if flag not in {*own, "--help", "--version"}:
                    wrong.append(f"{page.relative_to(REPO).as_posix()}: roboglot {span}: {flag}")
    assert not wrong, "\n".join(wrong)


def test_the_reader_finds_a_command_however_a_page_starts_it() -> None:
    """The check above is only as good as what it reads, so the ways a page starts Roboglot are each
    given to the reader here, and a command that does not exist has to be refused."""
    page = "\n".join(
        [
            "1. Do this:",
            "",
            "   ```bash",
            '   uvx --from "roboglot[lerobot]" roboglot run hello-world \\',
            "     --max-steps 3   # a comment",
            "   ROBOGLOT_LOG=1 uv run --no-sync roboglot doctor && roboglot list-adapters > out",
            r"   claude mcp add arm -- D:\venv\Scripts\roboglot.exe serve-mcp --robot arm-01",
            '   uv pip install "roboglot[lerobot]"',
            "   roboglot robot list [--probe]",
            "   ```",
            "",
            "```",
            "$ roboglot --no-color map",
            "roboglot map says which of them can be walked to now",
            "```",
            "",
            "```json",
            '{"command": "uvx", "args": ["--from", "roboglot[lerobot]", "roboglot", "serve-mcp"]}',
            "```",
        ]
    )
    found = list(_commands(page))
    assert found == [
        ["run", "hello-world", "--max-steps", "3"],
        ["doctor"],
        ["list-adapters"],
        ["serve-mcp", "--robot", "arm-01"],
        ["robot", "list", "--probe"],
        ["--no-color", "map"],
        ["serve-mcp"],
    ]
    assert [args for args in found if _refusal(args)] == []
    assert _refusal(["run", "hello-world", "--max-minutes", "3"])
    assert _refusal(["preflight"])
    assert _refusal(["ui"]), "0.37.0 removed the page's command, and no page may name it"
