"""What docs/guides/robolab/README.md quotes is what the commands on it print.

The guide shows a session with `robolab:mock`: the server it says to start, and what a few calls are
answered. Those words are the verbs' own, which change with the code and leave the page as it was.
So the page's own command starts the server here, as a client of MCP starts it, each call the page
quotes is made in turn, and each answer is held to the one under it.

The words are held and the numbers are not: a mock arm that is tuned comes to rest a millimetre from
where it did, which makes no page wrong. With `ROBOGLOT_REFRESH_ROBOLAB_GUIDE=1` a quote that
differs at all is written over with what was printed, numbers too, and the test fails saying so:
read the diff, then run it again without.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import shlex
import sys
import textwrap
from pathlib import Path
from typing import Any, TextIO

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from typer.testing import CliRunner

from roboglot.cli import app

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "docs" / "guides" / "robolab" / "README.md"
PROTOCOL = GUIDE.with_name("protocol.md")
REFRESH = os.environ.get("ROBOGLOT_REFRESH_ROBOLAB_GUIDE") == "1"
UV = "uv run --no-sync"
"""What a command of a checkout is typed after."""
BRIDGE = "PYTHON-OF-ROBOLAB bridge/robolab/run.py"
"""And how the guide types the program that runs in RoboLab's own Python."""
WIDTH = 100
"""A line of the guide, and a terminal: `list-adapters` is quoted as one that wide prints it."""


def _guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def _quote(start: str) -> str:
    """The one `text` block whose first line starts with `start`."""
    blocks = re.findall(r"^```text\n(.*?)^```$", _guide(), flags=re.MULTILINE | re.DOTALL)
    found = [block for block in blocks if block.startswith(start)]
    assert len(found) == 1, f"the guide has {len(found)} blocks that start with {start!r}"
    return found[0]


def _words(text: str) -> list[str]:
    """The words of an answer, with a `#` where each number is and no line breaks."""
    return re.sub(r"-?\d+(?:\.\d+)?", "#", text).split()


def _hold(quoted: str, printed: str) -> None:
    """What the guide quotes against what was printed."""
    if REFRESH and quoted.split() != printed.split():
        text = _guide()
        assert text.count(quoted) == 1, quoted
        with open(GUIDE, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace(quoted, printed))
        pytest.fail("refreshed the guide: read the diff, then run the test without the variable")
    if _words(quoted) != _words(printed):
        pytest.fail(f"the guide quotes\n{quoted}\nand what is printed now is\n{printed}")


def _call(line: str) -> tuple[str, dict[str, Any]]:
    """`robot_run_verb(verb="wait", params={"seconds": 1})` as a tool's name and its arguments."""
    call = ast.parse(line, mode="eval").body
    assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.args, line
    return call.func.id, {str(k.arg): ast.literal_eval(k.value) for k in call.keywords}


def _typed(command: str) -> list[list[str]]:
    """What the guide has a reader type after `command`, once for each time it is there. A
    backslash carries a command on to the next line."""
    lines = re.sub(r"\\\n\s*", " ", _guide()).splitlines()
    after = [line.removeprefix(f"{command} ") for line in lines if line.startswith(f"{command} ")]
    return [shlex.split(words) for words in after]


def _server() -> list[str]:
    """What the guide gives `roboglot` to start the server an episode has."""
    (words,) = [typed for typed in _typed(f"{UV} roboglot") if "--lock-glotfile" in typed]
    return words


async def _held(
    server: StdioServerParameters, log: TextIO, lines: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """One session: the server's tools, the arm's verbs, and what each line was answered."""
    async with (
        stdio_client(server, errlog=log) as (read, write),
        ClientSession(read, write) as client,
    ):
        await client.initialize()
        tools = [tool.name for tool in (await client.list_tools()).tools]
        listed: Any = (await client.call_tool("robot_list_verbs", {})).structured_content
        answers = []
        for line in lines:
            name, args = _call(line)
            result: Any = await client.call_tool(name, args)
            assert not result.is_error, (line, result)
            if name == "robot_observe":  # words, then a picture for each camera
                answers.append(result.content[0].text)
            else:
                answers.append(result.structured_content["summary"])
    return tools, [verb["name"] for verb in listed["verbs"]], answers


@pytest.mark.timeout(900)  # a loaded laptop has taken two minutes to import both ends
def test_the_session_in_the_guide_is_one_the_mock_answers(tmp_path: Path) -> None:
    """Started by the guide's own command, the server has the tools that the guide names and the
    arm the verbs of its table, and it answers each call as the guide says it does."""
    session = _quote("robot_observe(")
    lines = [exchange.split("\n", 1)[0] for exchange in session.strip("\n").split("\n\n")]
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "roboglot.cli", *_server()],
        cwd=REPO,
        env={
            **{name: os.environ[name] for name in ("PYTHONPATH",) if name in os.environ},
            "ROBOGLOT_MEMORY_DIR": str(tmp_path / "memory"),
            "ROBOGLOT_REGISTRY_DIR": str(tmp_path / "registry"),
        },
    )
    with open(tmp_path / "server.txt", "w", encoding="utf-8") as log:
        tools, verbs, answers = asyncio.run(_held(server, log, lines))
    unnamed = [name for name in tools if f"`{name}`" not in _guide()]
    assert not unnamed, f"the guide leaves out {unnamed} of the server's tools"
    table = _guide().split("## What the pilot can do\n", 1)[1].split("\n#", 1)[0]
    assert re.findall(r"^\| `(\w+)` \|", table, flags=re.MULTILINE) == verbs
    said = [textwrap.fill(words, WIDTH, break_on_hyphens=False) for words in answers]
    _hold(session, "\n".join(f"{line}\n{words}\n" for line, words in zip(lines, said, strict=True)))


def test_the_server_in_the_guide_is_the_one_an_episode_has(tmp_path: Path) -> None:
    """The guide gives the very command the runner writes for each episode's session, but that on
    the benchmark the robot is `robolab:sim`, with the address of that one episode."""
    from roboglot_robolab.evalrun.pilot import Air, Recipe

    typed = _server()
    recipe = Recipe(
        claude=("claude",),
        claude_code="",
        llm="",
        effort="",
        prompt="",
        glotfile=Path(typed[typed.index("--glotfile") + 1]),
        robot=typed[typed.index("--robot") + 1],
        server=("roboglot",),
    )
    (server,) = recipe.servers(Air(tmp_path), None)["mcpServers"].values()
    assert [word.replace("\\", "/") for word in server["args"]] == typed


@pytest.mark.parametrize(
    ("command", "source"),
    [
        (BRIDGE, "bridge/robolab/run.py"),
        (
            f"{UV} python -m roboglot_robolab.gate0",
            "robolab/src/roboglot_robolab/gate0.py",
        ),
    ],
    ids=["bridge", "gate0"],
)
def test_a_program_in_the_guide_takes_the_flags_it_is_given(command: str, source: str) -> None:
    """Each of the two makes its parser as it runs, so a flag is looked for in its source."""
    text = (REPO / source).read_text(encoding="utf-8")
    (words,) = _typed(command)
    unknown = [word for word in words if word.startswith("--") and f'"{word}"' not in text]
    assert not unknown, f"{source} takes no {unknown}"


def test_the_guide_has_the_runners_commands_and_no_flag_it_does_not_take() -> None:
    """`tests/test_docs_commands.py` reads the commands of `roboglot` alone. The runner's have a
    row each on the page, and a line a reader is to type is handed to its own parser. A flag in
    the text around them is one the runner takes, or else the bridge's program, and so is its
    value."""
    from roboglot_robolab.evalrun.cli import parser

    asked = parser()
    (commands,) = [a.choices for a in asked._actions if isinstance(a.choices, dict)]
    assert re.findall(r"^\| `roboglot-robolab (\w+)` \|", _guide(), re.MULTILINE) == list(commands)
    typed = _typed(f"{UV} roboglot-robolab")
    assert typed, "the guide types no command of the runner's"
    for words in typed:
        asked.parse_args(words)
    takes = {
        flag: action
        for command in (*commands.values(), commands["run"])
        for action in command._actions
        for flag in action.option_strings
    }
    bridge = (REPO / "bridge" / "robolab" / "run.py").read_text(encoding="utf-8")
    section = _guide().split("\n### The runner\n", 1)[1].split("\n## ", 1)[0]
    for span in re.findall(r"`(--[^`]+)`", section):
        flag, *value = span.split()
        if flag not in takes:
            assert f'"{flag}"' in bridge, f"neither the runner nor run.py takes {flag}"
        elif value and takes[flag].choices:
            assert value[0] in takes[flag].choices, f"{flag} takes no {value[0]}"


def test_practice_in_the_guide_is_what_the_protocol_declares() -> None:
    """protocol.md says before anything flies which tasks are practised on and how far things are
    moved. Whoever copies an example of practice from the guide practises on those and no
    others, and no example flies a layout that is scored. The groups that `status` is asked for
    are the page's three."""
    declared = PROTOCOL.read_text(encoding="utf-8")
    runner = _typed(f"{UV} roboglot-robolab")
    flown = [words for words in runner if words[0] == "run"]
    seen = set()
    for words in [*_typed(BRIDGE), *flown]:
        assert "--init-pose-noise" in words and "--default-layouts" not in words, words
        for flag in ("--init-pose-noise", "--task-shuffle-seed", "--task-draw"):
            if flag in words:
                seen.add(flag)
                given = f"{flag} {words[words.index(flag) + 1]}"
                assert re.search(rf"{re.escape(given)}(?![\d.])", declared), given
    assert len(seen) == 3, "the guide shows no practice on the tasks that were drawn"
    (told,) = [words for words in runner if "--groups" in words]
    (seed,) = set(re.findall(r"--task-shuffle-seed (\d+)", declared))
    sizes = re.findall(r"^\| (?:Practice|Check|Rest) \| (\d+) \|", declared, re.MULTILINE)
    assert told[told.index("--groups") + 1] == f"{seed}:{','.join(sizes)}"


def test_the_runners_examples_would_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A command can have every flag right and be refused all the same: `run` turns down whatever
    could be no entry for the leaderboard unless it is called practice, which every example is. A
    dry run says at its end why it would not start. The two that fly in the small world are typed as
    they are, but for a stand-in in Claude Code's place, and the other says that it is practice."""
    from roboglot_robolab.evalrun import cli, runner

    flown = [words for words in _typed(f"{UV} roboglot-robolab") if words[0] == "run"]
    assert flown and all("--practice" in words for words in flown)
    claude, kimi = [words for words in flown if "world" in words]
    assert "--dry-run" in claude and "--dry-run" in kimi
    fake = [sys.executable, str(REPO / "tests" / "robolab_fake_claude.py"), "claude"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEBIUS_API_KEY", "made-up")
    for words in ([*claude, "--claude", json.dumps(fake)], kimi):
        assert cli.main(words) == runner.DONE
        printed = capsys.readouterr().out
        assert "this is practice" in printed and "would not start" not in printed, printed
    assert not list(tmp_path.iterdir()), "a dry run writes nothing"


def test_the_guide_says_when_a_run_stops_by_itself() -> None:
    """The counts, the exit code, the share of a limit and the wait are the runner's."""
    from roboglot_robolab.evalrun import runner

    counted = ("none", "one", "two", "three", "four", "five")
    said = " ".join(_guide().split())
    assert (
        f"Where one slot loses {counted[runner.LOST_IN_A_SLOT]} in a row of one task, that task is "
        "set aside and the slot flies the next. Where they are of two tasks, or where "
        f"{counted[runner.LOST_IN_A_ROW]} in a row are lost over all slots, the run stops. Either "
        f"way it ends with exit code {runner.WRONG}."
    ) in said
    asked = runner.Options(max_sessions=1)
    assert (asked.stop_at, asked.wait_s) == (0.9, 6 * 3600)
    assert "once nine tenths of one of the account's limits are used" in said
    assert "waits for the reset either way, up to six hours," in said


def test_the_guides_table_of_open_llms_is_what_is_known_of_them() -> None:
    """How each one points, its pictures and its prices are what it is asked and charged by. The
    machine's page names each of them too."""
    from roboglot_robolab.evalrun import llms, pilot

    page = (REPO / "bridge" / "robolab" / "README.md").read_text(encoding="utf-8")
    bridge = " ".join(page.split())
    for llm, known in llms.KNOWN.items():
        read, cached, written = known.price
        ways = known.ways
        quality = f", at JPEG quality {ways.picture_quality}" if ways.picture_quality else ""
        assert (
            f"\n| `{llm}` | {known.name}, by {known.maker} | {ways.points_in} | {ways.pictures} at "
            f"most{quality} | ${read:.2f} read, ${cached:.2f} read from the cache and "
            f"${written:.2f} written |\n"
        ) in _guide()
        assert f"{known.name}, by {known.maker}, or" in bridge
    named = re.findall(r"^\| `[\w.-]+/[\w.-]+` \|", _guide(), re.MULTILINE)
    assert len(named) == len(llms.KNOWN)
    assert f"no session gets more than {pilot.MOST_ANSWERS} answers." in " ".join(_guide().split())


def test_the_guide_quotes_what_a_pilot_that_stops_too_early_is_told() -> None:
    from roboglot_robolab.evalrun import pilot

    said = " ".join(_guide().split())
    assert f'"{pilot.SEND_ON}"' in said
    ends = "After three times in a row without a move or a wait it ends."
    assert pilot.SENT_IN_A_ROW == 3 and ends in said


def test_the_guide_quotes_the_arms_row_as_list_adapters_prints_it() -> None:
    """The row that says whether the arm has run on the simulator, as a person sees it."""
    result = CliRunner().invoke(app, ["list-adapters"], env={"COLUMNS": str(WIDTH)})
    assert result.exit_code == 0, result.output
    lines = [line.rstrip() for line in result.output.splitlines()]
    (at,) = [n for n, line in enumerate(lines) if re.match(r"│ robolab\b", line)]
    row = [lines[at]]
    for line in lines[at + 1 :]:
        if not re.match(r"│ {2,}│", line):
            break
        row.append(line)
    _hold(_quote("│ robolab"), "\n".join(row) + "\n")
