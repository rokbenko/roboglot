"""What the changelog says is gone stays gone, and is refused in words that say what to do.

0.35.0's `### Removed` took out every simulator and what ran only on one: the 2D world's and
the physics backends, three commands, five run flags on six commands, the Microduck's `explore`
and `find`, three bundled tasks and the ToddlerBot daemon's `--sim`, with the `von` decision LLM
beside them. 0.36.0's takes out the MOSS and Huebot adapters, whose names are refused saying
which release took them. 0.37.0's takes out every decision LLM: five flags on `run` and on
`drive`, `list-models --kind decision`, the Microduck's `watch` and its bundled task, and ten
variables. Each row here is one refusal, and every expected word was
pasted from one real run of the refused command against a mock, never typed from the changelog,
so a test fails on the day the refusal changes what it says.

Guarded elsewhere, and not repeated: `--team N` (`tests/test_cli_pilots.py`), the coordinator's
task-file settings (`tests/test_glotfile.py`) and `list-llms` (`tests/test_llm_wording.py`).

The removed variables are named on stderr when one is set, by the owner's answer: the seven
that went with the simulators, the one that went with the MOSS adapter, and the ten that went
with the decision LLMs, three of them the names the removal of `--jev` had renamed. Their rows
are at the end. The three `ROBOGLOT_TRACE*` names have theirs in `tests/test_cli_log.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from roboglot.cli import app
from tests.conftest import plain_text
from tests.support import load_script, verb_column

REPO = Path(__file__).resolve().parents[1]
DAEMON = REPO / "bridge" / "toddlerbot" / "roboglot_toddlerbot_bridge.py"

runner = CliRunner()


def _refused(argv: list[str], code: int) -> str:
    """The output of `roboglot ARGV` as one plain line, once it exited with `code`."""
    result = runner.invoke(app, argv, env={"COLUMNS": "200"})
    assert result.exit_code == code, (argv, result.exit_code, result.output)
    return plain_text(result.output)


def _names(listed: str) -> list[str]:
    """The names of a refusal's `choose one of a, b, c`."""
    return listed.replace(",", " ").split()


# ── the simulator backends: refused at --robot, naming the ones the adapter has ─────────────


@pytest.mark.parametrize(
    "robot",
    [
        "microduck:sim2d",
        "open_duck:sim2d",
        "toddlerbot:sim2d",
        "alohamini:sim2d",
        "microduck:mujoco",
        "lerobot:mujoco",
    ],
)
def test_a_removed_simulator_backend_is_refused_naming_the_mock(robot: str) -> None:
    """A run on one stops before anything is built, saying which backends the adapter has; the
    mock is among them for every body that had a simulator."""
    adapter, backend = robot.split(":")
    argv = ["run", "hello-world", "--robot", robot, "--llm", "fake", "--no-memory"]
    said = _refused(argv, 1)
    opening = f"unknown backend '{backend}' for {adapter}; choose one of "
    assert opening in said, said
    assert "mock" in _names(said.split(opening, 1)[1]), said


# ── the MOSS and Huebot adapters: refused at --robot, naming the release that removed them ──


@pytest.mark.parametrize("robot", ["moss:mock", "moss:cockpit", "huebot:mock", "huebot:jsonrpc"])
def test_a_removed_adapter_is_refused_naming_the_release_that_removed_it(robot: str) -> None:
    """A run on one stops before anything is built. Said only as `unknown adapter`, as for a name
    that never existed, it would leave someone who drove one on 0.35.0 wondering whether they had
    mistyped it: the refusal says which release took the adapter out, and lists the adapters
    there are."""
    adapter = robot.split(":")[0]
    argv = ["run", "hello-world", "--robot", robot, "--llm", "fake", "--no-memory"]
    said = _refused(argv, 1)
    opening = f"unknown adapter '{adapter}': Roboglot 0.36.0 removed it; choose one of "
    assert opening in said, said
    assert "microduck" in _names(said.split(opening, 1)[1]), said


# ── the commands that ran only on a simulator ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "argv",
    [["robot", "twin"], ["preflight"], ["record"]],
    ids=["robot-twin", "preflight", "record"],
)
def test_a_removed_command_is_no_command(argv: list[str]) -> None:
    said = _refused(argv, 2)
    assert f"No such command '{argv[-1]}'." in said, said


# ── the run flags, on every command that took them ──────────────────────────────────────────

COMMANDS = [["run"], ["drive"], ["serve-mcp"], ["map"], ["places", "add"], ["validate"]]
FLAGS = [
    ["--seed", "1"],
    ["--live"],
    ["--gif"],
    ["--no-gif"],
    ["--gif-size", "64"],
    ["--room", "kitchen"],
]


@pytest.mark.parametrize("command", COMMANDS, ids=[" ".join(c) for c in COMMANDS])
@pytest.mark.parametrize("flag", FLAGS, ids=[f[0] for f in FLAGS])
def test_a_removed_flag_is_no_option(command: list[str], flag: list[str]) -> None:
    """`--help` comes last, so a flag that came back would print the help and exit 0 here
    rather than start a run, a drive or a server. Typer from 0.26 words the refusal `No such
    option: --seed`, and Click itself, under an older Typer, `No such option '--seed'.`"""
    said = _refused([*command, *flag, "--help"], 2)
    worded = (f"No such option: {flag[0]}", f"No such option '{flag[0]}'.")
    assert any(words in said for words in worded), said


@pytest.mark.parametrize(
    "argv", [["onboard", "serve", "--seed", "1"], ["onboard", "preflight", "--live"]]
)
def test_the_onboard_flags_of_the_same_names_stay(argv: list[str]) -> None:
    """`onboard serve --seed` seeds the stand-in radio and `onboard preflight --live` is the
    preflight's own: both still parse, which the rows above must not be read as denying."""
    result = runner.invoke(app, [*argv, "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "No such option" not in plain_text(result.output)


# ── what ran only on a simulator's room ─────────────────────────────────────────────────────


def test_the_microduck_has_no_explore_or_find() -> None:
    duck = runner.invoke(app, ["list-verbs", "--robot", "microduck:mock"], env={"COLUMNS": "200"})
    assert duck.exit_code == 0, duck.output
    verbs = verb_column(duck.output)
    assert "go_to_place" in verbs and not {"explore", "find"} & verbs, verbs


@pytest.mark.parametrize(
    "task", ["team-kick", "find-the-ball", "favourite-spot", "microduck-watch"]
)
def test_a_removed_bundled_task_is_not_found(task: str) -> None:
    from roboglot.glotfile.parser import NOT_A_TASK_FILE

    said = _refused(["validate", task], 1)
    # a name that is no task file's and no bundled task's, so nothing of that name is read
    assert f"{task}: {NOT_A_TASK_FILE}" in said, said


# ── the decision LLMs, which 0.37.0 took out ────────────────────────────────────────────────

DECISION_FLAGS = [
    ["--decision-llm", "jev"],
    ["--decision-url", "http://127.0.0.1:8009"],
    ["--decision-key", "a-key-of-your-own"],
    ["--decision-mode", "on"],
    ["--decision-frames"],
    ["--no-decision-frames"],
]
"""The five flags `run` and `drive` took for a decision LLM, the frames switch in both spellings."""


@pytest.mark.parametrize("command", [["run"], ["drive"]], ids=" ".join)
@pytest.mark.parametrize("flag", DECISION_FLAGS, ids=[f[0] for f in DECISION_FLAGS])
def test_a_flag_that_went_with_the_decision_llms_is_no_option(
    command: list[str], flag: list[str]
) -> None:
    """A script written for 0.36.0 that names a decision LLM has to stop at its first word, rather
    than fly the robot on the pilot alone with a flag that quietly did nothing. Click refuses it
    by name, as it refuses 0.35.0's run flags, and `--help` comes last, so a flag that came back
    would print the help and exit 0 here rather than start anything."""
    said = _refused([*command, *flag, "--help"], 2)
    worded = (f"No such option: {flag[0]}", f"No such option '{flag[0]}'.")
    assert any(words in said for words in worded), said


def test_list_models_refuses_the_decision_kind_naming_the_release_that_took_it() -> None:
    """`--kind decision` listed the decision LLMs. A value is no option, so Click cannot refuse it
    for the command, and the command's own refusal named the kinds it takes and nothing else,
    which left somebody who listed them on 0.36.0 wondering whether they had mistyped. It names
    the release that took it now, as a removed adapter's refusal does."""
    said = _refused(["list-models", "--kind", "decision"], 1)
    assert "--kind is pilot, policy or all, not 'decision': Roboglot 0.37.0 removed it" in said, (
        said
    )


def test_the_microduck_has_no_watch() -> None:
    """`watch` looked through a decision LLM to keep something in view, and went with them. A
    body that still offered it would hand the pilot a verb that could only refuse, so it is gone
    from what the duck declares, and `gaze`, which turns the head on the pilot's word, stays."""
    duck = runner.invoke(app, ["list-verbs", "--robot", "microduck:mock"], env={"COLUMNS": "200"})
    assert duck.exit_code == 0, duck.output
    verbs = verb_column(duck.output)
    assert "gaze" in verbs and "watch" not in verbs, verbs


# ── the ToddlerBot daemon's --sim ───────────────────────────────────────────────────────────


def test_the_toddlerbot_daemon_refuses_sim_even_for_the_real_robot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--sim real` was the default and drove the robot; the daemon drives the robot always and
    takes no `--sim` at all."""
    daemon = load_script(DAEMON, "toddlerbot_bridge_in_test_removed")
    with pytest.raises(SystemExit) as stopped:
        daemon.main(["--sim", "real"])
    assert stopped.value.code == 2
    assert "error: unrecognized arguments: --sim real" in capsys.readouterr().err


# ── the variables that went, named when one is still set ────────────────────────────────────

GONE_WITH_THE_SIMULATORS = [
    "ROBOGLOT_MUJOCO_BODY",
    "ROBOGLOT_MUJOCO_SHADOWS",
    "ROBOGLOT_MICRODUCK_ASSETS",
    "ROBOGLOT_LEROBOT_SIM_ASSETS",
    "ROBOGLOT_CACHE_DIR",
    "ROBOGLOT_STRICT_SEEDS",
    "ROBOGLOT_REQUIRE_GL",
]
"""The seven the changelog's 0.35.0 section says went with the simulators: five the simulators
and the onboard service read, and two the test suite read. None has a successor."""

GONE_WITH_THE_MOSS_ADAPTER = ["ROBOGLOT_MOSS_TOKEN"]
"""The one variable the MOSS adapter alone read, which went with it in 0.36.0. It has no
successor."""

GONE_WITH_THE_DECISION_LLMS = [
    "ROBOGLOT_DECISION_LLM",
    "ROBOGLOT_DECISION_URL",
    "ROBOGLOT_DECISION_KEY",
    "ROBOGLOT_DECISION_MODE",
    "ROBOGLOT_DECISION_FRAMES",
    "ROBOGLOT_DECISION_PRICE",
    "ROBOGLOT_LIVE_DECISION",
    "ROBOGLOT_JEV",
    "ROBOGLOT_JEV_PRICE",
    "ROBOGLOT_LIVE_JEV",
]
"""The ten that went with the decision LLMs in 0.37.0: the six that chose and configured one, the
switch of their paid tests, and the three older names the removal of `--jev` had renamed to some of
those, which were named with their new names until the new names went too. None has a
successor."""


def _stderr_lines(name: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every line on stderr that names `name`, for a command with `name` set to `1`, as a stale
    line in a `.env` or a shell would set it, once the command answered as it always does."""
    monkeypatch.setenv(name, "1")
    result = runner.invoke(app, ["list-verbs", "--robot", "microduck:mock", "--json"])
    assert result.exit_code == 0, result.output
    return [line.strip() for line in result.stderr.splitlines() if name in line]


@pytest.mark.parametrize("name", GONE_WITH_THE_SIMULATORS)
def test_a_variable_that_went_with_the_simulators_is_named_once_when_it_is_set(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each was ignored without a word, while the CLI named a renamed one, so a stale `.env`
    kept a line that did nothing and nobody was told. One line on stderr names it now, says it
    does nothing and how to be rid of it, and the command answers as before."""
    said = _stderr_lines(name, monkeypatch)
    assert said == [
        f"{name} no longer does anything and this run ignores it: it went with the simulators, "
        "so delete it"
    ], said


@pytest.mark.parametrize("name", GONE_WITH_THE_MOSS_ADAPTER)
def test_a_variable_that_went_with_the_moss_adapter_is_named_once_when_it_is_set(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The MOSS adapter went in 0.36.0 with the token only it read, and a `.env` written for a
    MOSS rover keeps that line. It gets the line the simulators' variables get, naming what it
    went with, and the command answers as before."""
    said = _stderr_lines(name, monkeypatch)
    assert said == [
        f"{name} no longer does anything and this run ignores it: it went with the MOSS adapter, "
        "so delete it"
    ], said


@pytest.mark.parametrize("name", GONE_WITH_THE_DECISION_LLMS)
def test_a_variable_that_went_with_the_decision_llms_is_named_once_when_it_is_set(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `.env` written for 0.36.0 keeps the line that chose a decision LLM, and unread it would
    leave somebody believing a stepper answered turns that the pilot flew alone. The three older
    names were told to set a variable that is gone itself, which sends a reader after nothing. Each
    gets the line the simulators' variables get, naming what it went with, and the command answers
    as before."""
    said = _stderr_lines(name, monkeypatch)
    assert said == [
        f"{name} no longer does anything and this run ignores it: it went with the decision LLMs, "
        "so delete it"
    ], said


def test_a_dotenv_that_still_names_them_reaches_no_other_tests_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever used a decision LLM may keep all ten in the `.env` the CLI loads in its root
    callback. The suite once stopped blanking them (`tests/conftest.py`), and on that machine
    every command a test invoked opened with the line above, so a test reading the output, or
    parsing it as JSON, failed there and nowhere else. With a `.env` naming all ten where a
    command runs, its output names none of them, and the `.env` adds none of them to the
    environment the tests after it share."""
    (tmp_path / ".env").write_text(
        "".join(f"{name}=1\n" for name in GONE_WITH_THE_DECISION_LLMS), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    try:
        result = runner.invoke(app, ["list-verbs", "--robot", "microduck:mock", "--json"])
    finally:
        # `load_dotenv` writes the environment behind monkeypatch's back, so what it added would
        # outlive this test
        added = [name for name in GONE_WITH_THE_DECISION_LLMS if os.environ.get(name)]
        for name in added:
            del os.environ[name]
    assert result.exit_code == 0, result.output
    assert added == [], "the .env put these in the environment every later test shares"
    said = result.output + result.stderr
    assert [name for name in GONE_WITH_THE_DECISION_LLMS if name in said] == [], said
