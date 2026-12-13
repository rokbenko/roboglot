"""The page's options: read off `roboglot run` and `roboglot drive`, and turned back into the
command a set of choices makes (`roboglot.webui.options`). Plain Python, no Streamlit."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import typer

from roboglot.agent.decision.factory import MODES
from roboglot.agent.providers.factory import EFFORTS
from roboglot.cli import CONTROLLERS, app
from roboglot.command import SECRET_FLAGS
from roboglot.perception import DETECTOR_CHOICES
from roboglot.webui.options import (
    LEFT_OUT,
    PANELS,
    SECRET_ENV,
    _kind,
    argv_for,
    body_refusal,
    by_panel,
    environment_for,
    options,
    parsed,
)


def _visible(command: str) -> set[str]:
    params = typer.main.get_command(app).commands[command].params  # type: ignore[attr-defined]
    return {p.name for p in params if not getattr(p, "hidden", False)}


@pytest.mark.parametrize("command", ["run", "drive"])
def test_every_option_a_command_has_is_offered_but_the_ones_the_page_leaves_out(
    command: str,
) -> None:
    """Derived, never listed: a flag Roboglot gains is on the page the day it lands."""
    offered = {o.name for o in options(command)}
    assert offered == _visible(command) - LEFT_OUT
    assert "front" not in offered, "the page's own flag is not one of its choices"


@pytest.mark.parametrize("command", ["run", "drive"])
def test_nothing_chosen_makes_the_bare_command(command: str) -> None:
    """But for a chat's memory, which the page shows on, as a run keeps it."""
    bare = [command] if command == "run" else [command, "--memory"]
    assert argv_for(command, {}) == bare
    defaults = {o.name: o.default for o in options(command)}
    assert argv_for(command, defaults) == [command], "the command's own defaults, said outright"


def test_every_kind_of_option_comes_back_through_roboglots_own_parser() -> None:
    chosen: dict[str, Any] = {
        "glotfile": "hello-world",
        "image": ["front.png", "side.png"],
        "max_steps": 7,
        "dry_run": True,
        "play": False,
        "async_chunks": False,
        "effort": "high",
        "robot": "microduck:mock",
        "decision_frames": True,
    }
    argv = argv_for("run", chosen)
    assert argv[:2] == ["run", "hello-world"]
    assert "--no-play" in argv and "--no-async-chunks" in argv and "--decision-frames" in argv
    got = parsed(argv)
    back = {name: list(v) if isinstance(v, tuple) else v for name, v in got.items()}
    assert {name: back[name] for name in chosen} == chosen
    kinds = {o.name: o.kind for o in options("run")}
    assert (kinds["max_steps"], kinds["fov_deg"]) == ("integer", "number")


def _one_value_option(**carries: Any) -> SimpleNamespace:
    """An option that takes one value, carrying its type the way one Typer or another does."""
    return SimpleNamespace(param_type_name="option", is_flag=False, multiple=False, **carries)


@pytest.mark.parametrize(
    ("annotation", "kind"), [(int, "integer"), (float, "number"), (str, "text")]
)
def test_a_typer_0_29_option_is_read_by_its_annotation(annotation: type, kind: str) -> None:
    """Typer 0.29 parses on an engine of its own, and its options carry `type_descriptor` with the
    annotation in it, and no `type` at all, whichever Typer this suite runs under."""
    option = _one_value_option(type_descriptor=SimpleNamespace(annotation=annotation))
    assert _kind(option) == kind


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("int", "integer"),
        ("int range", "integer"),
        ("integer", "integer"),
        ("float", "number"),
        ("float range", "number"),
        ("str", "text"),
    ],
)
def test_an_earlier_typers_option_is_read_by_its_click_type(name: str, kind: str) -> None:
    """Typer 0.28 and earlier carry a Click type, named in `type.name`, and no `type_descriptor`:
    Typer's own Click names an integer `int`, click's `integer`."""
    option = _one_value_option(type=SimpleNamespace(name=name))
    assert _kind(option) == kind


def test_a_secret_never_reaches_the_command_line() -> None:
    secrets = {
        "api_key": "sk-live",
        "token": "t0k",
        "host_token": "h0st",
        "policy_token": "p0l",
        "decision_key": "d3c",
    }
    argv = argv_for("run", {**secrets, "goal": "wave"})
    assert argv == ["run", "--goal", "wave"]
    assert not set(argv) & set(SECRET_FLAGS)
    assert {o.name for o in options("run") if o.secret} == set(secrets)


@pytest.mark.parametrize("command", ["run", "drive"])
def test_a_decision_servers_key_reaches_a_run_by_its_variable_alone(command: str) -> None:
    """`--decision-key` is offered as a session key, handed to a run as `ROBOGLOT_DECISION_KEY`,
    which both commands read when the flag is absent, and never put on the command line, beside
    the decision LLM it goes with or not."""
    option = next(o for o in options(command) if o.name == "decision_key")
    assert option.secret and SECRET_ENV["decision_key"] == "ROBOGLOT_DECISION_KEY"
    chosen = {"decision_llm": "local", "decision_url": "http://127.0.0.1:8000", "decision_key": "d"}
    argv = argv_for(command, chosen)
    assert "--decision-llm" in argv and not any("--decision-key" in a or a == "d" for a in argv)


@pytest.mark.parametrize("command", ["run", "drive"])
def test_the_extra_body_reaches_a_run_by_its_variable_and_never_its_command_line(
    command: str,
) -> None:
    """The extra body is the canonical place for an `authorization` header, and the page put it
    on its child's command line, which every user of a Linux machine can read, and on the "same
    as" line it shows. It goes by `ROBOGLOT_EXTRA_BODY`, which both commands read when the flag
    is absent, exactly as it was typed; a VLA pilot, which refuses the flag, is handed neither."""
    body = '{"authorization": "Bearer sk-in-the-page-body", "provider": {"sort": "price"}}'
    chosen = {"llm": "openrouter", "extra_body": body, "goal": "wave"}
    argv = argv_for(command, chosen)
    assert not any("--extra-body" in a or "sk-in-the-page-body" in a for a in argv), argv
    assert environment_for(command, chosen) == {"ROBOGLOT_EXTRA_BODY": body}
    assert environment_for(command, {"llm": "openrouter"}) == {}
    assert environment_for(command, {**chosen, "controller": "vla"}) == {}


@pytest.mark.parametrize("llm", ["anthropic", "gemini", "openrouter"])
@pytest.mark.parametrize("command", ["run", "drive"])
def test_an_extra_body_that_is_not_one_json_object_is_refused_before_the_run_starts(
    command: str, llm: str
) -> None:
    """On the command line `run` refused such a body for every pilot as it parsed the flag. By
    `ROBOGLOT_EXTRA_BODY` only the pilots on OpenAI's API read it, so for Anthropic's or Google's
    the page's run went ahead with the body unread and nothing said. The page refuses it before
    it starts the run, in the words `run` used for the flag; a good body, or none, is no refusal."""
    refused = body_refusal(command, {"llm": llm, "extra_body": "{not json"})
    assert refused is not None and refused.startswith("--extra-body: not valid JSON"), refused
    assert body_refusal(command, {"llm": llm, "extra_body": "[1, 2]"}) is not None
    assert body_refusal(command, {"llm": llm, "extra_body": '{"top_p": 0.5}'}) is None
    assert body_refusal(command, {"llm": llm}) is None
    assert body_refusal(command, {"llm": llm, "extra_body": "{x", "controller": "vla"}) is None


def test_one_set_of_choices_makes_both_commands() -> None:
    """A setup made once serves both modes: what drive does not take is simply not on its line."""
    chosen = {
        "robot": "microduck:mock",
        "llm": "fake",
        "play": True,
        "goal": "wave",
        "max_steps": 3,
    }
    run = argv_for("run", chosen)
    drive = argv_for("drive", chosen)
    assert "--play" in run and "--goal" in run
    assert drive == [
        "drive",
        *("--robot", "microduck:mock", "--llm", "fake", "--max-steps", "3", "--play", "--memory"),
    ], "drive takes --play and a memory for its goals, and no --goal"
    parsed(drive)


def test_the_words_an_option_takes_come_from_where_roboglot_defines_them() -> None:
    by_name = {o.name: o for o in options("run")}
    assert by_name["effort"].choices == tuple(EFFORTS)
    assert by_name["decision_mode"].choices == tuple(MODES)
    assert by_name["detector"].choices == tuple(DETECTOR_CHOICES)
    assert by_name["controller"].choices == tuple(CONTROLLERS)


def test_the_panels_come_in_the_order_help_shows_them() -> None:
    panels = list(by_panel("run"))
    assert panels[: len(PANELS)] == [p for p in PANELS if p in panels]
    assert by_panel("run")["Task"][0].kind == "task"


def test_a_vla_pilot_takes_no_llm_and_no_decision_llm_however_it_was_chosen() -> None:
    """`roboglot run` refuses an LLM's flag, a picture and --play beside --controller vla, and
    the Policies screen chooses a VLA without passing through Setup's pilot section."""
    values = {
        "robot": "lerobot:real",
        "controller": "vla",
        "policy_url": "http://127.0.0.1:9875",
        "llm": "fake",
        "vision": True,
        "decision_llm": "jev",
        "play": True,
    }
    argv = argv_for("run", {**values, "goal": "pick up the cube"})
    assert "--controller" in argv and "--policy-url" in argv
    for flag in ("--llm", "--vision", "--decision-llm", "--play"):
        assert flag not in argv, flag
    llm_run = argv_for("run", {**values, "controller": "llm", "goal": "x"})
    assert "--llm" in llm_run and "--decision-llm" in llm_run
    chat = argv_for("drive", values)
    assert "--controller" in chat and "--policy-url" in chat, "drive takes a VLA pilot too"
    for flag in ("--llm", "--vision", "--decision-llm", "--play"):
        assert flag not in chat, flag


def test_one_memory_switch_for_a_goal_and_a_chat() -> None:
    """A run keeps a memory unless told not to and a chat keeps none unless told to, and the page
    shows one switch, on. A chat nobody changed it for keeps a memory, as the switch says."""
    assert "--memory" in argv_for("drive", {})
    assert not {"--memory", "--no-memory"} & set(argv_for("run", {"goal": "x"}))
    assert not {"--memory", "--no-memory"} & set(argv_for("drive", {"memory": False}))
    assert "--no-memory" in argv_for("run", {"goal": "x", "memory": False})
