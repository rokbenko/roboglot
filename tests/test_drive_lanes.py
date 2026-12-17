"""What a typed line means before anything is asked of anybody (`roboglot.drive.lanes`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import pytest
from pydantic import BaseModel

import roboglot_microduck
from roboglot.adapters.factory import ADAPTER_NAMES, RobotSpec, _module, describe
from roboglot.drive.lanes import (
    MAX_CALLS_PER_VERB,
    ExactLane,
    _label,
    discrete_calls,
    is_brake,
    session_word,
)
from roboglot.drive.presets import presets_for
from roboglot.verbs.registry import (
    NoParams,
    Verb,
    VerbResult,
    default_registry,
    registry_from_manifest,
)


def _lane(extra: list[Verb] | None = None) -> ExactLane:
    manifest = describe(RobotSpec("microduck", "mock"))
    adapter = roboglot_microduck.MicroduckAdapter.__new__(roboglot_microduck.MicroduckAdapter)
    registry = registry_from_manifest(manifest, adapter)
    for verb in extra or ():
        registry.register(verb, replace=True)
    verbs = {name: registry.get(name) for name in registry.names()}
    return ExactLane(verbs, presets_for(manifest, verbs))


async def _does_nothing(_ctx: Any, _p: Any) -> VerbResult:
    return VerbResult.success("done")


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "stop",
        "STOP!",
        "stop now",
        "halt",
        "brake",
        "q",
        "Stop.",
        "q.",
        "'stop'",
        "-",
        "--",
        "-stop",
        "stop-",
        "stop-now",
        "q-tip",
    ],
)
def test_these_brake(line: str) -> None:
    """A full stop is punctuation, as an exclamation mark is: "Stop." read as the word "stop."
    and never braked. A line with no letter or digit in it brakes, and a first word read up to a
    hyphen: "-" became a goal, and "stop-now" walked on. "q-tip" brakes with them, since a
    false brake costs a line typed again and a missed one can cost a fall."""
    assert is_brake(line)


@pytest.mark.parametrize(
    "line", ["quack", "quack.", "stopwatch", "qq", "don't stop", "sit", "quack-stop", "-0.5"]
)
def test_these_do_not(line: str) -> None:
    """By whole word and from the front only: "quack" is a duck's word and never a brake."""
    assert not is_brake(line)


def test_the_sessions_own_words_are_one_word_lines() -> None:
    assert session_word("help") == "help" and session_word(" Quit ") == "quit"
    assert session_word("help me sit") is None and session_word("sit") is None


def test_every_closed_call_a_verb_has_reads_as_itself() -> None:
    """Each label `discrete_calls` spells is a line a person can type, and the lane reads it back as
    the very call it names, so the label the session prints is one that can be typed again."""
    lane = _lane()
    for name, verb in lane.verbs.items():
        for call in discrete_calls(verb.tool_schema()) or []:
            matched = lane.parse(call.label)
            assert matched is not None, call.label
            assert (matched.verb, matched.arguments) == (name, call.arguments), call.label
            assert matched.label == call.label


# ── which verbs are a closed set of calls ───────────────────────────────────────────────────


def _verbs(body: str) -> dict[str, Verb]:
    """The verb templates one body registers, named as that body spells them. `core` is the
    default vocabulary and every core template beside it, since a core verb a body offers only on
    some connections, the place verbs, is in no static default."""
    if body == "core":
        from roboglot.verbs.core import CORE

        return {**CORE, **{v.name: v for v in default_registry().verbs()}}
    return dict(_module(body).implementations())


def test_a_map_of_joints_is_never_a_closed_set_of_calls() -> None:
    """`move_joints` takes a free-form object of joint names the schema never lists, so there is
    nothing to enumerate even in principle, on any arm Roboglot ships."""
    bodies = [b for b in ADAPTER_NAMES if "move_joints" in _verbs(b)]
    assert len(bodies) == 4, f"expected four arms, found {bodies}"
    for body in bodies:
        assert discrete_calls(_verbs(body)["move_joints"].tool_schema()) is None, body


def test_a_free_string_with_a_default_is_not_a_closed_set() -> None:
    """`go_to()` is a legal call, and the string it defaults to is not the vocabulary: the
    detector's label set is what `target` can usefully be, and that set is nowhere in the schema.
    Read as a closed set, the lane would have taken the word "ball" for the only place to go."""
    core = _verbs("core")
    for name in ("go_to", "search_scan"):
        assert discrete_calls(core[name].tool_schema()) is None, name
    assert discrete_calls(_verbs("lerobot")["pick"].tool_schema()) is None


def test_a_number_with_a_number_for_a_default_is_a_speed_chosen_by_not_choosing() -> None:
    """`move()` walks at 0.15 m/s because that is the default, so leaving `vx` out picks it, and
    a lane that read `move` as one call would have chosen that speed for the person."""
    assert discrete_calls(_verbs("core")["move"].tool_schema()) is None
    assert discrete_calls(_verbs("toddlerbot")["look"].tool_schema()) is None


def test_a_nullable_number_with_a_null_default_leaves_the_verb_a_closed_set() -> None:
    """The exemption, in both directions, because it is the one clause anybody will widen. `gaze`
    has an optional exact `bearing_deg` that defaults to null: left out, it has no value at all and
    the verb does what its enum says, so the five directions are still five calls. `quack` is the
    same with its text. An inert parameter is left out of the call, never sent as null."""
    for body in ("microduck", "open_duck"):
        gaze = discrete_calls(_verbs(body)["gaze"].tool_schema())
        assert gaze is not None and len(gaze) == 5, body
        assert all("bearing_deg" not in call.arguments for call in gaze)
        quack = discrete_calls(_verbs(body)["quack"].tool_schema())
        assert quack is not None and len(quack) == 1 and quack[0].arguments == {}


def test_a_verbs_labels_are_the_product_of_its_closed_sets_and_nothing_else() -> None:
    """And they read like something a person would say out loud, because the session prints them
    and the lane takes each back as a line."""
    gripper = discrete_calls(_verbs("lerobot")["gripper"].tool_schema())
    assert gripper is not None
    assert [c.label for c in gripper] == ["gripper(open=true)", "gripper(open=false)"]
    assert [c.arguments for c in gripper] == [{"open": True}, {"open": False}]

    two_handed = discrete_calls(_verbs("xlerobot")["gripper"].tool_schema())
    assert two_handed is not None and len(two_handed) == 6
    assert "gripper(open=false, side=both)" in [c.label for c in two_handed]

    no_params = discrete_calls(_verbs("lerobot")["place"].tool_schema())
    assert no_params is not None
    assert [c.label for c in no_params] == ["place"] and no_params[0].arguments == {}


def test_a_verb_with_more_calls_than_the_bound_is_no_closed_set() -> None:
    """Past `MAX_CALLS_PER_VERB` calls a verb is read only written out, which keeps the lane's
    table to what `MAX_KEYS_PER_VERB` bounds."""
    wide = {
        "name": "wide",
        "input_schema": {
            "type": "object",
            "properties": {"a": {"enum": list("abcde")}, "b": {"enum": list("fghij")}},
        },
    }
    assert discrete_calls(wide) is None
    narrow = {"name": "narrow", "input_schema": {"properties": {"a": {"enum": list("abcde")}}}}
    calls = discrete_calls(narrow)
    assert calls is not None and len(calls) == 5 <= MAX_CALLS_PER_VERB


def test_a_label_reads_the_same_whatever_order_the_arguments_arrive_in() -> None:
    """The lane reads a label back as a call written out, so the same call has to be spelled one
    way whatever order its arguments arrived in, or a printed label would name another key."""
    assert _label("gripper", {"side": "left", "open": True}) == _label(
        "gripper", {"open": True, "side": "left"}
    )


@pytest.mark.parametrize(
    ("line", "verb", "arguments"),
    [
        ("kick left", "kick", {"leg": "left"}),
        ("Kick Right", "kick", {"leg": "right"}),
        ("Kick left.", "kick", {"leg": "left"}),
        ("gaze up", "gaze", {"direction": "up"}),
        ("report state", "report_state", {}),
        ("report_state", "report_state", {}),
        ("kick", "kick", {}),
        ("go to", "go_to", {}),
        ("walk to", "go_to", {}),
        ("say good morning", "say", {"text": "good morning"}),
        ("mark_place front door", "mark_place", {"name": "front door"}),
        ("mark place front door", "mark_place", {"name": "front door"}),
        ("MARK_PLACE Sofa", "mark_place", {"name": "Sofa"}),
        ("forget_place kitchen", "forget_place", {"name": "kitchen"}),
        ("move(vx=0.2, duration_s=2)", "move", {"vx": 0.2, "duration_s": 2}),
        ("walk(vx=-0.1)", "move", {"vx": -0.1}),
        ("go_to(target=person)", "go_to", {"target": "person"}),
        ("go_to(target=person)", "go_to", {"target": "person"}),
        (
            'move(vx={"shoulder_pan": 20, "gripper": -5.5}, duration_s=2)',
            "move",
            {"vx": {"shoulder_pan": 20, "gripper": -5.5}, "duration_s": 2},
        ),
        ("move(vx={shoulder_pan: 20})", "move", {"vx": {"shoulder_pan": 20}}),
        ("move(vx={})", "move", {"vx": {}}),
    ],
)
def test_a_line_that_names_a_call_outright_is_that_call(
    line: str, verb: str, arguments: dict[str, Any]
) -> None:
    matched = _lane().parse(line)
    assert matched is not None, line
    assert (matched.verb, matched.arguments, matched.refused) == (verb, arguments, None)


@pytest.mark.parametrize(
    ("line", "preset"),
    [
        ("forward", "forward"),
        ("walk forward", "forward"),
        ("go back", "back"),
        ("turn left", "turn left"),
        ("Turn left.", "turn left"),
    ],
)
def test_a_preset_is_a_move_with_roboglots_numbers(line: str, preset: str) -> None:
    matched = _lane().parse(line)
    assert matched is not None and matched.preset == preset and matched.verb == "move"
    assert matched.label.startswith(f"{preset}: move(")


def test_a_verbs_own_call_beats_a_preset_spelled_the_same_way() -> None:
    forward = Verb("forward", "the body's own forward", _does_nothing, NoParams)
    matched = _lane([forward]).parse("forward")
    assert matched is not None and matched.verb == "forward" and matched.preset is None


@pytest.mark.parametrize(
    "line",
    [
        "move(vx=__import__('os').system('echo hi'))",
        "move(vx=1+1)",
        "move(**{'vx': 1})",
        "move(0.2)",
        "move(vx={'a': 1+1})",
        "move(vx={'a': __import__('os').system('echo hi')})",
        "move(vx={**{'a': 1}})",
        "move(vx={1: 2})",
        "move(vx={1+1: 2})",
        "move(vx={'a': {'b': abs(1)}})",
        "nosuchverb(x=1)",
        "move(0.2)",
        "nosuchverb(x=1)",
        "say",
        "please be careful",
    ],
)
def test_a_line_the_lane_cannot_read_is_left_for_the_others(line: str) -> None:
    """Nothing written out is evaluated: anything but a literal value, a name it calls, an operator
    or a starred argument, and the line is not a call this lane reads."""
    assert _lane().parse(line) is None


class _OneValueEach(BaseModel):
    """Six parameters of one value each: one call, said with six values in any order."""

    a: Literal["a"]
    b: Literal["b"]
    c: Literal["c"]
    d: Literal["d"]
    e: Literal["e"]
    f: Literal["f"]


def test_a_verb_said_in_more_ways_than_the_lane_takes_is_left_for_the_others() -> None:
    """Every ordering of a call's values was a key, so a parameter of one value, which adds no
    call, multiplied the table by the number of values: ten of them were 3,628,800 keys for each
    name the verb is said by, built on the event loop after the robot had connected. A verb past
    `MAX_KEYS_PER_VERB` gets no key at all and is named for the session to say so; the shipped
    verbs, the widest of which needs twelve, keep every key they had (the tests above)."""
    from roboglot.drive.lanes import MAX_KEYS_PER_VERB

    odd = Verb("odd", "six values to say", _does_nothing, _OneValueEach)
    lane = ExactLane({"odd": odd}, {})
    assert math.factorial(6) > MAX_KEYS_PER_VERB
    assert lane.table == {} and lane.texts == {}, f"{len(lane.table)} keys"
    assert lane.untaken == {"odd": math.factorial(6)}
    assert lane.parse("odd a b c d e f") is None
    assert lane.parse("odd(a=a, b=b, c=c, d=d, e=e, f=f)") is None


def test_a_call_with_a_dict_in_it_shows_the_way_it_was_read() -> None:
    """The arm's `move_joints(positions=..., duration_s=...)` went to the pilot as a goal, since
    this lane read no dict: the one verb people type a number into, and the only one that was
    not theirs. The label is what the screen says ran, so it says what the numbers were."""
    matched = _lane().parse('move(vx={"shoulder_pan": 20, "gripper": -5.5}, duration_s=2)')
    assert matched is not None
    assert matched.label == "move(duration_s=2, vx={shoulder_pan: 20, gripper: -5.5})"


def test_a_dangerous_verb_is_named_and_refused() -> None:
    risky = Verb("cartwheel", "flips the body", _does_nothing, NoParams, safety_class="dangerous")
    matched = _lane([risky]).parse("cartwheel")
    assert matched is not None and matched.verb == "cartwheel"
    assert matched.refused is not None and "roboglot run" in matched.refused
