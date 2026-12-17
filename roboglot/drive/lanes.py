"""What a typed line means, before anything is asked of anybody: the brake, the session's own
words, and the exact lane, which matches a line that names a call outright in microseconds.

Everything here is pure and synchronous. A line the brake takes never waits on a network, a
parse or a lock, and a line the exact lane cannot read goes on to the pilot.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from roboglot.drive.presets import Preset
from roboglot.verbs.aliases import ALIASES
from roboglot.verbs.registry import Verb

MAX_CALLS_PER_VERB = 12
"""The most calls a verb may have and still be read as a closed set of them, which the exact lane
takes whole. The widest verb Roboglot ships has six (`gripper` on a two-armed body: three sides
times open or shut), so this is headroom rather than a limit, and the exact lane's own bounds are
derived from it (`CHOSEN_VALUES`, `MAX_KEYS_PER_VERB`). A task file lists at most this many
instructions for `manipulate` (`MAX_INSTRUCTIONS`), so each of them is one call."""


@dataclass(frozen=True)
class Call:
    """One concrete call a verb allows, and how it is spelled: `gripper(open=false)`, which the
    exact lane reads as the call written out and the session's record prints."""

    name: str
    arguments: dict[str, Any]
    label: str


def _closed_values(spec: Mapping[str, Any]) -> list[Any] | None:
    """The values this property can take, when they are a closed set, else None."""
    if "const" in spec:
        return [spec["const"]]
    if isinstance(spec.get("enum"), list):
        return list(spec["enum"])
    if spec.get("type") == "boolean":
        return [True, False]
    return None


def _allows_null(spec: Mapping[str, Any]) -> bool:
    if spec.get("type") == "null":
        return True
    return any(
        isinstance(member, Mapping) and member.get("type") == "null"
        for member in spec.get("anyOf") or ()
    )


def _inert(spec: Mapping[str, Any], *, required: bool) -> bool:
    """Whether leaving this property out chooses nothing by leaving it out.

    This is the hinge of the whole rule, and the two cases it separates look alike until you
    read the default. `gaze` has a nullable `bearing_deg` defaulting to null: omitted, it has
    no value at all, and the verb does exactly what its enum says. `move` has `vx` defaulting
    to 0.15, so `move()` walks the robot at 0.15 m/s, a speed chosen by not choosing. A
    default of null means nothing, and a default of 0.15 means 0.15."""
    if required:
        return False
    return "default" in spec and spec["default"] is None and _allows_null(spec)


def _label_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return json.dumps(value)


def _label(name: str, arguments: Mapping[str, Any]) -> str:
    """How one concrete call is spelled, everywhere it is spelled. Sorted by key, so the same call
    reads the same whatever order its arguments arrived in: the exact lane reads a label back as
    the call written out (`ExactLane._written`), so the spelling is load-bearing."""
    shown = ", ".join(f"{prop}={_label_value(arguments[prop])}" for prop in sorted(arguments))
    return f"{name}({shown})" if shown else name


def discrete_calls(schema: Mapping[str, Any]) -> list[Call] | None:
    """Every concrete call this tool allows, or None when it is not a closed set of calls.

    Takes a whole tool schema, as `Verb.tool_schema()` builds it. A tool is one when every
    property it has is either a closed set, an enum, a const or a boolean, or inert. One property
    that is a number, a free string, an object or an array, and the call is a value rather than
    one of a few: the exact lane reads such a verb only written out, or as the text it takes.
    """
    name = str(schema.get("name") or "")
    inner = schema.get("input_schema") or {}
    properties: Mapping[str, Any] = inner.get("properties") or {}
    required = set(inner.get("required") or ())
    closed: list[tuple[str, list[Any]]] = []
    for prop in sorted(properties):
        spec = properties[prop]
        if not isinstance(spec, Mapping):
            return None
        # An object or an array is continuous whatever else it says about itself. The arm's
        # `positions` is the case this exists for: a free-form map of joint name to degrees
        # whose keys the schema never lists.
        if spec.get("type") in ("object", "array"):
            return None
        values = _closed_values(spec)
        if values is not None:
            closed.append((prop, values))
        elif not _inert(spec, required=prop in required):
            return None
    total = 1
    for _prop, values in closed:
        total *= max(len(values), 1)
    if total > MAX_CALLS_PER_VERB:
        return None
    calls: list[Call] = []
    for combination in itertools.product(*(values for _prop, values in closed)):
        arguments = {
            prop: value for (prop, _values), value in zip(closed, combination, strict=True)
        }
        calls.append(Call(name=name, arguments=arguments, label=_label(name, arguments)))
    return calls


BRAKE_WORDS = ("", "stop", "halt", "brake", "q")
"""A line that is one of these, or starts with one as a whole word, brakes: an empty Enter, `stop`,
`halt`, `brake` and `q`. By word, so "quack" never brakes, and "stop now" does."""

SESSION_WORDS = ("help", "status", "quit", "exit")
"""Words that are the session's own, read after the brake and before any call."""

YES = ("y", "yes")
NO = ("n", "no")
"""The answers to a question drive puts, `did you mean kick(leg=left)? [y/N]`: a lone `y` or
`yes`, and a lone `n` or `no`."""

PRESET_VERBS = ("walk", "go", "move")
"""What may stand before `forward` or `back`: "walk forward" is the preset `forward`."""

CHOSEN_VALUES = int(math.log2(MAX_CALLS_PER_VERB))
"""The most values one call can carry when each is a choice of two or more: as many twos as
multiply to no more than `MAX_CALLS_PER_VERB`, which is three under its twelve."""

MAX_KEYS_PER_VERB = MAX_CALLS_PER_VERB * math.factorial(CHOSEN_VALUES)
"""The most lines the exact lane takes for one verb's calls, each call's values said in every
order: as many as a verb can need while every value it is said with is a choice, which is
`MAX_CALLS_PER_VERB` calls of `CHOSEN_VALUES` values each, seventy-two. The widest verb Roboglot
ships needs twelve. Only a parameter of one value, a `const` or an enum of one, takes a verb past
it: it adds a value to say and no call, so `discrete_calls` lets it by, and every
ordering of it was a key, built on the event loop after the robot had connected and its heartbeat
started. Ten of them were 3,628,800 keys for each name the verb is said by."""

UNTAKEN = (
    "{verb}: the exact lane cannot read it, since its calls said with their values in every "
    "order would be {ways} lines, past the {most} it takes for one verb, so a line naming it goes "
    "on to the pilot"
)
"""Said once, as the session opens, of each verb past `MAX_KEYS_PER_VERB`."""

_WORD = re.compile(r"[a-z0-9_'.\-]+")
_WORD_ANY_CASE = re.compile(_WORD.pattern, re.IGNORECASE)
"""`_WORD` on a line as typed, for finding where its words end in it."""


def words(line: str) -> list[str]:
    """A line's words as the lanes compare them: casefolded, punctuation around them dropped, and
    `_` read as a space, so `report_state` and "report state" are one call. A full stop at a
    word's end and a quote at either end are punctuation too, so "Stop." brakes as "stop" does,
    while a point inside a number and a minus before one stay."""
    found = _WORD.findall(line.casefold().replace("_", " ").replace(",", " "))
    return [w for w in (word.strip("'").rstrip(".") for word in found) if w]


def is_brake(line: str) -> bool:
    """A line with no letter or digit in it, an empty Enter or a `-` among them, or one whose
    first word, read up to a hyphen, is a brake word: "stop-now" and "-stop" brake, and so does
    "q-tip", while "quack" and "stopwatch" do not. Erring on the side of braking, since a false
    brake costs a line typed again and a missed one can cost a fall."""
    if not any(ch.isalnum() for ch in line):
        return True
    said = words(line)
    if not said:
        return True
    first = next((part for part in said[0].split("-") if part), "")
    return first in BRAKE_WORDS[1:]


def session_word(line: str) -> str | None:
    said = words(line)
    return said[0] if len(said) == 1 and said[0] in SESSION_WORDS else None


def answer_word(line: str) -> bool | None:
    """True for a lone yes, False for a lone no, and None for any other line."""
    said = words(line)
    if len(said) != 1:
        return None
    if said[0] in YES:
        return True
    if said[0] in NO:
        return False
    return None


@dataclass(frozen=True)
class Matched:
    """A line the exact lane read: the call it names, as the executor will be handed it, and how
    it was said, or why such a call is not drive's to run."""

    verb: str
    arguments: dict[str, Any] = field(default_factory=dict)
    label: str = ""
    preset: str | None = None
    refused: str | None = None


def _key(said: Iterable[str]) -> str:
    return " ".join(said)


def _rendered(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_rendered(v)}" for k, v in value.items()) + "}"
    return str(value).casefold()


class ExactLane:
    """Every line that names a call outright, for one body and one contract, built once when the
    session connects.

    Its keys are the labels of every closed-set call an allowed verb has
    (`discrete_calls`, `kick(leg=left)`), the verb's name with those values in any order
    ("kick left"), the bare name of a verb with nothing required, which is the call with the verb's
    own defaults, each alias of those, and the presets' phrasings. A verb's own call beats a
    preset spelled the same way. Two more forms are read as they come: a call written out,
    `move(vx=0.2)`, whose values are taken as literals and never evaluated, and a verb whose one
    required parameter is a string, which takes the rest of the line ("say good morning")."""

    def __init__(self, verbs: Mapping[str, Verb], presets: Mapping[str, Preset]) -> None:
        self.verbs = dict(verbs)
        self.table: dict[str, Matched] = {}
        self.texts: dict[str, tuple[str, str]] = {}
        """A verb's spoken names to it and the string parameter the rest of the line fills."""
        self.names: dict[str, str] = {}
        """Every way a verb is spelled, its aliases included, to its own name."""
        self.untaken: dict[str, int] = {}
        """Each verb this lane reads nothing of, to the lines its calls would have been said as,
        more than `MAX_KEYS_PER_VERB`, for the session to say so (`UNTAKEN`)."""
        for name in self.verbs:
            self.names[_key(words(name))] = name
        for alias, target in ALIASES.items():
            if target in self.verbs:
                self.names[_key(words(alias))] = target
        for preset in presets.values():
            for phrase in self._phrasings(preset.name):
                self.table[phrase] = Matched(
                    "move", dict(preset.call), preset.says(), preset=preset.name
                )
        for spoken, name in self.names.items():
            self._add_verb(spoken, name, self.verbs[name])
        if self.untaken:
            # nor read written out, so the lane reads nothing of such a verb, as `UNTAKEN` says
            self.names = {s: n for s, n in self.names.items() if n not in self.untaken}

    @staticmethod
    def _phrasings(preset: str) -> list[str]:
        if preset in ("forward", "back"):
            return [preset, *(f"{verb} {preset}" for verb in PRESET_VERBS)]
        return [preset]

    def _add_verb(self, spoken: str, name: str, verb: Verb) -> None:
        schema = verb.tool_schema()
        inner = schema.get("input_schema") or {}
        required = list(inner.get("required") or ())
        properties: Mapping[str, Any] = inner.get("properties") or {}
        calls = discrete_calls({**schema, "name": name}) or []
        # counted before a key is made, so a verb past the bound costs no more than the count
        ways = sum(math.factorial(len(call.arguments)) for call in calls)
        if ways > MAX_KEYS_PER_VERB:
            self.untaken[name] = ways
            return
        # The labels themselves, `kick(leg=left)`, are read as calls written out (`_written`),
        # which gives each the same arguments and the same spelling.
        for call in calls:
            matched = self._matched(name, verb, call.arguments, call.label)
            values = [_rendered(v) for v in call.arguments.values()]
            for order in itertools.permutations(values):
                self.table[_key([spoken, *order])] = matched
        if not required:
            # after the presets, so a verb's own name beats a preset spelled the same way
            self.table[spoken] = self._matched(name, verb, {}, name)
        if len(required) == 1 and (properties.get(required[0]) or {}).get("type") == "string":
            self.texts[spoken] = (name, required[0])

    @staticmethod
    def _matched(name: str, verb: Verb, arguments: dict[str, Any], label: str) -> Matched:
        refused = None
        if verb.safety_class == "dangerous":
            refused = (
                f"{name} is dangerous, and only a person answering at a terminal in `roboglot run` "
                "may clear it: drive never runs it"
            )
        return Matched(name, dict(arguments), label, refused=refused)

    def parse(self, line: str) -> Matched | None:
        """The call `line` names outright, or None for a line this lane cannot read."""
        said = words(line)
        if not said:
            return None
        if (hit := self.table.get(_key(said))) is not None:
            return hit
        if (written := self._written(line)) is not None:
            return written
        for size in range(min(len(said) - 1, 3), 0, -1):
            spoken = _key(said[:size])
            if spoken in self.texts:
                name, prop = self.texts[spoken]
                rest = self._rest(line, size)
                if rest:
                    label = f"{name}({prop}={rest!r})"
                    return self._matched(name, self.verbs[name], {prop: rest}, label)
        return None

    @staticmethod
    def _rest(line: str, size: int) -> str:
        """The line after its first `size` words as `words` counts them, as typed. Counted as
        `words` counts, `_` a space among them, or "mark_place front door" was the name "door"."""
        spaced = line.replace("_", " ").replace(",", " ")  # the same length as the line
        count = 0
        for match in _WORD_ANY_CASE.finditer(spaced):
            if not match.group().strip("'").rstrip("."):
                continue
            count += 1
            if count == size:
                return line[match.end() :].strip()
        return ""

    def _written(self, line: str) -> Matched | None:
        """A call written out as `name(key=value, ...)`, its values read as literals: numbers,
        strings, true and false, a bare word as the string it spells, and a `{key: value}` of
        those, which is how the arm's `move_joints` takes its positions. Nothing is evaluated,
        and anything else, a name it calls, an operator or a starred argument, is not a call
        this lane reads. The numbers are the person's own, and the executor validates and clamps
        them as it does anybody's."""
        text = line.strip()
        if "(" not in text or not text.endswith(")"):
            return None
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError:
            return None
        node = tree.body
        if not isinstance(node, ast.Call) or node.args or not isinstance(node.func, ast.Name):
            return None
        name = self.names.get(_key(words(node.func.id)))
        if name is None:
            return None
        arguments: dict[str, Any] = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                return None
            value = _literal(keyword.value)
            if value is _NOT_LITERAL:
                return None
            arguments[keyword.arg] = value
        shown = ", ".join(f"{k}={_rendered(v)}" for k, v in sorted(arguments.items()))
        return self._matched(name, self.verbs[name], arguments, f"{name}({shown})")


_NOT_LITERAL = object()


def _literal(node: ast.expr) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float | str | bool):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int | float)
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    if isinstance(node, ast.Name):
        lowered = node.id.casefold()
        if lowered in ("true", "false"):
            return lowered == "true"
        return node.id
    if isinstance(node, ast.Dict):
        read: dict[str, Any] = {}
        for key, value in zip(node.keys, node.values, strict=True):
            # `{**more}` has no key here, and a key is a joint's name: text, written or bare
            name = None if key is None else _literal(key)
            shown = _literal(value)
            if not isinstance(name, str) or shown is _NOT_LITERAL:
                return _NOT_LITERAL
            read[name] = shown
        return read
    return _NOT_LITERAL
