"""No word of the benchmark's own in what flies it.

RoboLab scores a pilot on tasks nobody may have prepared it for. So nothing in `roboglot-robolab`
names one: no task, no scene and no object, in the prompt, a tool's card, a refusal, a comment or
an example. A name there would be a hint to the pilot, or the first sign of code written for it.

**How the lists were made**, on 22 December 2026, from RoboLab at 364f1b88. A script took every
word out of `robolab/tasks/_metadata/task_metadata.json`: the names of its 120 tasks and of their
files, of their scenes and objects, and their instructions in all three wordings. That is 405
words, split where a name runs them together. Each was then read by hand and went to one of three
places:

- `NAMES`: a thing, a kind of thing or a place in those scenes. These may stand nowhere.
- `HINTS`: everyday words in code that would still tell a pilot what is coming, which are colours,
  materials and what those tasks ask for. These may not stand in what the pilot reads.
- Neither list: what nobody can write without, `table`, `object`, `container`, `left`, `place`,
  and `can`, which is a verb here.

`WHOLE` holds the names made of everyday words and hints alone, which no single word would give
away. Between them the three catch every one of the 120 tasks and 47 scenes and, but for the
table, of the 147 objects, in what the pilot reads.

A plural counts as its word. The lists are here and not in the package, which would otherwise ship
the very words it must not have.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("roboglot_robolab")

import roboglot_robolab
from roboglot_robolab import verbs

PACKAGE = Path(roboglot_robolab.__file__).resolve().parent
BRIDGE = Path(__file__).resolve().parents[1] / "bridge" / "robolab"

_NAMES = """
alphabet animal anza apple avocado bagel banana basket bbq bbqsauce bin birdhouse blackandbrassbowl
bluebin bottle bowl boxed bread breakfast butter canned cans carton ceramic ceramicmug cheez
chocolate citrus clamp clay coffee condiment cookie cooking cordless crabbypenholder crate cube
cubebox cup dish dishware dressing drill electric electronic eyeglasses figurine food foodpacking
fork fruit gadget glasses granola hammer husky jug juice ketchup keyboard ladle lemon lime lizard
marker masher mayonnaise measuringcup milk milkjug mouse mug mustard oatmeal onion orange pail pasta
phone pitcher plasticjerrican plasticpail plate pomegranate pot potato pudding pumpkin pumpkinlarge
pumpkinsmall rack raisin ranch recyclable recycle recycled redonion rubik salad sauce screwtoppail
shelf shelves smartphone snack soup spaghetti spam spatula speckled spoon squarepail sugar tomato
toy tuna utensil utilityjug vegetable whiteboard whitepackerbottle wireshelving workdesk yogurt
"""
_HINTS = """
beige black block blue box brown clean cleaning cleanup clutter color colored discard green grey
metal organic organization pack packing pink plastic purple red remote reorient scrub serving sort
spring stack stacked stacking storage throw toss tower unstack upright upside white wood wooden
yellow
"""
NAMES, HINTS = _NAMES.split(), _HINTS.split()
WHOLE = (
    "block stacking order agnostic",
    "block stacking specified order",
    "blue block",
    "clear organic objects",
    "clutter plastic",
    "colored blocks",
    "container a",
    "green block",
    "objects around table",
    "pick up green object",
    "red block",
    "remote control",
    "stack yellow on red",
    "storage box",
    "tool organization",
    "tools container",
    "tools picking",
    "wood block",
    "yellow block",
)

NOT_THEIRS = {
    "farend/tabletop.py": {"orange", "plate"},
    "evalrun/stream.py": {"bin"},
    "gate0.py": {"bins"},
    "setup_box.sh": {"bin", "container a", "keyboard"},
}
"""Words of these files that mean something else: a colour of the mock's own things and an outline
taken as a flat plate, the kind of a file that is no picture, what numpy's histogram calls its
intervals, and a folder of programs, a container they run in and the keyboard they are typed on."""


def words(text: str) -> list[str]:
    """The text's words, split where a name runs them together, as the lists were made. Python's
    own KeyboardInterrupt and a folder of programs called bin name nothing of RoboLab's."""
    text = re.sub(r"KeyboardInterrupt|\bbin/|/bin\b", " ", text)
    text = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return re.findall(r"[a-z]+", text.lower())


def forms(listed: list[str]) -> set[str]:
    return {word + ending for word in listed for ending in ("", "s", "es")}


def named(text: str, *, to_the_pilot: bool) -> set[str]:
    """What of RoboLab's own the text says."""
    said = words(text)
    line = f" {' '.join(said)} "
    listed = forms(NAMES) | (forms(HINTS) if to_the_pilot else set())
    return listed.intersection(said) | {whole for whole in WHOLE if f" {whole} " in line}


def strings(source: str) -> Iterator[str]:
    """Every string of a module that is not a docstring or a constant's note."""
    tree = ast.parse(source)
    notes = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in notes:
            yield node.value


@pytest.mark.parametrize(
    "text",
    [
        "Put the banana in the bowl.",
        "# as for RubiksCubeTask",
        "BBQSauceInBinTask",
        "grey_bin_left",
        "wireshelving_a01.usda",
        "e.g. two MUGS on a shelf",
        '{"camera": "wrist", "object": "marker"}',
        "BlockStackingOrderAgnosticTask",
        "the blue_block",
        "tools_picking.usda",
        "RemoteControl",
    ],
)
def test_a_name_of_the_benchmarks_is_found_however_it_is_written(text: str) -> None:
    assert named(text, to_the_pilot=False)


def test_an_everyday_word_is_none_and_a_hint_is_one_for_the_pilot_alone() -> None:
    fine = (
        "KeyboardInterrupt ends it. /usr/bin/python and bin/python can hold the object on the left "
        "of the container, above the table, and place it upwards. PlaceTask, combined, template."
    )
    assert not named(fine, to_the_pilot=True)
    for hint in ("the red object", "one block of text", "stack them", "sort by kind"):
        assert named(hint, to_the_pilot=True) and not named(hint, to_the_pilot=False)


def test_the_lists_are_sorted_and_no_word_is_in_both() -> None:
    assert sorted(NAMES) == NAMES and sorted(HINTS) == HINTS and sorted(WHOLE) == list(WHOLE)
    assert not forms(NAMES) & forms(HINTS)
    assert not {"table", "object", "container", "left", "right", "can", "tool"} & forms(
        NAMES + HINTS
    )


def test_what_the_pilot_reads_names_nothing_of_the_benchmarks() -> None:
    prompt = (PACKAGE / "pilot.md").read_text(encoding="utf-8")
    tasks = sorted((PACKAGE / "tasks").glob("*.glot"))
    assert "robot arm" in prompt and tasks, "there is something to read"
    for text in (prompt, verbs.cards(), *(task.read_text(encoding="utf-8") for task in tasks)):
        assert not named(text, to_the_pilot=True)
    # what its tools answer with is in these: their own words, the wire's and the refusals of reach
    for name in ("verbs.py", "transport.py", "__init__.py", "farend/kinematics.py"):
        for text in strings((PACKAGE / name).read_text(encoding="utf-8")):
            assert not named(text, to_the_pilot=True), f"{name}: {text!r}"


def test_no_file_of_the_package_names_anything_of_the_benchmarks() -> None:
    read = 0
    for folder in (PACKAGE, BRIDGE):
        for path in sorted(folder.rglob("*")):
            if path.suffix not in (".py", ".md", ".glot", ".sh", ".toml", ".txt"):
                continue
            read += 1
            name = path.relative_to(folder).as_posix()
            text = f"{name}\n{path.read_text(encoding='utf-8')}"
            found = named(text, to_the_pilot=False) - NOT_THEIRS.get(name, set())
            assert not found, f"{path}: {sorted(found)}"
    assert read > 10
