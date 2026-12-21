"""What a page of the documentation looks like to somebody who reads it.

`tests/test_docs.py` holds what the pages say to the code. This holds how they say it. Until
December 2026 they said it in walls: hundreds of paragraphs over a hundred words, the longest near a
thousand, each with a rule, its exception, its reason and its history in one breath. They were
rewritten as short paragraphs, lists and folds, and nothing keeps the next edit from adding one more
clause to a paragraph until it is a wall again. So a page that grows one fails here, with the
paragraph's first words.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from roboglot.glotfile.parser import load_glot

REPO = Path(__file__).resolve().parents[1]

WALL = 100
"""How many words a paragraph, a list item or a quotation may have where a reader meets it. Nearly
every one is 20 to 70. A longer one wants splitting, a list, or a fold for what only some need."""

HISTORY = (
    "docs/adr/",
    "docs/design/",
    "docs/examples/lerobot/e",
    "caap/results/",
    "caap/policies/",
)
"""What records how things were, and is not rewritten: decisions, design notes, logged runs, and
CaaP 0.1's evidence, kept byte for byte as CaaP measured it."""

NOT_OURS_TO_SHAPE = {
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",  # the Contributor Covenant's own text
    "docs/examples/lerobot/run-sheet.md",  # cards read one at a time at the bench
    "docs/passport/spec.md",  # normative: its sentences are the protocol
}


def _pages() -> list[Path]:
    """Every page somebody reads to find out how Roboglot is now, the root's, `.github`'s and the
    adapters', roboglot-caap's, roboglot-robolab's and the bridges' own among them."""
    found = [
        *REPO.glob("*.md"),
        *(REPO / ".github").rglob("*.md"),
        *(REPO / "docs").rglob("*.md"),
        *(REPO / "adapters").glob("*/README.md"),
        REPO / "caap" / "README.md",
        REPO / "robolab" / "README.md",
        *(REPO / "bridge").glob("*/README.md"),
    ]
    kept = []
    for path in sorted(found):
        rel = path.relative_to(REPO).as_posix()
        if rel not in NOT_OURS_TO_SHAPE and not rel.startswith(HISTORY):
            kept.append(path)
    return kept


GENERATED = ("<!-- generated: ", "<!-- example-log table")
GENERATED_ENDS = ("<!-- end generated: ", "<!-- end of the example-log table")
_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_FENCE = re.compile(r"^\s*(?:>\s?)*(```|~~~)")


def _paragraphs(text: str) -> Iterator[tuple[int, str, bool]]:
    """Each run of prose in `text`: the line it starts on, its words on one line, and whether it
    stands in a fold. A list item is one of its own, and so is a paragraph of a quotation or an
    alert. Code, tables, headings, HTML and generated blocks are none."""
    lines: list[str] = []
    start = fold = 0
    fenced = generated = False

    def said() -> Iterator[tuple[int, str, bool]]:
        if lines:
            yield start, " ".join(lines), fold > 0
            lines.clear()

    for number, raw in enumerate(text.splitlines(), 1):
        if _FENCE.match(raw):
            yield from said()
            fenced = not fenced
            continue
        if fenced:
            continue
        line = re.sub(r"^\s*(?:>\s?)+", "", raw) if raw.lstrip().startswith(">") else raw
        stripped = line.strip()
        if stripped.startswith("<!--"):
            yield from said()
            # what stands between a generated block's two markers (`scripts/docs_blocks.py`) is the
            # script's to shape, and a page is read past its end marker again
            generated = stripped.startswith(GENERATED) or (
                generated and not stripped.startswith(GENERATED_ENDS)
            )
            continue
        fold += stripped.count("<details")
        if not stripped or stripped.startswith(("<", "#", "|", "[!")) or generated:
            yield from said()
            fold -= stripped.count("</details>")
            continue
        if _ITEM.match(line):
            yield from said()
        if not lines:
            start = number
        lines.append(_ITEM.sub("", line).strip() if not lines else stripped)
    yield from said()


def test_the_paragraphs_of_a_page_are_found_as_a_reader_sees_them() -> None:
    """The measure itself, on every shape a page here has. One that skipped a list item, read
    nothing after a generated block, or counted a fold as if it were open, would let a wall through
    or refuse a page for nothing."""
    page = """# Title

One two
three.

- four five
  six
- seven

> [!WARNING]
> eight nine
>
> ten

| a | table |
|---|---|

```
code that is not prose
```

<details>
<summary>More</summary>

eleven twelve

</details>

<!-- generated: rows, by scripts/x.py from x.py. -->
thirteen
<!-- end generated: rows -->

fourteen
"""
    assert [(words, folded) for _line, words, folded in _paragraphs(page)] == [
        ("One two three.", False),
        ("four five six", False),
        ("seven", False),
        ("eight nine", False),
        ("ten", False),
        ("eleven twelve", True),
        ("fourteen", False),
    ]


@pytest.mark.parametrize("page", _pages(), ids=lambda path: path.relative_to(REPO).as_posix())
def test_no_paragraph_a_reader_meets_is_a_wall(page: Path) -> None:
    walls = [
        f"line {line}, {len(words.split())} words: {words[:80]}..."
        for line, words, folded in _paragraphs(page.read_text(encoding="utf-8"))
        if not folded and len(words.split()) > WALL
    ]
    assert not walls, (
        f"{page.relative_to(REPO).as_posix()} has paragraphs over {WALL} words. Split each, make a "
        "list of what is parallel, or fold what only some readers need:\n" + "\n".join(walls)
    )


def _readme() -> str:
    return (REPO / "README.md").read_text(encoding="utf-8")


def _unfenced(text: str) -> str:
    kept, fenced = [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
            line = ""
        kept.append("" if fenced else line)
    return "\n".join(kept)


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading, as `tests/test_docs.py` has it."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"`|<[^>]+>", "", heading))
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def test_the_readmes_contents_list_every_section_in_order() -> None:
    """The contents are folded, so a section with no line there is one nobody opens the list for."""
    prose = _unfenced(_readme())
    contents, body = prose.split("\n## Table of Contents\n", 1)[1].split("\n## ", 1)
    listed = re.findall(r"^\s*[-*] \[.*\]\(#([^)]+)\)$", contents, flags=re.M)
    headings = re.findall(r"^#{2,3}\s+(.+?)\s*$", "## " + body, flags=re.M)
    assert listed == [_slug(heading) for heading in headings]


def test_no_heading_of_the_readme_is_in_a_fold() -> None:
    """A link to a heading inside a closed fold lands nowhere in some browsers, and somebody who
    scrolls by never learns that the section is there."""
    fold = 0
    hidden = []
    for line in _unfenced(_readme()).splitlines():
        fold += line.count("<details")
        if fold and re.match(r"#{1,6} ", line):
            hidden.append(line)
        fold -= line.count("</details>")
    assert fold == 0, "a fold is opened and never closed, or the other way round"
    assert not hidden, hidden


def _robots_of_the_run(command: str) -> list[str]:
    """Each robot a `roboglot run` drives, as `<adapter>[:<backend>]`: those its `--robot` names,
    or else those of the task it names, read as Roboglot reads a task. The README's first run
    names a starter task, which says its robot itself."""
    named = re.findall(r"--robot[ =](\S+)", command)
    if named:
        return named
    task = re.search(r"roboglot run (\S+)", command)
    assert task is not None, command
    robots = load_glot(task[1]).frontmatter.robots
    return [robots] if isinstance(robots, str) else list((robots or {}).values())


def test_the_first_command_of_the_readme_needs_no_robot_and_comes_early() -> None:
    """Somebody who has a minute and no robot decides here whether this is for them. The page once
    had some 6,650 words before the first command that needed no hardware, and nobody reads that
    far."""
    readme = _readme()
    first = re.search(r"^```bash\n(.*?)^```$", readme, flags=re.M | re.S)
    assert first is not None
    assert "lerobot:real" not in first[1] and "--address" not in first[1], first[1]
    tried = re.search(
        r"^```bash\n((?:(?!^```$).)*?roboglot run.*?)^```$", readme, flags=re.M | re.S
    )
    assert tried is not None, "the README shows no `roboglot run`"
    robots = _robots_of_the_run(tried[1])
    assert robots and all(robot.endswith(":mock") for robot in robots), (
        f"the first run shown is one on a mock, and it drives {robots}"
    )
    before = sum(
        len(words.split())
        for _line, words, folded in _paragraphs(readme[: first.start()])
        if not folded
    )
    assert before <= 600, f"{before} words stand before the first command"


def test_the_readmes_passport_section_keeps_its_size_against_the_pages_it_sums_up() -> None:
    """`scripts/passport_readme_ratio.py` says the rule and had to be run by hand."""
    ran = subprocess.run(
        [sys.executable, "-X", "utf8", str(REPO / "scripts" / "passport_readme_ratio.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr


_CLONE = re.compile(
    r"git clone\s+(?:-\S+\s+)*(?P<url>(?:https://|git@)\S+?)(?:\.git)?(?=[\s\"'\\]|$)"
    r"(?:[ \t]+(?P<into>[^\s&#\"'\\]+))?"
)
_CD = re.compile(r"(?:^|&&|;)\s*cd\s+(?P<to>[^\s&;\"'\\]+)")


def _clones() -> Iterator[tuple[str, int, str, str]]:
    """Each `git clone` of an address in a living page or in code that a `cd` follows, on the same
    line after `&&` or on the next, with the folder the clone makes and the one the `cd` names."""
    listed = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    for name in listed:
        if not name.endswith((".md", ".py", ".sh", ".yml", ".yaml")):
            continue
        if name.startswith(HISTORY) or name == "CHANGELOG.md":
            continue
        lines = (REPO / name).read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            clone = _CLONE.search(line)
            if clone is None:
                continue
            made = clone["into"] or clone["url"].rstrip("/").rsplit("/", 1)[-1]
            then = _CD.search(line[clone.end() :])
            if then is None and number < len(lines):
                then = _CD.search(lines[number].strip().strip("\"'"))
            if then is not None:
                yield name, number, made.rstrip("/"), then["to"]


def test_a_clone_line_goes_into_the_folder_its_clone_makes() -> None:
    """The rename left the clone lines going into a folder no clone makes: `cd Roboglot`, after a
    clone of the repository under its earlier name. Each `git clone` of an address in a living page
    or in code that a `cd` follows goes into the folder that clone makes, or one inside it, which
    is the address's last part unless the line names a folder of its own."""
    clones = list(_clones())
    pages = {name for name, *_ in clones}
    assert {"README.md", "CONTRIBUTING.md"} <= pages, f"no clone line found in {pages}"
    wrong = [
        f"{name}:{number}: the clone makes {made}/ and the cd after it goes into {to}"
        for name, number, made, to in clones
        if to != made and not to.startswith(made + "/")
    ]
    assert not wrong, "\n".join(wrong)
