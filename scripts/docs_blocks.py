"""The blocks the `*_docs.py` scripts write into pages, and the markers that hold them.

A table a page shows and the code decides is rendered between two markers, so it is changed in the
code and the script run, never on the page:

    <!-- generated: NAME, by scripts/SCRIPT.py from SOURCE. Change a row there ... -->

    the block

    <!-- end generated: NAME -->

Each script says which blocks it renders and on which pages, and `Script` does the rest: finds
the markers, writes between them, or with `--check` says what would change and exits 1. A new
block is put on a page as `<!-- generated: NAME -->` and its end marker, and filled by running the
script that renders it. Pages are named from the repository's root and several scripts may write on
one of them, anywhere on it and in any order: each reads its own markers and leaves the others be.
`tests/test_docs.py` runs every script over every page it writes, on every commit.

README.md has rules of its own (`README_RULES`), and a block that would break one there is refused
before it is written.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

ROBOTS: dict[str, str] = {
    "microduck": "Microduck",
    "lerobot": "LeRobot",
    "rosbridge": "rosbridge",
    "open_duck": "Open Duck Mini v2",
    "xlerobot": "XLeRobot",
    "alohamini": "AlohaMini",
    "toddlerbot": "ToddlerBot",
    "huebot": "Huebot",
    "moss": "MOSS",
    "rosarm": "Industrial arm on ROS 2",
}
"""Each adapter as a page names it. One the catalogue has and this table does not is an error
rather than a blank cell, so a new robot cannot reach a page unnamed."""

README_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r";"), "a semicolon"),
    (re.compile("[\N{EN DASH}\N{EM DASH}]| - "), "a dash as punctuation"),
    (re.compile(r"^\s*> \[!", re.M), "a GitHub alert, which PyPI prints as text"),
    (re.compile(r"^[^|\n<][^\n]*\n[^|\n<]", re.M), "a paragraph on more than one line"),
    (
        re.compile(rf"^\| (?:{'|'.join(map(re.escape, ROBOTS.values()))}) \|", re.M),
        "a row that starts with a robot's bare name, which is how the verb table's rows are found",
    ),
)
"""What README.md may not hold, which `tests/test_docs.py` reads off the page: the house style of
the one page that is a front page and a PyPI description too."""

_START = re.compile(r"^<!-- generated: ([a-z0-9-]+)\b[^\n]*-->$", re.M)
"""A block's start, with or without the sentence the script writes after its name."""
_END = re.compile(r"^<!-- end generated: ([a-z0-9-]+) -->$", re.M)


@dataclass(frozen=True)
class Block:
    """One block: the file it is rendered from, which its start marker names so a reader of the
    page knows where to change a row, and what renders it for the page it is handed."""

    source: str
    render: Callable[[str], str]
    change: str = "Change a row there and run the script, not this table."


def anywhere(render: Callable[[], str]) -> Callable[[str], str]:
    """A block that reads the same on every page."""
    return lambda _page: render()


def link(target: str, page: str) -> str:
    """`target`, a path from the repository's root, as `page` links to it."""
    path, hash_, anchor = target.partition("#")
    if path == page and anchor:
        return f"#{anchor}"
    return posixpath.relpath(path, posixpath.dirname(page) or ".") + hash_ + anchor


def linked(text: str, page: str) -> str:
    """`text`, whose links are paths from the repository's root, with each as `page` links to
    it. An address, and an anchor on the page itself, are left as they are."""
    return re.sub(
        r"\]\((?![a-z]+:|#)([^)\s]+)\)", lambda found: f"]({link(found.group(1), page)})", text
    )


def cell(text: str) -> str:
    """A table cell: a pipe escaped, so `off|shadow|on` cannot split a row."""
    return text.replace("|", "\\|")


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def robot(name: str) -> str:
    """The adapter `name` as a page names it, linked to its own page from the repository's root."""
    try:
        return f"[{ROBOTS[name]}](docs/adapters/{name}/README.md)"
    except KeyError:
        raise SystemExit(
            f"scripts/docs_blocks.py has no name for {name!r}: add it to ROBOTS"
        ) from None


@dataclass(frozen=True)
class Script:
    """One script's blocks, by the name their markers carry, and which of them each page has."""

    name: str
    blocks: Mapping[str, Block]
    pages: Mapping[str, tuple[str, ...]]
    """By the page's path from the repository's root, each block once. Their order is the page's."""

    def start_marker(self, name: str) -> str:
        block = self.blocks[name]
        return (
            f"<!-- generated: {name}, by scripts/{self.name}.py from {block.source}. "
            f"{block.change} -->"
        )

    def _mine(self, start: re.Match[str]) -> bool:
        return start.group(1) in self.blocks or f"by scripts/{self.name}.py" in start.group(0)

    def rewrite(self, text: str, page: str) -> str:
        """`text` with every block of this script's that `page` carries rendered afresh between
        its markers.

        Refused rather than guessed: a block this script does not know, one the page should carry
        and does not, one that appears twice, one with no end marker before the next block's, and
        one README.md may not hold."""
        text = text.replace("\r\n", "\n")
        wanted = self.pages[page]
        found = [start.group(1) for start in _START.finditer(text) if self._mine(start)]
        if unknown := sorted(set(found) - set(self.blocks)):
            raise ValueError(f"{page} has blocks this script does not render: {unknown}")
        if sorted(found) != sorted(wanted):
            raise ValueError(
                f"{page} carries the blocks {found}, and should carry {list(wanted)}, each once"
            )
        for name in wanted:
            start = next(m for m in _START.finditer(text) if m.group(1) == name)
            end = _END.search(text, start.end())
            if end is None or end.group(1) != name:
                raise ValueError(f"{page}'s block {name} has no end marker")
            body = self.blocks[name].render(page)
            if page == "README.md":
                for rule, what in README_RULES:
                    if broken := rule.search(body):
                        raise ValueError(
                            f"README.md's block {name} would hold {what}: {broken.group(0)!r}"
                        )
            text = (
                text[: start.start()]
                + f"{self.start_marker(name)}\n\n{body}\n\n"
                + text[end.start() :]
            )
        return text

    def main(self, argv: Sequence[str]) -> int:
        check = "--check" in argv
        stale = []
        for page in self.pages:
            path = REPO / page
            with open(path, encoding="utf-8", newline="") as f:
                old = f.read()
            new = self.rewrite(old, page)
            if old.replace("\r\n", "\n") == new:
                continue
            stale.append(page)
            if not check:
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(new)
        if stale and check:
            print("stale pages: " + ", ".join(stale))
            print(f"run: uv run --no-sync python scripts/{self.name}.py")
            return 1
        for page in stale:
            print(f"rewrote {page}")
        return 0
