"""Render the days on record that an SO-101 ran Roboglot into the pages that list them, from
`ARM_BENCH` in `roboglot/adapters/catalogue.py`, or check that the pages still hold what it says.

The arm is the one body that has been on hardware, and the days it ran were once typed by hand
into every page that mentions it, so each bench day made some thirty sentences false. They sit
between two markers this script owns now. A day is added to `ARM_BENCH` and this script run, never
typed into a page. `tests/test_arm_bench.py` holds `ARM_BENCH` to the committed logs and runs this
script on every commit.

    uv run --no-sync python scripts/hardware_docs.py          # rewrite the pages
    uv run --no-sync python scripts/hardware_docs.py --check  # exit 1 if any page would change

It imports the catalogue and nothing else of Roboglot's, and reads no environment.
"""

from __future__ import annotations

import itertools
import re
import sys
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from roboglot.adapters.catalogue import ARM_BENCH

REPO = Path(__file__).resolve().parents[1]
WEB = "https://github.com/rokbenko/roboglot/blob/main/docs/examples/lerobot"
"""Where the examples are for a page read off GitHub, which is the adapter's own on PyPI."""

_START = re.compile(r"^<!-- generated: (arm-[a-z-]+)\b[^\n]*-->$", re.M)
_END = re.compile(r"^<!-- end generated: (arm-[a-z-]+) -->$", re.M)


@dataclass(frozen=True)
class Page:
    """A page with a block of this script's, and what rendering it there takes."""

    block: str
    examples: str
    """`docs/examples/lerobot`, as this page links to it."""
    width: int | None
    """The columns its paragraphs wrap at, or None for a page with a paragraph to a line."""


PAGES: dict[str, Page] = {
    "README.md": Page("arm-history", "docs/examples/lerobot", None),
    "PLAN.md": Page("arm-history", "docs/examples/lerobot", 96),
    "adapters/lerobot/README.md": Page("arm-history", WEB, 98),
    "docs/adapters/lerobot/README.md": Page("arm-days", "../../examples/lerobot", None),
    "docs/adapters/lerobot/first-run.md": Page("arm-history", "../../examples/lerobot", 98),
    "docs/adapters/lerobot/hardware-checklist.md": Page(
        "arm-history", "../../examples/lerobot", 98
    ),
    "docs/adapters/status.md": Page("arm-days", "../examples/lerobot", None),
    "docs/concepts/safety.md": Page("arm-history", "../examples/lerobot", 98),
}


def _listed(parts: Sequence[str]) -> str:
    """`a`, `a and b`, or `a, b and c`."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _days(page: Page) -> str:
    """One row per day and release, in the order they ran, each example linked to its log."""
    lines = ["| Day | Roboglot | LeRobot | What ran |", "|---|---|---|---|"]
    for day in ARM_BENCH:
        for runs in day.runs:
            logs = ", ".join(
                f"[{name}]({page.examples}/{name.lower()}/README.md)" for name in runs.examples
            )
            lines.append(
                f"| {day.day} | {runs.roboglot} | {runs.lerobot} | {logs or day.account} |"
            )
    return "\n".join(lines)


def _history(page: Page) -> str:
    """The same days in a paragraph, days in a row on the same release said together."""
    spells = [
        _listed([day.day for day in days]) + " on " + _listed(releases)
        for releases, days in (
            (releases, list(group))
            for releases, group in itertools.groupby(
                ARM_BENCH, key=lambda day: [runs.roboglot for runs in day.runs]
            )
        )
    ]
    ran = [runs for day in ARM_BENCH for runs in day.runs]
    under = []
    for lerobot, stretch in itertools.groupby(ran, key=lambda runs: runs.lerobot):
        releases = list(dict.fromkeys(runs.roboglot for runs in stretch))
        ends = releases[0] if len(releases) == 1 else f"{releases[0]} to {releases[-1]}"
        under.append(f"{lerobot} under Roboglot {ends}")
    logged = {name for runs in ran for name in runs.examples}
    text = (
        f"An SO-101 has run Roboglot on {len(ARM_BENCH)} days on record: "
        f"{', '.join(spells[:-1])}, and {spells[-1]}. "
        f"LeRobot was {_listed(under)}. The runs of {len(logged)} "
        f"[examples]({page.examples}/README.md) on those days have a log."
    )
    if page.width is None:
        return text
    return textwrap.fill(text, page.width, break_long_words=False, break_on_hyphens=False)


BLOCKS: dict[str, Callable[[Page], str]] = {"arm-days": _days, "arm-history": _history}


def start_marker(name: str) -> str:
    return (
        f"<!-- generated: {name}, by scripts/hardware_docs.py from ARM_BENCH in "
        "roboglot/adapters/catalogue.py. Change a row there and run the script, not this block. -->"
    )


def rewrite(text: str, name: str) -> str:
    """`text` with the page's block rendered afresh between its markers. Refused rather than
    guessed: a page with no block of its own, another's, two of them, or one with no end marker."""
    text = text.replace("\r\n", "\n")
    page = PAGES[name]
    starts = list(_START.finditer(text))
    if [start.group(1) for start in starts] != [page.block]:
        found = [start.group(1) for start in starts]
        raise ValueError(f"{name} carries the blocks {found}, and should carry [{page.block!r}]")
    end = _END.search(text, starts[0].end())
    if end is None or end.group(1) != page.block:
        raise ValueError(f"{name}'s block {page.block} has no end marker")
    body = BLOCKS[page.block](page)
    return (
        text[: starts[0].start()]
        + start_marker(page.block)
        + f"\n\n{body}\n\n"
        + text[end.start() :]
    )


def main(argv: Sequence[str]) -> int:
    check = "--check" in argv
    stale = []
    for name in PAGES:
        path = REPO / name
        with open(path, encoding="utf-8", newline="") as f:
            old = f.read()
        new = rewrite(old, name)
        if old.replace("\r\n", "\n") == new:
            continue
        stale.append(name)
        if not check:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(new)
    if stale and check:
        print("stale pages: " + ", ".join(stale))
        print("run: uv run --no-sync python scripts/hardware_docs.py")
        return 1
    for name in stale:
        print(f"rewrote {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
