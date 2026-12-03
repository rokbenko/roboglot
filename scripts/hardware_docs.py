"""Render the days on record that an SO-101 ran Roboglot into the pages that list them, from
`ARM_BENCH` in `roboglot/adapters/catalogue.py`, or check that the pages still hold what it says.

The arm is the one body that has been on hardware, and the days it ran were once typed by hand
into every page that mentions it, so each bench day made some thirty sentences false. They sit
between two markers this script owns now. A day is added to `ARM_BENCH` and this script run, never
typed into a page. `tests/test_arm_bench.py` holds `ARM_BENCH` to the committed logs, and
`tests/test_docs.py` runs this script on every commit.

    uv run --no-sync python scripts/hardware_docs.py          # rewrite the pages
    uv run --no-sync python scripts/hardware_docs.py --check  # exit 1 if any page would change

It imports the catalogue and nothing else of Roboglot's, and reads no environment.
"""

from __future__ import annotations

import itertools
import sys
import textwrap
from collections.abc import Sequence

from docs_blocks import Block, Script, link

from roboglot.adapters.catalogue import ARM_BENCH

EXAMPLES = "docs/examples/lerobot"
ON_THE_WEB = {
    "adapters/lerobot/README.md": f"https://github.com/rokbenko/roboglot/blob/main/{EXAMPLES}"
}
"""Where the examples are for a page read off GitHub, which is the adapter's own on PyPI."""

WIDTH = {
    "PLAN.md": 96,
    "adapters/lerobot/README.md": 98,
    "docs/adapters/lerobot/first-run.md": 98,
    "docs/adapters/lerobot/hardware-checklist.md": 98,
    "docs/concepts/safety.md": 98,
}
"""The columns a page's paragraphs wrap at. A page that is not here has a paragraph to a line."""


def _examples(page: str) -> str:
    return ON_THE_WEB.get(page) or link(EXAMPLES, page)


def _listed(parts: Sequence[str]) -> str:
    """`a`, `a and b`, or `a, b and c`."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _days(page: str) -> str:
    """One row per day and release, in the order they ran, each example linked to its log."""
    lines = ["| Day | Roboglot | LeRobot | What ran |", "|---|---|---|---|"]
    for day in ARM_BENCH:
        for runs in day.runs:
            logs = ", ".join(
                f"[{name}]({_examples(page)}/{name.lower()}/README.md)" for name in runs.examples
            )
            lines.append(
                f"| {day.day} | {runs.roboglot} | {runs.lerobot} | {logs or day.account} |"
            )
    return "\n".join(lines)


def _history(page: str) -> str:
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
        f"[examples]({_examples(page)}/README.md) on those days have a log."
    )
    if page not in WIDTH:
        return text
    return textwrap.fill(text, WIDTH[page], break_long_words=False, break_on_hyphens=False)


_SOURCE = "ARM_BENCH in roboglot/adapters/catalogue.py"
_CHANGE = "Change a row there and run the script, not this block."

SCRIPT = Script(
    "hardware_docs",
    blocks={
        "arm-days": Block(_SOURCE, _days, _CHANGE),
        "arm-history": Block(_SOURCE, _history, _CHANGE),
    },
    pages={
        "README.md": ("arm-history",),
        "PLAN.md": ("arm-history",),
        "adapters/lerobot/README.md": ("arm-history",),
        "docs/adapters/lerobot/README.md": ("arm-days",),
        "docs/adapters/lerobot/first-run.md": ("arm-history",),
        "docs/adapters/lerobot/hardware-checklist.md": ("arm-history",),
        "docs/adapters/status.md": ("arm-days",),
        "docs/concepts/safety.md": ("arm-history",),
    },
)

if __name__ == "__main__":
    sys.exit(SCRIPT.main(sys.argv[1:]))
