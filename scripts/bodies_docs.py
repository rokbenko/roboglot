"""Render the table of the bodies Roboglot only describes into `docs/adapters/status.md`, from the
body files under `roboglot/adapters/bodies/`, or check that the page still holds what they say.

A described body (ADR-0077) is one YAML and no code, so nothing but this table would ever put
its numbers on a page. The table sits between two markers this script owns. A figure is changed
in the body file and this script run, never in the table, and a test runs it on every commit and
fails when the page says something the files no longer do.

    uv run --no-sync python scripts/bodies_docs.py          # rewrite the page
    uv run --no-sync python scripts/bodies_docs.py --check  # exit 1 if the page would change

It imports the described module and the catalogue and nothing else of Roboglot's, and reads no
environment.
"""

from __future__ import annotations

import re
import sys

from docs_blocks import Block, Script, anywhere, table

from roboglot.adapters.catalogue import DESCRIBED, DESCRIBED_BODIES
from roboglot.adapters.described import DRIVES_NOTHING, describe
from roboglot.adapters.manifest import Figure, RobotManifest

_READ = re.compile(r"read (\d{4}-\d{2}-\d{2})")


def _line(text: str) -> str:
    """A body file's text on one line, however the YAML wrapped it."""
    return " ".join(text.split())


def _figure(fig: Figure | None, unit: str, *, absent: str = "not published") -> str:
    """`60 kg (official)`, with the note where the figure carries one; `not published` where the
    maker did not say, which is what the prompt tells the pilot too, for every figure the prompt
    lists as a gap. A back load is the one it does not: there the words are the verdict gate's."""
    if fig is None:
        return absent
    amount = f"{fig.value:g} {unit}".rstrip()
    note = f", {fig.note}" if fig.note else ""
    return _line(f"{amount} ({fig.confidence}{note})")


def _sources(manifest: RobotManifest) -> str:
    """Who the figures are read from, each source named once by its head, and the dates read."""
    sheet = manifest.datasheet
    assert sheet is not None
    heads: list[str] = []
    dates: set[str] = set()
    for _label, fig, _unit in sheet.known():
        head = fig.source.split(":", 1)[0]
        if head not in heads:
            heads.append(head)
        dates.update(_READ.findall(fig.source))
    when = ", ".join(sorted(dates))
    return _line(f"{'; '.join(heads)} (read {when})" if when else "; ".join(heads))


def _what(manifest: RobotManifest) -> str:
    """The blurb without the clause the section's heading already says of every row."""
    blurb = manifest.blurb
    tail = f"; {DRIVES_NOTHING}"
    if blurb.endswith(tail):
        blurb = blurb[: -len(tail)]
    return _line(blurb)


def described_bodies() -> str:
    """One row per described body, in the catalogue's order."""
    rows = []
    for name in DESCRIBED_BODIES:
        m = describe(name)
        sheet = m.datasheet
        assert sheet is not None, name
        tethered = "mains powered" if sheet.tethered else "not published"
        held = "none to hold with" if sheet.manipulator == "none" else "not published"
        rides = "it does not move" if m.mobility == "none" else "not published"
        rows.append(
            [
                f"`{DESCRIBED}:{name}`",
                _what(m),
                _figure(sheet.mass_kg, "kg"),
                _figure(sheet.height_m, "m"),
                _figure(sheet.dof, ""),
                _figure(sheet.payload_kg, "kg", absent=held),
                _figure(sheet.carries_kg, "kg", absent=rides),
                _figure(sheet.reach_m, "m", absent=held),
                _figure(sheet.endurance_min, "min", absent=tethered),
                _sources(m),
            ]
        )
    header = (
        "`--robot`",
        "What it is",
        "Mass",
        "Height",
        "Joints",
        "Payload",
        "Back load",
        "Reach",
        "Endurance",
        "Figures from",
    )
    return table(header, rows)


SCRIPT = Script(
    "bodies_docs",
    blocks={
        "described-bodies": Block(
            "roboglot/adapters/bodies/*.yaml",
            anywhere(described_bodies),
            "Change a body file and run the script, not this table.",
        )
    },
    pages={"docs/adapters/status.md": ("described-bodies",)},
)

if __name__ == "__main__":
    sys.exit(SCRIPT.main(sys.argv[1:]))
