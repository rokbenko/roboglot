"""Render what each tier means, and which extra and package every adapter has, into README.md and
`docs/adapters/status.md`, from `roboglot/adapters/catalogue.py`, or check that both still hold what
the catalogue says.

Both pages kept the two tables by hand, in words of their own, and they had drifted apart. They sit
between markers this script owns now: a row is changed in the catalogue and this script run, never
in a table. `tests/test_docs.py` runs it on every commit.

    uv run --no-sync python scripts/adapters_docs.py          # rewrite the pages
    uv run --no-sync python scripts/adapters_docs.py --check  # exit 1 if either page would change

It imports the catalogue and nothing else of Roboglot's, and reads no environment.
"""

from __future__ import annotations

import sys

from docs_blocks import Block, Script, linked, robot, table

from roboglot.adapters.catalogue import ADAPTERS, MARK, TIER_MEANING, TIERS


def tiers(page: str) -> str:
    """One row per tier, the furthest first."""
    rows = [[f"{MARK[tier]} **{tier}**", TIER_MEANING[tier]] for tier in reversed(TIERS)]
    return linked(table(("Tier", "What it means"), rows), page)


def adapters(page: str) -> str:
    """One row per adapter, in the catalogue's order. An adapter's package is named after it, which
    is the one name `roboglot/adapters/factory.py` takes it from."""
    rows = [
        [robot(info.name), f"`{info.extra}`", f"`roboglot-{info.name.replace('_', '-')}`"]
        for info in ADAPTERS
    ]
    return linked(table(("Adapter", "Extra", "Distribution"), rows), page)


_SOURCE = "roboglot/adapters/catalogue.py"

SCRIPT = Script(
    "adapters_docs",
    blocks={"tiers": Block(_SOURCE, tiers), "adapters": Block(_SOURCE, adapters)},
    pages={
        "README.md": ("tiers", "adapters"),
        "docs/adapters/status.md": ("tiers", "adapters"),
    },
)

if __name__ == "__main__":
    sys.exit(SCRIPT.main(sys.argv[1:]))
