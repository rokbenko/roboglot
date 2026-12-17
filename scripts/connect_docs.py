"""Render what connecting each real backend takes into README.md, from the connect blocks in
`roboglot/adapters/catalogue.py`, or check that the README still holds what the catalogue says.

The table sits between two markers this script owns. A block is changed in the catalogue and this
script run, never in the table, and a test runs it on every commit and fails when the README says
something the catalogue no longer does.

    uv run --no-sync python scripts/connect_docs.py          # rewrite the README's table
    uv run --no-sync python scripts/connect_docs.py --check  # exit 1 if it would change

It imports the catalogue and nothing else of Roboglot's, and reads no environment.
"""

from __future__ import annotations

import sys

from docs_blocks import Block, Script, linked, robot, table

from roboglot.adapters.catalogue import ADAPTERS, AdapterInfo, Connect

#: What an adapter's row says where no backend of its connects a robot yet: where to read the
#: address it would take, and what it would need on the robot. An adapter that is neither here nor
#: in the catalogue's connect blocks is an error rather than an empty row.
NOT_YET: dict[str, tuple[str, str]] = {
    "rosarm": (
        "The address it would take is on [its page](docs/adapters/rosarm/README.md#the-address)",
        "**On the robot:** a rosbridge that runs each action goal on a thread of its own",
    ),
}


def _code(text: str) -> str:
    """One value in backticks, and prose that names several left as prose."""
    return f"`{text}`" if " " not in text else text


def _address(block: Connect) -> str:
    # quoted where a shell would read the `&` as the end of the command
    example = f'"{block.example}"' if "&" in block.example else block.example
    said = [
        block.address,
        f"For example {_code(example)}",
        f"With none given, {_code(block.default)}" if block.default else "There is no default",
    ]
    if block.token_env:
        said.append(f"Its token is `--token` or `{block.token_env}`")
    return ". ".join(said)


def _not_yet(info: AdapterInfo) -> list[str]:
    """The row of an adapter whose real backend is described, so `make()` refuses it (ADR-0076)."""
    try:
        where, needs = NOT_YET[info.name]
    except KeyError:
        raise SystemExit(
            f"scripts/connect_docs.py has nothing to say of {info.name!r}, which connects no "
            "robot: add it to NOT_YET"
        ) from None
    refused = " and ".join(
        f"`{info.name}:{backend}`"
        for backend, tier in info.tiers.items()
        if tier.name == "described"
    )
    return [
        f"none yet: {refused} is refused at `make()` and at `roboglot robot add` until somebody "
        "names an owner and a date for its first hardware run",
        where,
        "none yet",
        needs,
    ]


def real_robots(page: str) -> str:
    """One row per adapter: the whole connect block, and the extra."""
    rows = []
    for info in ADAPTERS:
        for backend, block in info.connect.items():
            ready = f"**On the robot:** {block.on_robot}"
            if block.first:
                ready += f" **First:** {block.first}"
            if block.caution:
                ready += f" **Careful:** {block.caution}"
            rows.append(
                [
                    robot(info.name),
                    f"`{info.name}:{backend}`",
                    _address(block),
                    block.camera.removesuffix("."),
                    ready.removesuffix("."),
                    f"`{info.extra}`",
                ]
            )
        if not info.connect:
            rows.append([robot(info.name), *_not_yet(info), f"`{info.extra}`"])
    header = ("Body", "`--robot`", "`--address`", "Camera", "Before the first connect", "Extra")
    return linked(table(header, rows), page)


_SOURCE = "roboglot/adapters/catalogue.py"
_CHANGE = "Change a block there and run the script, not this table."

SCRIPT = Script(
    "connect_docs",
    blocks={"real-robots": Block(_SOURCE, real_robots, _CHANGE)},
    pages={"README.md": ("real-robots",)},
)

if __name__ == "__main__":
    sys.exit(SCRIPT.main(sys.argv[1:]))
