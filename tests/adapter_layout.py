"""Where an adapter's code lives, while some are their own packages and some are not.

The adapters are moving out of the core wheel one at a time, so for a while `lerobot` is
`roboglot_lerobot` in `adapters/lerobot/src/` and `toddlerbot` is still
`roboglot_toddlerbot` in `roboglot/`. A test that cares which robot a file belongs to
should not also have to care which half of that move it is in, so it asks here instead.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest

from roboglot.adapters import factory

REPO = Path(__file__).resolve().parents[1]

UNPUBLISHED = {
    "robolab": "roboglot-robolab's simulated arm exists only while RoboLab, a benchmark, runs it. "
    "It is found by its entry point, as a third party's adapter is, and is in neither the "
    "catalogue nor `roboglot[robots]` (ADR-0085)",
}
"""Every adapter a checkout has installed that is none of the robots Roboglot publishes, and why.
What is installed is otherwise what is published, so a test that says so names these and no other:
one that turns up beside them is a package somebody left out of the catalogue."""


def published_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """For one test, the machine of somebody who has every robot Roboglot publishes and no other:
    `UNPUBLISHED` is taken out of what is installed. For what Roboglot says of its own robots, the
    count `doctor` gives and the bodies a verdict names, which a checkout says of one more."""
    for name in UNPUBLISHED:
        monkeypatch.delitem(factory._installed(), name)


def adapter_module(name: str, sub: str = "") -> ModuleType:
    """An adapter's module by robot name, wherever that adapter currently lives."""
    tail = f".{sub}" if sub else ""
    for root in (f"roboglot_{name}", f"roboglot.adapters.{name}"):
        try:
            return importlib.import_module(root + tail)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(f"no adapter package for {name!r}")


def source_roots() -> tuple[Path, ...]:
    """Every directory holding Roboglot's own Python: the core, then each adapter package, then
    roboglot-caap's source, which no robot owns, and roboglot-robolab's, whose robot is a
    benchmark's. Both are held to the same rules."""
    adapters = sorted(p for p in (REPO / "adapters").glob("*/src") if p.is_dir())
    return (REPO / "roboglot", *adapters, REPO / "caap" / "src", REPO / "robolab" / "src")


def canonical_rel(path: Path) -> str:
    """One name for a file whichever layout it is in, so a rule outlives the move.

    `roboglot/adapters/lerobot/real.py` and `adapters/lerobot/src/roboglot_lerobot/real.py` are
    the same file to anything that reasons about which robot owns it, and both read back as
    `adapters/lerobot/real.py`. Core files keep their path under `roboglot/`, and
    roboglot-caap's and roboglot-robolab's, which no robot of Roboglot's owns, their path from the
    repository's root.
    """
    resolved = path.resolve()
    core = REPO / "roboglot"
    if resolved.is_relative_to(core):
        return resolved.relative_to(core).as_posix()
    if any(resolved.is_relative_to(REPO / folder) for folder in ("caap", "robolab")):
        return resolved.relative_to(REPO).as_posix()
    packages = REPO / "adapters"
    if resolved.is_relative_to(packages):
        rel = resolved.relative_to(packages).as_posix()
        name, _, tail = rel.partition("/")
        # adapters/<name>/src/roboglot_<name>/<file> -> adapters/<name>/<file>
        inner = tail.split("/", 2)
        return f"adapters/{name}/{inner[-1]}" if len(inner) >= 2 else f"adapters/{name}/{tail}"
    return resolved.as_posix()
