"""The digest of this package's own Python source, as it is on disk and as it was when loaded.

A process runs the roboglot-lerobot it loaded, and loads it from disk as it imports it. The step
cap, the rules the policy loop drives the arm by, the gripper's settle and the band a grasp is
held in are all here, so roboglot-caap names this package in a pass by this digest, and holds the
check and the server of programs to the source their process loaded
(`roboglot_caap.passes.arm_code`). The package imports this module before any other part of
itself (`roboglot_lerobot/__init__.py`), so that `LOADED` is the source as it stood before any of
it was loaded, and it imports nothing of the package's.

The digest is taken by roboglot-caap's rule for its own source
(`roboglot_caap.hashing.source_digest`), which this package cannot import, since roboglot-caap
is the package that depends on this one: every `.py` file's path from the package's folder, with
`/` between its parts, and the sha256 of its text, a byte-order mark dropped and every line
ending made LF, one line each in the paths' sorted order, hashed by that rule again. So a
checkout and a wheel that hold the same files have the same digest, whatever line endings either
was written with, and a file changed, added, moved or taken away changes it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def _text_sha256(data: bytes) -> str:
    """The sha256 of `data` read as UTF-8 text, a byte-order mark dropped and every line ending
    made LF, as roboglot-caap takes a program's (`roboglot_caap.hashing.program_sha256`)."""
    text = data.decode("utf-8").removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def package_digest() -> str:
    """The digest of this package's source as it is on disk now (the module's docstring), read
    afresh at every call. A file taken away or changed while it is read, as a checkout being
    switched does, raises OSError or ValueError: no digest is given of source that could not be
    read whole."""
    base = Path(__file__).resolve().parent
    files = sorted((path.relative_to(base).as_posix(), path) for path in base.rglob("*.py"))
    lines = "".join(f"{name} {_text_sha256(path.read_bytes())}\n" for name, path in files)
    return _text_sha256(lines.encode("utf-8"))


def _loaded() -> str | None:
    try:
        return package_digest()
    except (OSError, ValueError):
        return None


LOADED = _loaded()
"""The package's digest as its source stood when this module was first imported, before any other
part of the package (the module's docstring), or None where it could not be read whole. A process
runs the code this names unless the source changed on disk since, part of which it may then have
loaded, and a digest read later says so by differing (`roboglot_caap.passes.arm_loaded`)."""


__all__ = ["LOADED", "package_digest"]
