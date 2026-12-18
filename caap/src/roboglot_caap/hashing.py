"""The one rule a program's sha256 is taken by, and the digest of the package's own source.

A program's sha256 is CaaP's (`caap/gate.py`'s `policy_hash` at 733c0ba): of its text as UTF-8,
with a byte-order mark dropped and every line ending made LF, so the same program saved by another
editor on another system is the same program. The program runner's record, the dry run's record
and the record of passes all take it here, so a pass names the program the runner ran.

It imports nothing of the package's, so that any module of it can import this one.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

BOM = "\ufeff"
"""The byte-order mark an editor may put before a program's first line."""


def program_sha256(source: str | bytes) -> str:
    """A program's sha256, by CaaP's rule: its text as UTF-8, a byte-order mark dropped and every
    line ending made LF. Bytes are read as UTF-8, as the program runner reads a program."""
    text = source.decode("utf-8") if isinstance(source, bytes) else source
    text = text.removeprefix(BOM).replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_digest(root: str | Path) -> str:
    """A sha256 of the Python source under `root`: every `.py` file's path from `root`, with `/`
    between its parts, and its sha256 by the same rule, one line each in the paths' sorted order,
    hashed by that rule again. So a checkout and a wheel that hold the same files have the same
    digest, whatever line endings either was written with, and a file changed, added, moved or
    taken away changes it."""
    base = Path(root)
    files = sorted((path.relative_to(base).as_posix(), path) for path in base.rglob("*.py"))
    return program_sha256(
        "".join(f"{name} {program_sha256(path.read_bytes())}\n" for name, path in files)
    )


__all__ = ["BOM", "program_sha256", "source_digest"]
