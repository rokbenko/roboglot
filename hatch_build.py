"""The README, rewritten for PyPI at build time.

`README.md` is the long description on the PyPI project page, and its links are relative
because that is what is correct on GitHub: a relative link follows the branch you are
reading, so it works on `main`, on a tag and in a fork. PyPI has no such context, so every
one of them used to 404.

This metadata hook rewrites what PyPI cannot resolve, in both of the ways this README writes a
link: Markdown `[text](target)` and the raw `<a href="target">` inside the centred HTML blocks.
It also moves the addresses that name a file on this repository's `main`, which is how the
README's images are written. Every other absolute URL, in-page `#anchor` links and `mailto:` are
left exactly as they are. The repository's own README is never modified.

All of them go to the tag of the version being built, `v` and the version, whether or not that
tag exists yet: RELEASING.md pushes the tag before it publishes what was built from it. A
published page never changes and `main` does, so a page whose links followed `main` lost them
one by one as files were moved and removed.

`tests/test_pypi_readme.py` asserts the result has no relative link of either kind left, so
this staying correct does not depend on anyone remembering to open the PyPI page.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from hatchling.metadata.plugin.interface import MetadataHookInterface

REPOSITORY = "https://github.com/rokbenko/roboglot"
RAW = "https://raw.githubusercontent.com/rokbenko/roboglot"

_NOT_ABSOLUTE = r"(?!https?://|#|mailto:)"

RELATIVE_LINK = re.compile(rf"\]\({_NOT_ABSOLUTE}([^)]+)\)")
"""A Markdown link target PyPI cannot resolve."""

RELATIVE_HREF = re.compile(rf'(<a\s[^>]*href="){_NOT_ABSOLUTE}([^"]+)(")', re.I)
"""The same, in the raw HTML this README uses for its badges and centred blocks. Missing
these was the first version of this hook's own bug: four links kept 404ing while a test
said the rewrite was complete."""

ON_MAIN = re.compile(rf"({re.escape(REPOSITORY)}/(?:blob|raw|tree)|{re.escape(RAW)})/main/")
"""The address of a file on this repository's `main`, which moves on once a page is published."""


def tag(version: str) -> str:
    """The tag a version is released under (RELEASING.md, step 9)."""
    return f"v{version}"


def blob(version: str) -> str:
    """What a relative link is prefixed with: this repository, as `version` is tagged."""
    return f"{REPOSITORY}/blob/{tag(version)}/"


def absolutise(markdown: str, base: str) -> str:
    """Every relative link target, Markdown or HTML, prefixed with `base`."""
    out = RELATIVE_LINK.sub(lambda m: f"]({base}{m.group(1)})", markdown)
    return RELATIVE_HREF.sub(lambda m: f"{m.group(1)}{base}{m.group(2)}{m.group(3)}", out)


def at_the_tag(markdown: str, version: str) -> str:
    """Every address of a file on this repository's `main`, moved to the tag of `version`."""
    return ON_MAIN.sub(lambda m: f"{m.group(1)}/{tag(version)}/", markdown)


def relative_links(markdown: str) -> list[str]:
    """Every target PyPI could not resolve. Empty is the property the test asserts."""
    return RELATIVE_LINK.findall(markdown) + [m[1] for m in RELATIVE_HREF.findall(markdown)]


def pypi_readme(root: str | Path, version: str) -> str:
    readme = Path(root, "README.md").read_text(encoding="utf-8")
    return absolutise(at_the_tag(readme, version), blob(version))


class ReadmeHook(MetadataHookInterface):
    def update(self, metadata: dict[str, Any]) -> None:
        # hatchling reads `[tool.hatch.version]` into `version` before it calls a metadata hook
        metadata["readme"] = {
            "content-type": "text/markdown",
            "text": pypi_readme(self.root, metadata["version"]),
        }
