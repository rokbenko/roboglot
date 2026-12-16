"""A README, rewritten for its PyPI page at build time.

Every package in this repository has its `README.md` as the long description on its PyPI project
page: the core's at the root and each adapter's in the adapter's own folder. The core's writes
its links relative, because that is what is correct on GitHub: a relative link follows the branch
you are reading, so it works on `main`, on a tag and in a fork. PyPI has no such context, so
every one of them used to 404.

This metadata hook rewrites what PyPI cannot resolve, in both of the ways a README here writes a
link: Markdown `[text](target)` and the raw `<a href="target">` inside the core's centred HTML
blocks. It also moves the addresses that name a file on this repository's `main`, which is how
the core's README writes its images and each adapter's README its links. Every other absolute
URL, in-page `#anchor` links and `mailto:` are left exactly as they are. The README itself is
never modified.

All of them go to the tag of the version being built, `v` and the version, whether or not that
tag exists yet: RELEASING.md pushes the tag before it publishes what was built from it. A
published page never changes and `main` does, so a page whose links followed `main` lost them
one by one as files were moved and removed.

GitHub reads a relative link from the folder its README sits in. The hook's `folder` option names
that folder for an adapter, and a project that names none is at the root, as the core is.

A build reads only its own project's folder, and hatchling builds no wheel from an sdist that
left out the hook its `pyproject.toml` names, so each adapter keeps a copy of this file beside
its `pyproject.toml`, and its sdist carries it. `tests/test_pypi_readme.py` holds every copy to
this one byte for byte, and asserts that each built page has no relative link of either kind
left and every address of a file in this repository at the tag, so this staying correct does not
depend on anyone remembering to open a PyPI page.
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
"""The same, in the raw HTML the core's README uses for its badges and centred blocks. Missing
these was the first version of this hook's own bug: four links kept 404ing while a test
said the rewrite was complete."""

ON_MAIN = re.compile(rf"({re.escape(REPOSITORY)}/(?:blob|raw|tree)|{re.escape(RAW)})/main/")
"""The address of a file on this repository's `main`, which moves on once a page is published."""


def tag(version: str) -> str:
    """The tag a version is released under (RELEASING.md, step 9)."""
    return f"v{version}"


def blob(version: str, folder: str = "") -> str:
    """What a relative link is prefixed with: the folder its README sits in, in this repository
    as `version` is tagged. That is the root unless `folder` names another."""
    inside = folder.strip("/")
    return f"{REPOSITORY}/blob/{tag(version)}/" + (f"{inside}/" if inside else "")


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


def pypi_readme(root: str | Path, version: str, folder: str = "") -> str:
    """The README at `root` as its PyPI page, where `folder` is the README's in this repository."""
    readme = Path(root, "README.md").read_text(encoding="utf-8")
    return absolutise(at_the_tag(readme, version), blob(version, folder))


class ReadmeHook(MetadataHookInterface):
    def update(self, metadata: dict[str, Any]) -> None:
        # hatchling hands a hook its own table of pyproject.toml, `path` and all
        folder = self.config.get("folder", "")
        if not isinstance(folder, str):
            raise TypeError("Option `folder` of the README hook must be a string")
        # hatchling reads `[tool.hatch.version]` into `version` before it calls a metadata hook
        metadata["readme"] = {
            "content-type": "text/markdown",
            "text": pypi_readme(self.root, metadata["version"], folder),
        }
