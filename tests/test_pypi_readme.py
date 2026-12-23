"""The README is the PyPI long description, and PyPI cannot follow a relative link.

`README.md`'s links are relative on purpose: that is what is correct on GitHub, where a
relative link follows the branch you are reading. On the PyPI project page there is no
branch, so every one of them 404s. `hatch_build.py` rewrites them at build time.

That rewrite is invisible when it breaks: nothing in a normal run reads the built metadata,
and the only symptom is dead links on a page nobody on the team opens. So this test asserts
the property directly, without building anything. It checks both ways this README writes a
link, because the first cut of the hook handled only Markdown and left four raw `<a href>`
links 404ing while a narrower version of this test passed.

A link that resolves on the day can still rot: a published page never changes, and one that
points at `main` loses each link whose file is moved or removed there. So every link into this
repository goes to the tag of the version being built, and the images with them.

Each adapter's README is its own package's PyPI page, and so are roboglot-caap's and
roboglot-robolab's, and each names its files on `main`. So each of those packages carries a copy of
the hook, and the tests after the core's hold every copy to the root's and every such page to the
tag, as hatchling builds it from the tree and from the sdist.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tomllib
from email import message_from_bytes, message_from_string
from pathlib import Path

import pytest

import roboglot
from hatch_build import absolutise, blob, pypi_readme, relative_links
from tests.conftest import REPO
from tests.support import load_script

VERSION = roboglot.__version__
BLOB = f"https://github.com/rokbenko/roboglot/blob/v{VERSION}/"
"""Where a relative link has to go, spelled here rather than taken from the hook."""

PACKAGES = [
    *sorted(path.parent for path in REPO.glob("adapters/*/pyproject.toml")),
    REPO / "caap",
    REPO / "robolab",
]
"""Each adapter's folder, roboglot-caap's and roboglot-robolab's: a package of its own beside the
core, whose README is its PyPI page."""

OURS = re.compile(
    r"https://(?:github\.com/rokbenko/roboglot/(?:blob|raw|tree)"
    r"|raw\.githubusercontent\.com/rokbenko/roboglot)/([^/]+)/"
)
"""An address of a file in this repository, with the branch or tag it names, on either host."""

check_dist = load_script(REPO / "scripts" / "check_dist.py", "check_dist_for_the_pypi_pages")


def test_the_readme_itself_keeps_its_relative_links() -> None:
    """The repository's own README must NOT be absolutised: relative is right on GitHub."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert relative_links(readme), "README has no relative links left to rewrite"


def test_the_built_long_description_has_no_relative_links() -> None:
    left = relative_links(pypi_readme(REPO, VERSION))
    assert not left, f"these would 404 on the PyPI project page: {left}"


def test_every_link_and_image_of_this_repository_is_at_the_tag_of_the_version_built() -> None:
    """They went to `main`, and the pages of older releases lost them one by one: seventeen of the
    files 0.34.0's page linked to were gone from `main` within a week. The README names `main`
    itself for its images, which GitHub serves from another host, so both hosts are read here,
    and so is a version no tag has been pushed for, since a build comes before its tag."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    ours = re.compile(
        r"https://(?:github\.com/rokbenko/roboglot/(?:blob|raw|tree)"
        r"|raw\.githubusercontent\.com/rokbenko/roboglot)/([^/]+)/"
    )
    assert set(ours.findall(readme)) == {"main"}, "the README names its images on main"
    for version in (VERSION, "987.65.4"):
        built = pypi_readme(REPO, version)
        assert set(ours.findall(built)) == {f"v{version}"}
        images = re.findall(r'(?:src|srcset)="(https://raw\.githubusercontent\.com/[^"]+)"', built)
        assert images, "the README shows no image of its own"
        for image in images:
            base = f"https://raw.githubusercontent.com/rokbenko/roboglot/v{version}/"
            assert image.startswith(base), image
            assert (REPO / image.removeprefix(base)).is_file(), image


def test_the_built_long_description_keeps_the_layer_picture() -> None:
    """PyPI's renderer drops `<picture>` and keeps the `<img>` inside it, so the built description
    has to name the light file by an address PyPI can reach, inside the Architecture section."""
    built = pypi_readme(REPO, VERSION)
    section = built[built.index("## Architecture") :]
    assert re.search(r'<img src="https://[^"]+/docs/assets/architecture-light\.svg"', section), (
        "the layer picture is not in what PyPI renders"
    )


def test_both_link_syntaxes_are_covered() -> None:
    """Markdown and raw HTML, because this README uses both and only one was handled."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    md = re.compile(r"\]\((?!https?://|#|mailto:)([^)]+)\)").findall(readme)
    html = re.compile(r'<a\s[^>]*href="(?!https?://|#|mailto:)([^"]+)"', re.I).findall(readme)
    assert md and html, "expected both link styles in the README"
    built = pypi_readme(REPO, VERSION)
    for target in set(md) | set(html):
        assert f"{BLOB}{target}" in built, f"{target} was not rewritten"


def test_only_the_link_targets_change() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    built = pypi_readme(REPO, VERSION)
    n = len(relative_links(readme))
    assert n > 0
    # the prefix off every link and the images back on main, and what was built is the README
    raw = "https://raw.githubusercontent.com/rokbenko/roboglot/"
    undone = built.replace(BLOB, "").replace(f"{raw}v{VERSION}/", f"{raw}main/")
    assert undone == readme, "the rewrite inserted or dropped something besides the addresses"
    assert built.count(BLOB) == n
    # PyPI renders the whole file on one page, so in-page anchors must survive untouched
    for anchor in re.findall(r"\]\((#[^)]+)\)", readme):
        assert f"]({anchor})" in built, f"in-page anchor {anchor} was rewritten"


def test_absolutise_leaves_alone_what_pypi_can_already_resolve() -> None:
    keep = '[a](https://x.dev) [c](#anchor) [d](mailto:x@y.z) <a href="https://x.dev">e</a>'
    assert absolutise(keep, base=blob(VERSION)) == keep
    assert absolutise("[e](docs/faq.md)", base="B/") == "[e](B/docs/faq.md)"
    assert absolutise('<a href="LICENSE">L</a>', base="B/") == '<a href="B/LICENSE">L</a>'


def test_the_hook_hatchling_actually_calls_produces_that_description() -> None:
    """The helpers above could be right while the hook wires them up wrongly, so this is
    hatchling's own reading of the project, which hands the hook the version it took from
    `roboglot/__init__.py`."""
    from hatchling.metadata.core import ProjectMetadata
    from hatchling.plugin.manager import PluginManager

    metadata = ProjectMetadata(str(REPO), PluginManager())
    core = metadata.core
    assert metadata.version == VERSION
    assert core.readme_content_type == "text/markdown"
    assert core.readme == pypi_readme(REPO, VERSION)
    assert not relative_links(core.readme)


def test_pyproject_declares_the_hook_and_ships_it() -> None:
    """Half-applying this fails the build loudly, but a later edit could half-undo it."""
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert "readme" in cfg["project"]["dynamic"]
    assert "readme" not in cfg["project"], "a static readme= would win over the hook"
    assert cfg["tool"]["hatch"]["metadata"]["hooks"]["custom"]["path"] == "hatch_build.py"
    # the sdist must carry the hook, or building a wheel from it cannot run this, and only the
    # root's: each adapter keeps a copy of its own, which a pattern with no slash in front takes too
    assert "/hatch_build.py" in cfg["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]


def test_the_sdist_is_what_a_wheel_is_built_from_and_no_image_under_docs_ships_in_it() -> None:
    """The one rule keeping an image out of a published package, and the tests and the docs with it.

    The README serves every image from raw.githubusercontent, so no artefact needs any of them,
    and one that shipped would carry whatever terms it was made under into the sdist with no word
    said. The sdist also carried the whole of `tests/`, which cannot run from it, and the
    examples' logs: 5.8 MB where the wheel is 1.4. This asks hatchling which files it would take,
    because a pattern with no slash in front matches at any depth, and `README.md` alone brought
    every adapter's README along.
    """
    from hatchling.builders.sdist import SdistBuilder

    builder = SdistBuilder(str(REPO))
    files = {file.distribution_path.replace("\\", "/") for file in builder.recurse_included_files()}
    at_the_root = {path for path in files if "/" not in path}
    assert at_the_root == {"README.md", "LICENSE", "NOTICE", "hatch_build.py"}
    assert {path.split("/", 1)[0] for path in files - at_the_root} == {
        "roboglot",  # the package
        "tasks",  # the wheel's roboglot/tasks
        "bridge",  # never in a wheel: a robot or a board copies a file from it
    }


def test_a_wheel_built_from_the_sdist_is_the_one_built_from_the_tree(tmp_path: Path) -> None:
    """Whoever packages Roboglot from its sdist has to get what PyPI's wheel holds. The tree has
    everything, so a file the sdist dropped and the build needs is missing only from a wheel
    built from the sdist, and nobody builds that one by hand. Both are built here by hatchling
    itself, in this process, so nothing is fetched."""
    import tarfile

    from hatchling.builders.sdist import SdistBuilder
    from hatchling.builders.wheel import WheelBuilder

    (sdist,) = SdistBuilder(str(REPO)).build(directory=str(tmp_path / "sdist"))
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp_path, filter="data")
    unpacked = tmp_path / f"roboglot-{VERSION}"
    wheels = []
    for root, folder in ((REPO, "from-the-tree"), (unpacked, "from-the-sdist")):
        builder = WheelBuilder(str(root))
        (wheel,) = builder.build(directory=str(tmp_path / folder), versions=["standard"])
        wheels.append(_entries(Path(wheel)))
    tree, unpacked_tree = wheels
    assert tree.keys() == unpacked_tree.keys()
    assert [path for path in tree if tree[path] != unpacked_tree[path]] == []
    assert "roboglot/tasks/hello-world.glot" in tree and "roboglot/py.typed" in tree


def _entries(wheel: Path) -> dict[str, bytes]:
    import zipfile

    with zipfile.ZipFile(wheel) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


@pytest.mark.parametrize("package", PACKAGES, ids=[package.name for package in PACKAGES])
def test_every_package_s_hook_is_the_root_s_byte_for_byte(package: Path) -> None:
    """A build reads only its own project's folder, so each package beside the core keeps a copy
    of the hook. A copy edited on its own, or the root's edited and not copied over, would give
    one PyPI page a rewrite the others lack, and nothing a user runs would show it. So every copy
    is the root's, byte for byte: change the root's and copy it over."""
    copy = package / "hatch_build.py"
    assert copy.is_file(), f"{package.relative_to(REPO).as_posix()} has no copy of the hook"
    assert copy.read_bytes() == (REPO / "hatch_build.py").read_bytes(), f"{copy} is not the root's"


@pytest.mark.parametrize("package", PACKAGES, ids=[package.name for package in PACKAGES])
def test_every_package_declares_the_hook_and_its_sdist_ships_it(package: Path) -> None:
    """An adapter said `readme = "README.md"`, so no hook ran and its page kept the README's
    addresses on `main`. The hook is declared now and `readme` is left to it, with the folder the
    README sits in, which a relative link in it is read from. hatchling's own reading of what the
    sdist takes includes the hook, since hatchling builds no wheel from an sdist that left it out,
    and it takes nothing else a build does not read: roboglot-caap's evidence under `results/`
    and `policies/` among it."""
    from hatchling.builders.sdist import SdistBuilder

    cfg = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))
    assert "readme" in cfg["project"]["dynamic"]
    assert "readme" not in cfg["project"], "the README is the hook's to write: drop readme="
    assert cfg["tool"]["hatch"]["metadata"]["hooks"]["custom"] == {
        "path": "hatch_build.py",
        "folder": package.relative_to(REPO).as_posix(),
    }
    builder = SdistBuilder(str(package))
    files = {file.distribution_path.replace("\\", "/") for file in builder.recurse_included_files()}
    at_the_root = {path for path in files if "/" not in path}
    assert at_the_root == {"README.md", "LICENSE", "NOTICE", "pyproject.toml", "hatch_build.py"}
    assert {path.split("/", 1)[0] for path in files - at_the_root} == {"src"}


@pytest.mark.parametrize("package", PACKAGES, ids=[package.name for package in PACKAGES])
def test_every_package_s_page_links_into_this_repository_at_the_tag_of_the_version_built(
    package: Path,
) -> None:
    """Each package's README links to its page under `docs/` on `main`, and a published page never
    changes, so a page whose links followed `main` lost each one whose file was moved or removed
    there. Read as hatchling builds it, the page has no relative link in any way the release check
    reads one, every address of a file in this repository is at the tag of the version built, and
    nothing but those addresses differs from the README."""
    from hatchling.metadata.core import ProjectMetadata
    from hatchling.plugin.manager import PluginManager

    readme = (package / "README.md").read_text(encoding="utf-8")
    assert set(OURS.findall(readme)) == {"main"}, "the README names no file of this repository"
    metadata = ProjectMetadata(str(package), PluginManager())
    assert metadata.version == VERSION
    assert metadata.core.readme_content_type == "text/markdown"
    built = metadata.core.readme
    assert not [m[0] for m in check_dist.RELATIVE.finditer(built)], "a link PyPI cannot follow"
    assert set(OURS.findall(built)) == {f"v{VERSION}"}, f"{package.name}'s page follows main"
    undone = OURS.sub(lambda m: m[0].removesuffix(f"{m[1]}/") + "main/", built)
    assert undone == readme, "the rewrite changed something besides the addresses"


@pytest.mark.parametrize("package", PACKAGES, ids=[package.name for package in PACKAGES])
def test_a_wheel_built_from_a_package_s_sdist_carries_the_page_built_from_the_tree(
    package: Path, tmp_path: Path
) -> None:
    """A release builds every package's wheel from its sdist (`uv build --all-packages`), and so
    does whoever packages one from the sdist. So the sdist's PKG-INFO, a wheel built from the tree
    and a wheel built from the sdist carry one page, the one at the tag, and the two wheels are the
    same file for file. Built by hatchling itself, in this process, so nothing is fetched."""
    import tarfile

    from hatchling.builders.sdist import SdistBuilder
    from hatchling.builders.wheel import WheelBuilder

    (sdist,) = SdistBuilder(str(package)).build(directory=str(tmp_path / "sdist"))
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp_path, filter="data")
    unpacked = tmp_path / Path(sdist).name.removesuffix(".tar.gz")
    page = message_from_string((unpacked / "PKG-INFO").read_text(encoding="utf-8")).get_payload()
    assert set(OURS.findall(page)) == {f"v{VERSION}"}, f"{package.name}'s sdist follows main"
    wheels = []
    for root, folder in ((package, "from-the-tree"), (unpacked, "from-the-sdist")):
        builder = WheelBuilder(str(root))
        (wheel,) = builder.build(directory=str(tmp_path / folder), versions=["standard"])
        wheels.append(_entries(Path(wheel)))
    tree, from_the_sdist = wheels
    assert tree.keys() == from_the_sdist.keys()
    assert [path for path in tree if tree[path] != from_the_sdist[path]] == []
    (metadata,) = [path for path in tree if path.endswith(".dist-info/METADATA")]
    assert message_from_bytes(tree[metadata]).get_payload() == page


def test_a_relative_link_in_an_adapter_s_readme_is_read_from_the_adapter_s_folder(
    tmp_path: Path,
) -> None:
    """GitHub reads a relative link from the folder its README sits in, so one in an adapter's
    README names a file under that adapter's folder. Read from the root, as the core's are, it
    would name another file on the PyPI page, or none. A made-up adapter carries the real hook
    here and is read the way hatchling reads one: its relative links go under the folder its
    `folder` names, at the tag, where a browser resolves `../` as GitHub does, and a project that
    names no folder, as the core does, keeps the root."""
    from hatchling.metadata.core import ProjectMetadata
    from hatchling.plugin.manager import PluginManager

    readme = "# roboglot-arm\n\n[code](src/roboglot_arm/arm.py), [page](../../docs/arm.md)\n"
    hook = '[tool.hatch.metadata.hooks.custom]\npath = "hatch_build.py"\n'
    project = '[project]\nname = "roboglot-arm"\nversion = "1.2.3"\ndynamic = ["readme"]\n\n'
    built = {}
    for where, folder in (("adapters/arm", 'folder = "adapters/arm"\n'), ("core", "")):
        root = tmp_path / where
        root.mkdir(parents=True)
        shutil.copyfile(REPO / "hatch_build.py", root / "hatch_build.py")
        (root / "README.md").write_text(readme, encoding="utf-8")
        (root / "pyproject.toml").write_text(project + hook + folder, encoding="utf-8")
        built[where] = ProjectMetadata(str(root), PluginManager()).core.readme
    at = "https://github.com/rokbenko/roboglot/blob/v1.2.3/"
    assert built["adapters/arm"] == readme.replace("](", f"]({at}adapters/arm/")
    assert built["core"] == readme.replace("](", f"]({at}")


def _hook_cap() -> tuple[int, re.Pattern[str]]:
    """The general cap in KB, and the pattern of the paths the hook leaves to caps of their own,
    which pre-commit matches with `re.search` against each path, as this is used here."""
    import yaml

    config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "check-added-large-files"
    ]
    (maxkb,) = [int(a.removeprefix("--maxkb=")) for a in hook["args"] if a.startswith("--maxkb=")]
    return maxkb, re.compile(hook.get("exclude", "(?!)"))


def _script_constant(script: str, name: str) -> list[int]:
    """Every module-level assignment of `name` in `docs/assets/<script>`, evaluated."""
    import ast

    tree = ast.parse((REPO / "docs" / "assets" / script).read_text(encoding="utf-8"))
    return [
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == name for t in node.targets)
    ]


HERO = "docs/assets/lerobot.gif"
"""The README hero, a phone recording of the real arm under a real LLM."""

CAAP_FILM = "docs/assets/caap-arm.gif"
"""CaaP's phone film of the SO-101 under the program an LLM's loop ended with, shown on
`docs/guides/caap/results.md`: CaaP's own `docs/assets/arm.gif` at its commit `733c0ba`."""

CAAP_FILM_BYTES = 7_571_211
"""The film's own cap, which is its size to the byte. It is evidence of what CaaP 0.1 did on the
arm, kept as CaaP published it, so it is never made smaller here: encoded again, it would be
another file than CaaP's. The owner kept its 7.6 MB under an exception of its own on 17 December
2026, and this is that exception's number."""

CAAP_FILM_SHA256 = "3d7f40e4f9df5c7e4362cbd4b8bad3fc4ac292539adc0ad586be55a286d385c8"
"""The sha256 of CaaP's blob at `733c0ba`, so that a different film of the same size fails too."""

OVER_THE_CAP = {
    HERO: "a photograph of a lab does not fit the cap at a width worth leading a page with",
    CAAP_FILM: "CaaP's evidence, byte for byte, which encoding it again would make another file",
}
"""Every asset the large-file hook leaves out, with the reason it is over the general cap. Each
has a number of its own in `_own_caps` as well."""

EXCLUDE = (
    r"^(docs/assets/lerobot\.gif|docs/assets/caap-arm\.gif"
    r"|docs/examples/[^/]+/e[0-9]+/log/(part-[0-9]+/)?run\.gif)$"
)
"""The large-file hook's exclude, to the character. The tests here hold what it reaches in the
folders they walk, and a wider pattern can reach a file nobody has added yet, anywhere. So a hole
in the cap is written here as well as where the hook makes it, and widening it is a choice this
file sees."""


def _own_caps() -> dict[str, int]:
    """Each asset over the general cap, with the number that holds it instead: the hero's from the
    script that cuts it, and the film's its own size."""
    found = _script_constant("lerobot_hero.py", "HERO_MAX_BYTES")
    assert len(found) == 1, f"docs/assets/lerobot_hero.py names HERO_MAX_BYTES {len(found)} times"
    return {HERO: found[0], CAAP_FILM: CAAP_FILM_BYTES}


def test_the_assets_over_the_general_cap_are_the_hero_and_caaps_film() -> None:
    """An exclude in the hook is a hole in its cap. It has to be the one written here, and in
    `docs/assets` it has to reach exactly the files in OVER_THE_CAP, each with its reason there
    and its own number in `_own_caps`, or "excluded from the cap" quietly becomes "no cap". Each is
    over the general cap, or it needs no exception, and under its own, and the general cap still
    applies to every other asset (the test after these)."""
    maxkb, excluded = _hook_cap()
    assert excluded.pattern == EXCLUDE, (
        "the large-file hook's exclude in .pre-commit-config.yaml is not the one in EXCLUDE here. "
        "A hole in the cap is written in both places, with its own reason and its own number."
    )
    exempt = sorted(
        path.relative_to(REPO).as_posix()
        for path in (REPO / "docs" / "assets").iterdir()
        if excluded.search(path.relative_to(REPO).as_posix())
    )
    caps = _own_caps()
    assert exempt == sorted(OVER_THE_CAP) == sorted(caps), (
        f"the large-file hook excludes {exempt} in docs/assets, the assets with a reason to be "
        f"over the cap are {sorted(OVER_THE_CAP)}, and those with a number are {sorted(caps)}. "
        "A third exception needs its own reason and its own number."
    )
    for name in exempt:
        size = (REPO / name).stat().st_size
        assert size // 1024 > maxkb, (
            f"{name} is under the {maxkb} KB cap now, so it needs no exception: drop it from the "
            "exclude in .pre-commit-config.yaml and let the hook hold it like the rest."
        )
        assert size <= caps[name], f"{name} is {size} bytes against its own cap of {caps[name]}"


def test_the_hero_has_a_cap_of_its_own_and_it_is_written_down() -> None:
    """The README hero is a phone recording of a real arm, and a photograph does not compress
    the way a render does: the same seconds of bench cost megabytes at any width worth leading
    a page with. So it is excluded from the hook's cap and carries one of its own, in the script
    that cuts it, where a person reads it."""
    maxkb, _ = _hook_cap()
    size = (REPO / HERO).stat().st_size
    cap = _own_caps()[HERO]
    # and its other cap, the one for the frames sheet, still claims to mirror the hook
    general = _script_constant("lerobot_hero.py", "MAX_BYTES")
    assert general == [maxkb * 1024], (
        f"docs/assets/lerobot_hero.py caps everything but the hero at {general}, and the hook "
        f"refuses anything over {maxkb} KB ({maxkb * 1024} bytes). Move one of the two."
    )
    assert size <= cap, (
        f"{HERO} is {size} bytes against its own cap of {cap}. "
        "Lower --width, then --fps, then --colours."
    )


def test_caaps_film_is_caaps_own_file_to_the_byte_and_its_number_is_written_down() -> None:
    """CaaP's film is evidence of what CaaP 0.1 did on the arm, so it is not made to fit a cap:
    its cap is the file itself, its size and its sha256 as CaaP published it. A film encoded
    again, cut or swapped fails here, and so does a number that drifts from the one the hook's
    comment and the assets' catalogue give a person."""
    film = (REPO / CAAP_FILM).read_bytes()
    assert len(film) == CAAP_FILM_BYTES, (
        f"{CAAP_FILM} is {len(film)} bytes, and CaaP's arm.gif at 733c0ba is {CAAP_FILM_BYTES}. "
        "It is CaaP's file byte for byte: copy it again with git show, never encode it."
    )
    assert hashlib.sha256(film).hexdigest() == CAAP_FILM_SHA256, (
        f"{CAAP_FILM} has the size of CaaP's film and not its bytes: copy it again with git show"
    )
    written = f"{CAAP_FILM_BYTES:,} bytes"
    for where in (".pre-commit-config.yaml", "docs/assets/README.md"):
        assert written in (REPO / where).read_text(encoding="utf-8"), (
            f"{where} does not say {written}, the number the large-file hook's exception for "
            f"{CAAP_FILM} is held to"
        )
    catalogue = (REPO / "docs" / "assets" / "README.md").read_text(encoding="utf-8")
    assert CAAP_FILM_SHA256 in catalogue, (
        f"docs/assets/README.md does not give {CAAP_FILM}'s sha256 as {CAAP_FILM_SHA256}"
    )


def test_every_recorded_asset_is_under_that_cap_today() -> None:
    maxkb, excluded = _hook_cap()
    for asset in (REPO / "docs" / "assets").iterdir():
        if asset.is_file() and asset.suffix.lower() != ".py":
            if excluded.search(asset.relative_to(REPO).as_posix()):
                continue  # held to a number of its own by the tests above
            kb = asset.stat().st_size // 1024
            assert kb <= maxkb, f"docs/assets/{asset.name} is {kb} KB; the cap is {maxkb} KB"


def test_the_example_gifs_the_hook_leaves_out_are_held_to_a_cap_of_their_own() -> None:
    """An example's log carries the whole video of its run on a real arm as a GIF, which weighs
    megabytes at a width worth watching, so the large-file hook leaves those out and
    `scripts/example_log.py` holds them to `GIF_LIMIT` instead: it makes each GIF to fit, and its
    `check_all`, which `tests/test_example_logs.py` runs over every log, refuses one that does not.

    So the exclude has to reach every GIF under `docs/examples` and nothing else there. Short of
    one, a new example's log is refused by a hook it was never meant to meet; past the GIFs, a
    file no cap holds goes past the hook unweighed."""
    maxkb, excluded = _hook_cap()
    limit = load_script(REPO / "scripts" / "example_log.py", "example_log").GIF_LIMIT
    assert limit > maxkb * 1024, (
        f"GIF_LIMIT is {limit} bytes, inside the hook's {maxkb} KB, so the examples' GIFs need "
        "no exception: drop them from the exclude in .pre-commit-config.yaml."
    )
    files = sorted(path for path in (REPO / "docs" / "examples").rglob("*") if path.is_file())
    assert any(path.suffix == ".gif" for path in files), (
        "docs/examples holds no GIF, so this test is not testing anything"
    )
    for path in files:
        relative = path.relative_to(REPO).as_posix()
        if path.suffix == ".gif":
            assert excluded.search(relative), (
                f"{relative} is an example's GIF, held to GIF_LIMIT, and the large-file hook "
                f"would refuse it past {maxkb} KB: widen the exclude in .pre-commit-config.yaml"
            )
            assert path.stat().st_size <= limit, (
                f"{relative} is {path.stat().st_size} bytes, over GIF_LIMIT"
            )
        else:
            assert not excluded.search(relative), (
                f"the large-file hook leaves out {relative}, which no cap of its own holds"
            )
    # and a GIF anywhere else, which nothing caps, is weighed by the hook like any other file
    for elsewhere in ("docs/assets/next.gif", "docs/guides/run.gif", "web/run.gif", "run.gif"):
        assert not excluded.search(elsewhere), (
            f"the large-file hook would leave out {elsewhere}, which no cap of its own holds"
        )
