"""`scripts/check_dist.py`: what it says about a folder of built files, right and wrong.

Nothing here builds the project. A tree of two projects, a core and one adapter, is written into
a scratch folder with the four files a build of it would give, each a few lines long, and every
test breaks one thing in them and reads the line that names it. CI's packaging job runs the
script on the real twenty-two.
"""

from __future__ import annotations

import io
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from tests import test_names
from tests.support import load_script

REPO = Path(__file__).resolve().parents[1]
script = load_script(REPO / "scripts" / "check_dist.py", "check_dist")

VERSION = "1.2.3"
WINDOW = "<1.3,>=1.2.3"
"""The window of that version, in the order hatchling writes it."""

URL = "https://github.com/someone/robots"
LICENCES = {"LICENSE": "the licence\n", "NOTICE": "the notice\n"}
CLASSIFIERS = ("Programming Language :: Python :: 3", "Typing :: Typed")

Files = dict[str, dict[str, str | bytes]]
"""What each built file holds, by the file's name and then by the path inside it."""

CORE_WHEEL = "roboglot-1.2.3-py3-none-any.whl"
CORE_SDIST = "roboglot-1.2.3.tar.gz"
ARM_WHEEL = "roboglot_arm-1.2.3-py3-none-any.whl"
ARM_SDIST = "roboglot_arm-1.2.3.tar.gz"


def _tree(root: Path) -> None:
    """A repository of a core and one adapter, with what the script reads of it and no more."""
    for folder, name, source in (
        (root, "roboglot", "roboglot/__init__.py"),
        (root / "adapters" / "arm", "roboglot-arm", "src/roboglot_arm/__init__.py"),
    ):
        (folder / source).parent.mkdir(parents=True)
        (folder / source).write_text(f'__version__ = "{VERSION}"\n', encoding="utf-8")
        (folder / "pyproject.toml").write_text(
            f"""
[project]
name = "{name}"
license = "Apache-2.0"
requires-python = ">=3.12"
classifiers = {list(CLASSIFIERS)}

[project.urls]
Homepage = "{URL}"
Repository = "{URL}"

[tool.hatch.version]
path = "{source}"
""",
            encoding="utf-8",
        )
    for name, text in LICENCES.items():
        (root / name).write_bytes(text.encode())


def _metadata(name: str, requires: list[str], description: str) -> str:
    return "\n".join(
        [
            "Metadata-Version: 2.4",
            f"Name: {name}",
            f"Version: {VERSION}",
            f"Project-URL: Homepage, {URL}",
            f"Project-URL: Repository, {URL}",
            "License-Expression: Apache-2.0",
            *(f"License-File: {file}" for file in LICENCES),
            *(f"Classifier: {classifier}" for classifier in CLASSIFIERS),
            "Requires-Python: >=3.12",
            *(f"Requires-Dist: {line}" for line in requires),
            "Description-Content-Type: text/markdown",
            "",
            description,
        ]
    )


def _right() -> Files:
    """The four files, with nothing wrong in them."""
    core = _metadata(
        "roboglot",
        ["typer>=0.12", f"roboglot-arm[sdk]{WINDOW}; extra == 'arm'"],
        f"# Roboglot\n\n[the docs]({URL}/blob/v{VERSION}/docs/README.md) and [below](#below)\n",
    )
    arm = _metadata("roboglot-arm", [f"roboglot{WINDOW}", "pyzmq>=26"], f"# An arm\n\n{URL}\n")
    code = f'__version__ = "{VERSION}"\n'
    shared: dict[str, str | bytes] = {
        **LICENCES,
        ".gitignore": "dist/\n",
        "pyproject.toml": "[project]\n",
        "README.md": "# A README\n",
        "hatch_build.py": "",
    }
    return {
        CORE_WHEEL: {
            "roboglot/__init__.py": code,
            "roboglot/py.typed": "",
            "roboglot/tasks/hello-world.glot": "glot: 1\n",
            "roboglot-1.2.3.dist-info/METADATA": core,
            **{f"roboglot-1.2.3.dist-info/licenses/{n}": t for n, t in LICENCES.items()},
        },
        CORE_SDIST: {
            **shared,
            "PKG-INFO": core,
            "roboglot/__init__.py": code,
            "roboglot/py.typed": "",
            "tasks/hello-world.glot": "glot: 1\n",
            "bridge/arm/README.md": "# On the robot\n",
        },
        ARM_WHEEL: {
            "roboglot_arm/__init__.py": code,
            "roboglot_arm/py.typed": "",
            "roboglot_arm-1.2.3.dist-info/METADATA": arm,
            **{f"roboglot_arm-1.2.3.dist-info/licenses/{n}": t for n, t in LICENCES.items()},
        },
        ARM_SDIST: {
            **shared,
            "PKG-INFO": arm,
            "src/roboglot_arm/__init__.py": code,
            "src/roboglot_arm/py.typed": "",
        },
    }


def _write(folder: Path, files: Files) -> None:
    folder.mkdir()
    (folder / ".gitignore").write_text("*", encoding="utf-8")  # as uv leaves one
    for name, contents in files.items():
        raw = {p: t.encode() if isinstance(t, str) else t for p, t in contents.items()}
        if name.endswith(".whl"):
            with zipfile.ZipFile(folder / name, "w") as wheel:
                for path, data in raw.items():
                    wheel.writestr(path, data)
            continue
        with tarfile.open(folder / name, "w:gz") as sdist:
            for path, data in raw.items():
                member = tarfile.TarInfo(f"{name.removesuffix('.tar.gz')}/{path}")
                member.size = len(data)
                sdist.addfile(member, io.BytesIO(data))


def _say(tmp_path: Path, files: Files) -> list[str]:
    """What the script finds wrong with `files`, built from the made-up tree."""
    _tree(tmp_path / "repo")
    _write(tmp_path / "dist", files)
    return script.problems(tmp_path / "dist", script.projects(tmp_path / "repo"))


def _swap(file: str, path: str, old: str, new: str) -> Callable[[Files], None]:
    """Change one piece of text inside one built file."""

    def change(files: Files) -> None:
        text = files[file][path]
        assert isinstance(text, str) and old in text, f"{path} never said {old!r}"
        files[file][path] = text.replace(old, new)

    return change


def _drop(file: str, path: str) -> Callable[[Files], None]:
    return lambda files: files[file].__delitem__(path)


def _put(file: str, path: str, text: str) -> Callable[[Files], None]:
    return lambda files: files[file].__setitem__(path, text)


def test_four_right_files_have_nothing_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every other test here breaks one thing in these, so a line each of them finds is about
    what it broke."""
    assert _say(tmp_path, _right()) == []
    assert script.main([str(tmp_path / "dist")], repo=tmp_path / "repo") == 0
    assert capsys.readouterr().out.startswith("4 files of 1.2.3, ")


CORE_INFO = "roboglot-1.2.3.dist-info/METADATA"
ARM_INFO = "roboglot_arm-1.2.3.dist-info/METADATA"
ARM_LICENCE = "roboglot_arm-1.2.3.dist-info/licenses/LICENSE"

WRONG: dict[str, tuple[Callable[[Files], None], str]] = {
    "a missing file": (lambda files: files.__delitem__(ARM_SDIST) or None, f"{ARM_SDIST}: missing"),
    "a file of another release": (
        lambda files: files.__setitem__("roboglot_arm-1.2.2.tar.gz", {"PKG-INFO": ""}),
        "roboglot_arm-1.2.2.tar.gz: not a file this release has",
    ),
    "another name": (
        _swap(ARM_WHEEL, ARM_INFO, "Name: roboglot-arm", "Name: roboglot-leg"),
        f"{ARM_WHEEL}: Name is 'roboglot-leg', not 'roboglot-arm'",
    ),
    "another version": (
        _swap(ARM_SDIST, "PKG-INFO", f"Version: {VERSION}", "Version: 1.2.2"),
        f"{ARM_SDIST}: Version is '1.2.2', not '1.2.3'",
    ),
    "another Python": (
        _swap(CORE_WHEEL, CORE_INFO, "Requires-Python: >=3.12", "Requires-Python: >=3.11"),
        f"{CORE_WHEEL}: Requires-Python is '>=3.11', not '>=3.12'",
    ),
    "no licence expression": (
        _swap(ARM_WHEEL, ARM_INFO, "License-Expression: Apache-2.0\n", ""),
        f"{ARM_WHEEL}: License-Expression is None, not 'Apache-2.0'",
    ),
    "a licence file not named": (
        _swap(ARM_WHEEL, ARM_INFO, "License-File: NOTICE\n", ""),
        f"{ARM_WHEEL}: License-File 'NOTICE' is missing",
    ),
    "a licence file not there": (_drop(ARM_WHEEL, ARM_LICENCE), f"{ARM_WHEEL}: has no"),
    "a licence of other bytes": (
        _put(ARM_SDIST, "LICENSE", "the licence\r\n"),
        f"{ARM_SDIST}: LICENSE is not the repository's LICENSE",
    ),
    "a classifier lost": (
        _swap(CORE_SDIST, "PKG-INFO", "Classifier: Typing :: Typed\n", ""),
        f"{CORE_SDIST}: Classifier 'Typing :: Typed' is missing",
    ),
    "a URL of its own": (
        _swap(ARM_WHEEL, ARM_INFO, f"Homepage, {URL}", "Homepage, https://example.org"),
        f"{ARM_WHEEL}: Project-URL 'Homepage, https://example.org' is not the tree's",
    ),
    "a window left behind": (
        _swap(ARM_WHEEL, ARM_INFO, f"roboglot{WINDOW}", "roboglot<1.3,>=1.2.2"),
        f"{ARM_WHEEL}: Requires-Dist 'roboglot<1.3,>=1.2.2' is not on this release's window",
    ),
    "an extra with no window": (
        _swap(CORE_WHEEL, CORE_INFO, f"roboglot-arm[sdk]{WINDOW}", "roboglot-arm[sdk]"),
        f"{CORE_WHEEL}: Requires-Dist \"roboglot-arm[sdk]; extra == 'arm'\" is not on",
    ),
    "a core only an extra asks for": (
        _swap(ARM_WHEEL, ARM_INFO, f"roboglot{WINDOW}", f"roboglot{WINDOW}; extra == 'sdk'"),
        f"{ARM_WHEEL}: asks for no roboglot",
    ),
    "no types in the wheel": (
        _drop(CORE_WHEEL, "roboglot/py.typed"),
        f"{CORE_WHEEL}: has no roboglot/py.typed",
    ),
    "no types in the sdist": (
        _drop(ARM_SDIST, "src/roboglot_arm/py.typed"),
        f"{ARM_SDIST}: has no src/roboglot_arm/py.typed",
    ),
    "tests": (
        _put(CORE_SDIST, "tests/test_loop.py", ""),
        f"{CORE_SDIST}: tests is in the sdist, and no build needs it",
    ),
    "an example's log": (
        _put(CORE_SDIST, "docs/examples/arm/log/terminal.txt", ""),
        f"{CORE_SDIST}: docs/examples/arm/log/terminal.txt does not belong",
    ),
    "a compiled file": (
        _put(CORE_WHEEL, "roboglot/__pycache__/cli.cpython-312.pyc", ""),
        f"{CORE_WHEEL}: roboglot/__pycache__/cli.cpython-312.pyc does not belong",
    ),
    "a second package in a wheel": (
        _put(ARM_WHEEL, "bridge/daemon.py", ""),
        f"{ARM_WHEEL}: bridge is at its root, beside roboglot_arm",
    ),
    "no metadata": (_drop(ARM_SDIST, "PKG-INFO"), f"{ARM_SDIST}: has no PKG-INFO"),
    "a page that follows main": (
        _swap(CORE_WHEEL, CORE_INFO, f"blob/v{VERSION}", "blob/main"),
        f"{CORE_WHEEL}: the long description follows main, not the tag v1.2.3",
    ),
    "an adapter's page that follows main": (
        _swap(ARM_SDIST, "PKG-INFO", f"\n{URL}\n", f"\n{URL}/blob/main/docs/arm.md\n"),
        f"{ARM_SDIST}: the long description follows main, not the tag v1.2.3",
    ),
}


@pytest.mark.parametrize("what", list(WRONG))
def test_each_thing_wrong_is_named_with_the_file_it_is_in(tmp_path: Path, what: str) -> None:
    """One thing broken in four right files gives a line that starts with that file's name, and
    no line about another file: a check that never fires would let the release through, and one
    that fires on the wrong file would send a person to look at a right one."""
    change, line = WRONG[what]
    files = _right()
    change(files)
    found = _say(tmp_path, files)
    assert any(said.startswith(line) for said in found), found
    assert {said.split(":", 1)[0] for said in found} == {line.split(":", 1)[0]}, found


@pytest.mark.parametrize(
    ("markdown", "target"),
    [
        ("[a page](docs/faq.md)", "docs/faq.md"),
        ("![a picture](docs/a.png)", "docs/a.png"),
        ("[a page][faq]\n\n[faq]: docs/faq.md", "docs/faq.md"),
        ('<a class="x" href="LICENSE">', "LICENSE"),
        ('<img src="docs/a.png">', "docs/a.png"),
        ("<source srcset='docs/a.svg'>", "docs/a.svg"),
    ],
)
def test_a_relative_link_is_found_however_the_page_writes_it(
    tmp_path: Path, markdown: str, target: str
) -> None:
    """The first version of the hook that rewrites the README handled one way to write a link and
    missed the other, while its test said the page was right. This reads the finished page for
    every way there is."""
    files = _right()
    text = files[ARM_WHEEL][ARM_INFO]
    assert isinstance(text, str)
    files[ARM_WHEEL][ARM_INFO] = f"{text}\n{markdown}\n"
    assert _say(tmp_path, files) == [
        f"{ARM_WHEEL}: the long description has a relative link: {target!r}"
    ]


def test_a_file_over_its_bound_is_named_with_both_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A picture or a log that slips into a package is right in every other way, so the size is
    what finds it. The bound is lowered here to one byte under the file."""
    _tree(tmp_path / "repo")
    _write(tmp_path / "dist", _right())
    size = (tmp_path / "dist" / CORE_SDIST).stat().st_size
    monkeypatch.setattr(script, "MOST_BYTES", {"roboglot": size})
    monkeypatch.setattr(script, "MOST_BYTES_OTHERWISE", 10 * size)
    expected = script.projects(tmp_path / "repo")
    at_the_bound = script.problems(tmp_path / "dist", expected)
    assert not [line for line in at_the_bound if line.startswith(CORE_SDIST)]
    monkeypatch.setattr(script, "MOST_BYTES", {"roboglot": size - 1})
    assert f"{CORE_SDIST}: {size:,} bytes, over its bound of {size - 1:,}" in script.problems(
        tmp_path / "dist", expected
    )


@pytest.mark.parametrize("name", [CORE_WHEEL, CORE_SDIST])
def test_a_file_that_is_cut_short_is_named_and_the_rest_are_still_read(
    tmp_path: Path, name: str
) -> None:
    """A build that was interrupted leaves half a file, and a traceback about one of them would
    hide what is wrong with the others."""
    files = _right()
    del files[ARM_SDIST]["LICENSE"]
    _tree(tmp_path / "repo")
    _write(tmp_path / "dist", files)
    path = tmp_path / "dist" / name
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    found = script.problems(tmp_path / "dist", script.projects(tmp_path / "repo"))
    assert len(found) == 2, found
    assert found[0].startswith(f"{name}: could not be read: ")
    assert found[1] == f"{ARM_SDIST}: has no LICENSE"


def test_the_words_are_the_ones_the_tree_may_not_say() -> None:
    """The script spells them a second time, since it runs with no pytest to import. A word added
    to `tests/test_names.py` and not here would be kept out of the tree and let into a wheel."""
    spelled = {
        word: (pattern.pattern, pattern.flags, scope.pattern)
        for word, (pattern, scope) in script.WORDS.items()
        if word != "earlier-name"
    }
    assert spelled == {
        word: (pattern.pattern, pattern.flags, scope.pattern)
        for word, (_, pattern, scope) in test_names.RETIRED.items()
    }
    assert script.EARLIER == test_names.EARLIER


@pytest.mark.parametrize(
    ("path", "text", "word"),
    [
        ("roboglot/cli.py", f"# {test_names.EARLIER.title()} said so", "earlier-name"),
        ("roboglot/cli.py", "class Fl" + "eet:", "fleet-class"),
        ("roboglot/cli.py", "load('hello" + ".du" + "ck')", "task-file-extension"),
    ],
)
def test_a_word_the_tree_may_not_say_is_named_by_its_line(
    tmp_path: Path, path: str, text: str, word: str
) -> None:
    files = _right()
    files[CORE_WHEEL][path] = f"\n{text}\n"
    assert _say(tmp_path, files) == [
        f"{CORE_WHEEL}: {path}:2 says a word the tree may not say ({word})"
    ]


def test_a_path_with_the_earlier_name_is_found_in_a_picture_too(tmp_path: Path) -> None:
    """A file that is not text has no line to read, and its name is on every machine that
    installs it."""
    files = _right()
    path = f"roboglot/{test_names.EARLIER}.png"
    files[CORE_WHEEL][path] = b"\x89PNG\xff"
    assert _say(tmp_path, files) == [
        f"{CORE_WHEEL}: {path} is named with a word the tree may not say (earlier-name)"
    ]


def test_the_command_line_exits_one_with_a_line_for_each_thing_and_two_for_no_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = _right()
    del files[ARM_SDIST]["LICENSE"]
    del files[ARM_SDIST]["NOTICE"]
    _tree(tmp_path / "repo")
    _write(tmp_path / "dist", files)
    assert script.main([str(tmp_path / "dist")], repo=tmp_path / "repo") == 1
    said = capsys.readouterr()
    assert said.out.splitlines() == [
        f"{ARM_SDIST}: has no LICENSE",
        f"{ARM_SDIST}: has no NOTICE",
    ]
    assert "publish none of these files" in said.err
    with pytest.raises(SystemExit) as stopped:
        script.main([str(tmp_path / "nowhere")], repo=tmp_path / "repo")
    assert stopped.value.code == 2


def test_the_real_tree_is_eleven_projects_and_every_bound_names_one() -> None:
    """The script takes what to expect from the tree, so a package it did not see would be one it
    never misses, and a bound under a name that is gone would bound nothing. The core comes
    first, then each adapter, then roboglot-caap and roboglot-robolab."""
    found = script.projects(REPO)
    names = [project.name for project in found]
    adapters = sorted(p.parent.name for p in REPO.glob("adapters/*/pyproject.toml"))
    assert names == [
        "roboglot",
        *(f"roboglot-{a.replace('_', '-')}" for a in adapters),
        "roboglot-caap",
        "roboglot-robolab",
    ]
    assert len(names) == 11
    assert len({project.version for project in found}) == 1
    assert set(script.MOST_BYTES) <= set(names)
