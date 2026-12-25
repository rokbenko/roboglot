"""Read every built file before it is published, because nobody can take one back.

PyPI refuses a file name it has had once, even after the file is deleted, so a wheel without a
licence or a page full of dead links stays the one that version has. This opens what
`uv build --all-packages` wrote, the wheel and the sdist of the core, of each adapter, of
roboglot-caap and of roboglot-robolab, and says what is wrong with them, one line for each thing:

    python scripts/check_dist.py dist      # exit 0, or 1 with the list, or 2 for no such folder

What each file has to say is read from the tree this script sits in, so it is run from the tree
the files were built from: a release runs the copy in the tag's own archive (RELEASING.md, step
10). `tests/test_workspace.py` holds that tree's eleven `pyproject.toml` files to each other, and
this holds the files to the tree. Standard library only, so it runs on whatever Python is there.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import tomllib
import zipfile
import zlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from email import message_from_string
from email.message import Message
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CORE = "roboglot"
LICENCE_FILES = ("LICENSE", "NOTICE")

#: The most a file of each project may weigh, in bytes. The wheels 0.34.0 put on PyPI on
#: 2026-11-10 were 1,366,098 for the core, 388,155 for the arm and 173,830 for the largest of the
#: rest, roboglot-robolab's was 500,435 with its nineteen movements on 2026-12-25, and each bound is
#: the round number some 30 to 50 per cent above its own. A file past its bound has gained
#: something: look at what, and raise the bound if it belongs there.
MOST_BYTES = {CORE: 2_000_000, "roboglot-lerobot": 500_000, "roboglot-robolab": 700_000}
MOST_BYTES_OTHERWISE = 250_000

#: What an sdist holds at its root: what a build of it reads, the hook that writes its PyPI page
#: among them. An adapter's adds its source, and so do roboglot-robolab's and roboglot-caap's,
#: whose evidence under `results/` and `policies/` stays out. The core's adds its package, the task
#: files its wheel carries, and `bridge/`, which a robot or a board copies a file from and no wheel
#: has.
SDIST_ROOT = {
    "PKG-INFO",
    ".gitignore",
    "pyproject.toml",
    "README.md",
    "hatch_build.py",
    *LICENCE_FILES,
}
ADAPTER_SDIST_ROOT = SDIST_ROOT | {"src"}
CORE_SDIST_ROOT = SDIST_ROOT | {"roboglot", "tasks", "bridge"}

NEVER = re.compile(r"(?:^|/)(?:tests|examples|__pycache__|\.env[^/]*)(?:/|$)|\.pyc$")
"""A path no built file has, at any depth."""

# Spelled in pieces, because tests/test_names.py reads this file too.
_DUCK, _FLEET = "Duck", "Fl" + "eet"
EARLIER = "qua" + "ckd"

#: The words `tests/test_names.py` keeps out of the tree, and which paths each is kept out of: the
#: project's earlier name in any case, then that file's `RETIRED`, which a test holds these to.
WORDS: dict[str, tuple[re.Pattern[str], re.Pattern[str]]] = {
    "earlier-name": (re.compile(re.escape(EARLIER), re.IGNORECASE), re.compile(r".+")),
    "old-api-names": (
        re.compile(
            rf"\b(?:{_DUCK}Transport|{_DUCK}State|{_DUCK}Session|{_FLEET}Plan"
            rf"|build_{_FLEET.lower()}_server"
            rf"|{_FLEET.lower()}_from_flags|{_FLEET.upper()}_INSTRUCTIONS|{_FLEET.upper()}_MEMORY)\b"
        ),
        re.compile(r".+"),
    ),
    "fleet-class": (re.compile(rf"\b{_FLEET}\b"), re.compile(r".+\.py")),
    "task-file-extension": (
        re.compile(rf"\.{_DUCK.lower()}(?![\w-])", re.IGNORECASE),
        re.compile(r".+"),
    ),
    "task-file-name": (re.compile(f"{_DUCK.lower()}file", re.IGNORECASE), re.compile(r".+")),
}

_ELSEWHERE = r"(?!https?://|#|mailto:)"
RELATIVE = re.compile(
    rf"\]\(\s*{_ELSEWHERE}([^)\s]+)"  # [text](target) and ![text](target)
    rf"|^\[[^\]^][^\]]*\]:\s+{_ELSEWHERE}(\S+)"  # [label]: target
    rf"""|<[^<>]*\s(?:href|src|srcset)\s*=\s*["']{_ELSEWHERE}([^"']+)""",
    re.IGNORECASE | re.MULTILINE,
)
"""A link or an image PyPI cannot resolve, in each way Markdown and raw HTML write one."""

_REQUIREMENT = re.compile(
    rf"(?P<name>{CORE}(?:-[a-z0-9-]+)?)\s*(?:\[[^\]]*\])?\s*\(?(?P<window>[^;()]*)\)?\s*"
    r"(?:;(?P<marker>.*))?"
)
"""A requirement on one of the projects released together, as METADATA writes it."""

_UNREADABLE = (
    OSError,
    EOFError,
    ValueError,
    zlib.error,
    tarfile.TarError,
    zipfile.BadZipFile,
)
"""What a file that is cut short, or is not what its name says, raises as it is read."""


@dataclass(frozen=True)
class Project:
    """One of the projects released together, as the tree describes it."""

    name: str
    version: str
    package: str
    requires_python: str
    licence: str
    licences: dict[str, bytes]
    classifiers: tuple[str, ...]
    urls: dict[str, str]

    @property
    def stem(self) -> str:
        """The start of both file names, and the folder inside the sdist."""
        return f"{self.name.replace('-', '_')}-{self.version}"

    @property
    def wheel(self) -> str:
        return f"{self.stem}-py3-none-any.whl"

    @property
    def sdist(self) -> str:
        return f"{self.stem}.tar.gz"

    @property
    def window(self) -> set[str]:
        """What one project asks of another: from this release up to the next minor."""
        major, minor, _ = self.version.split(".")
        return {f">={self.version}", f"<{major}.{int(minor) + 1}"}


def projects(repo: Path) -> list[Project]:
    """The core, every adapter, roboglot-caap and roboglot-robolab under `repo`, the core first."""
    found = []
    for path in [
        repo / "pyproject.toml",
        *sorted(repo.glob("adapters/*/pyproject.toml")),
        *sorted(repo.glob("caap/pyproject.toml")),
        *sorted(repo.glob("robolab/pyproject.toml")),
    ]:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        project, hatch = data["project"], data["tool"]["hatch"]
        source = path.parent / hatch["version"]["path"]
        version = re.search(
            r'^__version__ = "(\d+\.\d+\.\d+)"$', source.read_text(encoding="utf-8"), re.M
        )
        if version is None:
            raise ValueError(f"{source} has no __version__ of three numbers")
        found.append(
            Project(
                name=project["name"],
                version=version.group(1),
                package=source.parent.name,
                requires_python=project["requires-python"],
                licence=project["license"],
                # the root's for every project, which is what makes the copies copies
                licences={name: (repo / name).read_bytes() for name in LICENCE_FILES},
                classifiers=tuple(project["classifiers"]),
                urls=project["urls"],
            )
        )
    return found


def _contents(path: Path) -> dict[str, bytes]:
    """Every file inside a wheel or an sdist, by its path there."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            return {i.filename: wheel.read(i) for i in wheel.infolist() if not i.is_dir()}
    files = {}
    with tarfile.open(path, "r:gz") as sdist:
        for member in sdist.getmembers():
            if member.isdir():
                continue
            stream = sdist.extractfile(member) if member.isfile() else None
            if stream is None:
                raise ValueError(f"{member.name} is neither a file nor a folder")
            files[member.name] = stream.read()
    return files


def _same(what: str, found: object, expected: object) -> Iterator[str]:
    if found != expected:
        yield f"{what} is {found!a}, not {expected!a}"


def _same_set(what: str, found: Iterable[str], expected: Iterable[str]) -> Iterator[str]:
    found, expected = set(found), set(expected)
    yield from (f"{what} {value!a} is missing" for value in sorted(expected - found))
    yield from (f"{what} {value!a} is not the tree's" for value in sorted(found - expected))


def _requirements(project: Project, metadata: Message) -> Iterator[str]:
    """Each requirement on a project released beside this one is on this release's window, and an
    adapter asks for the core whatever extras it is installed with."""
    on_the_core = False
    for line in metadata.get_all("Requires-Dist", []):
        match = _REQUIREMENT.fullmatch(line.strip())
        if match is None:
            if line.strip().startswith(CORE):
                yield f"Requires-Dist {line!a} could not be read"
            continue
        window = {part.strip() for part in match["window"].split(",") if part.strip()}
        if window != project.window:
            asked = ",".join(sorted(project.window, reverse=True))
            yield f"Requires-Dist {line!a} is not on this release's window, {asked}"
        if match["name"] == CORE and match["marker"] is None:
            on_the_core = True
    if project.name != CORE and not on_the_core:
        yield f"asks for no {CORE}"


def _description(project: Project, text: str) -> Iterator[str]:
    """The long description is the PyPI page, where a relative link leads nowhere and one on
    `main` leads to whatever `main` holds by the day it is read."""
    if not text.strip():
        yield "the long description is empty"
    relative = [next(g for g in m.groups() if g is not None) for m in RELATIVE.finditer(text)]
    for target in dict.fromkeys(relative):  # a link written twice is one thing to mend
        yield f"the long description has a relative link: {target!a}"
    slug = project.urls["Repository"].removeprefix("https://github.com/")
    on_main = re.compile(
        rf"(?:github\.com/{re.escape(slug)}/(?:blob|raw|tree)"
        rf"|raw\.githubusercontent\.com/{re.escape(slug)})/main/[^\s)\"'>]*"
    )
    for link in dict.fromkeys(on_main.findall(text)):
        yield f"the long description follows main, not the tag v{project.version}: {link!a}"


def _metadata(project: Project, raw: bytes) -> Iterator[str]:
    """What METADATA in a wheel, or PKG-INFO in an sdist, has to say."""
    metadata = message_from_string(raw.decode("utf-8"))
    yield from _same("Name", metadata["Name"], project.name)
    yield from _same("Version", metadata["Version"], project.version)
    yield from _same("Requires-Python", metadata["Requires-Python"], project.requires_python)
    yield from _same("License-Expression", metadata["License-Expression"], project.licence)
    yield from _same_set("License-File", metadata.get_all("License-File", []), LICENCE_FILES)
    classifiers = metadata.get_all("Classifier", [])
    yield from _same_set("Classifier", classifiers, project.classifiers)
    for classifier in classifiers:
        if classifier.startswith("License ::"):
            yield f"Classifier {classifier!a} is deprecated beside a licence expression"
    urls = metadata.get_all("Project-URL", [])
    yield from _same_set("Project-URL", urls, [f"{k}, {v}" for k, v in project.urls.items()])
    yield from _requirements(project, metadata)
    yield from _description(project, str(metadata.get_payload()))


def _words(files: dict[str, bytes]) -> Iterator[str]:
    """Every word the tree may not say, in a path or in a file that reads as UTF-8."""
    for path, raw in files.items():
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = ""  # a picture, whose path is read all the same
        for word, (pattern, scope) in WORDS.items():
            if not scope.fullmatch(path):
                continue
            if pattern.search(path):
                yield f"{path} is named with a word the tree may not say ({word})"
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                yield f"{path}:{line} says a word the tree may not say ({word})"


def _common(
    project: Project, files: dict[str, bytes], *, metadata: str, licences: str, typed: str
) -> Iterator[str]:
    """What a wheel and an sdist are both held to, each with its own places for the same files."""
    if metadata in files:
        yield from _metadata(project, files[metadata])
    else:
        yield f"has no {metadata}"
    for name, expected in project.licences.items():
        path = licences + name
        if path not in files:
            yield f"has no {path}"
        elif files[path] != expected:
            yield f"{path} is not the repository's {name}"
    if typed not in files:
        yield f"has no {typed}, so a type checker ignores the package's types"
    for path in files:
        if NEVER.search(path):
            yield f"{path} does not belong in a published file"
    yield from _words(files)


def _wheel(project: Project, files: dict[str, bytes]) -> Iterator[str]:
    info = f"{project.stem}.dist-info"
    for top in sorted({path.split("/", 1)[0] for path in files} - {project.package, info}):
        yield f"{top} is at its root, beside {project.package}"
    yield from _common(
        project,
        files,
        metadata=f"{info}/METADATA",
        licences=f"{info}/licenses/",
        typed=f"{project.package}/py.typed",
    )


def _sdist(project: Project, files: dict[str, bytes]) -> Iterator[str]:
    folder = project.stem + "/"
    outside = sorted(path for path in files if not path.startswith(folder))
    for path in outside:
        yield f"{path} is outside {folder}"
    inside = {p.removeprefix(folder): raw for p, raw in files.items() if p.startswith(folder)}
    core = project.name == CORE
    allowed = CORE_SDIST_ROOT if core else ADAPTER_SDIST_ROOT
    for top in sorted({path.split("/", 1)[0] for path in inside} - allowed):
        yield f"{top} is in the sdist, and no build needs it"
    yield from _common(
        project,
        inside,
        metadata="PKG-INFO",
        licences="",
        typed=f"{'' if core else 'src/'}{project.package}/py.typed",
    )


def problems(folder: Path, expected: Sequence[Project]) -> list[str]:
    """What is wrong with the files in `folder`, a line apiece, each starting with the file's
    name; none when it holds a right wheel and a right sdist of each project and nothing else."""
    out = []
    # uv writes a .gitignore into the folder it builds into, and nothing uploads it
    present = {path.name for path in folder.iterdir()} - {".gitignore"}
    names = {name for project in expected for name in (project.wheel, project.sdist)}
    out += [f"{name}: missing" for name in sorted(names - present)]
    out += [f"{name}: not a file this release has" for name in sorted(present - names)]
    for project in expected:
        most = MOST_BYTES.get(project.name, MOST_BYTES_OTHERWISE)
        for name, check in ((project.wheel, _wheel), (project.sdist, _sdist)):
            if name not in present:
                continue
            path = folder / name
            size = path.stat().st_size
            if size > most:
                out.append(f"{name}: {size:,} bytes, over its bound of {most:,}")
            try:
                out += [f"{name}: {problem}" for problem in check(project, _contents(path))]
            except _UNREADABLE as error:
                out.append(f"{name}: could not be read: {error!a}")
    return out


def main(argv: Sequence[str] | None = None, *, repo: Path = REPO) -> int:
    parser = argparse.ArgumentParser(description="Check every built file before it is published.")
    parser.add_argument("folder", type=Path, help="the folder `uv build --out-dir` wrote into")
    folder = parser.parse_args(argv).folder
    if not folder.is_dir():
        parser.error(f"{folder} is not a folder")
    expected = projects(repo)
    found = problems(folder, expected)
    for line in found:
        print(line)
    if found:
        print(f"{len(found)} things wrong: publish none of these files", file=sys.stderr)
        return 1
    files = [folder / name for p in expected for name in (p.wheel, p.sdist)]
    size = sum(path.stat().st_size for path in files)
    print(f"{len(files)} files of {expected[0].version}, {size:,} bytes, and nothing wrong")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
