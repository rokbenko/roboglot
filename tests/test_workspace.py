"""Eleven packages are released together, so nothing about them may drift apart.

Roboglot is one repository and eleven distributions now: the core, one per robot, roboglot-caap,
which is no robot, and roboglot-robolab, whose robot is a benchmark's. That buys an install with no
robot in it, and it costs a set of facts that have to agree and that no single file owns. A version
in eleven places, a catalogue in the core that names eight adapters none of which it imports, an
entry point in each of those eight, in roboglot-robolab and in nothing else, and a dependency window
in both directions. Every one of those is a thing somebody can half-update.
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import importlib.util
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

import roboglot
from roboglot.adapters.base import LEROBOT_PYTHONS, no_lerobot_here
from roboglot.adapters.catalogue import ADAPTERS, BY_NAME, ENTRY_POINT_GROUP
from roboglot.adapters.factory import adapter_names, info, is_installed
from roboglot_lerobot import upstream_api
from tests.adapter_layout import UNPUBLISHED
from tests.support import load_script

REPO = Path(__file__).resolve().parents[1]
ADAPTER_MEMBERS = sorted(p for p in (REPO / "adapters").glob("*/pyproject.toml"))
"""The `pyproject.toml` of each robot Roboglot publishes, found by its entry point."""
NAMES = [p.parent.name for p in ADAPTER_MEMBERS]
CAAP = REPO / "caap" / "pyproject.toml"
"""roboglot-caap's: a package of its own and no robot, which the core imports only inside the
commands of `roboglot caap`."""
ROBOLAB = REPO / "robolab" / "pyproject.toml"
"""roboglot-robolab's: the simulated arm of a benchmark, found by its entry point as an adapter is
and none of the robots Roboglot publishes (`tests.adapter_layout.UNPUBLISHED`)."""
MEMBERS = [*ADAPTER_MEMBERS, CAAP, ROBOLAB]
"""Every package but the core: the adapters, roboglot-caap and roboglot-robolab, each a workspace
member."""
MEMBER_IDS = [*NAMES, "caap", "robolab"]


def _page(member: Path) -> str:
    """The page a package's `Documentation` address names: a robot's own under docs/adapters/,
    and the guides of roboglot-caap and roboglot-robolab."""
    if member in (CAAP, ROBOLAB):
        return f"docs/guides/{member.parent.name}/README.md"
    return f"docs/adapters/{member.parent.name}/README.md"


def _toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _dist(requirement: str) -> str:
    """The distribution a requirement names, without its extras or its version window."""
    return re.split(r"[\[><=]", requirement, maxsplit=1)[0]


WINDOW = re.compile(
    r"(?P<dist>roboglot(?:-[a-z-]+)?)(?:\[[a-z]+\])?"
    r">=(?P<floor>\d+\.\d+(?:\.\d+)?),<(?P<ceiling>\d+\.\d+)"
)
"""A window one of the eleven packages pins another with, as `scripts/set_version.py` writes
it."""


def _release(text: str) -> tuple[int, ...]:
    """A version's numbers, with the zeros PEP 440 reads into a shorter one: 0.16 is 0.16.0."""
    numbers = tuple(int(n) for n in text.split("."))
    return numbers + (0,) * (3 - len(numbers))


def _window_breach(requirement: str, version: str) -> str | None:
    """What is wrong with the window `requirement` pins for packages released as `version`, or
    None. RELEASING.md: a window starts at the release it ships in and ends before the next
    minor, `>=X.Y.Z,<X.Y+1`, so a patch raises every floor to itself and a minor moves the
    whole window. A window written before 0.16.1, from the minor alone (`>=0.16`), starts at
    the same release, since PEP 440 reads 0.16 as 0.16.0."""
    window = WINDOW.fullmatch(requirement)
    if window is None:
        return f"{requirement} has no window scripts/set_version.py writes"
    major, minor, _ = _release(version)
    if _release(window["floor"]) != _release(version):
        return f"{requirement} does not start at {version}, the release it ships in"
    if _release(window["ceiling"]) != (major, minor + 1, 0):
        return f"{requirement} does not end before {major}.{minor + 1}, the next minor"
    return None


def test_every_package_directory_is_a_workspace_member() -> None:
    """`uv` resolves a member from the globs in the root, so a package that is not matched by
    one installs from PyPI instead of from the checkout, and a contributor's change to it is
    silently not the one under test. The members are every adapter's folder, roboglot-caap's and
    roboglot-robolab's, and the root answers each of them from the workspace."""
    root = _toml(REPO / "pyproject.toml")
    assert root["tool"]["uv"]["workspace"]["members"] == ["adapters/*", "caap", "robolab"]
    sources = root["tool"]["uv"]["sources"]
    for member in MEMBERS:
        dist = _toml(member)["project"]["name"]
        assert sources.get(dist) == {"workspace": True}, dist
    assert [_toml(m)["project"]["name"] for m in ADAPTER_MEMBERS] == [
        f"roboglot-{name.replace('_', '-')}" for name in NAMES
    ]
    assert _toml(CAAP)["project"]["name"] == "roboglot-caap"
    assert _toml(ROBOLAB)["project"]["name"] == "roboglot-robolab"


@pytest.mark.parametrize("member", MEMBERS, ids=MEMBER_IDS)
def test_a_package_carries_the_same_version_as_the_core(member: Path) -> None:
    """Each package carries its own `__version__`, because a package's sdist holds only its
    own source and cannot read the core's. They ship together, so they must not differ.
    `scripts/set_version.py` writes all eleven at once for exactly this reason."""
    src = next((member.parent / "src").glob("roboglot_*/__init__.py"))
    found = re.search(r'^__version__ = "([^"]+)"$', src.read_text(encoding="utf-8"), re.M)
    assert found, f"{src} has no __version__"
    assert found.group(1) == roboglot.__version__


@pytest.mark.parametrize("member", MEMBERS, ids=MEMBER_IDS)
def test_a_package_is_described_on_pypi_the_way_the_core_is(member: Path) -> None:
    """The adapters said only their name, their licence and two addresses, so a search by
    classifier never found one and its page linked to no issues and no changelog. Every package
    says what the core says, and differs in its own documentation page and its keywords, which
    are words the core uses too. The hatchling they are built with is the core's as well, since
    an older one writes no licence expression into the metadata at all."""
    root, data = _toml(REPO / "pyproject.toml"), _toml(member)
    core, package = root["project"], data["project"]
    for key in ("license", "license-files", "requires-python", "authors", "classifiers"):
        assert package[key] == core[key], key
    assert data["build-system"] == root["build-system"]
    page = _page(member)
    assert (REPO / page).is_file()
    documentation = f"{core['urls']['Repository']}/blob/main/{page}"
    assert package["urls"] == {**core["urls"], "Documentation": documentation}
    assert package["keywords"] and set(package["keywords"]) <= set(core["keywords"])
    heading = (member.parent / "README.md").read_text(encoding="utf-8").splitlines()[0]
    assert heading == f"# {package['name']}", "the heading of its PyPI page is not its name"


def test_the_core_s_addresses_are_the_repository_s_and_its_licence_is_an_expression() -> None:
    """What the test above holds the ten to. PEP 639 retires the `License ::` classifiers beside
    a licence expression, and an installer reads one or the other, never both."""
    project = _toml(REPO / "pyproject.toml")["project"]
    repository = "https://github.com/rokbenko/roboglot"
    assert project["urls"] == {
        "Homepage": repository,
        "Repository": repository,
        "Issues": f"{repository}/issues",
        "Documentation": f"{repository}/blob/main/docs/README.md",
        "Changelog": f"{repository}/blob/main/CHANGELOG.md",
    }
    assert (REPO / "docs" / "README.md").is_file() and (REPO / "CHANGELOG.md").is_file()
    assert project["license"] == "Apache-2.0"
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]
    assert "Typing :: Typed" in project["classifiers"]


@pytest.mark.parametrize("member", MEMBERS, ids=MEMBER_IDS)
def test_a_package_ships_the_licence_the_notice_and_its_types(member: Path) -> None:
    """Apache-2.0 asks whoever hands the code on to hand on the licence and the NOTICE with it,
    and an adapter's files held neither. A build reads only its own project's folder, so each has
    a copy, and the copies are the root's byte for byte: change the root's and copy it over.
    roboglot-caap's sdist and roboglot-robolab's name each file from their folder's root, with a
    slash in front. `py.typed` is what makes a type checker read an installed package's
    annotations."""
    root = _toml(REPO / "pyproject.toml")["project"]
    assert root["license-files"] == ["LICENSE", "NOTICE"]
    taken = _toml(member)["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    for name in root["license-files"]:
        copy = member.parent / name
        assert copy.read_bytes() == (REPO / name).read_bytes(), f"{copy} is not the root's"
        assert {name, f"/{name}"} & set(taken), f"the sdist leaves {name} out"
    (package,) = (member.parent / "src").glob("roboglot_*")
    assert (package / "py.typed").is_file()
    assert (REPO / "roboglot" / "py.typed").is_file()


@pytest.mark.parametrize("member", MEMBERS, ids=MEMBER_IDS)
def test_a_package_allows_the_core_it_is_released_with_and_none_before_it(member: Path) -> None:
    """The window a package allows has to admit the core it ships beside, or the release
    resolves to nothing on the day it is published. It admits no core from before it either,
    so a package from a patch never installs beside a core that lacks what the patch gave it,
    and it ends before the next minor, where the interface moves (RELEASING.md)."""
    data = _toml(member)
    pin = next(d for d in data["project"]["dependencies"] if d.startswith("roboglot>="))
    breach = _window_breach(pin, roboglot.__version__)
    assert breach is None, breach


@pytest.mark.parametrize("member", ADAPTER_MEMBERS, ids=NAMES)
def test_an_adapter_declares_the_entry_point_that_makes_it_findable(member: Path) -> None:
    """The entry point is the whole mechanism: an adapter that does not declare one is
    installed and invisible, which looks exactly like an adapter that is not installed."""
    name = member.parent.name
    declared = _toml(member)["project"]["entry-points"][ENTRY_POINT_GROUP]
    assert declared == {name: f"roboglot_{name}"}, declared


def test_roboglot_caap_is_no_adapter_and_the_core_names_it_only_inside_its_commands() -> None:
    """roboglot-caap is a package of the workspace and no robot (the owner's word, 2026-12-17):
    it declares no entry point in the group a robot is found by, so `list-adapters` never shows
    it and no `--robot` names it, the catalogue has no row for it and `roboglot[robots]` leaves it
    out. The core imports it only inside the commands of `roboglot caap`, in the function that
    runs, so an install without it is the Roboglot it was but for those commands. It asks for the
    arm's package in the window it asks for the core in, since both ship in one release."""
    project = _toml(CAAP)["project"]
    assert ENTRY_POINT_GROUP not in project.get("entry-points", {}), project.get("entry-points")
    assert "roboglot-caap" not in {f"roboglot-{row.name.replace('_', '-')}" for row in ADAPTERS}
    extras = _toml(REPO / "pyproject.toml")["project"]["optional-dependencies"]
    assert "roboglot-caap" not in {_dist(d) for d in extras["robots"]}
    deps = project["dependencies"]
    core = next(d for d in deps if d.startswith("roboglot>="))
    arm = next(d for d in deps if d.startswith("roboglot-lerobot>="))
    assert arm.removeprefix("roboglot-lerobot") == core.removeprefix("roboglot"), deps
    naming = [
        path.relative_to(REPO).as_posix()
        for path in sorted((REPO / "roboglot").rglob("*.py"))
        if re.search(r"\broboglot_caap\b", path.read_text(encoding="utf-8"))
    ]
    assert naming == ["roboglot/cli.py"], f"the core names roboglot_caap: {naming}"
    # every line of cli.py that names it is inside a function, so no import of the module does
    text = (REPO / "roboglot" / "cli.py").read_text(encoding="utf-8")
    functions = [
        range(node.lineno, (node.end_lineno or node.lineno) + 1)
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    outside = [
        number
        for number, line in enumerate(text.splitlines(), start=1)
        if re.search(r"\broboglot_caap\b", line) and not any(number in f for f in functions)
    ]
    assert not outside, f"cli.py names roboglot_caap outside a function at lines {outside}"


def test_roboglot_robolab_is_found_as_an_adapter_is_and_is_none_of_the_robots_published() -> None:
    """roboglot-robolab is the simulated arm of a benchmark (ADR-0085). It declares the entry point
    an adapter is found by, so where it is installed `list-adapters` shows it and `--robot
    robolab:mock` names it, and nothing that lists or counts Roboglot's robots does: it has no
    catalogue row, `roboglot[robots]` leaves it out, and it comes with an extra of its own. No
    module of the core names it, so what the core knows of it is what it knows of any adapter it
    does not publish. And no simulator comes with it, as a requirement or as an extra: RoboLab, its
    Isaac Sim and its torch are installed on their own, in their own Python."""
    project = _toml(ROBOLAB)["project"]
    assert project["entry-points"] == {ENTRY_POINT_GROUP: {"robolab": "roboglot_robolab"}}
    assert set(UNPUBLISHED) == {"robolab"} and not set(UNPUBLISHED) & set(BY_NAME)
    extras = _toml(REPO / "pyproject.toml")["project"]["optional-dependencies"]
    assert "roboglot-robolab" not in {_dist(d) for d in extras["robots"]}
    assert [_dist(d) for d in extras["robolab"]] == ["roboglot-robolab"]
    assert "optional-dependencies" not in project, project["optional-dependencies"]
    asked = {_dist(d) for d in project["dependencies"]}
    simulators = {"robolab", "isaacsim", "isaaclab", "mujoco", "torch"}
    assert "roboglot" in asked and not asked & simulators, asked & simulators
    naming = [
        path.relative_to(REPO).as_posix()
        for path in sorted((REPO / "roboglot").rglob("*.py"))
        if re.search(r"\broboglot_robolab\b", path.read_text(encoding="utf-8"))
    ]
    assert not naming, f"the core names roboglot_robolab: {naming}"


def test_the_command_line_loads_roboglot_caap_only_when_a_caap_command_runs() -> None:
    """The whole command line built, and its help and the caap group's printed, in a process of its
    own: none of it loads roboglot_caap, which only a caap command that runs imports."""
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from roboglot.cli import app\n"
        "for args in (['--help'], ['caap', '--help'], ['caap', 'cell', 'show', '--help']):\n"
        "    assert CliRunner().invoke(app, args).exit_code == 0, args\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'roboglot_caap'))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout


def test_the_arm_family_installs_the_binding_it_drives_through_in_the_same_window() -> None:
    """The industrial arms are a family over rosbridge's binding (ADR-0075): their transport
    builds its roslibpy through `roboglot_rosbridge.ws` and reads the protocol from its refs, so
    an arm with no rosbridge package does not import, and the SDK it asks for is the binding's
    own extra. Both windows are the core's and move with it, and `scripts/set_version.py` moves
    every window it finds, which this holds too: a release that moved one of the two would leave
    the package uninstallable."""
    member = _toml(REPO / "adapters" / "rosarm" / "pyproject.toml")
    deps = member["project"]["dependencies"]
    core = next(d for d in deps if d.startswith("roboglot>="))
    binding = next(d for d in deps if d.startswith("roboglot-rosbridge>="))
    assert binding.removeprefix("roboglot-rosbridge") == core.removeprefix("roboglot"), deps
    (sdk,) = member["project"]["optional-dependencies"]["sdk"]
    assert sdk == "roboglot-rosbridge[sdk]" + core.removeprefix("roboglot"), sdk
    assert member["tool"]["uv"]["sources"]["roboglot-rosbridge"] == {"workspace": True}
    script = (REPO / "scripts" / "set_version.py").read_text(encoding="utf-8")
    pattern = re.search(r"WINDOW = re\.compile\(r'(.+)'\)", script)
    assert pattern, "scripts/set_version.py has no WINDOW to read"
    windows = f"{core!r} {binding!r} {sdk!r}".replace("'", '"')
    assert len(re.findall(pattern.group(1), windows)) == 3


def test_the_core_publishes_an_extra_for_every_robot_it_names() -> None:
    """The catalogue is what `list-adapters` prints on a machine with nothing installed, so
    the extra it names has to be one that exists and that pulls in that adapter's package."""
    extras = _toml(REPO / "pyproject.toml")["project"]["optional-dependencies"]
    for row in ADAPTERS:
        assert row.extra, f"{row.name} names no extra to install it with"
        key = row.extra.removeprefix("roboglot[").removesuffix("]")
        assert key in extras, f"{row.extra} is not an extra this package has"
        dist = f"roboglot-{row.name.replace('_', '-')}"
        assert any(d.startswith(dist) for d in extras[key]), (key, extras[key])
    assert {_dist(d) for d in extras["robots"]} == {
        f"roboglot-{r.name.replace('_', '-')}" for r in ADAPTERS
    }


def test_every_extra_pins_the_adapter_it_installs_to_this_release() -> None:
    """An extra that names an adapter and no window lets `roboglot[microduck]==0.10.0` resolve an
    adapter from another release, which for the first release that publishes them means a later
    one, and the only thing that rejects that is the adapter's own back-pin, which arrives as a
    resolver error rather than as the right version. Both windows are written by
    `scripts/set_version.py` in one pass, so they have to agree: each starts at this release and
    ends before the next minor. No extra is exempt: what a contributor installs is the `dev`
    dependency group, which is not an extra, and the test below holds it."""
    extras = _toml(REPO / "pyproject.toml")["project"]["optional-dependencies"]
    breaches = []
    for key, requirements in extras.items():
        for requirement in requirements:
            if not requirement.startswith("roboglot-"):
                continue
            if (breach := _window_breach(requirement, roboglot.__version__)) is not None:
                breaches.append(f"{key}: {breach}")
    assert not breaches, breaches


def test_the_dev_group_installs_every_package_from_the_workspace_and_is_never_published() -> None:
    """A contributor's environment was the `dev` extra, published with the wheel, so
    `roboglot[dev]` was offered to every user with ten adapters and no window on any of them. It
    is the `dev` dependency group now, which no wheel carries and a bare `uv sync` installs, and
    it names each adapter bare: no window, so the workspace answers it at the checkout's own
    version, and no `[sdk]`, so no robot SDK comes with it. roboglot-caap and roboglot-robolab are
    named bare too: neither has an extra, and the workspace answers both as it answers the
    adapters. An extra named `dev` again would be published again, and a group uv no longer
    installs by default would leave a bare `uv sync` without the suite's tools."""
    root = _toml(REPO / "pyproject.toml")
    assert "dev" not in root["project"]["optional-dependencies"]
    dev = root["dependency-groups"]["dev"]
    adapters = {f"roboglot-{name.replace('_', '-')}" for name in NAMES}
    assert {_dist(d) for d in dev} >= adapters, adapters - {_dist(d) for d in dev}
    for requirement in dev:
        if _dist(requirement) in adapters:
            assert requirement == _dist(requirement), f"the dev group pins {requirement}"
            assert root["tool"]["uv"]["sources"][requirement] == {"workspace": True}
    for beside in ("roboglot-caap", "roboglot-robolab"):
        assert beside in dev, f"the dev group leaves {beside} out, or pins it"
        assert root["tool"]["uv"]["sources"][beside] == {"workspace": True}
    defaults = root["tool"]["uv"].get("default-groups", ["dev"])  # uv's own default is ["dev"]
    assert defaults == "all" or "dev" in defaults, "a bare uv sync no longer installs dev"


def _windows(root: Path) -> list[str]:
    """Every window in the eleven `pyproject.toml` files under `root`, as written."""
    found = []
    for path in [
        root / "pyproject.toml",
        *sorted(root.glob("adapters/*/pyproject.toml")),
        root / "caap" / "pyproject.toml",
        root / "robolab" / "pyproject.toml",
    ]:
        found += re.findall(r'"(roboglot[^"]*>=[^"]*)"', path.read_text(encoding="utf-8"))
    return found


def test_set_version_starts_every_window_at_the_release_for_a_patch_and_for_a_minor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`scripts/set_version.py`, run on a copy of the eleven packages for the next patch and
    then the next minor, writes every window this suite holds the eleven to: a patch raises each
    floor to itself, `>=X.Y.Z,<X.Y+1`, and a minor moves the whole window, `>=X.Y.0,<X.Y+1`. It
    has to read the windows written before 0.16.1, from the minor alone, as well as the ones it
    writes, or the release after would leave every window where it was."""
    script = load_script(REPO / "scripts" / "set_version.py", "set_version")
    kept = [REPO / "pyproject.toml", *MEMBERS, *script.version_files()]
    for path in kept:
        copy = tmp_path / path.relative_to(REPO)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)
    monkeypatch.setattr(script, "REPO", tmp_path)
    count = len(_windows(REPO))
    assert count > len(MEMBERS), "the core's extras pin adapters too"
    major, minor, patch = _release(roboglot.__version__)
    for version in (f"{major}.{minor}.{patch + 1}", f"{major}.{minor + 1}.0"):
        assert script.main(["set_version.py", version]) == 0
        windows = _windows(tmp_path)
        assert len(windows) == count, windows
        for window in windows:
            assert f">={version},<" in window, window
            breach = _window_breach(window, version)
            assert breach is None, breach
        for path in script.version_files():
            assert f'__version__ = "{version}"' in path.read_text(encoding="utf-8"), path


def test_the_catalogue_and_the_installed_adapter_agree_about_the_robot() -> None:
    """The catalogue describes a robot without importing it, which is the only way to list one
    that is not installed. Nothing checks that description against the adapter itself, so this
    does: a backend added to one and not the other is a `--robot` that parses and cannot run. What
    a checkout installs is what the catalogue publishes, but for `UNPUBLISHED`, each named there
    with its reason: `info` reads such a one from its own module, so it has no row to disagree
    with."""
    for name in adapter_names():
        if not is_installed(name):
            continue
        # the described row lives in the core and lists bodies, not a package (ADR-0077)
        where = f"roboglot_{name}" if info(name).kind == "adapter" else f"roboglot.adapters.{name}"
        module = importlib.import_module(where)
        assert tuple(module.BACKENDS) == info(name).backends, name
        if name in UNPUBLISHED:
            assert name not in BY_NAME, f"Roboglot publishes {name}: take it out of UNPUBLISHED"
            continue
        assert name in BY_NAME, f"{name} is installed but Roboglot does not publish it"


def test_the_arms_extras_ask_for_the_release_upstream_api_read() -> None:
    """LeRobot 0.7.0 replaced the library that talks to the arm's motors with rustypot, and
    upstream_api.py was read against it and again at 0.7.1, so `roboglot[lerobot]` and
    `roboglot[lerobot-vla]` ask for 0.7.0 on and stop below the patch after the one read, which
    may move the bus again, and the arm's extra
    holds rustypot below its next minor. Both reach LeRobot through
    roboglot-lerobot's own extras, which is where the window is. Whoever reads a newer one changes
    `PYPI_VERSION_READ`, and this sends them to the windows and the ignore in dependabot.yml.

    The override that lifted 0.6.1's cap on Pillow for a checkout went with 0.6.1: a checkout
    that resolves past what a wheel asks for is CI testing something nobody installs."""
    assert upstream_api.PYPI_VERSION_READ == "0.7.1"
    member = _toml(REPO / "adapters" / "lerobot" / "pyproject.toml")
    extras = member["project"]["optional-dependencies"]
    for name in ("sdk", "vla"):
        (asks,) = [r for r in extras[name] if _dist(r) == "lerobot"]
        assert ">=0.7,<0.7.2;" in asks, f"roboglot-lerobot[{name}] asks for {asks}"
    (bus,) = [r for r in extras["sdk"] if _dist(r) == "rustypot"]
    assert ">=1.13.1,<1.14;" in bus, f"roboglot-lerobot[sdk] asks for {bus}"
    core = _toml(REPO / "pyproject.toml")
    for extra, theirs in (("lerobot", "sdk"), ("lerobot-vla", "vla")):
        (asks,) = core["project"]["optional-dependencies"][extra]
        assert asks.startswith(f"roboglot-lerobot[{theirs}]>="), (
            f"roboglot[{extra}] asks for {asks}"
        )
    assert "override-dependencies" not in core.get("tool", {}).get("uv", {})
    ignores = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    (uv,) = [u for u in ignores["updates"] if u["package-ecosystem"] == "uv"]
    (lerobot,) = [i for i in uv["ignore"] if i["dependency-name"] == "lerobot"]
    assert lerobot["versions"] == [">=0.7.2"], lerobot
    (rustypot,) = [i for i in uv["ignore"] if i["dependency-name"] == "rustypot"]
    assert rustypot["versions"] == [">=1.14"], rustypot


def test_the_arms_extras_bring_lerobot_on_the_pythons_roboglot_says_they_do() -> None:
    """The markers decide where `roboglot[lerobot]` brings LeRobot, and `no_lerobot_here` is what
    doctor and the arm's refusal say about it, in the core, which cannot read an adapter's
    pyproject.toml once both are installed. A marker moved without the other would have doctor
    send a person to a Python that installs nothing, so each is asked of every Python the packages
    declare."""
    declared = [
        tuple(int(n) for n in found.groups())
        for line in _toml(REPO / "pyproject.toml")["project"]["classifiers"]
        if (found := re.fullmatch(r"Programming Language :: Python :: (\d+)\.(\d+)", line))
    ]
    assert set(LEROBOT_PYTHONS) < set(declared), declared
    extras = _toml(REPO / "adapters" / "lerobot" / "pyproject.toml")["project"][
        "optional-dependencies"
    ]
    for requirement in [*extras["sdk"], *extras["vla"]]:
        marker = Requirement(requirement).marker
        assert marker is not None, f"{requirement} is asked for on every Python"
        for major, minor in declared:
            version = f"{major}.{minor}"
            brings = marker.evaluate({"python_version": version, "python_full_version": version})
            assert brings is (no_lerobot_here((major, minor)) is None), (requirement, version)
    assert no_lerobot_here((3, 14)) == (
        "LeRobot has no build for Python 3.14: the real arm and its learned policies need "
        "Python 3.12 or 3.13"
    )


def test_ci_serves_the_policies_on_the_lerobot_their_refs_read() -> None:
    """CI's policy job is what POLICY_PIPELINE's VERIFIED rests on, so it installs the LeRobot
    `policy/upstream_api.py` was read at, and torch from the CPU index inside the window that
    release asks for (`torch>=2.7,<2.16.0`, `torchvision>=0.22.0,<0.30.0`, its pyproject.toml
    lines 62 and 63). The job pinned 0.6.1 by a line of its own, which nothing held to the
    refs, so a re-read could have left CI serving the release before it. The same job runs the
    arm's real backend over LeRobot's own bus, which the arm's refs were read at too, and which
    needs rustypot, so it is the same release and its `[feetech]` extra, and the run requires
    rustypot rather than skipping without it."""
    from roboglot_lerobot.policy import upstream_api as policies

    assert policies.VERSION == upstream_api.VERSION
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["policy"]
    runs = [step.get("run", "") for step in job["steps"]]
    (install,) = [run for run in runs if "lerobot[" in run]
    assert f'"lerobot[xvla,feetech]=={policies.VERSION}"' in install, install
    assert '"torch>=2.7,<2.16" "torchvision>=0.22,<0.30"' in install, install
    assert any("tests/test_lerobot_real_bus.py" in run for run in runs), runs
    assert job["env"]["ROBOGLOT_REQUIRE_LEROBOT_BUS"] == "1"


def test_every_published_adapter_is_installed_for_the_suite() -> None:
    """The dev group carries all eight without their SDKs, so the suite drives every body
    against a mock. One missing would not fail loudly; its tests would quietly skip. It carries
    `UNPUBLISHED` beside them, whose tests would skip the same way."""
    installed = {ep.name for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)}
    published = {row.name for row in ADAPTERS}  # the described row is in the core, no package
    assert published <= installed, published - installed
    assert set(UNPUBLISHED) <= installed, set(UNPUBLISHED) - installed
