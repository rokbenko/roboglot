"""The files around the code, held to it: GitHub's own, the root pages and the READMEs of the
packages and the bridges.

A person meets these before any page under `docs/`: the form for a bug, the page that says what to
send, the README of a package on PyPI. Each of them repeats something the code decides, a flag a
record hides, a step of a checklist, a protocol's name, and most of those had drifted.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from roboglot.adapters.catalogue import ADAPTERS
from roboglot.command import BODY_FLAGS, SECRET_FLAGS, URL_FLAGS
from roboglot_microduck import upstream_api as microduck

REPO = Path(__file__).resolve().parents[1]
FORMS = REPO / ".github" / "ISSUE_TEMPLATE"
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
GITHUB = PROJECT["urls"]["Repository"]
NUMBER_WORDS = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _one_line(text: str) -> str:
    """A page's text as a reader sees it, the quote marks of an alert's lines taken out."""
    return " ".join(re.sub(r"^> ?", "", text, flags=re.M).split())


def _forms_that_ask_for_the_terminal() -> list[str]:
    return sorted(p.name for p in FORMS.glob("*.yml") if "`terminal.txt`" in p.read_text("utf-8"))


@pytest.mark.parametrize(
    "name",
    [
        "CONTRIBUTING.md",
        "SECURITY.md",
        *(f".github/ISSUE_TEMPLATE/{form}" for form in _forms_that_ask_for_the_terminal()),
    ],
)
def test_a_page_that_says_what_a_record_hides_names_every_flag_it_hides(name: str) -> None:
    """Each of these tells a person what is safe to paste. All but SECURITY.md named two of the
    four secret flags and three of the six that take a URL, and said nothing else was hidden, and
    SECURITY.md left `--map-address` out of the six it counted."""
    text = _one_line(_read(name))
    missing = [f for f in (*SECRET_FLAGS, *URL_FLAGS, *BODY_FLAGS) if f"`{f}`" not in text]
    assert not missing, f"{name} does not say a record hides what {missing} carry"
    if name == "SECURITY.md":
        assert f"The {NUMBER_WORDS[len(URL_FLAGS)]} flags that take a URL" in text


def _steps_offered(form: str) -> list[int]:
    fields = yaml.safe_load((FORMS / form).read_text(encoding="utf-8"))["body"]
    (step,) = [field for field in fields if field.get("id") == "step"]
    return [int(re.match(r"\d+", option)[0]) for option in step["attributes"]["options"]]  # type: ignore[index]


@pytest.mark.parametrize(
    ("form", "adapter", "step", "first"),
    [
        # the arm's first three are the bench: what it is, its sweep and its switch
        ("lerobot-hardware-report.yml", "lerobot", r"^(\d+)\. \*\*", 4),
        ("microduck-hardware-report.yml", "microduck", r"^## (\d+)\. ", 1),
        ("open-duck-hardware-report.yml", "open_duck", r"^## (\d+)\. ", 1),
    ],
)
def test_a_hardware_report_offers_the_steps_its_checklist_has(
    form: str, adapter: str, step: str, first: int
) -> None:
    """The form asks which step of the checklist a person reached, so a step the checklist gains
    or loses moves both."""
    checklist = _read(f"docs/adapters/{adapter}/hardware-checklist.md")
    steps = [int(number) for number in re.findall(step, checklist, flags=re.M)]
    assert _steps_offered(form) == [number for number in steps if number >= first]


def test_the_microduck_s_form_and_the_plan_name_the_api_roboglot_read() -> None:
    """Both still said API 41 after the read of 2026-11-08 moved the pin to API 50, so a person
    whose robot is the one Roboglot read was told to expect a warning."""
    version, floor = microduck.API_VERSION.name, microduck.API_FLOOR.name
    form = _one_line((FORMS / "microduck-hardware-report.yml").read_text(encoding="utf-8"))
    assert f"from API {floor} up and warns when it is not the {version} it read" in form
    plan = _one_line(_read("PLAN.md"))
    assert f"read at {microduck.RELEASE} on API v{version}, a `robotd` on any version" in plan
    assert f"from API v{floor} up served with a warning when it is not v{version}" in plan


def _bridges() -> list[str]:
    return sorted(path.name for path in (REPO / "bridge").iterdir() if any(path.glob("*.py")))


def test_every_wire_protocol_with_a_version_is_on_the_public_surface() -> None:
    """RELEASING.md lists the protocols that carry a version of their own, and the list missed one
    of the bridges Roboglot ships for a robot."""
    sources = [
        *(REPO / "bridge").glob("*/*.py"),
        REPO / "adapters" / "lerobot" / "src" / "roboglot_lerobot" / "policy" / "protocol.py",
    ]
    names = {
        name
        for path in sources
        for name in re.findall(
            r'^PROTOCOL = "([\w-]+)"$', path.read_text(encoding="utf-8"), flags=re.M
        )
    }
    assert len(names) > 3, names
    missing = sorted(name for name in names if f"`{name}`" not in _read("RELEASING.md"))
    assert not missing, f"RELEASING.md's public surface leaves out {missing}"


def test_contributing_counts_and_names_every_bridge() -> None:
    """CONTRIBUTING.md said there were four lots of code under `bridge/` and named four, after a
    fifth had been added."""
    bridges = _bridges()
    said = re.search(
        r"there are (\w+) lots of it now \(([^)]*)\)", _one_line(_read("CONTRIBUTING.md"))
    )
    assert said, "CONTRIBUTING.md no longer counts what is under bridge/"
    assert said[1] == NUMBER_WORDS[len(bridges)], (said[1], bridges)
    assert sorted(re.findall(r"`(\w+)/`", said[2])) == bridges


#: How SECURITY.md names each body where it says who stops it.
_BODY_WORDS = {
    "microduck": "a Microduck",
    "open_duck": "an Open Duck Mini",
    "rosbridge": "A rosbridge base",
    "lerobot": "a LeRobot arm",
    "xlerobot": "An XLeRobot's",
    "alohamini": "an AlohaMini's",
    "toddlerbot": "A ToddlerBot",
    "rosarm": "An industrial arm on ROS 2",
}


def test_security_says_who_stops_every_body_roboglot_drives() -> None:
    """The paragraph went through the bodies one by one and stopped one short: the
    industrial arm, which finishes the move it was given when Roboglot goes quiet, was not in it."""
    assert set(_BODY_WORDS) == {a.name for a in ADAPTERS if a.kind == "adapter"}
    section = (
        _read("SECURITY.md")
        .split('## What "security" means', 1)[1]
        .split("\n\nRoboglot also", 1)[0]
    )
    text = _one_line(section)
    missing = [words for words in _BODY_WORDS.values() if words not in text]
    assert not missing, f"SECURITY.md does not say who stops {missing}"


def test_the_readme_gives_the_core_s_size_once() -> None:
    """One page said the core install was about 120 MB and about 250 MB. It says it in one place
    now, under Installation, and a second place that could disagree with it fails here."""
    sizes = re.findall(r"about (\d+) MB", _read("README.md"))
    assert len(sizes) == 1, sizes


def test_every_package_s_readme_opens_with_the_name_pip_installs() -> None:
    """The Open Duck Mini's was headed with its import name, which PyPI shows over a package
    called something else. Each adapter's is held to it, and roboglot-caap's and
    roboglot-robolab's."""
    adapters = sorted(path.parent for path in (REPO / "adapters").glob("*/pyproject.toml"))
    assert len(adapters) == len(_BODY_WORDS)
    for folder in [*adapters, REPO / "caap", REPO / "robolab"]:
        name = tomllib.loads((folder / "pyproject.toml").read_text("utf-8"))["project"]["name"]
        title = (folder / "README.md").read_text(encoding="utf-8").splitlines()[0]
        assert title == f"# {name}", folder.name


def test_a_new_issue_is_a_form_or_one_of_the_places_for_everything_else() -> None:
    """Blank issues are off, so whatever no form is for needs a link beside them: a vulnerability
    in private, and a question and an idea in Discussions. SUPPORT.md sends people to the same
    places."""
    config: dict[str, Any] = yaml.safe_load((FORMS / "config.yml").read_text(encoding="utf-8"))
    assert config["blank_issues_enabled"] is False
    links = config["contact_links"]
    assert all(set(link) == {"name", "url", "about"} for link in links), links
    private = f"{GITHUB}/security/advisories/new"
    talk = [f"{GITHUB}/discussions/categories/{category}" for category in ("q-a", "ideas")]
    assert [link["url"] for link in links] == [private, *talk]
    assert private in _read("SECURITY.md")
    assert [url for url in talk if url not in _read("SUPPORT.md")] == []


def test_the_code_s_owner_is_the_repository_s() -> None:
    """A login that does not exist, or has no write access, is ignored by GitHub in silence."""
    rules = [
        line.split()
        for line in _read(".github/CODEOWNERS").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert rules == [["*", "@" + GITHUB.split("/")[-2]]]


def test_the_citation_says_what_the_package_says_of_itself() -> None:
    """It carries no version and no date, which a release would have to move by hand."""
    cited = yaml.safe_load(_read("CITATION.cff"))
    assert cited["cff-version"] == "1.2.0" and cited["message"] and cited["type"] == "software"
    assert cited["title"].lower() == PROJECT["name"]
    assert PROJECT["description"].startswith(cited["abstract"])
    assert cited["license"] == PROJECT["license"]
    assert cited["repository-code"] == GITHUB
    authors = [f"{who['given-names']} {who['family-names']}" for who in cited["authors"]]
    assert authors == [who["name"] for who in PROJECT["authors"]]
    assert not {"version", "date-released"} & set(cited)
